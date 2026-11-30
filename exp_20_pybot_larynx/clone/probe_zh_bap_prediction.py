"""Cross-validated prediction of voiced six-band aperiodicity from Mandarin text.

Run with python -m exp_20_pybot_larynx.clone.probe_zh_bap_prediction.
The target is the microphone waveform's pitch-lag estimator, with bap_scale=1.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter1d

from exp_20_pybot_larynx import EXP_DIR
from exp_20_pybot_larynx.clone import probe_zh_final_coverage as probe
from exp_20_pybot_larynx.clone.profile import extract_clone_profile, load_base_speaker_profile
from exp_20_pybot_larynx.clone.verify_clone_melcd import _rms_norm
from exp_20_pybot_larynx.larynx.synth import BAND_CENTERS_6, LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2


CENTERS = np.array([1 / 6, 1 / 2, 5 / 6])
MODES = ("v10", "constant", "shared", "class", "rank", "flat")
DEFAULT_OUTPUT = EXP_DIR / "samples" / "zh_voiced_bap_prediction"


@dataclass
class Segment:
    part: str
    phone: str
    frames: np.ndarray
    phase: np.ndarray


def segments(ctrl, spans):
    output = []
    for span in spans:
        for part, phone, start, end in (
            ("onset", span.onset, span.start_fr, span.split_fr),
            ("final", span.final, span.split_fr, span.end_fr),
        ):
            if end <= start:
                continue
            frames = np.arange(start, end)
            frames = frames[ctrl.voiced[frames] & (ctrl.f0_hz[frames] > 40)]
            if len(frames):
                output.append(Segment(part, phone, frames, (frames - start + 0.5) / (end - start)))
    return output


def analysis(wav):
    return analyze_true_harmonic_env(_rms_norm(wav, -20), bap_scale=1.0)


def interior(voiced):
    # Stay two frames away from every estimated voicing transition.
    return minimum_filter1d(voiced.astype(np.uint8), size=5, mode="constant").astype(bool)


def frame_pairs(real, carrier, ctrl):
    re, rf, rv, _ = real
    ce, cf, cv, _ = carrier
    rv = interior(rv & (rf > 40))
    cv = interior(cv & (cf > 40)) & interior(ctrl.voiced & (ctrl.f0_hz > 40))
    ir, it = probe.dtw_align_real_to_tts(re, real[2], ce, carrier[2])
    good = rv[ir] & cv[it]
    ir, it = ir[good], it[good]
    frames, first = np.unique(it, return_index=True)
    # Pick one observed frame per carrier frame, avoiding an unvoiced gap between tied matches.
    end = np.r_[first[1:], len(ir)]
    refs = ir[(first + end - 1) // 2]
    mapping = np.full(len(ctrl.voiced), -1, dtype=int)
    mapping[frames] = refs
    return mapping


def anchors(segment, real_bap, mapping):
    refs = mapping[segment.frames]
    valid = refs >= 0
    phases, values = segment.phase[valid], real_bap[refs[valid]]
    if len(phases) < 5 or len(np.unique(refs[valid])) < 3:
        return None
    nearest = max(2, int(np.ceil(len(phases) / 3)))
    return np.array([np.median(values[np.argsort(np.abs(phases - c))[:nearest]], axis=0) for c in CENTERS])


def fit_table(records):
    # Repetitions in an original recording cannot give its class mean more votes.
    groups = defaultdict(lambda: defaultdict(list))
    for source, part, phone, points in records:
        for key in (("all",), (part,), (part, phone)):
            groups[key][source].append(points)
    return {
        key: (np.median([np.median(x, axis=0) for x in sources.values()], axis=0), len(sources))
        for key, sources in groups.items()
    }


def forecast(ctrl, parts, table):
    candidates = {k: ctrl.bap.copy() for k in MODES}
    center = np.median(table[("all",)][0], axis=0)
    for seg in parts:
        shared, _ = table.get((seg.part,), table[("all",)])
        specific, count = table.get((seg.part, seg.phone), (shared, 0))
        weight = count / (count + 2) if count >= 2 else 0.0
        curve = shared + weight * (specific - shared)

        def interpolate(points):
            return np.column_stack([np.interp(seg.phase, CENTERS, x) for x in points.T])

        candidates["constant"][seg.frames] = center
        candidates["shared"][seg.frames] = interpolate(shared)
        target = interpolate(curve)
        candidates["class"][seg.frames] = target
        candidates["flat"][seg.frames] = np.mean(target, axis=0)
    if parts:
        ids = np.concatenate([s.frames for s in parts])
        assert len(ids) == len(np.unique(ids))
        for b in range(ctrl.bap.shape[1]):
            order = np.argsort(ctrl.bap[ids, b], kind="stable")
            candidates["rank"][ids[order], b] = np.sort(candidates["class"][ids, b])
            assert np.array_equal(np.sort(candidates["rank"][ids, b]), np.sort(candidates["class"][ids, b]))
    return candidates


def correlation(ref, cand):
    a = ref - ref.mean(axis=0)
    b = cand - cand.mean(axis=0)
    den = np.sqrt(np.sum(a * a, axis=0) * np.sum(b * b, axis=0))
    return [float(x / y) if y > 1e-7 else None for x, y in zip(np.sum(a * b, axis=0), den)]


def score(reference, predicted, mapping, parts, common):
    ref_list, pred_list, centered = [], [], []
    for seg in parts:
        frames = seg.frames[(mapping[seg.frames] >= 0) & common[seg.frames]]
        if len(frames) < 5 or len(np.unique(mapping[frames])) < 3:
            continue
        ref, pred = reference[mapping[frames]], predicted[frames]
        ref_list.append(ref)
        pred_list.append(pred)
        centered.append(np.mean(np.abs((pred - pred.mean(0)) - (ref - ref.mean(0))), axis=0))
    if not ref_list:
        return None
    r, t = np.concatenate(ref_list), np.concatenate(pred_list)
    return dict(
        n_frames=len(r),
        n_segments=len(centered),
        mae=np.mean(np.abs(t - r), 0).tolist(),
        centered=np.mean(centered, 0).tolist(),
        corr=correlation(r, t),
    )


def summarize(report):
    """Equal votes for the original recordings, then for clips within each recording."""
    rows = [row for row in report["rows"] if row["raw"]["v10"] is not None]
    sources = sorted({row["source"] for row in rows})
    if not sources:
        return {"scored_clips": 0}

    def source_means(lookup):
        return np.asarray(
            [np.mean([lookup(r) for r in rows if r["source"] == source], axis=0) for source in sources]
        )

    summary = {
        "scored_clips": len(rows),
        "scored_segments": sum(row["raw"]["v10"]["n_segments"] for row in rows),
        "scored_frames": sum(row["raw"]["v10"]["n_frames"] for row in rows),
        "band_centers_hz": report["band_centers_hz"],
        "c0": {},
    }
    for metric in ("mae", "floor", "ceiling"):
        summary["c0"][metric] = source_means(lambda r: r["c0"][metric]).mean(axis=0).tolist()
    # A constant band has undefined correlation. Preserve missing values explicitly.
    corr = {}
    for band in range(len(BAND_CENTERS_6)):
        group = []
        for source in sources:
            values = [
                r["c0"]["corr"][band]
                for r in rows
                if r["source"] == source and r["c0"]["corr"][band] is not None
            ]
            if values:
                group.append(np.mean(values))
        corr[str(int(BAND_CENTERS_6[band]))] = float(np.mean(group)) if group else None
    summary["c0"]["corr"] = corr

    for domain in ("raw", "rendered"):
        summary[domain] = {}
        for metric in ("mae", "centered"):
            results = {}
            for mode in MODES:
                values = source_means(lambda r: r[domain][mode][metric])
                pair = source_means(
                    lambda r: np.subtract(r[domain]["class"][metric], r[domain][mode][metric])
                )
                deltas = [
                    np.mean(np.subtract(r[domain]["class"][metric], r[domain][mode][metric])) for r in rows
                ]
                results[mode] = {
                    "bands": values.mean(axis=0).tolist(),
                    "mean": float(values.mean()),
                    "class_wins_clips": sum(float(x) < -1e-9 for x in deltas),
                    "class_wins_sources": int(np.sum(pair.mean(axis=1) < -1e-9)),
                }
            summary[domain][metric] = results
    return summary


def run(output):
    clips = probe.load_clips(probe.DEMO / "sparkle_manifest.json")
    kb = probe.AcousticKnowledgeStage7.load(probe.STAGE7_KNOWLEDGE_PATH)
    base = load_base_speaker_profile()
    phase = np.asarray(probe.load_speaker_assets_v15()["glottal_bank"].coherent_phasor)
    features, enrollment = {}, {}

    def measured(clip):
        if clip.uid not in features:
            features[clip.uid] = analysis(clip.wav)
        return features[clip.uid]

    def records(clip):
        if clip.uid not in enrollment:
            # Fixed text-only carrier. The fitting coordinates of a training clip never depend on a held recording.
            ctrl, spans, _, wav = probe.plan(clip, None, kb, base, phase)
            real = measured(clip)
            mapping = frame_pairs(real, analysis(wav), ctrl)
            items = []
            for seg in segments(ctrl, spans):
                points = anchors(seg, real[3], mapping)
                if points is not None:
                    items.append((clip.source, seg.part, seg.phone, points))
            enrollment[clip.uid] = items
        return enrollment[clip.uid]

    output.mkdir(parents=True, exist_ok=True)
    report = dict(band_centers_hz=BAND_CENTERS_6.tolist(), modes=MODES, folds=[], rows=[])
    for held in sorted({c.source for c in clips}):
        test = [c for c in clips if c.source == held]
        texts = {c.text for c in test}
        train = [c for c in clips if c.source != held and c.text not in texts]
        samples = [r for c in train for r in records(c)]
        table = fit_table(samples)
        profile = extract_clone_profile(
            [_rms_norm(c.wav, -20) for c in train], name="sparkle", profile_id=f"bap_leave_{held}"
        )
        preds = []
        for c in test:
            ctrl, spans, settings, native = probe.plan(c, profile, kb, base, phase)
            parts = segments(ctrl, spans)
            candidates = forecast(ctrl, parts, table)
            # All candidates and their rendered waveforms precede any use of this fold's reference for scoring.
            emitted = {"v10": analysis(native)}
            for k in MODES[1:]:
                changed = ctrl.copy()
                changed.bap = candidates[k]
                emitted[k] = analysis(synthesize_larynx_v2(changed, **settings))
            preds.append((c, ctrl, parts, settings, candidates, emitted))
        for c, ctrl, parts, settings, candidates, emitted in preds:
            real = measured(c)
            mapping = frame_pairs(real, emitted["v10"], ctrl)
            common = np.logical_and.reduce([interior(v[2] & (v[1] > 40)) for v in emitted.values()])
            raw, rendered = {}, {}
            for k in MODES:
                raw[k] = score(real[3], candidates[k], mapping, parts, common)
                rendered[k] = score(real[3], emitted[k][3], mapping, parts, common)
            # Measurement sanity on C0 with no time warp. A measurement can saturate or change after resynthesis.
            e, f, v, b = real
            c0 = LarynxControl(f, v, e, b, n_samples=len(c.wav))
            cs = {**settings, "uv_level_boost_db": 0.0, "subharm_strength": 0.0}
            reco = analysis(synthesize_larynx_v2(c0, **cs))
            mask = interior(v & (f > 40)) & interior(reco[2] & (reco[1] > 40))
            r, y = b[mask], reco[3][mask]
            sanity = dict(
                corr=correlation(r, y),
                mae=np.mean(np.abs(r - y), 0).tolist(),
                ceiling=np.mean(r >= np.sqrt(0.985) - 1e-6, 0).tolist(),
                floor=np.mean(r <= 0.020001, 0).tolist(),
                n_frames=len(r),
            )
            report["rows"].append(dict(id=c.uid, source=held, raw=raw, rendered=rendered, c0=sanity))
        report["folds"].append(dict(source=held, n_train=len(train), n_test=len(test), tokens=len(samples)))
        (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False), "utf8")
        print(f"{held}: {len(report['rows'])}/{len(clips)} clips", flush=True)
    (output / "summary.json").write_text(json.dumps(summarize(report), indent=2, allow_nan=False), "utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    run(parser.parse_args().output)
