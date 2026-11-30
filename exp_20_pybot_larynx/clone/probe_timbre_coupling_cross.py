"""Factorial test of donor spectrum vs enrolled identity on a shared speech performance.

Use actual held-out BDL/RMS spectra as two surrogate carriers. The profiles, phone data
and target corrections come from enrollment only. The test carriers are diagnostic.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import product

import numpy as np

from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.adapter import apply_clone_to_control
from exp_20_pybot_larynx.clone.check_arctic_candidate_identity import describe
from exp_20_pybot_larynx.clone.probe_arctic_label_bank import LabeledBank, generate
from exp_20_pybot_larynx.clone.probe_arctic_phone import PhoneModel
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import (
    load_json,
    output_shape,
    write_json,
)
from exp_20_pybot_larynx.clone.probe_buzz_oracle_ladder import Capture
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import (
    assert_matched,
    write_listening_wavs,
)
from exp_20_pybot_larynx.clone.probe_english_envelope import (
    alignment_features,
    exchange_envelope,
    frame_map,
)
from exp_20_pybot_larynx.clone.probe_english_vowel_rules import VOWEL_IPAS
from exp_20_pybot_larynx.clone.probe_sparkle_cross_text_identity import descriptor
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile
from exp_20_pybot_larynx.clone.synthesize_arctic_phone import synthesize
from exp_20_pybot_larynx.clone.verify_clone_melcd import _rms_norm
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from pybot_webui import engine

SAMPLES = data.OUT.parent
OUT = SAMPLES / "timbre_coupling_cross"
MODELS = SAMPLES / "arctic_label_bank"
ANCHORS = ("a0258", "b0016")
SPEAKERS = data.SPEAKERS
ROUTES = ("carrier", "adapter", "current_table", "absolute_table")


class PhoneCapture(Capture):
    def synthesize_segment(self, *args, english_phone_transform, **kwargs):
        def observe(ctrl, spans):
            self.spans = list(spans)
            return english_phone_transform(ctrl, spans)

        return super().synthesize_segment(
            *args, english_phone_transform=observe, **kwargs
        )


def coordinate(value, left, right):
    """Signed projection with natural endpoints at zero and one."""
    axis = right - left
    return float(np.sum((value - left) * axis) / np.sum(axis**2))


def summarize(scores):
    # Equal marginal weights for the two carrier identities and two target identities.
    bd_bd, bd_rm, rm_bd, rm_rm = (
        scores[carrier][target] for carrier, target in product(SPEAKERS, repeat=2)
    )
    return dict(
        target_shift=(bd_rm - bd_bd + rm_rm - rm_bd) / 2,
        carrier_shift=(rm_bd - bd_bd + rm_rm - bd_rm) / 2,
        interaction=(rm_rm - rm_bd) - (bd_rm - bd_bd),
        target_shift_bdl_carrier=bd_rm - bd_bd,
        target_shift_rms_carrier=rm_rm - rm_bd,
        bdl_to_rms=bd_rm,
        rms_to_bdl=rm_bd,
    )


def aligned_carriers(clip, control, recordings):
    pred, active = alignment_features(clip.samples, control)
    eligible, spectra = [], {}
    for speaker in SPEAKERS:
        wav = recordings[speaker]
        natural = measured_controls(wav)
        observed, real_active = alignment_features(wav, natural)
        dst, src = _dtw_align_path(pred, observed)
        alignment = frame_map(control, natural, dst, src)
        eligible.append(
            alignment.valid & real_active[alignment.lo] & real_active[alignment.hi]
        )
        spectra[speaker] = alignment.sample(natural.log_env)
    common = active & np.logical_and.reduce(eligible)
    return (
        {s: exchange_envelope(control, spectra[s], common) for s in SPEAKERS},
        common,
        active,
    )


def vowel_contrasts(shapes, measured, spans):
    frames = np.flatnonzero(measured)
    tokens = defaultdict(list)
    for span in spans:
        if span.phone not in VOWEL_IPAS:
            continue
        cuts = np.linspace(span.start, span.end, 4)
        bins = [(frames >= lo) & (frames < hi) for lo, hi in zip(cuts[:-1], cuts[1:])]
        if min(mask.sum() for mask in bins) < 2:
            continue
        # The same frames and vowel token enter all factorial cells.
        curves = {
            k: np.stack([v[mask].mean(0) for mask in bins]) for k, v in shapes.items()
        }
        effects = {
            "reference": curves["carrier", "rms", "bdl"]
            - curves["carrier", "bdl", "bdl"]
        }
        for route in ROUTES[1:]:
            effects[route + "_target"] = np.mean(
                [curves[route, d, "rms"] - curves[route, d, "bdl"] for d in SPEAKERS], 0
            )
            effects[route + "_carrier"] = np.mean(
                [curves[route, "rms", t] - curves[route, "bdl", t] for t in SPEAKERS], 0
            )
        tokens[span.phone].append(effects)
    return {
        p: {k: np.mean([t[k] for t in group], 0) for k in group[0]}
        for p, group in tokens.items()
    }


def cross_text_vowels(folds):
    # A sentence contributes one mean per eligible vowel; it is excluded from its predictor.
    output = {}
    for mode in ("whole", "within_vowel"):
        totals = defaultdict(list)
        counts = []
        for index, query in enumerate(folds):
            numerators = defaultdict(float)
            denom = 0.0
            included = 0
            for phone, cur in query.items():
                examples = [
                    fold[phone]["reference"]
                    for j, fold in enumerate(folds)
                    if j != index and phone in fold
                ]
                if len(examples) < 3:
                    continue
                axis = np.mean(examples, axis=0)
                if mode == "within_vowel":
                    axis -= axis.mean(0)
                denom += np.sum(axis**2)
                for name, effect in cur.items():
                    numerators[name] += np.sum(axis * effect)
                included += 1
            counts.append(included)
            if denom > 0:
                for name, value in numerators.items():
                    totals[name].append(value / denom)
        if "reference" not in totals:
            output[mode] = {"matched_counts": counts}
            continue
        reference = np.array(totals["reference"])
        draws = np.random.default_rng(621).integers(
            len(reference), size=(5000, len(reference))
        )
        output[mode] = {
            "phone_types_per_text": counts,
            "eligible_texts": len(reference),
            "positive_control_mean": float(reference.mean()),
            "positive_control_by_text": reference.tolist(),
            "positive_control_positive_count": int((reference > 0).sum()),
            "normalized_effects": {
                k: float(np.mean(v) / reference.mean()) for k, v in totals.items()
            },
            "conditional_reference_ci95": np.quantile(
                reference[draws].mean(1), [0.025, 0.975]
            ).tolist(),
        }
    return output


def one(studio, item, clock_speaker, recordings, profiles, banks, models, centers):
    sid = item["sentence"]
    encoded = synthesize(item["text"], clock_speaker, studio=studio)
    clip, control, settings, spans = (
        studio.clip,
        studio.control,
        studio.options,
        studio.spans,
    )
    assert encoded == engine.encode_wav_bytes(
        engine.normalize_audio(studio.raw, target_dbfs=clip.params["target_dbfs"])
    )
    carriers, common, active = aligned_carriers(clip, control, recordings)
    measured = common & control.voiced
    assert measured.sum() >= 10
    # A fixed bandwidth avoids treating Arctic's 16-kHz recording ceiling as timbre.
    # A common render settings object/seed, level, pitch, energy and clock for every condition.
    shapes, metrics, sounds, diagnostics = {}, {}, {}, {}
    for carrier_name, carrier in carriers.items():
        for target_name in SPEAKERS:
            changed, _, cfg = apply_clone_to_control(
                carrier,
                profiles[carrier_name],
                profiles[target_name],
                strength=clip.params["imitation_strength"],
                clone_f0=True,
                clone_glottal=True,
                ceiling="release",
            )
            # Let the adapter use its normal pitch-sensitive spectral branch. Only
            # pass the resulting shape onward, excluding all non-spectral controls.
            adapted = exchange_envelope(control, changed.log_env, common)
            diagnostics[f"{carrier_name}_{target_name}"] = {
                k: cfg[k]
                for k in ("manifold_mode", "trueharm_v9", "vtln_mode", "uv_mode")
            }
            current = generate(
                adapted,
                spans,
                None,
                banks[target_name],
                ["output_energy_shape"],
                models[target_name],
            )["output_energy_shape"]
            absolute, _, _ = banks[target_name].predict(adapted, spans)
            for route, candidate in zip(ROUTES, (carrier, adapted, current, absolute)):
                key = (route, carrier_name, target_name)
                if route == "carrier" and target_name == SPEAKERS[1]:
                    first = (route, carrier_name, SPEAKERS[0])
                    shapes[key], metrics[key] = shapes[first], metrics[first]
                    continue
                result = exchange_envelope(control, candidate.log_env, common)
                assert_matched(control, result, common)
                wav = synthesize_larynx_v2(result, **settings)
                assert len(wav) == len(clip.samples) and np.isfinite(wav).all()
                shape = output_shape(wav, len(common))[measured, 2:33]
                shapes[key] = shape - shape.mean(axis=1, keepdims=True)
                v = descriptor(wav).ravel()
                metrics[key] = {
                    "gallery": coordinate(v, centers["bdl"], centers["rms"]),
                    "distance_bdl": float(np.linalg.norm(v - centers["bdl"])),
                    "distance_rms": float(np.linalg.norm(v - centers["rms"])),
                }
                if sid in ANCHORS:
                    label = (
                        f"carrier_{carrier_name}"
                        if route == "carrier"
                        else f"{carrier_name}_to_{target_name}_{route}"
                    )
                    sounds[label] = wav
    lower, upper = [shapes["carrier", sp, "bdl"] for sp in SPEAKERS]
    dynamic_lower, dynamic_upper = [v - v.mean(axis=0) for v in (lower, upper)]
    rows = {}
    for route in ROUTES:
        results = {}
        for source in SPEAKERS:
            results[source] = {}
            for target in SPEAKERS:
                shape = shapes[route, source, target]
                results[source][target] = {
                    **metrics[route, source, target],
                    "aligned": coordinate(shape, lower, upper),
                    "dynamic": coordinate(
                        shape - shape.mean(axis=0), dynamic_lower, dynamic_upper
                    ),
                    "shape_rmse_bdl_db": float(
                        np.mean((shape - lower) ** 2) ** 0.5 * 20 / np.log(10)
                    ),
                    "shape_rmse_rms_db": float(
                        np.mean((shape - upper) ** 2) ** 0.5 * 20 / np.log(10)
                    ),
                }
        rows[route] = dict(cells=results)
        for metric in ("gallery", "aligned", "dynamic"):
            values = {s: {t: results[s][t][metric] for t in SPEAKERS} for s in SPEAKERS}
            rows[route][metric] = summarize(values)
    if sounds:
        write_listening_wavs(OUT, sid, sounds)
    row = dict(
        sentence=sid,
        text=item["text"],
        clock=clock_speaker,
        matched_active_fraction=float(common[active].mean()),
        periodic_frames=int(measured.sum()),
        adapter_paths=diagnostics,
        routes=rows,
        real_gallery={
            s: coordinate(
                descriptor(recordings[s]).ravel(), centers["bdl"], centers["rms"]
            )
            for s in SPEAKERS
        },
    )
    return row, vowel_contrasts(shapes, measured, spans)


def main():
    OUT.mkdir(exist_ok=True)
    items = data.by_key(data.load_manifest())
    split = data.load_split()
    fresh = load_json(SAMPLES / "arctic_fresh_texts" / "frozen_texts.json")["rows"][:10]
    tests = [items["bdl", sid] for sid in ANCHORS] + fresh
    ids = {q["sentence"] for q in tests}
    assert len(ids) == 12 and ids.isdisjoint(split["enroll_indices"])
    gallery_ids = [sid for sid in sorted(split["test_indices"]) if sid not in ids]
    assert len(gallery_ids) == 38
    centers = {
        s: np.mean(
            [describe(data.REPO / items[s, sid]["path"]) for sid in gallery_ids], axis=0
        )
        for s in SPEAKERS
    }
    profiles = {
        s: VoiceCloneProfile.from_json(
            (data.OUT / "profiles" / f"{s}_n200.json").read_text("utf8")
        )
        for s in SPEAKERS
    }
    banks = {s: LabeledBank.load(MODELS / f"test_{s}_bank.npz") for s in SPEAKERS}
    models = {s: PhoneModel.load(MODELS / f"test_{s}_output.npz") for s in SPEAKERS}
    assert all(p.n_clips == 200 for p in profiles.values())
    assert load_json(MODELS / "locked.json")["selected"] == "output_energy_shape"
    studio = PhoneCapture()
    rows, folds = [], []
    for i, q in enumerate(tests):
        sid = q["sentence"]
        ref = {}
        for s in SPEAKERS:
            path = (
                data.REPO / items[s, sid]["path"]
                if sid in ANCHORS
                else SAMPLES / "arctic_fresh_texts" / "recordings" / f"{s}_{sid}.wav"
            )
            ref[s] = _rms_norm(
                data.active_region(data.read_wav_24k(path)), target_dbfs=-20
            )
        row, fold = one(
            studio, q, SPEAKERS[i % 2], ref, profiles, banks, models, centers
        )
        rows.append(row)
        folds.append(fold)
        print(
            sid,
            {
                route: tuple(
                    round(row["routes"][route]["aligned"][k], 3)
                    for k in ("target_shift", "carrier_shift")
                )
                for route in ROUTES
            },
            flush=True,
        )
    draws = np.random.default_rng(621).integers(len(rows), size=(5000, len(rows)))
    summary = {}
    for route in ROUTES:
        summary[route] = {}
        group = [row["routes"][route] for row in rows]
        for metric in ("gallery", "aligned", "dynamic"):
            agg = {}
            for name in group[0][metric]:
                obs = np.array([v[metric][name] for v in group])
                agg[name] = dict(
                    mean=float(obs.mean()),
                    ci95=np.quantile(obs[draws].mean(1), [0.025, 0.975]).tolist(),
                )
            summary[route][metric] = agg
        summary[route]["closer_to_target_out_of_12"] = {
            f"{s}_to_{t}": sum(
                v["cells"][s][t][f"distance_{t}"]
                < v["cells"][s][t][f"distance_{SPEAKERS[1 - SPEAKERS.index(t)]}"]
                for v in group
            )
            for s, t in product(SPEAKERS, repeat=2)
        }
        summary[route]["cross_source_to_target_shape_db"] = {
            f"{s}_to_{t}": float(
                np.mean([v["cells"][s][t][f"shape_rmse_{t}_db"] for v in group])
            )
            for s, t in product(SPEAKERS, repeat=2)
        }
    write_json(
        OUT / "results.json",
        dict(
            method="Same-text surrogate carriers measured from BDL and RMS recordings, placed on one Studio phone clock per text; its speaker alternates by sentence order. Both substitutions use identical active, same-voicing supported frames. After every manipulation only the shape is taken, preserving the common control's frame power, pitch, voicing, source, renderer settings and seed. The release adapter gets the real source's own enrollment profile; forward pitch transforms enabled internally for the normal spectral branch, discarded before rendering and before the phone layer. current_table adds the locked output_energy_shape calibration trained for the production carrier. absolute_table replaces the shape with the enrollment-derived absolute phone prediction, still using the input spectrum for neighbor selection. Held-out audio provides the surrogate inputs only. This is a stress test, not normal generation or a listening result.",
            statistics="Gallery projection uses independent 38-text human centroids in periodic cepstral quartiles (0=BDL, 1=RMS); in that space positive-control carriers need not land at 0 or 1. Aligned projection uses the two actual same-clock carrier WAVs as 0 and 1, on common active voiced 5-ms frames and Mel bands 2..32. Dynamic further subtracts each utterance's time mean per band. A projected shift of one covers the full axis; negative indicates reversal. Main effects average paired differences over the other factor. Bootstrap by text, readers and galleries fixed. Real-to-real DTW alignment and fixed clock necessarily retain recording/performance differences. Source-matched adapter and mismatched-source target table are separate rows.",
            cross_text_vowel_method="Each phone token needs at least two common voiced frames per onset/middle/end third. Average the RMS minus BDL same-clock measured-spectrum waveform contrast per vowel per text. For each held text project its contrasts on the same vowel averaged over at least three other texts, then compute ratio of mean output projections to the measured held-out contrast projection. Within-vowel removes the mean of the three phases so only repeatable changes remain. One pair of speakers and a small phone sample. The leave-one-text-out positive control determines whether the direction learned from other texts predicts that held-out reading.",
            cross_text_vowels=cross_text_vowels(folds),
            gallery_ids=gallery_ids,
            summary=summary,
            rows=rows,
        ),
    )
    for route in ROUTES:
        print(
            route,
            {
                k: (
                    round(v["target_shift"]["mean"], 3),
                    round(v["carrier_shift"]["mean"], 3),
                )
                for k, v in summary[route].items()
                if "target_shift" in v
            },
        )


if __name__ == "__main__":
    main()
