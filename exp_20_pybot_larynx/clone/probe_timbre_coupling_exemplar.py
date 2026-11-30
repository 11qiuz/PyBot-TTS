"""A text-determined contiguous vowel residual from one registration example per vowel.

Run this module after probe_timbre_coupling_contrast --distribution.
"""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import zlib

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import resample_poly

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.clone.probe_arctic_fresh_texts import (
    CACHE,
    ID,
    load_prompt_table,
    norm,
    read_wave,
)
from exp_20_pybot_larynx.clone.probe_arctic_label_bank import PHASE, category, frame_features, interp_rows
from exp_20_pybot_larynx.clone.probe_feedback02_rms import EVENT_STEP, features
from exp_20_pybot_larynx.clone.probe_timbre_coupling_bank import (
    FRESH,
    SPEAKERS,
    TRAINED,
    CaptureInput,
    LabeledBank,
    alignment_features,
    data,
    engine,
    load_json,
    mel_frames,
    output_shape,
    render,
    score,
    synthesize_larynx_v2,
    write_json,
    _rms_norm,
)
from exp_20_pybot_larynx.clone.probe_timbre_coupling_contrast import (
    OUT as PREVIOUS,
    coeff,
    distribution_stats,
    preplan,
    reference_wave_vectors,
    vowel_vectors,
)
from exp_20_pybot_larynx.crossling.en_articulation import VOWEL_IPAS
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env

OUT = data.OUT.parent / "timbre_coupling_exemplar"


def protocol():
    path = OUT / "protocol.json"
    if path.exists():
        return load_json(path)
    previous = load_json(FRESH / "frozen_texts.json")
    used = set(previous["excluded_ids"]) | {r["sentence"] for r in previous["rows"]}
    for file in FRESH.parent.rglob("*.json"):
        if OUT in file.parents:
            continue
        if file.relative_to(FRESH.parent).parts[0].startswith(("buzz", "feedback", "timbre")):
            used.update(ID.findall(file.read_text(encoding="utf8", errors="ignore")))
    prompts = load_prompt_table()
    words = {s: norm(t) for s, t in prompts["bdl"].items()}
    banned = {v for s, v in words.items() if s in used}
    counts = Counter(words.values())
    eligible = sorted(
        s
        for s, v in words.items()
        if s.startswith("b")
        and int(s[1:]) >= 300
        and s not in used
        and v not in banned
        and counts[v] == 1
        and prompts["rms"].get(s) == prompts["bdl"][s]
    )
    assert len(eligible) >= 20
    rec = dict(
        rule="First 20 eligible sentence IDs in ascending order. Inherit the earlier frozen split's excluded list, exclude its 20 test items plus b-IDs in all buzz*, feedback*, timbre* experiment JSON files under samples, and normalized duplicate texts. Selection used parquet transcript/file fields only. Both speakers read identical text. No claim of disjointness from undocumented activity.",
        fixed_candidate="On each vowel, retain 16 registration neighbors by the existing category/log-duration distance. Among tokens within 0.08 of the best, deterministic five-phone context hash breaks ties. Add the entire selected 9-point absolute 80-cepstrum shape trajectory minus the nearest-16 weighted mean to the released target shape. Strength 1; 15 ms raised-cosine boundary fade. No per-frame noise; no target-take observations.",
        carrier="Target-independent between the two test conditions: equal log-spectral and glottal-control averages of native BDL/RMS base plans, geometric F0 midpoint on jointly voiced frames, common voicing when both agree and voiced side when only one voices. One deterministic seed and stock vocoder settings across all target and condition renders.",
        check="Compare with release on the same carrier: per-speaker, per-vowel independent-text within spread and energy distance to own and other gallery; check P95 10 ms spectral jumps around vowel edges and whole-utterance Mel. No listening claim.",
        eligible=len(eligible),
        rows=[dict(sentence=s, text=prompts["bdl"][s]) for s in eligible[:20]],
    )
    write_json(path, rec)
    return rec


def recordings(rows):
    wanted = {r["sentence"] for r in rows}
    result = {}
    for sp in SPEAKERS:
        batcher = pq.ParquetFile(next(CACHE.glob(f"{sp}-*.parquet")))
        for batch in batcher.iter_batches(columns=["file", "audio"], batch_size=24):
            for r in batch.to_pylist():
                sid = Path(r["file"]).stem.split("-")[-1]
                if sid in wanted:
                    result[sp, sid] = resample_poly(read_wave(r["audio"]["bytes"], 16000), 3, 2)
    assert len(result) == 2 * len(wanted)
    return result


def get_carrier(readers):
    left, right = (readers[s].base for s in SPEAKERS)
    ctrl = left.copy()
    for key in ("log_env", "bap", "rd", "glottal_tilt_db_per_oct", "jitter_frac", "shimmer_frac"):
        setattr(ctrl, key, 0.5 * (getattr(left, key) + getattr(right, key)))
    assert len(left.voiced) == len(right.voiced)
    ctrl.voiced = left.voiced | right.voiced
    both = left.voiced & right.voiced
    ctrl.f0_hz = np.maximum(left.f0_hz, right.f0_hz)
    ctrl.f0_hz[both] = np.sqrt(left.f0_hz[both] * right.f0_hz[both])
    return ctrl


def residual(bank, spans, shape):
    out = np.zeros_like(shape)
    tokens = []
    for i, s in enumerate(spans):
        cat, duration = frame_features(spans, None, i)
        if s.phone not in VOWEL_IPAS or cat[0] not in bank.by_phone or s.end - s.start < 4:
            continue
        context, lengths, _, targets = bank.by_phone[cat[0]]
        distance = (
            0.85 * (context[:, 1] != cat[1])
            + 0.85 * (context[:, 2] != cat[2])
            + 0.5 * abs(lengths - duration)
        )
        keep = np.argsort(distance, kind="stable")[:16]
        weights = np.exp(-1.5 * (distance[keep] - distance[keep].min()))
        average = np.tensordot(weights / weights.sum(), targets[keep, :, :80], axes=1)
        near = keep[distance[keep] <= distance[keep[0]] + 0.08]
        key = "|".join(category(spans[j].phone) if 0 <= j < len(spans) else "#" for j in range(i - 2, i + 3))
        tie = int.from_bytes(hashlib.sha256(key.encode("utf8")).digest()[:8], "little")
        chosen = near[tie % len(near)]
        curve = targets[chosen, :, :80] - average
        n = s.end - s.start
        phase = ((np.arange(n) + 0.5) / n) * len(PHASE) - 0.5
        diff = cep_to_log_env(interp_rows(curve, phase), n_bins=shape.shape[1])
        boundary = np.minimum(np.arange(n), np.arange(n)[::-1])
        taper = 0.5 - 0.5 * np.cos(np.pi * np.minimum(boundary / 3.0, 1.0))
        out[s.start : s.end] = diff * taper[:, None]
        tokens.append(dict(phone=s.phone, source=int(chosen), eligible=int(len(near))))
    return out, tokens


def seam_flux(wav, spans):
    flux, _ = features(wav)
    near = np.zeros(len(flux), bool)
    for s in spans:
        if s.phone in VOWEL_IPAS:
            for fr in (s.start, s.end):
                j = fr * HOP // EVENT_STEP
                near[max(0, j - 6) : min(len(near), j + 7)] = True
    return float(np.percentile(flux[near], 95))


def trial(studio, banks, item, natural, gallery, first):
    sid, text = item["sentence"], item["text"]
    readers = preplan(studio, banks, text)
    base = get_carrier(readers)
    settings = {"seed": zlib.crc32(text.encode("utf8")) % 1_000_000}
    spans = readers["bdl"].spans
    support = readers["bdl"].supported & readers["rms"].supported
    pre = synthesize_larynx_v2(base, **settings)
    _, active = alignment_features(pre, base)
    use = active & base.voiced & support
    vec = {k: {} for k in ("recorded", "release", "exemplar")}
    metrics, tokens = {}, {}
    for sp in SPEAKERS:
        gold_vec, gold = reference_wave_vectors(base, spans, pre, natural[sp, sid])
        vec["recorded"][sp] = gold_vec
        gold_mel = mel_frames(gold, SR)
        release = readers[sp].shapes["release"]
        diff, tokens[sp] = residual(banks[sp], spans, release)
        metrics[sp] = {}
        for mode, target_shape in (("release", release), ("exemplar", release + diff)):
            wav = render(base, target_shape, support, settings)
            vec[mode][sp] = vowel_vectors(spans, use, coeff(output_shape(wav, len(use))))
            metrics[sp][mode] = dict(
                mel=score(gold_mel, _rms_norm(data.active_region(wav))), edge_p95_db=seam_flux(wav, spans)
            )
            if first:
                (OUT / f"{sid}_{sp}_{mode}.wav").write_bytes(
                    engine.encode_wav_bytes(_rms_norm(wav, target_dbfs=-21))
                )
        if first:
            (OUT / f"{sid}_{sp}_reference.wav").write_bytes(
                engine.encode_wav_bytes(_rms_norm(gold, target_dbfs=-21))
            )
    phones = set(gallery).intersection(*(vec[m][s] for m in vec for s in SPEAKERS))
    return dict(sid=sid, phones=sorted(phones), metrics=metrics, tokens=tokens), {
        m: {p: [v[s][p].tolist() for s in SPEAKERS] for p in sorted(phones)} for m, v in vec.items()
    }


def main():
    OUT.mkdir(exist_ok=True)
    config = protocol()
    print("frozen", [(r["sentence"]) for r in config["rows"]], flush=True)
    source = load_json(PREVIOUS / "distribution_vectors.json")["gallery"]
    natural = recordings(config["rows"])
    banks = {sp: LabeledBank.load(TRAINED / f"test_{sp}_bank.npz") for sp in SPEAKERS}
    studio = CaptureInput()
    rows, vectors = [], {}
    for index, r in enumerate(config["rows"]):
        metrics, v = trial(studio, banks, r, natural, source, index == 0)
        rows.append(metrics)
        vectors[r["sentence"]] = v
        print(r["sentence"], flush=True)
    cells, means = distribution_stats(source, vectors)
    paired = {}
    draws = np.random.default_rng(1987).integers(len(rows), size=(10000, len(rows)))
    for m in ("mel", "edge_p95_db"):
        by = np.array(
            [[[r["metrics"][sp][tag][m] for tag in ("release", "exemplar")] for sp in SPEAKERS] for r in rows]
        )
        baseline, candidate = by.mean(axis=1).T
        d = candidate - baseline
        paired[m] = dict(
            release=float(baseline.mean()),
            exemplar=float(candidate.mean()),
            increases=int((d > 0).sum()),
            delta=float(d.mean()),
            ci95=np.quantile(d[draws].mean(1), [0.025, 0.975]).tolist(),
        )
    write_json(OUT / "vectors.json", dict(test=vectors))
    write_json(OUT / "results.json", dict(method=config, means=means, cells=cells, paired=paired, rows=rows))
    print(means, paired, flush=True)


def uncertainty():
    """Two-sample delete-one-text intervals with the set of eligible vowel cells held fixed."""
    original = load_json(OUT / "results.json")
    names = {cell["phone"] for cell in original["cells"]}
    gallery = {
        p: v for p, v in load_json(PREVIOUS / "distribution_vectors.json")["gallery"].items() if p in names
    }
    test = load_json(OUT / "vectors.json")["test"]
    keys = ("spread_gain", "energy_change", "id_margin_change")

    def effect(g, t):
        cells, _ = distribution_stats(g, t, minimum=3)
        assert len(cells) == len(names) * 2
        values = []
        for c in cells:
            x = c["scores"]
            base, cand, real = (x[k] for k in ("release", "exemplar", "recorded"))
            values.append(
                [
                    abs(base["relative_spread"] - real["relative_spread"])
                    - abs(cand["relative_spread"] - real["relative_spread"]),
                    cand["own_energy"] - base["own_energy"],
                    cand["id_margin"] - base["id_margin"],
                ]
            )
        return np.mean(values, axis=0)

    dt = np.array([effect(gallery, {s: v for s, v in test.items() if s != sid}) for sid in test])
    dg = np.array(
        [
            effect({p: {s: v for s, v in rows.items() if s != sid} for p, rows in gallery.items()}, test)
            for sid in sorted(set(s for g in gallery.values() for s in g))
        ]
    )
    var = sum((len(z) - 1) / len(z) * np.sum((z - z.mean(axis=0)) ** 2, axis=0) for z in (dt, dg))
    estimates = effect(gallery, test)
    out = dict(
        method="Approximate 95% normal intervals from independent gallery-text and paired evaluation-text jackknife components. Fixed set of vowel-speaker cells. spread_gain positive=closer to the held-out real spread. energy_change negative=closer to own real sample cloud. Two fixed speakers.",
        stats={
            k: dict(mean=float(v), approx_ci95=[float(v - 1.96 * s), float(v + 1.96 * s)])
            for k, v, s in zip(keys, estimates, np.sqrt(var))
        },
    )
    write_json(OUT / "uncertainty.json", out)
    print(out["stats"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uncertainty", action="store_true")
    if parser.parse_args().uncertainty:
        uncertainty()
    else:
        main()
