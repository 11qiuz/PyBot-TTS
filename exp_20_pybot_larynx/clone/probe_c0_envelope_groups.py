"""Replace groups of predicted voiced shape on the original speaker's C0 clock.

Run from the repository root with
python -m exp_20_pybot_larynx.clone.probe_c0_envelope_groups --workers 4.
All 16 subsets use the same real-take alignment and the same synthesis seed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.clone.c0_timbre_inputs import C0ExperimentInputs, render_on_real_clock
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames, score
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import assert_matched
from exp_20_pybot_larynx.clone.probe_english_envelope import exchange_envelope
from exp_20_pybot_larynx.clone.probe_paired_timbre import OUT as PAIRED, visible_wave, write_json
from exp_20_pybot_larynx.clone.probe_timbre_coupling_native import mel_contour, paired_rms
from exp_20_pybot_larynx.clone.profile import log_env_to_mel_dct, mel_dct_to_log_env


OUT = EXP_DIR / "samples" / "c0_envelope_groups"
PREDICTORS = ("personal_half_12", "p3c_12")
COEFFICIENTS = ((1, 8), (8, 24), (24, 48))
GROUPS = ("coarse_1_7", "middle_8_23", "fine_24_47", "remaining")


def split_shape(true_env, pred_env):
    """Add up to the supplied log-shape change, modulo per-frame uniform gain."""
    delta = pred_env - true_env
    coefficients = log_env_to_mel_dct(delta)
    dc = np.zeros_like(coefficients)
    dc[:, 0] = coefficients[:, 0]
    shape_delta = delta - mel_dct_to_log_env(dc)
    groups = []
    for start, end in COEFFICIENTS:
        block = np.zeros_like(coefficients)
        block[:, start:end] = coefficients[:, start:end]
        groups.append(mel_dct_to_log_env(block))
    groups.append(shape_delta - sum(groups))
    if not np.allclose(sum(groups), shape_delta, atol=1e-12, rtol=0):
        raise ValueError("Group differences do not sum to the full change")
    return groups


def measured(case, wave, ref_mel, ref_contour):
    contour = mel_contour(wave, case.c0, case.valid)
    return {"mel_lsd_db": score(ref_mel, visible_wave(wave)),
            "clock_shape_db": paired_rms(contour, ref_contour)}


def save_wave(directory, label, speaker, uid, wave):
    path = directory / "wavs" / label / speaker / f"{uid}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not np.isfinite(wave).all():
        raise ValueError(f"Invalid PCM output for {label}, {speaker}, {uid}")
    peak = float(np.max(np.abs(wave)))
    gain = 0.999 / peak if peak >= 1 else 1.0
    sf.write(path, wave * gain, SR, subtype="PCM_16")
    return path, gain


def evaluate_case(directory, case, speaker, uid):
    base = case.c0
    mask = case.valid
    if not mask.any() or np.any(mask & ~base.voiced):
        raise ValueError(f"Invalid scoring mask for {speaker}, {uid}")
    reference = mel_frames(visible_wave(case.real), SR)
    anchor = render_on_real_clock(base, case.seed)
    anchor_contour = mel_contour(anchor, base, mask)
    anchor_path, _ = save_wave(directory, "c0", speaker, uid, anchor)
    old_path = PAIRED / "test" / "wavs" / "c0" / speaker / f"{uid}.wav"
    saved, _ = sf.read(anchor_path, dtype="int16")
    old, _ = sf.read(old_path, dtype="int16")
    if not np.array_equal(old, saved):
        raise ValueError(f"C0 no longer reproduces prior PCM: {old_path}")
    scores = {"c0": measured(case, anchor, reference, anchor_contour)}
    for predictor in PREDICTORS:
        predicted = case.predicted_env[predictor]
        groups = split_shape(base.log_env[mask], predicted[mask])
        exact = exchange_envelope(base, predicted, mask)
        for subset in range(1, 16):
            env = base.log_env.copy()
            for index, component in enumerate(groups):
                if subset & (1 << index):
                    env[mask] += component
            control = exchange_envelope(base, env, mask)
            assert_matched(base, control, mask)
            if subset == 15 and not np.allclose(control.log_env, exact.log_env, atol=2e-12, rtol=0):
                raise ValueError("Full replacement must match independently transferred shape")
            wave = render_on_real_clock(control, case.seed)
            label = f"{predictor}__g{subset:02d}"
            _, gain = save_wave(directory, label, speaker, uid, wave)
            scores[label] = measured(case, wave, reference, anchor_contour)
            scores[label]["export_gain"] = gain
    result = {
        "speaker": speaker, "uid": uid, "seed": int(case.seed),
        "edited_frames": int(mask.sum()), "voiced_frames": int(base.voiced.sum()),
        "total_frames": int(len(mask)), "source_pcm_max_lsb": case.source_pcm_max_lsb, "scores": scores,
    }
    write_json(directory / "rows" / speaker / f"{uid}.json", result)
    return result


def summarize(rows):
    """Weight readers equally within each prompt. Bootstrap whole prompts."""
    rng = np.random.default_rng(20261202)
    ids = sorted({r["uid"] for r in rows})
    speakers = sorted({r["speaker"] for r in rows})
    if len(rows) != len(ids) * len(speakers):
        raise ValueError("Incomplete reader by prompt grid")
    draws = rng.integers(len(ids), size=(10000, len(ids)))
    index = {(r["uid"], r["speaker"]): r for r in rows}
    stats = {}
    for name, members in [("both", speakers)] + [(sp, [sp]) for sp in speakers]:
        groups = {}
        for predictor in PREDICTORS:
            keys = ["c0", *(f"{predictor}__g{mask:02d}" for mask in range(1, 16))]
            db = np.array([[[index[u, sp]["scores"][k]["mel_lsd_db"] for k in keys]
                            for sp in members] for u in ids])
            fixed = np.array([[[index[u, sp]["scores"][k]["clock_shape_db"] for k in keys]
                               for sp in members] for u in ids])
            avg, clock = db.mean(axis=1), fixed.mean(axis=1)
            subsets = {}
            for mask, key in enumerate(keys):
                delta = avg[:, mask] - avg[:, 0]
                subsets[key] = {
                    "mel_lsd_db": float(avg[:, mask].mean()),
                    "delta_c0_db": float(delta.mean()),
                    "delta_c0_ci95": np.quantile(delta[draws].mean(1), [.025, .975]).tolist(),
                    "clock_shape_db": float(clock[:, mask].mean()),
                    "mean_db_ci95": np.quantile(avg[:, mask][draws].mean(1), [.025, .975]).tolist(),
                    "recordings_gt_4db": int(np.sum(db[:, :, mask] > 4.0)),
                    "recordings": int(len(ids) * len(members)),
                    "texts_mean_gt_4db": int(np.sum(avg[:, mask] > 4.0)),
                }
            shapley = {}
            for j, group in enumerate(GROUPS):
                bit = 1 << j
                contribution = np.zeros(len(ids))
                for subset in range(16):
                    if subset & bit:
                        continue
                    n = subset.bit_count()
                    weight = math.factorial(n) * math.factorial(3-n) / math.factorial(4)
                    contribution += weight * (avg[:, subset | bit] - avg[:, subset])
                shapley[group] = {
                    "db": float(contribution.mean()),
                    "ci95": np.quantile(contribution[draws].mean(1), [.025, .975]).tolist(),
                }
            expected = float(np.mean(avg[:, 15] - avg[:, 0]))
            if abs(sum(v["db"] for v in shapley.values()) - expected) > 1e-9:
                raise ValueError("Factorial attribution failed efficiency identity")
            groups[predictor] = {"subsets": subsets, "shapley_db": shapley}
        stats[name] = groups
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    ctx = C0ExperimentInputs()
    split = ctx.split
    ids, speakers = split["ids"]["test"], split["speakers"]["test"]
    manifest = json.loads((PAIRED / "test" / "manifest.json").read_text(encoding="utf8"))
    manifest["baseline"] = "c0"
    manifest["variant_baselines"] = {}
    manifest["items"] = []
    for uid in ids:
        for s in speakers:
            labels = ["c0", *(f"{p}__g{m:02d}" for p in PREDICTORS for m in range(1, 16))]
            for label in labels:
                path = OUT / "wavs" / label / s / f"{uid}.wav"
                manifest["items"].append({"uid": uid, "speaker": s, "text": split["texts"][uid],
                                          "variant": label, "wav": str(path)})
    write_json(OUT / "judge_manifest.json", manifest)
    write_json(OUT / "design.json", {
        "groups": list(GROUPS), "predictors": list(PREDICTORS), "baseline": "real-clock C0",
        "test": ids, "speakers": speakers,
        "mask": "Path from reference-neutral synthesis to the real take. Only matched voiced frames are edited.",
        "subsets": "Integer suffix encodes replaced groups by 4-bit mask, g15 replaces all four.",
        "residual": "Original shape difference minus the reconstructed 1..47 terms and the per-frame DC. "
                    "Every subset restores C0 envelope power exactly.",
        "metrics": "Whole-take DTW Mel-LSD to the real WAV and no-DTW 5 ms matched voiced log-mel shape RMS "
                   "to C0. Bootstrap intervals resample the common texts. Factorial allocation averages marginal "
                   "increments over all 24 orders; it does not represent human perceptual importance.",
    })
    # Prepare real-clock alignments on the parent, cap the number of large case objects in flight.
    tasks = [(sp, uid) for uid in ids for sp in speakers]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = []
        for speaker, uid in tasks:
            case = ctx.case(speaker, uid)
            pending.append(pool.submit(evaluate_case, OUT, case, speaker, uid))
            if len(pending) >= 2 * args.workers:
                row = pending.pop(0).result()
                rows.append(row)
                print(len(rows), row["speaker"], row["uid"], flush=True)
        rows.extend(task.result() for task in pending)
    stats = summarize(rows)
    write_json(OUT / "results.json", {"summary": stats, "rows": rows})
    for predictor in PREDICTORS:
        cell = stats["both"][predictor]
        print(predictor, {tag: round(cell["subsets"][tag]["mel_lsd_db"], 4)
                          for tag in ("c0", *(f"{predictor}__g{m:02d}" for m in (1, 2, 4, 8, 3, 7, 15)))},
              cell["shapley_db"], flush=True)


if __name__ == "__main__":
    main()
