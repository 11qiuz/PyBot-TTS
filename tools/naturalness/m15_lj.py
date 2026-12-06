"""Run the fixed-speaker M15 English synthesis and same-speaker replay experiments."""

from __future__ import annotations

import argparse
from hashlib import file_digest
from itertools import combinations
from pathlib import Path
import pickle
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.signal import correlate
import soundfile as sf

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_english_envelope import exchange_envelope, log_level
from exp_20_pybot_larynx.clone.probe_lj_natural_repeats import lsd
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_v5_eval.metrics import check_wav_sanity

from .m14_data import ReferenceAlignmentError, _gmm_spans
from .m14_f5_replay import same_clock_error
from .m14_probe import OUT as M14, put_on_clock, seed_for
from .m14_ruler import decode, level_match
from .m15_lj_data import (
    DB_PER_NEPER, GROUPS, GROUP_NAMES, LJ, N_KNOTS, OUT, TOKENS,
    control_observations, expand_curve, freeze_split, read_json, training_observations,
    verify_split, vowel_contexts, write_json,
)
from .m15_lj_model import MODES, Model, apply_trajectories, base_control, design, render, synth_controls


def file_sha(path):
    with path.open("rb") as fh:
        return file_digest(fh, "sha256").hexdigest()


def fit(out):
    split = freeze_split(out)
    start = perf_counter()
    data, vowels, edges, used = training_observations(split)
    model = Model.fit(data, vowels, edges)
    model.save(out / "model.npz")
    info = {
        "schema": split["schema"], "split_sha256": file_sha(out / "split.json"),
        "model_sha256": file_sha(out / "model.npz"), "tokens_sha256": file_sha(TOKENS),
        "fit_recordings": len(used), "used_ids": used, "vowel_observations": len(data),
        "adjacent_pairs": len(edges), "feature_count": len(model.feature_keys),
        "mixture_priors": model.prior.tolist(), "fit_seconds": perf_counter() - start,
    }
    write_json(out / "fit.json", info)
    print({k: v for k, v in info.items() if k != "used_ids"}, flush=True)


def frozen_model(out):
    info = read_json(out / "fit.json")
    if info["split_sha256"] != file_sha(out / "split.json") or info["model_sha256"] != file_sha(out / "model.npz"):
        raise ValueError("The fitted M15 model or its frozen split changed")
    return Model.load(out / "model.npz"), info


def load_aligner():
    with (M14 / "english_aligner.pkl").open("rb") as fh:
        return pickle.load(fh)


def analyze(wave):
    env, f0, v, bap = analyze_true_harmonic_env(wave, bap_scale=1.0)
    return LarynxControl(f0, v, env, bap, n_samples=len(wave))


def align(aligner, wave, ctrl, phones):
    events = [SimpleNamespace(ipa=p["ipa"], word_id=p["word_idx"], is_phrase_final=p["is_phrase_final"],
                              pause_after_ms=p["pause_after_ms"]) for p in phones]
    return _gmm_spans(aligner, wave, ctrl, events)


def speech_file(uid):
    return LJ / "wavs" / f"{uid}.wav"


def save_wave(path, wave):
    wave, rms = level_match(wave)
    sanity = check_wav_sanity(wave, SR)
    if not sanity["ok"]:
        raise ValueError(f"{path}: {sanity['issues']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wave, SR, subtype="PCM_16")
    return rms


def matched_voiced_frames(receiver, donor, region):
    match = region & receiver.voiced & donor.voiced
    if match.sum() < 20:
        raise ReferenceAlignmentError("Too few jointly voiced frames for transfer")
    taper = np.clip((distance_transform_edt(np.r_[False, match, False])[1:-1] - 1.) / 2., 0., 1.)
    return match, taper


def pitch_and_level(receiver, donor, region):
    match, taper = matched_voiced_frames(receiver, donor, region)
    f0 = 12 * np.log2(donor.f0_hz[match] / receiver.f0_hz[match])
    gain = (log_level(donor.log_env[match]) - log_level(receiver.log_env[match]))[:, 0]
    f0 = (f0 - np.median(f0)) * taper[match]
    gain = (gain - np.median(gain)) * taper[match]
    result = receiver.copy()
    result.f0_hz[match] *= np.exp2(f0 / 12.)
    result.log_env[match] += gain[:, None]
    return result, {
        "voiced_coverage": float(match.sum() / (region & receiver.voiced).sum()),
        "f0_rms_change_st": float(np.sqrt(np.mean(f0 ** 2))),
        "power_rms_change_db": float(DB_PER_NEPER * np.sqrt(np.mean(gain ** 2))),
    }


def phone_region(ctrl, spans):
    region = np.zeros(len(ctrl.voiced), dtype=bool)
    for a, b in spans:
        region[a:b] = True
    return region


def repeated_readings(out):
    split = freeze_split(out)
    aligner = load_aligner()
    rows, skipped = [], []
    for group in split["repeats"]:
        pair = None
        for a, b in combinations(group["takes"], 2):
            phones = plan_en_v2(a["text"])["phones"]
            if [p["ipa"] for p in phones] != [p["ipa"] for p in plan_en_v2(b["text"])["phones"]]:
                continue
            x, y = (decode(speech_file(c["id"])) for c in (a, b))
            down_x, down_y = visible_wave(x)[::3], visible_wave(y)[::3]
            correlation = float(np.max(np.abs(correlate(down_x, down_y, method="fft"))) /
                                (np.linalg.norm(down_x) * np.linalg.norm(down_y)))
            if correlation < .8:
                pair = (a, b, x, y, phones, correlation)
                break
        if pair is None:
            skipped.append({"words": group["words"], "note": "No distinct recordings with matching phone plans"})
            continue
        a, b, x, y, phones, correlation = pair
        ca, cb = analyze(x), analyze(y)
        try:
            sa, sb = align(aligner, x, ca, phones), align(aligner, y, cb, phones)
        except ReferenceAlignmentError as failure:
            skipped.append({"words": group["words"], "note": str(failure)})
            continue
        directions = [(a, b, x, ca, cb, sa, sb), (b, a, y, cb, ca, sb, sa)]
        for dest, other, original, receiver, donor, rec_span, other_span in directions:
            seed = seed_for(dest["id"])
            same = put_on_clock(receiver, rec_span, donor, other_span)
            same = put_on_clock(same, other_span, receiver, rec_span)
            different = put_on_clock(donor, other_span, receiver, rec_span)
            region = phone_region(receiver, rec_span)
            try:
                mixed, coverage = pitch_and_level(same, different, region)
            except ReferenceAlignmentError as failure:
                skipped.append({"id": dest["id"], "words": group["words"], "note": str(failure)})
                continue
            waveforms = {
                "human": original, "c0": render(receiver, seed), "roundtrip": render(same, seed),
                "mixed": render(mixed, seed), "other_full": render(different, seed),
            }
            if len({len(w) for w in waveforms.values()}) != 1:
                raise ValueError("Repeated readings are off the shared clock")
            for name, wave in waveforms.items():
                save_wave(out / "repeat_wavs" / dest["id"] / f"{name}.wav", wave)
            lsd = {k: same_clock_error(original, w) for k, w in waveforms.items() if k != "human"}
            rows.append({"id": dest["id"], "donor": other["id"], "text": dest["text"], "words": group["words"],
                         "wave_correlation": correlation, **coverage, "same_clock_shape_db": lsd})
    write_json(out / "repeats.json", {"providers": "LJSpeech and frozen M14 English GMM-HMM", "rows": rows, "skipped": skipped})
    print(f"Replayed {len(rows)} directions across {len(set(r['words'] for r in rows))} repeat texts", flush=True)


def synthesis_pass(cases, model, output):
    generated = []
    for trial in cases:
        seed = seed_for(trial["id"])
        started = perf_counter()
        phones, vowels, controls, paths, subharm = synth_controls(trial["text"], seed, model)
        control_seconds = perf_counter() - started
        stats, records = {}, {}
        sample_counts = set()
        for name, (ctrl, spans, changes) in controls.items():
            wave_start = perf_counter()
            wave = render(ctrl, seed, subharm)
            elapsed = perf_counter() - wave_start
            sample_counts.add(len(wave))
            rms = save_wave(output / trial["id"] / f"{name}.wav", wave)
            features, observed_ids = control_observations(vowels, spans, ctrl)
            records[name] = {i: v for i, v in zip(observed_ids, features)}
            stats[name] = {"samples": len(wave), "active_rms_dbfs": rms,
                           "render_rtf": elapsed * SR / len(wave), "changes": changes}
        if len(sample_counts) != 1:
            raise ValueError("The text system branches have different utterance lengths")
        row = {**trial, "seed": seed, "stats": stats, "control_rtf_all_modes": control_seconds * SR / len(wave),
               "state_vowels": len(paths), "different_state_vowels": sum(any(i != j for j in s) for i, s in paths)}
        generated.append((row, phones, vowels, records))
    return generated


def control_summary(arrays, contexts, model):
    names = ["human", *MODES]
    values = {name: np.concatenate(arrays[name]) for name in names}
    vowels = [v for keys in contexts for v in keys]
    mean = design(vowels, model.feature_keys) @ model.regression
    truth = values["human"]
    raw_correlations = {}
    mask = np.zeros((truth.shape[1], truth.shape[1]), dtype=bool)
    for start, a in enumerate(GROUPS):
        for b in GROUPS[start + 1:]:
            mask[a, b] = True
    for name, obs in values.items():
        residual = (obs - mean) / model.scale
        sd = residual.std(axis=0)
        z = (residual - residual.mean(axis=0)) / np.maximum(sd, 1e-9)
        raw_correlations[name] = (z.T @ z / len(z))[mask]
    result = {}
    stress = np.asarray([v.stress > 0 for v in vowels])
    for name, obs in values.items():
        peak_offsets = []
        for v in obs:
            pitch = expand_curve(v[GROUPS[1]], N_KNOTS)
            level = expand_curve(v[GROUPS[2]], N_KNOTS)
            if np.ptp(pitch) >= .8 and np.ptp(level) >= 2.:
                peak_offsets.append(float((np.argmax(pitch) - np.argmax(level)) / N_KNOTS))
        result[name] = {
            "stress_weak_duration_ratio": float(np.exp(np.median(obs[stress, 0]) - np.median(obs[~stress, 0]))),
            "pitch_minus_power_peak_phase_median": float(np.median(peak_offsets)) if peak_offsets else None,
            "measurable_peaks": len(peak_offsets),
            "cross_group_correlation_mae": float(np.mean(np.abs(raw_correlations[name] - raw_correlations["human"]))),
            "aligned_feature_rmse": {label: float(np.sqrt(np.mean(((obs[:, group] - truth[:, group]) /
                model.scale[group]) ** 2))) for label, group in zip(GROUP_NAMES, GROUPS)},
        }
    return result


def evaluate(out, phase):
    split = freeze_split(out)
    verify_split(split)
    model, info = frozen_model(out)
    output = out / phase / "wavs"
    data = synthesis_pass(split[phase], model, output)
    write_json(out / phase / "generated.json", {"model_sha256": info["model_sha256"], "rows": [r for r, *_ in data]})
    print(f"Generated all {len(data) * len(MODES)} {phase} text-only WAVs", flush=True)
    # Open reference recordings only once synthesis for the entire split has finished.
    aligner = load_aligner()
    arrays = {name: [] for name in ["human", *MODES]}
    contexts, rows, failures = [], [], []
    for row, phones, vowels, produced in data:
        folder = output / row["id"]
        wave = decode(speech_file(row["id"]))
        ctrl = analyze(wave)
        save_wave(folder / "human.wav", wave)
        save_wave(folder / "c0.wav", render(ctrl, row["seed"]))
        ref = mel_frames(visible_wave(wave), SR)
        row["original_reading_mel_lsd_db"] = {name: lsd(ref, mel_frames(visible_wave(decode(folder / f"{name}.wav")), SR))
                                               for name in [*MODES, "c0"]}
        rows.append(row)
        try:
            spans = align(aligner, wave, ctrl, phones)
        except ReferenceAlignmentError as failure:
            failures.append({"id": row["id"], "reason": str(failure)})
            continue
        measured, valid = control_observations(vowels, spans, ctrl)
        shared = np.asarray([all(i in produced[key] for key in MODES) for i in valid], dtype=bool)
        if not np.any(shared):
            failures.append({"id": row["id"], "reason": "No jointly voiced vowel nuclei"})
            continue
        matched = valid[shared]
        keys = [vowels[i] for i in matched]
        contexts.append(keys)
        arrays["human"].append(measured[shared])
        for name in MODES:
            arrays[name].append(np.stack([produced[name][i] for i in matched]))
        density = model.log_density_gain(measured, [vowels[i] for i in valid])
        row["vowels"] = {"planned": len(vowels), "real_valid": len(valid), "matched": len(matched),
                         "joint_density_gain_nats_per_vowel": float(np.mean(density))}
    if not contexts:
        raise ValueError("None of the references yielded enough voiced vowels")
    summary = {name: float(np.mean([r["original_reading_mel_lsd_db"][name] for r in rows])) for name in [*MODES, "c0"]}
    result = {"phase": phase, "model_sha256": info["model_sha256"], "aligner_sha256": file_sha(M14 / "english_aligner.pkl"),
              "same_recording_mel_lsd_db": summary, "matched_control_metrics": control_summary(arrays, contexts, model),
              "rows": rows, "alignment_failures": failures}
    write_json(out / phase / "scores.json", result)
    print(f"Scored {len(rows)} {phase} texts, {sum(map(len, contexts))} shared nuclei, Mel-LSD {summary}", flush=True)


def measured_trajectory_replay(out):
    """Use real trajectories with exactly the text system's integration code and caps."""
    split = freeze_split(out)
    recorded = {r["id"]: r for r in read_json(out / "heldout/scores.json")["rows"]}
    aligner = load_aligner()
    rows = []
    for trial in split["heldout"]:
        uid = trial["id"]
        seed = recorded[uid]["seed"]
        phones, spans, base, subharm = base_control(trial["text"], seed)
        vowels, _ = vowel_contexts(phones)
        observed, use = control_observations(vowels, spans, base)
        source = decode(speech_file(uid))
        reference = analyze(source)
        reference_spans = align(aligner, source, reference, phones)
        measured, valid = control_observations(vowels, reference_spans, reference)
        shared = sorted(set(use) & set(valid))
        if not shared:
            continue
        bs = {i: row for i, row in zip(use, observed)}
        ref = {i: row for i, row in zip(valid, measured)}
        control, _, changes = apply_trajectories(base, spans, [vowels[j] for j in shared],
                                                np.stack([bs[j] for j in shared]), np.stack([ref[j] for j in shared]))
        wave = render(control, seed, subharm)
        path = out / "oracle_wavs" / f"{uid}.wav"
        save_wave(path, wave)
        original_mel = mel_frames(visible_wave(source), SR)
        distance = lsd(original_mel, mel_frames(visible_wave(decode(path)), SR))
        base_on_reference_clock = put_on_clock(base, spans, reference, reference_spans)
        region = phone_region(reference, reference_spans[[vowels[j].phone for j in shared]])
        match, taper = matched_voiced_frames(reference, base_on_reference_clock, region)
        transferred_pitch_level, _ = pitch_and_level(reference, base_on_reference_clock, region)
        env_delta = (reference.log_env - base_on_reference_clock.log_env) * taper[:, None]
        added_vowel_shape = exchange_envelope(base_on_reference_clock, base_on_reference_clock.log_env + env_delta, match)
        removed_vowel_shape = exchange_envelope(reference, reference.log_env - env_delta, match)
        fixed = {
            "c0": reference, "text_on_reference_clock": base_on_reference_clock,
            "text_plus_real_vowel_shape": added_vowel_shape,
            "c0_with_text_vowel_shape": removed_vowel_shape,
            "c0_with_text_vowel_pitch_and_level": transferred_pitch_level,
        }
        exact_clock = {name: same_clock_error(source, render(ctrl, seed, subharm)) for name, ctrl in fixed.items()}
        rows.append({"id": uid, "vowels_used": len(shared), "vowels_planned": len(vowels), "changes": changes,
                     "measured_trajectory_db": distance,
                     "baseline_db": recorded[uid]["original_reading_mel_lsd_db"]["baseline"],
                     "fixed_clock_voiced_vowels": int(match.sum()), "fixed_clock_shape_db": exact_clock})
    write_json(out / "oracle.json", {"scope": "Heldout recordings read for diagnostic replay", "rows": rows})
    print(f"Rendered real vowel controls through M15 on {len(rows)} texts", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "repeats", "dev", "heldout", "oracle", "text"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--text")
    parser.add_argument("--mode", choices=MODES, default="joint")
    parser.add_argument("--wav", type=Path)
    args = parser.parse_args()
    if args.action == "fit":
        fit(args.out)
    elif args.action == "repeats":
        repeated_readings(args.out)
    elif args.action == "oracle":
        measured_trajectory_replay(args.out)
    elif args.action == "text":
        if not args.text or args.wav is None:
            parser.error("text synthesis requires --text and --wav")
        model, _ = frozen_model(args.out)
        seed = seed_for(args.text)
        _, _, controls, _, subharm = synth_controls(args.text, seed, model)
        save_wave(args.wav, render(controls[args.mode][0], seed, subharm))
        print(args.wav, flush=True)
    else:
        evaluate(args.out, args.action)


if __name__ == "__main__":
    main()
