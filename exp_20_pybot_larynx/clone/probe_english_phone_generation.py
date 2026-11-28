"""Predict spectral shape and relative frame energy on the full English phone plan."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import zlib

import numpy as np
from scipy.signal import resample_poly

from exp_20_pybot_larynx import N_CEP, SR
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import (
    active_recording,
    fit_time_points,
    write_listening_wavs,
)
from exp_20_pybot_larynx.clone.probe_english_envelope import exchange_envelope, log_level
from exp_20_pybot_larynx.clone.probe_english_phone_coverage import aligned_envelope, voicing_runs
from exp_20_pybot_larynx.clone.probe_english_vowel_motion import read_sets
from exp_20_pybot_larynx.clone.probe_english_vowel_rules import PhoneSpan, capture_with_context
from exp_20_pybot_larynx.clone.probe_english_vowel_state import canonical, independent_arctic
from exp_20_pybot_larynx.clone.probe_text_vowel_controls import (
    Example,
    PHASES,
    Unit,
    features,
    fit_rules,
    voice_color,
)
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.clone.verify_studio_pairs import Recording
from exp_20_pybot_larynx.crossling.en_articulation import VOWEL_IPAS
from exp_20_pybot_larynx.crossling.fetch_ljspeech_stage11 import (
    EXTRACTED_DIR,
    MANIFEST_OUT_PATH,
    _CLEAN_TEXT_RE,
    _read_wav_float64,
)
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v5_eval.metrics import check_wav_sanity, compute_spectral_distances
from pybot_webui import engine

MIN_RUN = 5
DB_PER_NEPER = 20 / np.log(10)
BLEND = 0.5


def envelope_features(env, valid, *, n_cep=N_CEP):
    """Store relative log RMS separately from the frequency-shape coefficients."""
    coeff = log_env_to_cep(env, n_cep=n_cep)
    level = log_level(env).ravel()
    coeff[:, 0] = level - np.percentile(level[valid], 85)
    return coeff


def phone_runs(base, spans, *, n_points=PHASES, n_cep=N_CEP):
    plan_mask = np.zeros_like(base.voiced)
    for span in spans:
        plan_mask[span.start : span.end] = True
    cep = envelope_features(base.log_env, plan_mask, n_cep=n_cep)
    units = []
    for span in spans:
        for run in voicing_runs(span, base.voiced):
            if run.stop - run.start < max(MIN_RUN, n_points):
                continue
            basis, anchors = fit_time_points(cep[run], n_points)
            units.append(
                Unit(PhoneSpan(span.phone, run.start, run.stop, span.left, span.right), basis, anchors)
            )
    return units, cep, plan_mask


def rule_key(base, span):
    return f"{span.phone}/{int(base.voiced[span.start])}"


def rule_features(unit, color):
    return np.column_stack((features(unit, color), unit.initial[:, 0]))


def examples_for_speech(target, speaker, base, units, cep, donor, valid, color):
    gold = envelope_features(donor, valid, n_cep=cep.shape[1])
    tokens = []
    for unit in units:
        span = unit.span
        cut = slice(span.start, span.end)
        matched = valid[cut]
        if matched.sum() < max(MIN_RUN, 0.7 * len(matched)):
            continue
        basis = unit.basis[matched]
        if np.min(np.sum(basis, axis=0)) < 1.0:
            continue
        residual = gold[cut][matched] - cep[cut][matched]
        points, _, rank, _ = np.linalg.lstsq(basis, residual, rcond=None)
        if rank == unit.basis.shape[1]:
            tokens.append(
                Example(speaker, target.text, rule_key(base, span), rule_features(unit, color), points)
            )
    return tokens


def generated_controls(base, units, color, table):
    rules, scale, mapping = table
    mask = np.zeros_like(base.voiced)
    vowel_mask = np.zeros_like(mask)
    estimated_delta = np.zeros((len(mask), mapping.shape[1]))
    for unit in units:
        span = unit.span
        rule = rules.get(rule_key(base, span))
        if rule is None:
            continue
        normalized = np.clip((rule_features(unit, color) - rule.features) / scale, -3.0, 3.0)
        points = rule.target + normalized @ mapping
        run = slice(span.start, span.end)
        taper = np.minimum(np.arange(1, span.end - span.start + 1), np.arange(span.end - span.start, 0, -1))
        estimated_delta[run] = np.minimum(1.0, taper / 3.0)[:, None] * (unit.basis @ points)
        mask[run] = True
        vowel_mask[run] = span.phone in VOWEL_IPAS and base.voiced[span.start]
    log_gain = BLEND * np.clip(estimated_delta[:, :1], -6 / DB_PER_NEPER, 6 / DB_PER_NEPER)
    estimated_delta[:, 0] = 0.0
    shape_delta = cep_to_log_env(estimated_delta, n_bins=base.log_env.shape[1])
    donor = base.log_env + BLEND * np.clip(shape_delta, -8 / DB_PER_NEPER, 8 / DB_PER_NEPER)

    shape = exchange_envelope(base, donor, mask)
    level = exchange_envelope(base, base.log_env + log_gain, mask, mode="full")
    joint = exchange_envelope(shape, shape.log_env + log_gain, mask, mode="full")
    vowel = exchange_envelope(base, joint.log_env, vowel_mask, mode="full")
    other = exchange_envelope(base, joint.log_env, mask & ~vowel_mask, mode="full")
    return {"shape": shape, "level": level, "joint": joint, "vowels": vowel, "other": other}, mask


def relative_errors(env, target, valid):
    shape = env - log_level(env)
    gold_shape = target - log_level(target)
    delta = DB_PER_NEPER * (shape[valid] - gold_shape[valid])
    level = log_level(env[valid]).ravel()
    gold = log_level(target[valid]).ravel()
    level -= np.percentile(level, 85)
    gold -= np.percentile(gold, 85)
    return {
        "shape_db": float(np.median(np.sqrt(np.mean(delta**2, axis=1)))),
        "level_db": float(np.median(DB_PER_NEPER * np.abs(level - gold))),
    }


def fresh_ljspeech(output, excluded):
    """Select unused utterances from the chapter held out of the base English bank."""
    curated = json.loads(MANIFEST_OUT_PATH.read_text("utf-8"))["utterances"]
    sorted_rows = sorted(curated, key=lambda row: row["id"])
    train = [row for row in sorted_rows if row["split"] == "train"][:3]
    prompts = [
        Recording(row["id"], row["text"], MANIFEST_OUT_PATH.parent / "wavs" / f"{row['id']}.wav")
        for row in train
    ]
    skip = excluded | {canonical(row["text"]) for row in curated}
    targets = []
    with (EXTRACTED_DIR / "metadata.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.reader(source, delimiter="|", quoting=csv.QUOTE_NONE):
            if len(row) < 3:
                continue
            uid = row[0].strip()
            text = row[2].strip() or row[1].strip()
            if not uid.startswith("LJ050-") or not _CLEAN_TEXT_RE.fullmatch(text):
                continue
            key = canonical(text)
            if key in skip or not 5 <= len(key.split()) <= 21 or any(ch.isdigit() for ch in text):
                continue
            wav, sr = _read_wav_float64(EXTRACTED_DIR / "wavs" / f"{uid}.wav")
            if sr != 22050 or not 2 * sr <= len(wav) <= 7 * sr or np.max(np.abs(wav)) >= 0.998:
                continue
            path = output / "inputs" / f"{uid}.wav"
            path.write_bytes(engine.encode_wav_bytes(resample_poly(wav, 160, 147), sr=SR))
            targets.append(Recording(uid, text, path))
            skip.add(key)
            if len(targets) == 8:
                break
    if len(targets) != 8:
        raise ValueError("Expected eight new recordings from the held-out LJSpeech chapter")
    return prompts, targets


def run(previous_dir, earlier_dir, output, cache):
    old = json.loads((previous_dir / "text_vowel_controls.json").read_text("utf-8"))
    earlier = json.loads((earlier_dir / "vowel_state.json").read_text("utf-8"))
    arctic, local_lj = read_sets()
    excluded = {canonical(row["text"]) for row in (*old["rows"], *earlier["rows"])}
    excluded.update(
        canonical(item.text)
        for prompts, targets in (*arctic.values(), *local_lj.values())
        for item in prompts + targets
    )
    output.mkdir(parents=True, exist_ok=True)
    fresh, ids = independent_arctic(cache, output, excluded)
    fresh["ljspeech"] = fresh_ljspeech(output, excluded)
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()

    def enroll(speaker, prompts):
        return studio.extract_and_save_clone_profile(
            speaker, [p.path.read_bytes() for p in prompts], profile_id=f"paired_{speaker}", save_to_disk=False
        )

    def capture(profile, target):
        return capture_with_context(
            studio,
            target,
            {
                "clone_profile_id": profile.profile_id,
                "seed": zlib.crc32(target.text.encode("utf-8")) % 1000000,
                "imitation_strength": 0.90,
            },
            vowels_only=False,
        )

    examples = []
    for speaker, (prompts, targets) in arctic.items():
        profile = enroll(speaker, prompts)
        color = voice_color(profile)
        for target in targets:
            if target.uid[-4:] not in old["train_ids"]:
                continue
            wav, base, _, spans = capture(profile, target)
            units, cep, plan = phone_runs(base, spans)
            donor, _, _, both_active = aligned_envelope(active_recording(target), wav, base)
            examples.extend(
                examples_for_speech(target, speaker, base, units, cep, donor, both_active & plan, color)
            )
        print("Extracted through", speaker, len(examples), flush=True)

    rows, models = [], {}
    for speaker, (prompts, targets) in fresh.items():
        profile = enroll(speaker, prompts)
        color = voice_color(profile)
        eligible = [item for item in examples if item.speaker != speaker]
        table = fit_rules(eligible)
        models[speaker] = {
            "training_voices": sorted({item.speaker for item in eligible}),
            "tokens": len(eligible),
            "rules": len(table[0]),
        }
        for index, target in enumerate(targets):
            if canonical(target.text) in excluded or canonical(target.text) in {
                canonical(p.text) for p in prompts
            }:
                raise ValueError(f"Repeated test text {target.uid}")
            wav, base, kwargs, spans = capture(profile, target)
            active = _active_slice(wav, None, None)
            begin = (active.ctypes.data - wav.ctypes.data) // wav.itemsize
            cut = slice(begin, begin + len(active))
            units, _, plan = phone_runs(base, spans)
            ctrls, mask = generated_controls(base, units, color, table)
            tracks = {"v8": _rms_norm(active, target_dbfs=-20)}
            # All candidate waveforms are ready before the test recording is read.
            for name, ctrl in ctrls.items():
                for field in (
                    "f0_hz",
                    "voiced",
                    "bap",
                    "rd",
                    "jitter_frac",
                    "shimmer_frac",
                    "glottal_tilt_db_per_oct",
                ):
                    if not np.array_equal(getattr(ctrl, field), getattr(base, field)):
                        raise ValueError(f"{field} changed in {target.uid}/{name}")
                if not np.array_equal(ctrl.log_env[~mask], base.log_env[~mask]):
                    raise ValueError(f"Changed envelope outside of phones in {target.uid}/{name}")
                tracks[name] = _rms_norm(synthesize_larynx_v2(ctrl, **kwargs)[cut], target_dbfs=-20)
            ref = active_recording(target)
            donor, _, _, both_active = aligned_envelope(ref, wav, base)
            measured = mask & both_active
            scores = {}
            for name, audio in tracks.items():
                if len(audio) != len(active) or not check_wav_sanity(audio, SR, expected_sr=SR)["ok"]:
                    raise ValueError(f"Invalid {target.uid}/{name}")
                scores[name] = compute_spectral_distances(ref, audio, sr=SR)
                ctrl = base if name == "v8" else ctrls[name]
                scores[name]["same_clock"] = relative_errors(ctrl.log_env, donor, measured)
            row = {
                "id": target.uid,
                "speaker": speaker,
                "text": target.text,
                "split": "ljspeech" if speaker == "ljspeech" else "known" if speaker in arctic else "new_voice",
                "phone_coverage": float(mask.sum() / plan.sum()),
                "scores": scores,
            }
            if index == 0 and speaker in ("bdl", "rms", "aew", "ljspeech"):
                voice = active_recording(prompts[0])
                write_listening_wavs(output, target.uid, {"voice": voice, "real": ref, **tracks})
            rows.append(row)
        print("Scored", speaker, len(targets), flush=True)
    report = {"train_ids": old["train_ids"], "test_ids": ids, "models": models, "rows": rows}
    (output / "phone_generation.json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous_dir", type=Path)
    parser.add_argument("earlier_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
        / "datasets--MikhailT--cmu-arctic"
        / "snapshots",
    )
    run(**vars(parser.parse_args()))
