"""Generate three-point C0-style English vowel envelopes from text and a voice profile."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import zlib

import numpy as np

from exp_20_pybot_larynx import HOP, N_CEP, SR
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import (
    MIN_VOWEL_FRAMES,
    active_recording,
    assert_matched,
    blend_boundaries,
    fit_time_points,
    write_listening_wavs,
)
from exp_20_pybot_larynx.clone.probe_english_envelope import (
    alignment_features,
    exchange_envelope,
    frame_map,
    log_level,
)
from exp_20_pybot_larynx.clone.probe_english_frication import ANCHOR, VALIDATION
from exp_20_pybot_larynx.clone.probe_english_vowel_motion import read_sets
from exp_20_pybot_larynx.clone.probe_english_vowel_rules import TRAIN_TEXTS, VowelSpan, capture_with_context
from exp_20_pybot_larynx.clone.probe_english_vowel_state import (
    canonical,
    independent_arctic,
    ljspeech_confirmation,
)
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from exp_v5_eval.metrics import check_wav_sanity, compute_spectral_distances
from pybot_webui import engine

PRIOR_ORDER = 24
CLASS_COUNT = 9
PHASES = 3
LISTEN_VOICES = {"bdl", "rms", "aew", "ljspeech"}


@dataclass(frozen=True)
class Unit:
    span: VowelSpan
    basis: np.ndarray
    initial: np.ndarray


@dataclass(frozen=True)
class Example:
    speaker: str
    text: str
    phone: str
    features: np.ndarray
    relative_target: np.ndarray


@dataclass(frozen=True)
class Rule:
    features: np.ndarray
    target: np.ndarray


def voice_color(profile):
    """Broad spectral color obtained from the existing audio-only enrollment."""
    color = np.zeros(N_CEP)
    color[1:PRIOR_ORDER] = log_env_to_cep(profile.voiced_env_mean, n_cep=PRIOR_ORDER)[1:]
    return color


def phone_units(base, spans):
    coefficients = log_env_to_cep(base.log_env, n_cep=N_CEP)
    coefficients[:, 0] = 0.0  # Frame energy comes from the receiving control.
    units = []
    for span in spans:
        edges = np.flatnonzero(np.diff(np.r_[False, base.voiced[span.start : span.end], False]))
        if not edges.size:
            continue
        start, end = max(edges.reshape(-1, 2), key=lambda pair: pair[1] - pair[0]) + span.start
        if end - start < MIN_VOWEL_FRAMES:
            continue
        basis, points = fit_time_points(coefficients[start:end], PHASES)
        units.append(Unit(VowelSpan(span.phone, int(start), int(end), span.left, span.right), basis, points))
    return units


def features(unit, color):
    span = unit.span
    n_points = len(unit.initial)
    shape = unit.initial[:, 1:PRIOR_ORDER] - color[1:PRIOR_ORDER]
    left, right = np.eye(CLASS_COUNT)[[span.left, span.right]]
    onset_weight = np.linspace(1.0, 0.0, n_points)[:, None]
    duration = np.full((n_points, 1), np.log((span.end - span.start) * HOP / (0.08 * SR)))
    return np.column_stack((shape, onset_weight * left, onset_weight[::-1] * right, duration))


def measured_points(real_wav, base_wav, base, units):
    env, f0, voiced, bap = analyze_true_harmonic_env(real_wav, bap_scale=1.0)
    real = LarynxControl(f0, voiced, env, bap, n_samples=len(real_wav))
    source, _ = alignment_features(base_wav, base)
    target, active = alignment_features(real_wav, real)
    source_path, target_path = _dtw_align_path(source, target)
    mapping = frame_map(base, real, source_path, target_path)
    usable = (
        mapping.valid
        & real.voiced[mapping.lo]
        & real.voiced[mapping.hi]
        & active[mapping.lo]
        & active[mapping.hi]
    )
    cepstrum = log_env_to_cep(real.log_env, n_cep=N_CEP)
    cepstrum[:, 0] = 0.0
    mapped = mapping.sample(cepstrum)
    return fit_measured_points(mapped, usable, units)


def fit_measured_points(mapped, usable, units):
    """Reconstruct the previous three-point control on its original support."""
    result = []
    for unit in units:
        cut = slice(unit.span.start, unit.span.end)
        valid = usable[cut]
        if valid.sum() < max(6, 0.65 * len(valid)):
            result.append(None)
            continue
        fitted, _, rank, _ = np.linalg.lstsq(unit.basis[valid], mapped[cut][valid], rcond=None)
        if rank < PHASES or min(unit.basis[valid].sum(axis=0)) < 1.0:
            result.append(None)
        else:
            result.append(fitted)
    return result


def fit_rules(examples):
    groups = defaultdict(list)
    for example in examples:
        groups[example.phone].append(example)
    rules = {}
    x_blocks, y_blocks, weights = [], [], []
    for phone, group in groups.items():
        counts = Counter(row.speaker for row in group)
        if len(counts) < 2 or len({row.text for row in group}) < 2:
            continue
        # Give each recording voice equal weight in this phone, including frequent reduced vowels.
        weight = np.array([1 / (len(counts) * counts[row.speaker]) for row in group])
        x = np.stack([row.features for row in group])
        y = np.stack([row.relative_target for row in group])
        rule = Rule(np.average(x, axis=0, weights=weight), np.average(y, axis=0, weights=weight))
        rules[phone] = rule
        x_blocks.append((x - rule.features).reshape(-1, x.shape[-1]))
        y_blocks.append((y - rule.target).reshape(-1, y.shape[-1]))
        weights.append(np.repeat(weight, x.shape[1]))
    if not rules:
        raise ValueError("No phoneme rules with cross-speaker support")
    x, y, weight = np.concatenate(x_blocks), np.concatenate(y_blocks), np.concatenate(weights)
    scale = np.maximum(np.sqrt(np.average(x**2, axis=0, weights=weight)), 0.2)
    x = np.clip(x / scale, -3.0, 3.0)
    weighted_x = weight[:, None] * x
    ridge = 0.25 * weight.sum() * np.eye(x.shape[1])
    mapping = np.linalg.solve(x.T @ weighted_x + ridge, weighted_x.T @ y)
    return rules, scale, mapping


def predict(units, color, fitted_rules):
    rules, scale, mapping = fitted_rules
    values = {name: [] for name in ("compact_v8", "prototype", "predicted", "half")}
    for unit in units:
        rule = rules.get(unit.span.phone)
        if rule is None:
            for group in values.values():
                group.append(None)
            continue
        prototype = rule.target + color
        residual = np.clip((features(unit, color) - rule.features) / scale, -3.0, 3.0)
        predicted = prototype + residual @ mapping
        values["compact_v8"].append(unit.initial)
        values["prototype"].append(prototype)
        values["predicted"].append(predicted)
        values["half"].append(0.5 * (predicted + unit.initial))
    return values


def decode(base, units, points):
    shape = base.log_env - log_level(base.log_env)
    mask = np.zeros_like(base.voiced)
    spans = []
    for unit, anchors in zip(units, points, strict=True):
        if anchors is None:
            continue
        span = unit.span
        mask[span.start : span.end] = True
        shape[span.start : span.end] = cep_to_log_env(unit.basis @ anchors, n_bins=shape.shape[1])
        spans.append((span.phone, span.start, span.end))
    shape = blend_boundaries(shape - log_level(shape), base.voiced, spans)
    control = exchange_envelope(base, shape, mask)
    assert_matched(base, control, mask)
    return control, mask


def measure_local(base, controls, accepted):
    hz = np.fft.rfftfreq(base.n_fft, 1 / base.sr)
    band = (hz >= 350) & (hz <= 4000)
    target = controls["oracle"].log_env[accepted][:, band]
    scores = {}
    for name, ctrl in controls.items():
        delta = (ctrl.log_env[accepted][:, band] - target) * 20 / np.log(10)
        scores[name] = float(np.median(np.sqrt(np.mean(delta**2, axis=1))))
    return scores


def run(previous_dir, output, cache):
    output.mkdir(parents=True, exist_ok=True)
    previous = json.loads((previous_dir / "vowel_state.json").read_text("utf-8"))
    arctic, local_lj = read_sets()
    excluded = {
        canonical(item.text)
        for prompts, targets in (*arctic.values(), *local_lj.values())
        for item in prompts + targets
    } | {canonical(row["text"]) for row in previous["rows"]}
    fresh, text_ids = independent_arctic(cache, output, excluded)
    if set(text_ids) & set(previous["shared_test_ids"]):
        raise ValueError("Earlier test texts were reused")
    fresh["ljspeech"] = ljspeech_confirmation(excluded)
    train_ids = set(TRAIN_TEXTS)
    for target in arctic["bdl"][1]:
        suffix = target.uid[-4:]
        if suffix not in {ANCHOR, *VALIDATION}:
            train_ids.add(suffix)
        if len(train_ids) == 18:
            break
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()

    def enroll(sp, prompts):
        return studio.extract_and_save_clone_profile(
            sp, [p.path.read_bytes() for p in prompts], profile_id=f"paired_{sp}", save_to_disk=False
        )

    def capture(profile, target):
        params = {
            "clone_profile_id": profile.profile_id,
            "imitation_strength": 0.9,
            "seed": zlib.crc32(target.text.encode("utf-8")) % 1000000,
        }
        return capture_with_context(studio, target, params)

    examples = []
    train_text = set()
    for speaker, (prompts, targets) in arctic.items():
        profile = enroll(speaker, prompts)
        color = voice_color(profile)
        for target in targets:
            if target.uid[-4:] not in train_ids:
                continue
            train_text.add(canonical(target.text))
            wav, base, _, spans = capture(profile, target)
            units = phone_units(base, spans)
            measured = measured_points(active_recording(target), wav, base, units)
            for unit, gold in zip(units, measured, strict=True):
                if gold is not None:
                    examples.append(
                        Example(speaker, target.text, unit.span.phone, features(unit, color), gold - color)
                    )
        print("Fitted source", speaker, len(examples), "cumulative vowel tokens", flush=True)

    rows = []
    folds = {}
    for speaker, (prompts, targets) in fresh.items():
        profile = enroll(speaker, prompts)
        color = voice_color(profile)
        selected = [row for row in examples if row.speaker != speaker]
        fitted = fit_rules(selected)
        folds[speaker] = {
            "training_voices": sorted({row.speaker for row in selected}),
            "training_tokens": len(selected),
            "phone_rules": sorted(fitted[0]),
        }
        enrollment_text = {canonical(p.text) for p in prompts}
        for target in targets:
            text = canonical(target.text)
            if text in excluded or text in train_text or text in enrollment_text:
                raise ValueError(f"Overlapping test transcript for {target.uid}")
            wav, base, kwargs, spans = capture(profile, target)
            active = _active_slice(wav, None, None)
            begin = (active.ctypes.data - wav.ctypes.data) // wav.itemsize
            cut = slice(begin, begin + len(active))
            units = phone_units(base, spans)
            estimates = predict(units, color, fitted)
            tracks = {"v8": _rms_norm(active, target_dbfs=-20)}
            controls = {"v8": base}
            for name, points in estimates.items():
                controls[name], _ = decode(base, units, points)
                tracks[name] = _rms_norm(synthesize_larynx_v2(controls[name], **kwargs)[cut], target_dbfs=-20)

            # Render every text-only candidate before reading the held-out audio.
            ref = active_recording(target)
            measured = measured_points(ref, wav, base, units)
            verified = [
                gold if initial is not None else None
                for gold, initial in zip(measured, estimates["compact_v8"], strict=True)
            ]
            controls["oracle"], accepted = decode(base, units, verified)
            tracks["oracle"] = _rms_norm(
                synthesize_larynx_v2(controls["oracle"], **kwargs)[cut], target_dbfs=-20
            )
            metrics = {}
            for name, audio in tracks.items():
                if len(audio) != len(active) or not check_wav_sanity(audio, SR, expected_sr=SR)["ok"]:
                    raise ValueError(f"Invalid audio {target.uid}/{name}")
                metrics[name] = compute_spectral_distances(ref, audio, sr=SR)
            row = {
                "id": target.uid,
                "text": target.text,
                "speaker": speaker,
                "split": "ljspeech" if speaker == "ljspeech" else "known" if speaker in arctic else "new_voice",
                "serial_vowels": len(units),
                "oracle_frames": int(accepted.sum()),
                "active_voiced_frames": int(base.voiced.sum()),
                "local_envelope_db": measure_local(base, controls, accepted) if accepted.any() else {},
                "v8_sha256": hashlib.sha256(engine.encode_wav_bytes(tracks["v8"])).hexdigest(),
                "metrics": metrics,
            }
            if speaker in LISTEN_VOICES and target.uid == targets[0].uid:
                write_listening_wavs(output, target.uid, {"real": ref, **tracks})
                available = [u for u, p in zip(units, estimates["half"], strict=True) if p is not None]
                if available:
                    span = max(available, key=lambda u: u.span.end - u.span.start).span
                    times = [
                        max(0, (span.start * HOP - begin) / SR - 0.06),
                        min(len(active) / SR, (span.end * HOP - begin) / SR + 0.06),
                    ]
                    row["focus"] = {"ipa": span.phone, "times": times}
            rows.append(row)
        print("Scored unseen text", speaker, len(targets), flush=True)
    report = {"train_ids": sorted(train_ids), "test_text_ids": text_ids, "folds": folds, "rows": rows}
    (output / "text_vowel_controls.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
        / "datasets--MikhailT--cmu-arctic"
        / "snapshots",
    )
    run(**vars(parser.parse_args()))
