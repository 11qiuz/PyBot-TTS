"""Vary the envelope on the C0 clock and test compact controls for measured vowels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np

from exp_20_pybot_larynx import HOP, N_CEP, SR
from exp_20_pybot_larynx.clone.lsf_ops import (
    enforce_lsf_spacing,
    env_to_lpc,
    lpc_to_log_env,
    lpc_to_lsf_fast,
    lsf_to_lpc_batch,
)
from exp_20_pybot_larynx.clone.probe_english_envelope import (
    alignment_features,
    exchange_envelope,
    frame_map,
    log_level,
)
from exp_20_pybot_larynx.clone.probe_english_frication import groups, matched_levels
from exp_20_pybot_larynx.clone.probe_english_vowel_rules import capture_with_context
from exp_20_pybot_larynx.clone.verify_clone_forensics import measure_physical_forensics
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _read_wav, _rms_norm
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from exp_v5_eval.metrics import check_wav_sanity, compute_spectral_distances
from pybot_webui import engine

BLENDS = {"mix25": 0.25, "mix50": 0.50, "mix75": 0.75, "mix100": 1.0}
LISTEN = {"rms_0007", "bdl_0007", "clb_0019", "LJ050-0014"}
MIN_VOWEL_FRAMES = 8
SPECTRAL_ORDER = 24


def matched_vowels(real, v8, spans, mapping, active):
    """Project vowel boundaries onto the recording and keep supported voiced runs."""
    vowel_id = np.full(len(v8.voiced), -1, dtype=int)
    for index, span in enumerate(spans):
        vowel_id[span.start : span.end] = index
    left, right = vowel_id[mapping.lo], vowel_id[mapping.hi]
    supported = (
        mapping.valid
        & active
        & real.voiced
        & v8.voiced[mapping.lo]
        & v8.voiced[mapping.hi]
        & (left >= 0)
        & (left == right)
    )
    labels = np.where(supported, left, -1)
    cuts = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    return [
        (spans[labels[start]].phone, int(start), int(end))
        for start, end in zip(cuts[:-1], cuts[1:])
        if labels[start] >= 0 and end - start >= MIN_VOWEL_FRAMES
    ]


def time_point_basis(frame_count, count):
    """Interpolate equally spaced midpoint anchors on the frame clock."""
    positions = (np.arange(frame_count) + 0.5) / frame_count
    centers = (np.arange(count) + 0.5) / count
    return np.column_stack([np.interp(positions, centers, column) for column in np.eye(count)])


def fit_time_points(values, count):
    """Fit anchors in the same domain used for interpolation."""
    basis = time_point_basis(len(values), count)
    points = np.linalg.lstsq(basis, values, rcond=None)[0]
    return basis, points


def blend_boundaries(shape, voiced, spans):
    """Use adjacent decoded frames, including the retained consonants, for short joins."""
    out = shape.copy()
    weight = np.array([[1 / 3], [1 / 6]])
    for _, start, end in spans:
        if start and voiced[start - 1]:
            out[start : start + 2] += weight * (shape[start - 1] - shape[start : start + 2])
        if end < len(shape) and voiced[end]:
            out[end - 2 : end] += weight[::-1] * (shape[end] - shape[end - 2 : end])
    return out


def compact_vowels(real, spans):
    mask = np.zeros_like(real.voiced)
    for _, start, end in spans:
        mask[start:end] = True
    shape = real.log_env - log_level(real.log_env)
    n_bins = shape.shape[1]
    cep = log_env_to_cep(shape, n_cep=N_CEP)
    lpc, _ = env_to_lpc(shape[mask], order=SPECTRAL_ORDER, n_fft=real.n_fft)
    lsf = np.zeros((len(shape), SPECTRAL_ORDER))
    lsf[mask] = enforce_lsf_spacing(lpc_to_lsf_fast(lpc), min_sep=1e-4)

    shapes = {
        name: shape.copy()
        for name in (
            "join",
            "full_one",
            "full_three",
            "full_five",
            "cep_frames",
            "cep_three",
            "cep64_three",
            "lsf_frames",
            "lsf_three",
        )
    }
    for _, start, end in spans:
        span = slice(start, end)
        for name, count in (("full_one", 1), ("full_three", 3), ("full_five", 5)):
            basis, points = fit_time_points(shape[span], count)
            shapes[name][span] = basis @ points
        basis, points = fit_time_points(cep[span], 3)
        time_cep = basis @ points
        shapes["cep_three"][span] = cep_to_log_env(time_cep[:, :SPECTRAL_ORDER], n_bins=n_bins)
        shapes["cep64_three"][span] = cep_to_log_env(time_cep, n_bins=n_bins)
        basis, points = fit_time_points(lsf[span], 3)
        # Ordered anchor frequencies keep the interpolant a valid all-pole filter.
        angles = basis @ enforce_lsf_spacing(points, min_sep=1e-4)
        shapes["lsf_three"][span] = lpc_to_log_env(
            lsf_to_lpc_batch(angles), np.ones(end - start), n_fft=real.n_fft
        )

    shapes["cep_frames"][mask] = cep_to_log_env(cep[mask, :SPECTRAL_ORDER], n_bins=n_bins)
    shapes["lsf_frames"][mask] = lpc_to_log_env(
        lsf_to_lpc_batch(lsf[mask]), np.ones(mask.sum()), n_fft=real.n_fft
    )
    # Bring all decoded frames to the same energy before mixing the short boundaries.
    controls = {
        name: exchange_envelope(real, blend_boundaries(env - log_level(env), real.voiced, spans), mask)
        for name, env in shapes.items()
    }
    return controls, mask


def assert_matched(real, ctrl, mask):
    for field in ("f0_hz", "voiced", "bap", "rd", "glottal_tilt_db_per_oct", "jitter_frac", "shimmer_frac"):
        if not np.array_equal(getattr(real, field), getattr(ctrl, field)):
            raise ValueError(f"Changed non-envelope control {field}")
    if real.n_samples != ctrl.n_samples or not np.array_equal(real.log_env[~mask], ctrl.log_env[~mask]):
        raise ValueError("Envelope edit escaped the selected frames")
    if not np.allclose(log_level(real.log_env), log_level(ctrl.log_env), rtol=0, atol=1e-10):
        raise ValueError("Envelope power changed")


def envelope_error(real, ctrl, mask):
    original, changed = real.log_env[mask], ctrl.log_env[mask]
    hz = np.fft.rfftfreq(real.n_fft, 1 / real.sr)
    band = (hz >= 350) & (hz <= 4000)
    delta = (changed - original)[:, band] * (20 / np.log(10))
    per_frame = np.sqrt(np.mean(delta**2, axis=1))
    return {"median": float(np.median(per_frame)), "p90": float(np.percentile(per_frame, 90))}


def active_recording(recording):
    return _rms_norm(_active_slice(_read_wav(recording.path), None, None), target_dbfs=-20)


def write_listening_wavs(out, uid, sounds):
    rms = {key: float(np.sqrt(np.mean(y * y))) for key, y in sounds.items()}
    common = min(0.085, *(0.92 * rms[key] / np.max(np.abs(wav)) for key, wav in sounds.items()))
    for key, wav in sounds.items():
        (out / f"{uid}_{key}.wav").write_bytes(engine.encode_wav_bytes(wav * (common / rms[key])))


def run(swap_dir, buzz_dir, output, anchors_only=False):
    previous = json.loads((swap_dir / "envelope_swaps.json").read_text("utf-8"))
    known = {row["id"]: row for row in previous["rows"]}
    output.mkdir(parents=True, exist_ok=True)
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    rows = []
    for corpus, speaker, enrollment, targets in groups():
        if anchors_only:
            targets = [target for target in targets if target.uid in LISTEN]
        if not targets:
            continue
        if [r.uid for r in enrollment] != previous["prompts"][speaker]:
            raise ValueError("Enrollment changed")
        profile = studio.extract_and_save_clone_profile(
            speaker,
            [r.path.read_bytes() for r in enrollment],
            profile_id=f"paired_{speaker}",
            save_to_disk=False,
        )
        for target in targets:
            uid = target.uid
            params = {
                "clone_profile_id": profile.profile_id,
                "imitation_strength": 0.90,
                "seed": zlib.crc32(target.text.encode("utf-8")) % 1000000,
            }
            v8_wav, v8, kwargs, spans = capture_with_context(studio, target, params)
            v8_active = _rms_norm(_active_slice(v8_wav, None, None), target_dbfs=-20)
            v8_sha = hashlib.sha256(engine.encode_wav_bytes(v8_active)).hexdigest()
            if v8_sha != known[uid]["v8_sha256"]:
                raise ValueError(f"V8 waveform changed for {uid}")

            ref = active_recording(target)
            env, f0, voiced, bap = analyze_true_harmonic_env(ref, bap_scale=1.0)
            real = LarynxControl(f0, voiced, env, bap, n_samples=len(ref))
            oracle_kwargs = {**kwargs, "subharm_strength": 0.0, "uv_level_boost_db": 0.0}
            oracle = matched_levels(synthesize_larynx_v2(real, **oracle_kwargs), ref)
            if (
                uid == "rms_0007"
                and engine.encode_wav_bytes(oracle) != (buzz_dir / f"{uid}_resynthesis.wav").read_bytes()
            ):
                raise ValueError("The previously heard RMS C0 changed")

            real_features, active = alignment_features(ref, real)
            v8_features, _ = alignment_features(v8_wav, v8)
            ir, iv = _dtw_align_path(real_features, v8_features)
            mapping = frame_map(real, v8, ir, iv)
            mapped = mapping.sample(v8.log_env)
            vowels = matched_vowels(real, v8, spans, mapping, active)
            if not vowels:
                raise ValueError(f"No supported voiced vowels for {uid}")
            compressed, vowel_mask = compact_vowels(real, vowels)
            longest = max(vowels, key=lambda x: x[2] - x[1])
            focus = [
                max(0, longest[1] * HOP - round(0.055 * SR)) / SR,
                min(len(ref), longest[2] * HOP + round(0.055 * SR)) / SR,
            ]
            row = {
                "id": uid,
                "speaker": speaker,
                "corpus": corpus,
                "text": target.text,
                "voice_reference_id": enrollment[0].uid,
                "v8_sha256": v8_sha,
                "vowels": vowels,
                "focus": {"ipa": longest[0], "times": focus},
                "voiced_frames": int(real.voiced.sum()),
                "vowel_frames": int(vowel_mask.sum()),
                "swap_coverage": float(np.mean(mapping.valid[active])),
                "conditions": {},
            }
            raw = {"c0": oracle}
            row["conditions"]["v8"] = compute_spectral_distances(ref, v8_active, sr=SR)
            controls = {"c0": real, **compressed}
            for name, fraction in BLENDS.items():
                shape = real.log_env + fraction * (mapped - real.log_env)
                controls[name] = exchange_envelope(real, shape, mapping.valid)
            if uid in LISTEN:
                row["reference_forensics"] = measure_physical_forensics(ref)
            for name, ctrl in controls.items():
                mask = mapping.valid if name in BLENDS else vowel_mask
                assert_matched(real, ctrl, mask)
                wav = oracle
                if name != "c0":
                    wav = synthesize_larynx_v2(ctrl, **oracle_kwargs)
                    norm = np.linalg.norm(wav)
                    if not np.isfinite(norm) or not norm:
                        raise ValueError(f"{uid}/{name} has invalid energy")
                    wav = wav * (np.linalg.norm(ref) / norm)
                peak = float(np.max(np.abs(wav)))
                # A single linear gain leaves the waveform intact when its crest would exceed PCM range.
                wav = wav * min(1.0, 0.92 / peak)
                raw[name] = wav
                if len(wav) != len(ref) or not check_wav_sanity(wav, SR, expected_sr=SR)["ok"]:
                    raise ValueError(f"{uid}/{name} failed waveform checks")
                distance = compute_spectral_distances(ref, wav, sr=SR)
                distance["peak_at_reference_rms"] = peak
                distance["vowel_envelope_db"] = envelope_error(real, ctrl, vowel_mask)
                if uid in LISTEN:
                    distance["forensics"] = measure_physical_forensics(wav)
                row["conditions"][name] = distance

            for new, old in (("c0", "oracle"), ("mix100", "oracle_v8_shape")):
                before = known[uid]["conditions"][old]["mel_lsd_db"]
                if not np.isclose(row["conditions"][new]["mel_lsd_db"], before, rtol=0, atol=1e-5):
                    raise ValueError(f"Previous {uid}/{old} measurement changed")
            if uid in LISTEN:
                write_listening_wavs(
                    output, uid, {"real": ref, "voice": active_recording(enrollment[0]), **raw}
                )
            rows.append(row)
            print(
                uid,
                "vowels",
                len(vowels),
                "C0/50%/three points/3 x LSF24",
                *(
                    round(row["conditions"][name]["mel_lsd_db"], 3)
                    for name in ("c0", "mix50", "full_three", "lsf_three")
                ),
                flush=True,
            )
    report = {
        "min_vowel_frames": MIN_VOWEL_FRAMES,
        "spectral_order": SPECTRAL_ORDER,
        "higher_cepstral_order": N_CEP,
        "blend_fractions": BLENDS,
        "rows": rows,
    }
    (output / "c0_vowel_controls.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("swap_dir", type=Path)
    parser.add_argument("buzz_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--anchors-only", action="store_true")
    run(**vars(parser.parse_args()))
