"""Find which measured controls close the gap between V8 and complete resynthesis."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import (
    active_recording,
    assert_matched,
    write_listening_wavs,
)
from exp_20_pybot_larynx.clone.probe_english_envelope import (
    alignment_features,
    capture,
    exchange_envelope,
    frame_map,
    log_level,
    transfer_pitch,
    transfer_source,
)
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _read_wav, _rms_norm
from exp_20_pybot_larynx.clone.verify_studio_pairs import Recording
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from exp_v5_eval.metrics import check_wav_sanity, compute_spectral_distances
from pybot_webui import engine

SPEAKERS = ("bdl", "rms")
ENROLLMENT = ("a0001", "a0002", "a0003")
ANCHOR = "bdl_a0140"


def path_positions(destination, source, frame_count):
    """Use the mean source index at every destination frame of a DTW path."""
    count = np.bincount(destination, minlength=frame_count)
    if np.any(count == 0):
        raise ValueError("The time map skipped a destination frame")
    positions = np.bincount(destination, weights=source, minlength=frame_count) / count
    if np.any(np.diff(positions) < 0):
        raise ValueError("The time map is not monotone")
    return positions


def retime(control, positions, sample_count):
    """Interpolate within one voicing class and keep the nearest side at a transition."""
    lo = np.floor(positions).astype(int)
    hi = np.ceil(positions).astype(int)
    fraction = positions - lo
    nearest = np.where(fraction < 0.5, lo, hi)
    boundary = control.voiced[lo] != control.voiced[hi]
    lo[boundary] = nearest[boundary]
    hi[boundary] = nearest[boundary]

    def map_array(values):
        weight = fraction[:, None] if values.ndim == 2 else fraction
        return (1.0 - weight) * values[lo] + weight * values[hi]

    return LarynxControl(
        f0_hz=np.exp(map_array(np.log(np.maximum(control.f0_hz, 1.0)))) * control.voiced[nearest],
        voiced=control.voiced[nearest],
        log_env=map_array(control.log_env),
        bap=map_array(control.bap),
        glottal_tilt_db_per_oct=map_array(control.glottal_tilt_db_per_oct),
        jitter_frac=map_array(control.jitter_frac),
        shimmer_frac=map_array(control.shimmer_frac),
        sr=control.sr,
        hop=control.hop,
        n_fft=control.n_fft,
        n_samples=sample_count,
        rd=map_array(control.rd),
    )


def assemble(wav, base, reference):
    env, f0, voiced, bap = analyze_true_harmonic_env(reference, bap_scale=1.0)
    c0 = LarynxControl(f0, voiced, env, bap, n_samples=len(reference))
    text_features, active = alignment_features(wav, base)
    real_features, _ = alignment_features(reference, c0)
    to_text, to_real = _dtw_align_path(text_features, real_features)
    aligned = frame_map(base, c0, to_text, to_real)
    donor = aligned.sample(c0.log_env)

    shape = exchange_envelope(base, donor, aligned.valid)
    assert_matched(base, shape, aligned.valid)
    matched_active = aligned.valid & active
    if not matched_active.any():
        raise ValueError("No matched active speech for the envelope substitution")
    # Restore relative frame levels with the median shift between recording and V8 removed.
    gain = np.median(log_level(base.log_env[matched_active]) - log_level(donor[matched_active]))
    level = exchange_envelope(base, donor + gain, aligned.valid, mode="full")
    source = transfer_source(shape, c0, aligned)
    pitch = transfer_pitch(source, c0, aligned)
    for altered in (source, pitch):
        if not np.array_equal(altered.log_env, shape.log_env) or not np.array_equal(
            altered.voiced, base.voiced
        ):
            raise ValueError("Changing source or pitch altered the envelope or voicing class")
        if altered.n_samples != base.n_samples:
            raise ValueError("Changing source or pitch altered the duration")
    if not np.array_equal(source.f0_hz, base.f0_hz):
        raise ValueError("Changing source altered the pitch")

    text_positions = path_positions(to_text, to_real, len(base.voiced))
    real_positions = path_positions(to_real, to_text, len(c0.voiced))
    warped = retime(c0, text_positions, len(wav))
    roundtrip = retime(warped, real_positions, len(reference))
    coverage = {
        "active": float(np.mean(aligned.valid[active])),
        "active_voiced": float(np.mean(aligned.valid[active & base.voiced])),
        "active_unvoiced": float(np.mean(aligned.valid[active & ~base.voiced])),
    }
    return {
        "c0": c0,
        "shape": shape,
        "shape_level": level,
        "shape_source": source,
        "shape_pitch": pitch,
        "c0_on_v8": warped,
        "roundtrip": roundtrip,
    }, coverage


def run(prior_dir, output):
    previous = json.loads((prior_dir / "text_vowel_controls.json").read_text("utf-8"))
    inputs = prior_dir / "inputs"
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for speaker in SPEAKERS:
        prompts = [(inputs / f"{speaker}_{suffix}.wav").read_bytes() for suffix in ENROLLMENT]
        profile = studio.extract_and_save_clone_profile(
            speaker, prompts, profile_id=f"paired_{speaker}", save_to_disk=False
        )
        for former in previous["rows"]:
            if former["speaker"] != speaker:
                continue
            uid = former["id"]
            target = Recording(uid, former["text"], inputs / f"{uid}.wav")
            params = {
                "clone_profile_id": profile.profile_id,
                "seed": zlib.crc32(target.text.encode("utf-8")) % 1000000,
                "imitation_strength": 0.90,
            }
            wav, base, kwargs = capture(studio, target, params)
            active = _active_slice(wav, None, None)
            begin = (active.ctypes.data - wav.ctypes.data) // wav.itemsize
            cut = slice(begin, begin + len(active))
            v8 = _rms_norm(active, target_dbfs=-20)
            if hashlib.sha256(engine.encode_wav_bytes(v8)).hexdigest() != former["v8_sha256"]:
                raise ValueError(f"V8 waveform changed for {uid}")

            ref = active_recording(target)
            c0_kwargs = {**kwargs, "subharm_strength": 0.0, "uv_level_boost_db": 0.0}
            source_kwargs = {**kwargs, "subharm_strength": 0.0}
            controls, coverage = assemble(wav, base, ref)
            tracks = {"v8": v8}
            scores = {"v8": former["metrics"]["v8"], "vowel_three": former["metrics"]["oracle"]}
            for name, ctrl in controls.items():
                if name in ("c0", "roundtrip", "c0_on_v8"):
                    settings = c0_kwargs
                elif name in ("shape_source", "shape_pitch"):
                    settings = source_kwargs
                else:
                    settings = kwargs
                on_recording_clock = name in ("c0", "roundtrip")
                rendered = synthesize_larynx_v2(ctrl, **settings)
                audio = _rms_norm(rendered if on_recording_clock else rendered[cut], target_dbfs=-20)
                expected = len(ref) if on_recording_clock else len(active)
                if len(audio) != expected or not check_wav_sanity(audio, SR, expected_sr=SR)["ok"]:
                    raise ValueError(f"Invalid audio {uid}/{name}")
                scores[name] = compute_spectral_distances(ref, audio, sr=SR)
                tracks[name] = audio
            row = {
                "id": uid,
                "text": target.text,
                "speaker": speaker,
                "alignment_coverage": coverage,
                "vowel_three_voiced_fraction": former["oracle_frames"] / former["active_voiced_frames"],
                "seconds": {"reference": len(ref) / SR, "v8": len(active) / SR},
                "scores": scores,
            }
            if uid == ANCHOR:
                row["focus"] = former["focus"]
                prior_vowel = _read_wav(prior_dir / f"{uid}_oracle.wav")
                if len(prior_vowel) != len(active):
                    raise ValueError("The previous three-point oracle is on a different clock")
                voice = active_recording(
                    Recording(f"{speaker}_{ENROLLMENT[0]}", "", inputs / f"{speaker}_{ENROLLMENT[0]}.wav")
                )
                write_listening_wavs(
                    output, uid, {"real": ref, "voice": voice, "vowel_three": prior_vowel, **tracks}
                )
            rows.append(row)
            print(uid, *(f"{key}={score['mel_lsd_db']:.3f}" for key, score in scores.items()), flush=True)
    (output / "resynthesis_gap.json").write_text(
        json.dumps({"anchor": ANCHOR, "rows": rows}, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior_dir", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
