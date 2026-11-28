"""Isolate vowel coverage, spectral resolution and consonant controls on the V8 clock."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np

from exp_20_pybot_larynx import N_CEP, SR
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import (
    active_recording,
    assert_matched,
    time_point_basis,
    write_listening_wavs,
)
from exp_20_pybot_larynx.clone.probe_english_envelope import (
    alignment_features,
    exchange_envelope,
    frame_map,
    log_level,
)
from exp_20_pybot_larynx.clone.probe_english_resynthesis_gap import ANCHOR, ENROLLMENT, SPEAKERS
from exp_20_pybot_larynx.clone.probe_english_vowel_rules import capture_with_context
from exp_20_pybot_larynx.clone.probe_text_vowel_controls import decode, fit_measured_points, phone_units
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.clone.verify_studio_pairs import Recording
from exp_20_pybot_larynx.crossling.en_articulation import VOWEL_IPAS
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from exp_v5_eval.metrics import check_wav_sanity, compute_spectral_distances
from pybot_webui import engine


def aligned_envelope(ref, wav, base):
    env, f0, voiced, bap = analyze_true_harmonic_env(ref, bap_scale=1.0)
    real = LarynxControl(f0, voiced, env, bap, n_samples=len(ref))
    text_features, active = alignment_features(wav, base)
    real_features, ref_active = alignment_features(ref, real)
    to_text, to_real = _dtw_align_path(text_features, real_features)
    mapping = frame_map(base, real, to_text, to_real)
    both_active = mapping.valid & ref_active[mapping.lo] & ref_active[mapping.hi]
    return mapping.sample(real.log_env), mapping.valid, active, both_active


def voicing_runs(span, voiced):
    changes = np.flatnonzero(np.diff(voiced[span.start : span.end])) + span.start + 1
    boundaries = np.r_[span.start, changes, span.end]
    return [slice(int(start), int(end)) for start, end in zip(boundaries[:-1], boundaries[1:]) if end > start]


def fitted_phone_envelopes(donor, matched, base, spans, *, n_cep=N_CEP):
    """Approximate the reference with up to three points per continuous portion of a phone."""
    shape = log_env_to_cep(donor, n_cep=n_cep)
    shape[:, 0] = 0.0
    envelope = base.log_env.copy()
    mask = np.zeros_like(matched)
    for span in spans:
        for run in voicing_runs(span, base.voiced):
            valid = matched[run]
            samples = int(valid.sum())
            if not samples:
                continue
            count = min(3, max(1, samples // 3))
            basis = time_point_basis(len(valid), count)[valid]
            points, _, rank, _ = np.linalg.lstsq(basis, shape[run][valid], rcond=None)
            if rank < count:
                decoded = np.broadcast_to(np.mean(shape[run][valid], axis=0), (samples, n_cep))
            else:
                decoded = basis @ points
            envelope[run][valid] = cep_to_log_env(decoded, n_bins=donor.shape[1])
            mask[run] = valid
    return envelope, mask


def build_conditions(base, spans, donor, valid, active, both_active, rules):
    vowel_spans = [span for span in spans if span.phone in VOWEL_IPAS]
    units = phone_units(base, vowel_spans)
    cep = log_env_to_cep(donor, n_cep=N_CEP)
    cep[:, 0] = 0.0
    points = fit_measured_points(cep, both_active & base.voiced, units)
    prior, prior_mask = decode(
        base,
        units,
        [point if unit.span.phone in rules else None for unit, point in zip(units, points, strict=True)],
    )
    common = valid & prior_mask
    vowel = np.zeros_like(valid)
    for span in vowel_spans:
        vowel[span.start : span.end] = True
    vowel &= base.voiced & valid
    other_voiced = valid & base.voiced & ~vowel
    unvoiced = valid & ~base.voiced
    np.testing.assert_array_equal(vowel | other_voiced | unvoiced, valid)
    compressed, phone_mask = fitted_phone_envelopes(donor, valid, base, spans)
    conditions = {"vowel_three": prior}
    for name, envelope, mask in (
        ("matched_three", prior.log_env, common),
        ("matched_frames", donor, common),
        ("all_vowels", donor, vowel),
        ("other_only", donor, other_voiced | unvoiced),
        ("all_voiced", donor, vowel | other_voiced),
        ("all_shape", donor, valid),
        ("phone_frames", donor, phone_mask),
        ("phone_three", compressed, phone_mask),
    ):
        control = exchange_envelope(base, envelope, mask)
        assert_matched(base, control, mask)
        conditions[name] = control
    ref_gain = np.median(log_level(base.log_env[valid & active]) - log_level(donor[valid & active]))
    conditions["all_energy"] = exchange_envelope(base, donor + ref_gain, valid, mode="full")
    coverage = {
        "prior": int(prior_mask.sum()),
        "matched_prior": int(common.sum()),
        "vowel": int((vowel & active).sum()),
        "other_voiced": int((other_voiced & active).sum()),
        "unvoiced": int((unvoiced & active).sum()),
        "mapped": int((valid & active).sum()),
        "active": int(active.sum()),
        "phone": int((phone_mask & active).sum()),
    }
    return conditions, coverage


def run(previous_dir, gap_dir, output):
    previous = json.loads((previous_dir / "text_vowel_controls.json").read_text("utf-8"))
    gap = {
        row["id"]: row["scores"]
        for row in json.loads((gap_dir / "resynthesis_gap.json").read_text("utf-8"))["rows"]
    }
    inputs = previous_dir / "inputs"
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for speaker in SPEAKERS:
        prompts = [(inputs / f"{speaker}_{suffix}.wav").read_bytes() for suffix in ENROLLMENT]
        profile = studio.extract_and_save_clone_profile(
            speaker, prompts, profile_id=f"paired_{speaker}", save_to_disk=False
        )
        rules = set(previous["folds"][speaker]["phone_rules"])
        for row in previous["rows"]:
            if row["speaker"] != speaker:
                continue
            uid = row["id"]
            record = Recording(uid, row["text"], inputs / f"{uid}.wav")
            params = {
                "clone_profile_id": profile.profile_id,
                "seed": zlib.crc32(record.text.encode("utf-8")) % 1000000,
                "imitation_strength": 0.90,
            }
            wav, base, kwargs, spans = capture_with_context(studio, record, params, vowels_only=False)
            active = _active_slice(wav, None, None)
            begin = (active.ctypes.data - wav.ctypes.data) // wav.itemsize
            cut = slice(begin, begin + len(active))
            baseline = _rms_norm(active, target_dbfs=-20)
            if hashlib.sha256(engine.encode_wav_bytes(baseline)).hexdigest() != row["v8_sha256"]:
                raise ValueError(f"The V8 control changed for {uid}")
            ref = active_recording(record)
            donor, valid, activity, both_active = aligned_envelope(ref, wav, base)
            controls, coverage = build_conditions(base, spans, donor, valid, activity, both_active, rules)
            if coverage["prior"] != row["oracle_frames"]:
                raise ValueError(f"The original vowel intervention changed for {uid}")
            tracks = {"v8": baseline}
            scores = {"v8": row["metrics"]["v8"]}
            for name, ctrl in controls.items():
                audio = _rms_norm(synthesize_larynx_v2(ctrl, **kwargs)[cut], target_dbfs=-20)
                if len(audio) != len(active) or not check_wav_sanity(audio, SR, expected_sr=SR)["ok"]:
                    raise ValueError(f"Invalid waveform {uid}/{name}")
                tracks[name] = audio
                scores[name] = compute_spectral_distances(ref, audio, sr=SR)
            for now, prior in (
                ("vowel_three", "vowel_three"),
                ("all_shape", "shape"),
                ("all_energy", "shape_level"),
            ):
                if not np.isclose(scores[now]["mel_lsd_db"], gap[uid][prior]["mel_lsd_db"], atol=1e-7, rtol=0):
                    raise ValueError(f"The known {prior} branch changed for {uid}")
            result = {
                "id": uid,
                "text": row["text"],
                "speaker": speaker,
                "coverage": coverage,
                "scores": scores,
            }
            if uid == ANCHOR:
                result["focus"] = row["focus"]
                voice = Recording(speaker, "", inputs / f"{speaker}_{ENROLLMENT[0]}.wav")
                write_listening_wavs(output, uid, {"voice": active_recording(voice), **tracks})
            rows.append(result)
            print(
                uid,
                *(
                    f"{k}={scores[k]['mel_lsd_db']:.3f}"
                    for k in (
                        "matched_three",
                        "matched_frames",
                        "all_vowels",
                        "all_voiced",
                        "all_shape",
                        "phone_three",
                    )
                ),
                flush=True,
            )
    (output / "phone_coverage.json").write_text(
        json.dumps({"rows": rows}, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous_dir", type=Path)
    parser.add_argument("gap_dir", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
