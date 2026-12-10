"""Unit, tone-topology, orthogonality, and Stage B 8/8 tests for Stage P8 Track 8B prosody."""

from __future__ import annotations

import ast
from contextlib import ExitStack
import math
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.profile import extract_clone_profile_from_wavs
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.multilingual import renderer as _mr
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine
from tools.naturalness.zh_nat_p6_bank import _run_stage_b_controls
from tools.naturalness.zh_p8_prosody import (
    _P8BProsodyPatch,
    apply_zh_p8_prosody_to_control,
    extract_zh_p8_prosody,
    zh_p8_prosody_from_profile,
)

FORBIDDEN_ML_IMPORTS = {
    "torch",
    "torchaudio",
    "onnxruntime",
    "transformers",
    "safetensors",
    "tensorflow",
    "faster_whisper",
    "speechbrain",
    "ctranslate2",
}


def _make_synthetic_mandarin_ctrl() -> tuple[LarynxControl, list[PhoneEvent]]:
    """Build a synthetic 4-tone Mandarin `LarynxControl` + `PhoneEvent` sequence."""
    # Syllables: T1 (55 high), T2 (35 rising), pause, T3 (214 dipping), T4 (51 falling)
    base_f0 = 150.0
    events: list[PhoneEvent] = []
    f0_parts: list[np.ndarray] = []
    voi_parts: list[np.ndarray] = []
    cur = 0

    def _add_syl(ipa_on: str | None, ipa_v: str, tone: int, st_traj: np.ndarray, *, phrase_final: bool = False):
        nonlocal cur
        if ipa_on:
            n_on = 6
            events.append(
                PhoneEvent(
                    ipa=ipa_on, allophone=ipa_on, lang="zh", phone_key=f"zh:{ipa_on}",
                    prosody_tag=0, start_fr=cur, end_fr=cur + n_on, is_vowel=False, word_id=f"w{cur}",
                )
            )
            f0_parts.append(np.zeros(n_on, dtype=np.float64))
            voi_parts.append(np.zeros(n_on, dtype=bool))
            cur += n_on
        n_v = len(st_traj)
        events.append(
            PhoneEvent(
                ipa=ipa_v, allophone=ipa_v, lang="zh", phone_key=f"zh:{ipa_v}",
                prosody_tag=tone, start_fr=cur, end_fr=cur + n_v, is_vowel=True,
                is_phrase_final=phrase_final, word_id=f"w{cur}",
            )
        )
        f0_parts.append(base_f0 * (2.0 ** (st_traj / 12.0)))
        voi_parts.append(np.ones(n_v, dtype=bool))
        cur += n_v

    _add_syl("t", "a", 1, np.full(24, 2.2))
    _add_syl("m", "a", 2, np.linspace(-1.2, 2.5, 26))
    # Internal pause of 24 frames (120 ms) -> splits into 2 breath groups
    events.append(
        PhoneEvent(
            ipa="sil", allophone="sil", lang="zh", phone_key="sil",
            prosody_tag=0, start_fr=cur, end_fr=cur + 24, is_pause=True,
        )
    )
    f0_parts.append(np.zeros(24, dtype=np.float64))
    voi_parts.append(np.zeros(24, dtype=bool))
    cur += 24
    _add_syl("n", "i", 3, np.concatenate([np.linspace(-1.0, -3.5, 16), np.linspace(-3.5, -1.8, 12)]))
    _add_syl("ʂ", "i", 4, np.linspace(3.2, -2.8, 26), phrase_final=True)

    f0 = np.concatenate(f0_parts)
    voi = np.concatenate(voi_parts)
    n_fr = len(f0)
    log_env = np.full((n_fr, N_BINS), -2.5, dtype=np.float64)
    log_env[~voi] = -6.0
    bap = np.full((n_fr, N_BAP), 0.25, dtype=np.float64)
    ctrl = LarynxControl(f0_hz=f0, voiced=voi, log_env=log_env, bap=bap)
    return ctrl, events


def _make_target_prosody(*, wide: bool = True) -> dict[str, float | np.ndarray]:
    if wide:
        q10 = np.array([-5.8, -3.9, -2.5, -1.3, -0.35, 0.35, 1.4, 2.7, 4.3, 6.4], dtype=np.float64)
        return {
            "version": 1.0,
            "n_clips": 4.0,
            "total_voiced_s": 8.0,
            "f0_median_hz": 125.0,
            "f0_iqr_st": 5.2,
            "f0_std_st": 3.8,
            "f0_skewness": 0.35,
            "f0_kurtosis": 0.2,
            "f0_cdf_q10_st": q10,
            "df0_dt_p50_st_per_s": 9.5,
            "df0_dt_p90_st_per_s": 28.0,
            "phrase_declin_st_per_s": -2.2,
            "onset_lift_st": 1.1,
            "final_offset_st": -1.8,
            "onset_f0_slope_st_per_s": 3.0,
            "final_f0_slope_st_per_s": -5.5,
            "syllables_per_sec": 3.8,
            "pause_ratio": 0.14,
            "pause_ms_p50": 220.0,
            "pause_ms_p90": 420.0,
            "voiced_run_ms_p50": 240.0,
            "unvoiced_run_ms_p50": 70.0,
            "sonorant_obstruent_dur_ratio": 3.2,
            "phrase_final_lengthening_ratio": 1.45,
            "syllable_npvi": 55.0,
            "syllable_loudness_range_db": 8.0,
            "voiced_unvoiced_contrast_db": 11.0,
            "glottal_openness_rd_proxy": 1.05,
        }
    q10 = np.array([-2.1, -1.4, -0.9, -0.5, -0.2, 0.2, 0.5, 0.9, 1.4, 2.1], dtype=np.float64)
    return {
        "version": 1.0,
        "n_clips": 4.0,
        "total_voiced_s": 8.0,
        "f0_median_hz": 110.0,
        "f0_iqr_st": 1.8,
        "f0_std_st": 1.3,
        "f0_skewness": -0.1,
        "f0_kurtosis": -0.2,
        "f0_cdf_q10_st": q10,
        "df0_dt_p50_st_per_s": 4.5,
        "df0_dt_p90_st_per_s": 14.0,
        "phrase_declin_st_per_s": -0.6,
        "onset_lift_st": 0.2,
        "final_offset_st": -0.4,
        "onset_f0_slope_st_per_s": 0.0,
        "final_f0_slope_st_per_s": -1.5,
        "syllables_per_sec": 5.6,
        "pause_ratio": 0.06,
        "pause_ms_p50": 130.0,
        "pause_ms_p90": 240.0,
        "voiced_run_ms_p50": 180.0,
        "unvoiced_run_ms_p50": 80.0,
        "sonorant_obstruent_dur_ratio": 2.0,
        "phrase_final_lengthening_ratio": 1.08,
        "syllable_npvi": 35.0,
        "syllable_loudness_range_db": 5.5,
        "voiced_unvoiced_contrast_db": 9.0,
        "glottal_openness_rd_proxy": 0.95,
    }


def test_zh_p8_prosody_zero_ml_imports() -> None:
    src_path = REPO_ROOT / "tools" / "naturalness" / "zh_p8_prosody.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint(FORBIDDEN_ML_IMPORTS), f"Forbidden ML imports: {imported & FORBIDDEN_ML_IMPORTS}"


def test_extract_zh_p8_prosody_zero_pickle_roundtrip() -> None:
    sample_p = REPO_ROOT / "legacy" / "exp_v8_data" / "corpus" / "zh" / "SSB0073" / "SSB00730001.wav"
    if sample_p.is_file():
        wav, _ = sf.read(sample_p, dtype="float64")
        prof = extract_clone_profile_from_wavs([sample_p], name="p8_test", profile_id="p8_test_ssb0073")
        wavs = [wav]
    else:
        t = np.arange(SR * 2, dtype=np.float64) / float(SR)
        f0 = 140.0 + 25.0 * np.sin(2.0 * np.pi * 1.5 * t)
        phase = np.cumsum(2.0 * np.pi * f0 / float(SR))
        wav = 0.12 * (np.sin(phase) + 0.5 * np.sin(2.0 * phase) + 0.25 * np.sin(3.0 * phase))
        prof = None
        wavs = [wav]

    prosody = extract_zh_p8_prosody(wavs, prof)
    assert isinstance(prosody, dict) and len(prosody) >= 20
    for k, v in prosody.items():
        assert isinstance(v, (float, np.ndarray)), f"Unexpected value type for {k}: {type(v)}"
        if isinstance(v, np.ndarray):
            assert v.dtype != object and np.issubdtype(v.dtype, np.floating)
            assert np.all(np.isfinite(v))
        else:
            assert math.isfinite(v)

    q10 = prosody["f0_cdf_q10_st"]
    assert isinstance(q10, np.ndarray) and q10.shape == (10,)
    assert np.all(np.diff(q10) > 0.0), f"f0_cdf_q10_st not strictly increasing: {q10}"
    assert abs(0.5 * (float(q10[4]) + float(q10[5]))) < 1e-6

    with tempfile.TemporaryDirectory() as tmpdir:
        npz_p = Path(tmpdir) / "test_p7.npz"
        np.savez_compressed(npz_p, **prosody)
        with np.load(npz_p, allow_pickle=False) as d:
            assert set(d.files) == set(prosody.keys())
            for k in d.files:
                assert str(d[k].dtype) != "object"
                np.testing.assert_allclose(d[k], prosody[k], rtol=1e-6, atol=1e-6)

    # Empty wavs falls back cleanly via VoiceCloneProfile
    fb = extract_zh_p8_prosody([], prof)
    assert isinstance(fb["f0_cdf_q10_st"], np.ndarray) and fb["f0_cdf_q10_st"].shape == (10,)
    assert np.all(np.diff(fb["f0_cdf_q10_st"]) > 0.0)


def test_mandarin_tone_topology_never_inverts_and_range_follows_target() -> None:
    ctrl, events = _make_synthetic_mandarin_ctrl()
    wide_p = _make_target_prosody(wide=True)
    narrow_p = _make_target_prosody(wide=False)

    out_wide, meta_w = apply_zh_p8_prosody_to_control(ctrl, events, wide_p, strength=0.85, clone_f0=True, clone_rate=False)
    out_narrow, meta_n = apply_zh_p8_prosody_to_control(ctrl, events, narrow_p, strength=0.85, clone_f0=True, clone_rate=False)

    assert meta_w["applied"] and meta_w["f0_applied"] and not meta_w["rhythm_applied"]
    assert meta_n["applied"] and meta_n["f0_applied"] and not meta_n["rhythm_applied"]
    assert len(out_wide.f0_hz) == len(ctrl.f0_hz)
    assert np.array_equal(out_wide.voiced, ctrl.voiced)
    assert np.all(out_wide.f0_hz[~ctrl.voiced] == 0.0)
    assert np.all(np.isfinite(out_wide.f0_hz))

    # Wide target produces wider F0 IQR than narrow target
    iqr_w = float(np.percentile(12.0 * np.log2(out_wide.f0_hz[ctrl.voiced]), 75) - np.percentile(12.0 * np.log2(out_wide.f0_hz[ctrl.voiced]), 25))
    iqr_n = float(np.percentile(12.0 * np.log2(out_narrow.f0_hz[ctrl.voiced]), 75) - np.percentile(12.0 * np.log2(out_narrow.f0_hz[ctrl.voiced]), 25))
    assert iqr_w > iqr_n + 0.8

    # Check Tone 2 rising and Tone 4 falling and Tone 1 > Tone 3 preserved in BOTH
    for out in (out_wide, out_narrow):
        t1 = [e for e in events if e.is_vowel and e.prosody_tag == 1][0]
        t2 = [e for e in events if e.is_vowel and e.prosody_tag == 2][0]
        t3 = [e for e in events if e.is_vowel and e.prosody_tag == 3][0]
        t4 = [e for e in events if e.is_vowel and e.prosody_tag == 4][0]

        f2 = out.f0_hz[t2.start_fr : t2.end_fr]
        f4 = out.f0_hz[t4.start_fr : t4.end_fr]
        assert float(np.median(f2[-6:])) > float(np.median(f2[:6])) + 1.0  # Tone 2 strictly rising
        assert float(np.median(f4[:6])) > float(np.median(f4[-6:])) + 1.5  # Tone 4 strictly falling
        assert float(np.median(out.f0_hz[t1.start_fr : t1.end_fr])) > float(np.median(out.f0_hz[t3.start_fr : t3.end_fr]))


def test_control_orthogonality_at_control_level() -> None:
    ctrl, events = _make_synthetic_mandarin_ctrl()
    tgt = _make_target_prosody(wide=True)

    # 1. strength=0 -> exact identity
    out0, m0 = apply_zh_p8_prosody_to_control(ctrl, events, tgt, strength=0.0, clone_f0=True, clone_rate=True)
    assert not m0["applied"]
    np.testing.assert_array_equal(out0.f0_hz, ctrl.f0_hz)
    np.testing.assert_array_equal(out0.voiced, ctrl.voiced)

    # 2. clone_f0=False, clone_rate=False -> exact identity
    out_off, m_off = apply_zh_p8_prosody_to_control(ctrl, events, tgt, strength=0.90, clone_f0=False, clone_rate=False)
    assert not m_off["applied"]
    np.testing.assert_array_equal(out_off.f0_hz, ctrl.f0_hz)

    # 3. clone_f0=True, clone_rate=False -> exact frame count & spectral tensors untouched
    out_f0, _ = apply_zh_p8_prosody_to_control(ctrl, events, tgt, strength=0.75, clone_f0=True, clone_rate=False)
    assert len(out_f0.f0_hz) == len(ctrl.f0_hz)
    np.testing.assert_array_equal(out_f0.log_env, ctrl.log_env)
    np.testing.assert_array_equal(out_f0.bap, ctrl.bap)
    np.testing.assert_array_equal(out_f0.rd, ctrl.rd)

    # 4. pitch_shift_st shift invariance: +3 st in -> exact +3 st out
    ctrl_up = ctrl.copy()
    ctrl_up.f0_hz[ctrl_up.voiced] *= 2.0 ** (3.0 / 12.0)
    out_up, _ = apply_zh_p8_prosody_to_control(ctrl_up, events, tgt, strength=0.75, clone_f0=True, clone_rate=False)
    shift_st = 12.0 * np.log2(out_up.f0_hz[ctrl.voiced] / out_f0.f0_hz[ctrl.voiced])
    np.testing.assert_allclose(shift_st, 3.0, atol=0.02)

    # 5. clone_f0=False, clone_rate=True -> median F0 preserved, duration differentiates slow vs fast
    slow_p = _make_target_prosody(wide=True)   # 3.8 syl/s
    fast_p = _make_target_prosody(wide=False)  # 5.6 syl/s
    out_sl, m_sl = apply_zh_p8_prosody_to_control(ctrl, events, slow_p, strength=0.80, clone_f0=False, clone_rate=True)
    out_fs, m_fs = apply_zh_p8_prosody_to_control(ctrl, events, fast_p, strength=0.80, clone_f0=False, clone_rate=True)
    assert not m_sl["f0_applied"] and m_sl["rhythm_applied"]
    assert not m_fs["f0_applied"] and m_fs["rhythm_applied"]
    assert len(out_sl.f0_hz) > len(out_fs.f0_hz)
    med_orig = float(np.median(ctrl.f0_hz[ctrl.voiced]))
    assert abs(12.0 * math.log2(float(np.median(out_sl.f0_hz[out_sl.voiced])) / med_orig)) < 0.05
    assert abs(12.0 * math.log2(float(np.median(out_fs.f0_hz[out_fs.voiced])) / med_orig)) < 0.05


def test_p8b_prosody_patch_stage_b_8_of_8_and_8a_composition() -> None:
    ssb_dir = REPO_ROOT / "legacy" / "exp_v8_data" / "corpus" / "zh" / "SSB0073"
    sample_paths = sorted(ssb_dir.glob("*.wav"))[:6] if ssb_dir.is_dir() else []
    if not sample_paths:
        pytest.skip(f"Missing sample WAVs under: {ssb_dir}")

    wavs = [sf.read(p, dtype="float64")[0] for p in sample_paths]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        eng = LarynxStudioEngine(default_save_dir=tmp_path / "out", clone_dir=tmp_path / "clones")
        eng.ensure_ready()
        prof = eng.extract_and_save_clone_profile(
            "P8B_StageB",
            [p.read_bytes() for p in sample_paths],
            save_to_disk=False,
            profile_id="p8b_stageb_ssb0073",
        )
        tgt_prosody = extract_zh_p8_prosody(wavs, prof)

        # 1) Track 8B alone: 8/8 Stage B controls
        res_8b = _run_stage_b_controls(
            eng,
            prof,
            base_policy="male_s16",
            patches=[_P8BProsodyPatch(tgt_prosody, strength=0.75)],
        )
        assert res_8b["all_ok"], f"Stage B failed with _P8BProsodyPatch alone: {res_8b}"

        # 2) Track 8A + 8B composed (both ExitStack orders)
        from tools.naturalness.zh_p8_spectral import _P8ASpectralPatch

        for order_name, patches in (
            ("8A_then_8B", [_P8ASpectralPatch(), _P8BProsodyPatch(tgt_prosody, strength=0.75)]),
            ("8B_then_8A", [_P8BProsodyPatch(tgt_prosody, strength=0.75), _P8ASpectralPatch()]),
        ):
            res_comp = _run_stage_b_controls(eng, prof, base_policy="male_s16", patches=patches)
            assert res_comp["all_ok"], f"Stage B failed for {order_name}: {res_comp}"

        # 3) Verify _P8BProsodyPatch changes F0 contour at strength>0 while staying identity at strength=0 & preset=off
        txt = "今天天气真不错，我们一起去散步吧。"
        base_kw = {
            "engine_mode": "multilingual_s13",
            "quality_tier": "realtime",
            "base_voice_policy": "male_s16",
            "clone_profile_id": prof.profile_id,
            "imitation_strength": 0.90,
            "clone_f0": True,
            "clone_rate": False,
            "zh_p7_preset": "clean_traj",
            "seed": 2026,
        }
        rec_p7 = eng.synthesize_segment(txt, base_kw)

        wide_p = _make_target_prosody(wide=True)
        with _P8BProsodyPatch(wide_p, strength=0.80):
            rec_8b = eng.synthesize_segment(txt, base_kw)
            rec_8b_zero = eng.synthesize_segment(txt, {**base_kw, "imitation_strength": 0.0})
            rec_8b_off = eng.synthesize_segment(txt, {**base_kw, "zh_p7_preset": "off"})

        rec_p7_zero = eng.synthesize_segment(txt, {**base_kw, "imitation_strength": 0.0})
        rec_p7_off = eng.synthesize_segment(txt, {**base_kw, "zh_p7_preset": "off"})

        assert check_wav_sanity(rec_8b.samples, SR, expected_sr=SR)["ok"]
        assert rec_8b.wav_bytes != rec_p7.wav_bytes
        assert rec_8b_zero.wav_bytes == rec_p7_zero.wav_bytes
        assert rec_8b_off.wav_bytes == rec_p7_off.wav_bytes
