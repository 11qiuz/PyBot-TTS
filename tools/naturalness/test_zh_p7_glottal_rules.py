"""Unit tests for Stage P7 Track 3C dynamic glottal & micro-prosody rules."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent
from tools.naturalness.zh_p7_glottal_rules import (
    _P73CGlottalPatch,
    apply_glottal_dynamics_to_ctrl,
    extract_glottal_dynamics,
    glottal_dynamics_from_profile,
    smooth_glottal_boundaries,
    soft_limit_crest,
    stabilize_syllable_loudness,
)


def _make_ctrl(n_fr: int = 80, f0_val: float = 135.0, *, all_unvoiced: bool = False) -> LarynxControl:
    rng = np.random.default_rng(42)
    voiced = np.zeros(n_fr, dtype=bool)
    f0 = np.zeros(n_fr, dtype=np.float64)
    if not all_unvoiced and n_fr >= 12:
        voiced[4 : n_fr - 4] = True
        t = np.linspace(0.0, 1.0, int(np.count_nonzero(voiced)))
        f0[voiced] = f0_val * (1.0 + 0.08 * np.sin(math.tau * t) - 0.12 * t)
    log_env = rng.normal(-2.5, 0.4, size=(n_fr, N_BINS))
    bap = np.full((n_fr, N_BAP), 0.18, dtype=np.float64)
    bap[:, 0] = 0.06
    rd = np.ones(n_fr, dtype=np.float64) * 1.05
    return LarynxControl(f0_hz=f0, voiced=voiced, log_env=log_env, bap=bap, rd=rd, sr=SR, hop=HOP, n_fft=N_FFT)


def _make_events(n_fr: int = 80) -> list[PhoneEvent]:
    mid = n_fr // 2
    return [
        PhoneEvent("m", "m", "zh", "zh:m", 0, 4, 16),
        PhoneEvent("a", "a", "zh", "zh:a", 1, 16, mid - 2, is_vowel=True, is_phrase_final=True, pause_after_ms=90.0),
        PhoneEvent("sp", "sp", "zh", "zh:sp", 0, mid - 2, mid + 10, is_pause=True),
        PhoneEvent("s", "s", "zh", "zh:s", 0, mid + 10, mid + 20),
        PhoneEvent("i", "i", "zh", "zh:i", 4, mid + 20, n_fr - 4, is_vowel=True, is_phrase_final=True),
    ]


def _make_prof(f0: float = 120.0, h1_h2: float = -2.5, hnr: float = 8.5, creak: float = 0.10) -> Any:
    return SimpleNamespace(
        profile_id="test_spk",
        name="test_spk",
        n_clips=2,
        f0_median_hz=f0,
        f0_p10_hz=f0 * 0.80,
        f0_p90_hz=f0 * 1.25,
        f0_iqr_st=4.5,
        ope_h1_h2_db=h1_h2,
        hnr_median_db=hnr,
        bap6_voiced_median=[0.20, 0.55, 0.70, 0.85, 0.92, 0.95],
        creak_subharm_score=creak,
        phrase_declin_st_per_s=-2.8,
        glottal_phase_frames=48,
    )


def _synth_harmonic_wave(dur_s: float, f0_hz: float, *, h2_gain: float, tail_subharm: float, tail_noise: float) -> np.ndarray:
    n = int(round(dur_s * SR))
    t = np.arange(n, dtype=np.float64) / float(SR)
    # 1.4 s active voiced phrase with 80 ms fade
    u = t / max(dur_s, 1e-3)
    f0_t = f0_hz * (1.0 - 0.14 * u)
    phase = math.tau * np.cumsum(f0_t) / float(SR)
    sig = np.sin(phase) + h2_gain * np.sin(2.0 * phase) + 0.35 * np.sin(3.0 * phase)
    tail_gate = np.clip((u - 0.65) / 0.25, 0.0, 1.0)
    if tail_subharm > 0.0:
        sig += tail_subharm * tail_gate * np.sin(0.5 * phase)
    if tail_noise > 0.0:
        rng = np.random.default_rng(7)
        sig += tail_noise * tail_gate * rng.standard_normal(n)
    env = np.minimum(1.0, t / 0.04) * np.minimum(1.0, (dur_s - t) / 0.04)
    return 0.25 * sig * env


def test_strength_zero_identity() -> None:
    ctrl = _make_ctrl(80, 130.0)
    events = _make_events(80)
    glottal = {
        "rd_init": 0.75,
        "rd_med": 0.80,
        "rd_final": 1.60,
        "subharm_strength": 0.20,
        "ap_glottal_mod": 0.78,
        "coh_mix": 0.72,
        "bap6_init_delta": [0.05] * 6,
        "bap6_final_delta": [0.15] * 6,
        "bap6_med": [0.20] * 6,
        "phrase_declin_st_per_s": -3.5,
    }
    out, kw = apply_glottal_dynamics_to_ctrl(ctrl, events, glottal, strength=0.0, clone_f0=True, apply_f0_declin=True)
    assert out is not ctrl
    assert np.array_equal(out.f0_hz, ctrl.f0_hz)
    assert np.array_equal(out.voiced, ctrl.voiced)
    assert np.array_equal(out.rd, ctrl.rd)
    assert np.array_equal(out.bap, ctrl.bap)
    assert np.array_equal(out.log_env, ctrl.log_env)
    assert np.array_equal(out.glottal_tilt_db_per_oct, ctrl.glottal_tilt_db_per_oct)
    assert kw == {"subharm_strength": 0.0, "ap_glottal_mod": 0.55, "coh_mix": 0.55}


def test_bounded_outputs_under_extreme_targets() -> None:
    ctrl = _make_ctrl(90, 105.0)
    events = _make_events(90)
    extreme = {
        "rd_init": -10.0,
        "rd_med": 0.1,
        "rd_final": 99.0,
        "subharm_strength": 5.0,
        "ap_glottal_mod": 12.0,
        "coh_mix": -3.0,
        "bap6_init_delta": [-5.0] * 6,
        "bap6_final_delta": [5.0] * 6,
        "bap6_med": [0.99] * 6,
        "phrase_declin_st_per_s": -40.0,
    }
    out, kw = apply_glottal_dynamics_to_ctrl(ctrl, events, extreme, strength=1.0, clone_f0=True)
    assert np.all(np.isfinite(out.rd))
    assert float(np.min(out.rd)) >= 0.50 and float(np.max(out.rd)) <= 2.20
    assert np.all(np.isfinite(out.bap))
    assert float(np.min(out.bap)) >= 0.004 and float(np.max(out.bap)) <= 0.985
    assert 0.0 <= kw["subharm_strength"] <= 0.25
    assert 0.0 <= kw["ap_glottal_mod"] <= 0.95
    assert 0.0 <= kw["coh_mix"] <= 1.0


def test_clone_f0_false_invariance() -> None:
    ctrl = _make_ctrl(80, 145.0)
    events = _make_events(80)
    glottal = glottal_dynamics_from_profile(_make_prof(f0=105.0, h1_h2=-3.0, hnr=8.0, creak=0.12))
    out, _ = apply_glottal_dynamics_to_ctrl(
        ctrl,
        events,
        glottal,
        strength=0.95,
        clone_f0=False,
        apply_f0_declin=True,
    )
    assert np.array_equal(out.f0_hz, ctrl.f0_hz)
    # rd and bap still adapt dynamically even when F0 is locked
    vm = ctrl.voiced & (ctrl.f0_hz > 40.0)
    assert not np.allclose(out.rd[vm], ctrl.rd[vm])


def test_events_empty_and_degenerate_controls_safety() -> None:
    glottal = glottal_dynamics_from_profile(_make_prof())
    # Empty events tuple with normal control
    ctrl = _make_ctrl(70, 115.0)
    out, kw = apply_glottal_dynamics_to_ctrl(ctrl, (), glottal, strength=0.90, clone_f0=True)
    assert out.rd.shape == (70,) and np.all(np.isfinite(out.rd))
    assert out.bap.shape == (70, N_BAP) and np.all(np.isfinite(out.bap))
    assert 0.0 <= kw["subharm_strength"] <= 0.25

    # Zero-frame control
    empty_ctrl = _make_ctrl(0)
    out_e, kw_e = apply_glottal_dynamics_to_ctrl(empty_ctrl, (), glottal, strength=0.90)
    assert len(out_e.f0_hz) == 0 and kw_e["subharm_strength"] == 0.0

    # All-unvoiced control
    uv_ctrl = _make_ctrl(40, all_unvoiced=True)
    out_u, kw_u = apply_glottal_dynamics_to_ctrl(uv_ctrl, (), glottal, strength=0.90)
    assert np.array_equal(out_u.bap, uv_ctrl.bap) and kw_u["subharm_strength"] == 0.0

    # Empty wavs fallback in extract_glottal_dynamics
    fb = extract_glottal_dynamics([], _make_prof())
    assert 0.55 <= fb["rd_med"] <= 1.95
    assert 0.0 <= fb["subharm_strength"] <= 0.25


def test_extract_glottal_dynamics_separates_pressed_creaky_vs_airy() -> None:
    pressed_w = _synth_harmonic_wave(1.5, 105.0, h2_gain=1.45, tail_subharm=0.38, tail_noise=0.02)
    airy_w = _synth_harmonic_wave(1.5, 255.0, h2_gain=0.38, tail_subharm=0.0, tail_noise=0.14)

    g_pressed = extract_glottal_dynamics([pressed_w], _make_prof(f0=105.0, h1_h2=-3.2, hnr=8.0, creak=0.10))
    g_airy = extract_glottal_dynamics([airy_w], _make_prof(f0=255.0, h1_h2=6.0, hnr=14.0, creak=0.0))

    assert g_pressed["rd_med"] < g_airy["rd_med"]
    assert g_pressed["subharm_strength"] > g_airy["subharm_strength"]
    assert 0.0 <= g_pressed["subharm_strength"] <= 0.25
    assert 0.0 <= g_airy["subharm_strength"] <= 0.25
    assert len(g_pressed["bap6_med"]) == N_BAP
    assert len(g_pressed["bap6_final_delta"]) == N_BAP


def test_patch_context_manager_hooks_and_restores_cleanly() -> None:
    from exp_20_pybot_larynx.clone import xling_profile as _xp
    from exp_20_pybot_larynx.multilingual import renderer as _mr

    orig_xling = _xp.apply_xling_clone_to_control
    orig_v2 = _mr.synthesize_larynx_v2
    seen_kw: list[dict[str, Any]] = []

    def _fake_xling(ctrl, events, tgt_prof, *a, **kw):
        return ctrl.copy(), None, {"recommended_subharm_strength": 0.0}

    def _fake_v2(ctrl, *a, **kw):
        seen_kw.append(dict(kw))
        return np.zeros(len(ctrl.f0_hz) * HOP, dtype=np.float64)

    glottal = glottal_dynamics_from_profile(_make_prof(f0=105.0, h1_h2=-3.0, hnr=7.8, creak=0.11))
    ctrl = _make_ctrl(60, 105.0)
    events = _make_events(60)
    prof = _make_prof()

    with patch.object(_xp, "apply_xling_clone_to_control", _fake_xling), patch.object(_mr, "synthesize_larynx_v2", _fake_v2):
        with _P73CGlottalPatch(glottal):
            out_ctrl, _, meta = _xp.apply_xling_clone_to_control(ctrl, events, prof, strength=0.90, clone_f0=False)
            assert np.array_equal(out_ctrl.f0_hz, ctrl.f0_hz)
            assert "p73c_glottal" in meta
            _mr.synthesize_larynx_v2(out_ctrl, seed=1)
        assert _xp.apply_xling_clone_to_control is _fake_xling
        assert _mr.synthesize_larynx_v2 is _fake_v2

    assert _xp.apply_xling_clone_to_control is orig_xling
    assert _mr.synthesize_larynx_v2 is orig_v2
    assert len(seen_kw) == 1
    assert 0.0 < seen_kw[0]["subharm_strength"] <= 0.25
    assert "ap_glottal_mod" in seen_kw[0] and "coh_mix" in seen_kw[0]


def test_phrase_position_localization_preserves_medial_cores() -> None:
    ctrl = _make_ctrl(100, 110.0)
    # Single phrase across frames 4..96 with uniform initial rd=1.15
    ctrl.rd[:] = 1.15
    events = [
        PhoneEvent("m", "m", "zh", "zh:m", 0, 4, 24),
        PhoneEvent("a", "a", "zh", "zh:a", 1, 24, 70, is_vowel=True),
        PhoneEvent("n", "n", "zh", "zh:n", 4, 70, 96, is_vowel=True, is_phrase_final=True),
    ]
    glottal = {
        "rd_init": 0.80,
        "rd_med": 0.80,
        "rd_final": 0.80,
        "subharm_strength": 0.14,
        "ap_glottal_mod": 0.48,
        "coh_mix": 0.50,
        "bap6_init_delta": [0.08, 0.0, 0.0, 0.0, 0.0, 0.0],
        "bap6_final_delta": [0.14, 0.05, 0.03, 0.0, 0.0, 0.0],
        "bap6_med": [0.30, 0.85, 0.90, 0.98, 0.98, 0.98],
        "phrase_declin_st_per_s": -3.5,
    }
    out, kw = apply_glottal_dynamics_to_ctrl(ctrl, events, glottal, strength=0.90, clone_f0=True)
    # Medial core (frames 35..60) shifts gently from 1.15, while phrase-final tail (frames 88..95) lifts for creak
    med_shift = abs(float(np.median(out.rd[35:60])) - 1.15)
    fin_rd = float(np.mean(out.rd[88:96]))
    assert med_shift < 0.12
    assert fin_rd > float(np.median(out.rd[35:60])) + 0.12
    assert 0.0 < kw["subharm_strength"] <= 0.25
    assert kw["coh_mix"] <= 0.55


def test_smooth_glottal_boundaries_cliffs_glitches_and_pauses() -> None:
    ctrl = _make_ctrl(100, 110.0)
    # 1. Inject an abrupt -30 dB cliff at frame 40 -> 41 and 1-frame voiced dropout at frame 25
    ctrl.log_env[4:41] = -2.0
    ctrl.log_env[41:96] = -6.0  # ~34.7 dB drop
    ctrl.voiced[41:55] = False
    ctrl.f0_hz[41:55] = 0.0
    # 1-frame voiced dropout at frame 25 inside continuous run
    ctrl.voiced[25] = False
    ctrl.f0_hz[25] = 0.0
    ctrl.log_env[25] = -12.0

    sm = smooth_glottal_boundaries(ctrl, max_drop_db_per_hop=10.5, release_frames=4, onset_frames=2)
    # 1-frame dropout bridged
    assert bool(sm.voiced[25]) is True
    assert sm.f0_hz[25] > 80.0
    # Energy drop at frame 40 -> 41 smoothed below 14 dB/hop (no -30 dB cliff)
    pwr = np.mean(np.exp(2.0 * sm.log_env), axis=1)
    e_db = 10.0 * np.log10(np.maximum(pwr, 1e-16))
    assert (e_db[40] - e_db[41]) < 14.0
    # Long internal pause frames remain unvoiced (Stage B pause_ok invariance)
    assert not np.any(sm.voiced[46:55])


def test_dark_male_rd_floor_and_subharm_cap() -> None:
    ctrl = _make_ctrl(80, 105.0)
    glottal = glottal_dynamics_from_profile(_make_prof(f0=104.0, h1_h2=-3.5, hnr=7.5, creak=0.16))
    out, kw = apply_glottal_dynamics_to_ctrl(ctrl, (), glottal, strength=0.95, clone_f0=True)
    vm = out.voiced & (out.f0_hz > 40.0)
    assert float(np.min(out.rd[vm])) >= 0.96
    assert 0.0 <= kw["subharm_strength"] <= 0.08


def test_stabilize_syllable_loudness_compresses_jumps_and_preserves_deadzone_and_pauses() -> None:
    db_per_np = 20.0 / math.log(10.0)
    # Part A: +/-10 dB adjacent syllable jump (-5 dB -> +5 dB -> -5 dB -> 0 dB) with pause
    n_fr = 120
    ctrl = LarynxControl(
        f0_hz=np.zeros(n_fr, dtype=np.float64),
        voiced=np.zeros(n_fr, dtype=bool),
        log_env=np.full((n_fr, N_BINS), -12.0, dtype=np.float64),
        bap=np.full((n_fr, N_BAP), 0.10, dtype=np.float64),
        sr=SR,
        hop=HOP,
        n_fft=N_FFT,
    )
    spans_db = [(10, 22, -5.0), (26, 38, +5.0), (42, 54, -5.0), (96, 108, 0.0)]
    for s, e, db_off in spans_db:
        ctrl.voiced[s:e] = True
        ctrl.f0_hz[s:e] = 120.0
        ctrl.log_env[s:e] = -3.0 + db_off / db_per_np

    pause_orig = ctrl.log_env[60:90].copy()
    st = stabilize_syllable_loudness(ctrl, deadzone_db=2.0, comp_ratio=0.35, max_dev_db=4.5, max_adj_jump_db=4.5)
    assert np.array_equal(st.log_env[60:90], pause_orig)

    from tools.naturalness.zh_p7_glottal_rules import _AW2
    l_aw = 10.0 * np.log10(np.sum(np.exp(2.0 * st.log_env) * _AW2[None, :], axis=1) + 1e-18)
    s_meds = [float(np.median(l_aw[s:e])) for s, e, _ in spans_db]
    assert abs(s_meds[1] - s_meds[0]) <= 4.501
    assert abs(s_meds[2] - s_meds[1]) <= 4.501

    # Part B: +/-1.5 dB stress within deadzone=2.0 dB stays completely untouched
    ctrl_dz = ctrl.copy()
    for s, e, db_off in [(10, 22, -1.5), (26, 38, 0.0), (42, 54, +1.5), (96, 108, 0.0)]:
        ctrl_dz.log_env[s:e] = -3.0 + db_off / db_per_np
    st_dz = stabilize_syllable_loudness(ctrl_dz, deadzone_db=2.0)
    assert np.allclose(st_dz.log_env, ctrl_dz.log_env)


def test_soft_limit_crest_clamps_spike_and_preserves_rms_and_below_knee() -> None:
    t = np.arange(SR, dtype=np.float64) / float(SR)
    x = 0.08 * np.sin(math.tau * 220.0 * t)
    rms_base = float(np.sqrt(np.mean(x * x)))
    # Inject isolated 21 dB crest factor spike
    spike_amp = rms_base * (10.0 ** (21.0 / 20.0))
    x[12000:12004] = spike_amp
    pre_act_rms = float(np.sqrt(np.mean(x * x)))

    y = soft_limit_crest(x, max_crest_db=14.5, knee_ratio=0.72)
    post_act_rms = float(np.sqrt(np.mean(y * y)))
    post_crest_db = 20.0 * math.log10(float(np.max(np.abs(y))) / post_act_rms)

    assert post_crest_db <= 15.0
    assert abs(20.0 * math.log10(post_act_rms / pre_act_rms)) < 0.2
    # Below-knee sinusoid away from spike stays preserved (within tiny <0.2 dB global RMS scale)
    assert np.allclose(y[:8000], x[:8000], rtol=0.025, atol=1e-4)
    # Signal already below knee is bit-exact untouched
    y_clean = soft_limit_crest(0.08 * np.sin(math.tau * 220.0 * t), max_crest_db=14.5, knee_ratio=0.72)
    assert np.array_equal(y_clean, 0.08 * np.sin(math.tau * 220.0 * t))



