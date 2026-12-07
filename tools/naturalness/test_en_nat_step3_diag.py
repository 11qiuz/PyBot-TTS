"""Unit tests for Step 3 quantitative pre-screen diagnostics (`en_nat_step3_diag`)."""

from __future__ import annotations

import math

import numpy as np

from exp_20_pybot_larynx import N_BAP, N_BINS
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env
from tools.naturalness.en_nat_step3_diag import (
    band_stats_ctrl,
    evaluate_stage_a_taper_gate,
    evaluate_stage_c_gates,
    make_isolated_contrast_profile,
)


def _dummy_profile() -> VoiceCloneProfile:
    return VoiceCloneProfile(
        profile_id="dummy_bdl",
        name="dummy_bdl",
        created_at="2026-12-07T00:00:00",
        n_clips=12,
        total_voiced_s=24.0,
        effective_bw_hz=8000.0,
        f0_median_hz=124.0,
        f0_log_std=0.14,
        f0_iqr_st=3.2,
        syllable_rate_hz=4.0,
        f1_median_hz=480.0,
        f2_median_hz=1520.0,
        f3_median_hz=2550.0,
        n_formant_frames=2000,
        tilt_db_per_oct=-3.4,
        hnr_median_db=14.0,
        ope_h1_h2_db=2.5,
        bri_formant_sharp_db=5.0,
        bap6_voiced_median=[0.05] * 6,
        voiced_ceps_q32=[0.1] * 32,
        manner_deltas_q14={"vowel": [0.0] * 14},
        manner_counts={"vowel": 100},
        unvoiced_tilt_slope=0.0,
        unvoiced_rel_level_np=-1.2,
        glottal_phase_re=[1.0] * 32,
        glottal_phase_im=[0.0] * 32,
        glottal_phase_frames=100,
        f0_p10_hz=104.0,
        f0_p90_hz=148.0,
        mean_pause_ms=130.0,
        speaking_habit={
            "f0_median_hz": 124.0,
            "syllables_per_sec": 4.0,
            "pause_ms_p50": 130.0,
        },
    )


def test_band_stats_ctrl_monotonic_low_band() -> None:
    t = np.linspace(0.0, 4.0 * math.pi, 120)
    cep_base = np.zeros((120, 64), dtype=np.float64)
    cep_base[:, 0] = -1.0
    cep_base[:, 2] = 0.25 * np.sin(t)
    cep_base[:, 10] = 0.15 * np.cos(2.0 * t)
    cep_hi = cep_base.copy()
    cep_hi[:, 1:8] *= 2.0

    voiced = np.ones(120, dtype=bool)
    voiced[:10] = False
    f0 = np.where(voiced, 125.0, 0.0)
    bap = np.full((120, N_BAP), 0.05, dtype=np.float64)

    s_base = band_stats_ctrl(LarynxControl(f0_hz=f0, log_env=cep_to_log_env(cep_base, n_bins=N_BINS), bap=bap, voiced=voiced))
    s_hi = band_stats_ctrl(LarynxControl(f0_hz=f0, log_env=cep_to_log_env(cep_hi, n_bins=N_BINS), bap=bap, voiced=voiced))

    assert s_base["voiced_frames"] == 110
    assert s_base["total_frames"] == 120
    assert s_hi["c1_7"]["temporal_std_db"] > s_base["c1_7"]["temporal_std_db"] * 1.5
    assert s_hi["c1_7"]["frame_flux_db"] > s_base["c1_7"]["frame_flux_db"] * 1.5
    assert abs(s_hi["c8_23"]["temporal_std_db"] - s_base["c8_23"]["temporal_std_db"]) < 1e-6


def test_make_isolated_contrast_profile_preserves_spectral_fields() -> None:
    base = _dummy_profile()
    f0_lo = make_isolated_contrast_profile(base, profile_id="f0_lo", f0_ratio=2.0 ** (-2.0 / 12.0))
    f0_hi = make_isolated_contrast_profile(base, profile_id="f0_hi", f0_ratio=2.0 ** (+2.0 / 12.0))
    assert math.isclose(12.0 * math.log2(f0_hi.f0_median_hz / f0_lo.f0_median_hz), 4.0, rel_tol=1e-6)
    assert f0_lo.syllable_rate_hz == base.syllable_rate_hz
    assert f0_lo.voiced_ceps_q32 == base.voiced_ceps_q32 == f0_hi.voiced_ceps_q32
    assert f0_lo.speaking_habit["syllables_per_sec"] == base.speaking_habit["syllables_per_sec"]

    r_slow = make_isolated_contrast_profile(base, profile_id="r_slow", rate_ratio=0.82)
    r_fast = make_isolated_contrast_profile(base, profile_id="r_fast", rate_ratio=1.18)
    assert (r_fast.syllable_rate_hz / r_slow.syllable_rate_hz - 1.0) >= 0.40
    assert r_slow.f0_median_hz == base.f0_median_hz == r_fast.f0_median_hz
    assert r_slow.voiced_ceps_q32 == base.voiced_ceps_q32 == r_fast.voiced_ceps_q32


def test_stage_a_and_c_gate_evaluators() -> None:
    g_pass = evaluate_stage_a_taper_gate(
        {"c1_7": {"temporal_std_db": 6.60, "frame_flux_db": 1.88}},
        {"c1_7": {"temporal_std_db": 7.00, "frame_flux_db": 1.96}},
    )
    assert g_pass["taper_primary_pass"] is True

    g_fail = evaluate_stage_a_taper_gate(
        {"c1_7": {"temporal_std_db": 6.60, "frame_flux_db": 1.88}},
        {"c1_7": {"temporal_std_db": 6.90, "frame_flux_db": 1.95}},
    )
    assert g_fail["std_pass"] is False
    assert g_fail["taper_primary_pass"] is False

    c_gates = evaluate_stage_c_gates(
        pilot_asr={"Fixed_Male_HQ": {"total_edits": 2}},
        pilot_ecapa={"Fixed_Male_HQ": {"sim_bdl": 0.375, "bdl_vs_rms_margin": 0.31}},
        pilot_dyn={"Fixed_Male_HQ": {"c8_23": {"temporal_std_db": 3.85}}},
        disjoint_asr={"Old_PyBot_Studio": {"total_edits": 4}, "Fixed_Male_HQ": {"total_edits": 3}},
        pooled_asr={
            "Fixed_Male_HQ": {"total_edits": 5},
            "Route_AutoMultiReg_HQ": {"total_edits": 5},
            "Fixed_Male_HQ_Habit0": {"total_edits": 6},
            "Fixed_Male_HQ_DeepHabit": {"total_edits": 5},
        },
        pooled_ecapa={
            "Fixed_Male_HQ": {"sim_bdl": 0.380},
            "Route_AutoMultiReg_HQ": {"sim_bdl": 0.365},
            "Fixed_Male_HQ_Habit0": {"sim_bdl": 0.382},
            "Fixed_Male_HQ_DeepHabit": {"sim_bdl": 0.381},
        },
        addon_controls_ok={
            "Route_AutoMultiReg_HQ": True,
            "Fixed_Male_HQ_Habit0": True,
            "Fixed_Male_HQ_DeepHabit": False,
        },
    )
    assert c_gates["fixed_male_hq_pilot_replication"]["passed"] is True
    assert c_gates["fixed_male_hq_disjoint_dev"]["noninferior_passed"] is True
    assert c_gates["addon_verdicts"]["Route_AutoMultiReg_HQ"]["verdict"] == "DISCARD"
    assert c_gates["addon_verdicts"]["Fixed_Male_HQ_Habit0"]["verdict"] == "DISCARD"
    assert c_gates["addon_verdicts"]["Fixed_Male_HQ_DeepHabit"]["verdict"] == "DISCARD"
