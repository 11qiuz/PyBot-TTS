"""Unit tests for Stage D (P3) prosody-conditioned coupled envelope pre-screen."""

from __future__ import annotations

import math

import numpy as np

from exp_20_pybot_larynx import N_BAP, N_BINS
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent
from tools.naturalness.en_nat_step3_p3 import (
    _apply_hh_coupled_modulation,
    compute_contrast_metrics,
    compute_join_jumps,
    enforce_invariants,
    evaluate_p3_gates,
    phone_prominence,
)


def _ev(
    ipa: str,
    start_fr: int,
    end_fr: int,
    *,
    prosody_tag: int = 0,
    is_vowel: bool = False,
    is_func_word: bool = False,
    is_phrase_final: bool = False,
    word_pos: int = 2,
) -> PhoneEvent:
    return PhoneEvent(
        ipa=ipa,
        allophone=ipa,
        lang="en",
        phone_key=f"en:{ipa}",
        prosody_tag=prosody_tag,
        start_fr=start_fr,
        end_fr=end_fr,
        word_id="w1",
        word_pos=word_pos,
        is_vowel=is_vowel,
        is_func_word=is_func_word,
        is_phrase_final=is_phrase_final,
        is_pause=False,
    )


def test_phone_prominence_ordering() -> None:
    p_fin_str = phone_prominence(_ev("i", 0, 10, prosody_tag=1, is_vowel=True, is_func_word=False, is_phrase_final=True))
    p_str = phone_prominence(_ev("i", 0, 10, prosody_tag=1, is_vowel=True, is_func_word=False, is_phrase_final=False))
    p_sec = phone_prominence(_ev("i", 0, 10, prosody_tag=2, is_vowel=True, is_func_word=False))
    p_unstr_c = phone_prominence(_ev("ə", 0, 10, prosody_tag=0, is_vowel=True, is_func_word=False))
    p_func_red = phone_prominence(_ev("ə", 0, 10, prosody_tag=0, is_vowel=True, is_func_word=True))
    p_unvoiced = phone_prominence(_ev("s", 0, 10, prosody_tag=0, is_vowel=False, is_func_word=False))
    assert p_fin_str > p_str > p_sec > 0.0 > p_unstr_c > p_func_red
    assert p_unvoiced == 0.0


def test_enforce_invariants_and_hh_modulation() -> None:
    n_fr = 80
    cep = np.zeros((n_fr, 64), dtype=np.float64)
    cep[:, 0] = -1.2
    cep[10:30, 0] = -0.7
    cep[50:70, 0] = -1.5
    cep[10:30, 2] = 0.45
    cep[50:70, 2] = -0.35
    voiced = np.ones(n_fr, dtype=bool)
    voiced[:10] = False
    f0 = np.where(voiced, 125.0, 0.0)
    bap = np.full((n_fr, N_BAP), 0.07, dtype=np.float64)
    base_ctrl = LarynxControl(
        f0_hz=f0,
        voiced=voiced,
        log_env=cep_to_log_env(cep, n_bins=N_BINS),
        bap=bap,
        n_samples=n_fr * 120,
    )
    events = [
        _ev("s", 0, 10, is_vowel=False),
        _ev("i", 10, 30, prosody_tag=1, is_vowel=True, is_func_word=False),
        _ev("n", 30, 50, prosody_tag=0, is_vowel=False, is_func_word=False),
        _ev("ə", 50, 70, prosody_tag=0, is_vowel=True, is_func_word=True),
        _ev("m", 70, 80, prosody_tag=0, is_vowel=False, is_func_word=False),
    ]
    spans = np.asarray([(e.start_fr, e.end_fr) for e in events], dtype=np.int64)

    base_met = compute_contrast_metrics(base_ctrl.log_env, base_ctrl.voiced, events, spans)
    mod_ctrl = _apply_hh_coupled_modulation(base_ctrl, events, beta_energy_db=1.6, alpha_shape=0.25)
    # Perturb bap & voiced intentionally to verify enforce_invariants restores them strictly
    mod_ctrl.bap = mod_ctrl.bap + 0.1
    mod_ctrl.voiced[15] = False
    locked, inv = enforce_invariants(mod_ctrl, base_ctrl, events)

    assert inv["max_abs_bap_diff"] == 0.0
    assert inv["voiced_changed_frames"] == 0
    assert inv["voiced_ltas_drift_db"] < 1e-4
    assert inv["unvoiced_ltas_drift_db"] < 1e-4

    mod_met = compute_contrast_metrics(locked.log_env, locked.voiced, events, spans)
    assert mod_met["delta_energy_db"] > base_met["delta_energy_db"] + 1.0
    assert mod_met["delta_shape_db"] > base_met["delta_shape_db"]

    joins = compute_join_jumps(locked.log_env, locked.voiced, events)
    assert joins["n_joins"] >= 1
    assert math.isfinite(joins["p95_c1_7_db"])


def test_evaluate_p3_gates_rejects_any_violation() -> None:
    base_kw = dict(
        base_name="Base_Fixed_Male_HQ",
        dyn_pilot={"P3_X": {"c1_7": {"temporal_std_db": 7.15, "frame_flux_db": 2.02}, "c8_23": {"temporal_std_db": 3.88}}},
        invariants={"P3_X": {"max_abs_bap_diff": 0.0, "voiced_changed_frames": 0, "voiced_ltas_drift_db": 0.002, "unvoiced_ltas_drift_db": 0.001}},
        join_pooled={"Base_Fixed_Male_HQ": {"p95_c1_7_db": 1.20, "p95_c1_23_db": 1.50}, "P3_X": {"p95_c1_7_db": 1.25, "p95_c1_23_db": 1.55}},
        contrast_closer_pilot={"P3_X": {"energy_closer_n": 4, "shape_closer_n": 4}},
        asr_pooled={"Base_Fixed_Male_HQ": {"total_edits": 6}, "P3_X": {"total_edits": 6}},
        ecapa_pooled={"Base_Fixed_Male_HQ": {"sim_bdl": 0.380}, "P3_X": {"sim_bdl": 0.375}},
        controls_ok={"P3_X": True},
    )
    ok_res = evaluate_p3_gates(variant_name="P3_X", **base_kw)
    assert ok_res["all_gates_passed"] is True

    bad_ltas = {**base_kw, "invariants": {"P3_X": {"max_abs_bap_diff": 0.0, "voiced_changed_frames": 0, "voiced_ltas_drift_db": 0.02, "unvoiced_ltas_drift_db": 0.0}}}
    assert evaluate_p3_gates(variant_name="P3_X", **bad_ltas)["ltas_ok"] is False
    assert evaluate_p3_gates(variant_name="P3_X", **bad_ltas)["all_gates_passed"] is False

    bad_join = {**base_kw, "join_pooled": {"Base_Fixed_Male_HQ": {"p95_c1_7_db": 1.00, "p95_c1_23_db": 1.50}, "P3_X": {"p95_c1_7_db": 1.15, "p95_c1_23_db": 1.55}}}
    assert evaluate_p3_gates(variant_name="P3_X", **bad_join)["join_jump_ok"] is False

    bad_con = {**base_kw, "contrast_closer_pilot": {"P3_X": {"energy_closer_n": 3, "shape_closer_n": 5}}}
    assert evaluate_p3_gates(variant_name="P3_X", **bad_con)["human_contrast_ok"] is False

    bad_dyn = {**base_kw, "dyn_pilot": {"P3_X": {"c1_7": {"temporal_std_db": 6.95, "frame_flux_db": 2.02}, "c8_23": {"temporal_std_db": 3.88}}}}
    assert evaluate_p3_gates(variant_name="P3_X", **bad_dyn)["pilot_dyn_ok"] is False

    bad_wer = {**base_kw, "asr_pooled": {"Base_Fixed_Male_HQ": {"total_edits": 6}, "P3_X": {"total_edits": 7}}}
    assert evaluate_p3_gates(variant_name="P3_X", **bad_wer)["wer_ok"] is False
