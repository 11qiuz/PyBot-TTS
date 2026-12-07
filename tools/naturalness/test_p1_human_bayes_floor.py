"""Unit tests for P1 Human-vs-Human Repeated-Reading Bayes Floor Calibration."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from tools.naturalness.c1a_error_attribution import DB_PER_NEPER, SUBEVENT_NAMES
from tools.naturalness.p1_human_bayes_floor import (
    HEADROOM_VERDICT_FREEZE,
    HEADROOM_VERDICT_PASS,
    _bootstrap_rmse_comparison,
    apply_stop_rule,
    evaluate_clock_direction,
    summarize_prompt_subset,
)


def _dummy_submasks(n_fr: int, active: np.ndarray) -> dict[str, np.ndarray]:
    masks = {s: np.zeros(n_fr, dtype=bool) for s in SUBEVENT_NAMES}
    masks["vowels_interior"] = active.copy()
    return masks


def _dummy_pair_record(
    words: str,
    *,
    hh_mse: float,
    s10_mse: float,
    c2_mse: float,
    neither_in_train: bool = True,
    is_warren_title: bool = False,
) -> dict:
    def _arm(tot: float) -> dict:
        return {
            "total_mse": tot,
            "env_no_utt_dc_mse": tot * 0.9,
            "level_mse": tot * 0.5,
            "shape_mse": tot * 0.5,
            "utt_dc_mse": tot * 0.1,
            "phone_mean_mse": tot * 0.2,
            "intra_phone_mse": tot * 0.2,
            "cep1_9_mse": tot * 0.3,
            "cep10_23_mse": tot * 0.1,
            "cep1_23_mse": tot * 0.4,
            "cep24_63_mse": tot * 0.08,
            "cep64_plus_mse": tot * 0.02,
            "subevents_mse": {s: tot for s in SUBEVENT_NAMES},
        }

    return {
        "a": f"{words}_a",
        "b": f"{words}_b",
        "words": words,
        "n_words": len(words.split()),
        "n_phones": 10,
        "neither_in_train": neither_in_train,
        "any_in_train": not neither_in_train,
        "prompt_text_in_train": False,
        "is_warren_title": is_warren_title,
        "covered_frac_min": 1.0,
        "human": _arm(hh_mse),
        "s10": _arm(s10_mse),
        "c2": _arm(c2_mse),
        "s10_vs_other": _arm(s10_mse + hh_mse * 0.5),
        "c2_vs_other": _arm(c2_mse + hh_mse * 0.5),
        "f0": {
            "hh_mse_st2": 4.0,
            "hh_centered_mse_st2": 3.0,
            "hh_corr": 0.65,
            "hh_std_ratio_b_over_a": 1.05,
            "hh_std_ratio_a_over_b": 0.95,
            "hh_abs_log_std_ratio": 0.05,
            "s10_mse_st2": 9.0,
            "s10_centered_mse_st2": 8.0,
            "s10_corr": 0.35,
            "s10_std_ratio": 0.50,
        },
        "mel_lsd_db": {
            "human_a_vs_b": 3.5,
            "s10_refclock": 7.0,
            "c2_refclock": 6.8,
            "baseline_text": 7.1,
            "c2_text": 6.9,
        },
    }


def test_sqrt2_bayes_floor_identity_on_synthetic_takes() -> None:
    """Verify RMSE_Bayes = sqrt(MSE(A, B) / 2) recovers sigma and true headroom gap."""
    rng = np.random.default_rng(7)
    n_prompts = 600
    sigma = 4.0
    bias = 3.0
    n_samp = 40

    mu = rng.normal(0.0, 2.0, size=(n_prompts, n_samp))
    a = mu + rng.normal(0.0, sigma, size=(n_prompts, n_samp))
    b = mu + rng.normal(0.0, sigma, size=(n_prompts, n_samp))
    m_c2 = mu + bias
    m_s10 = mu + 2.0 * bias

    hh_mse = np.mean((a - b) ** 2, axis=1)
    c2_mse = 0.5 * (np.mean((m_c2 - a) ** 2, axis=1) + np.mean((m_c2 - b) ** 2, axis=1))
    s10_mse = 0.5 * (np.mean((m_s10 - a) ** 2, axis=1) + np.mean((m_s10 - b) ** 2, axis=1))

    idx = rng.integers(0, n_prompts, size=(500, n_prompts))
    res = _bootstrap_rmse_comparison(hh_mse, s10_mse, c2_mse, idx)

    expected_bayes = sigma
    expected_c2 = math.sqrt(sigma ** 2 + bias ** 2)  # 5.0
    assert abs(res["bayes_floor_rmse"] - expected_bayes) < 0.15
    assert abs(res["c2_rmse"] - expected_c2) < 0.15
    assert abs(res["gap_c2_vs_bayes"]["mean"] - (expected_c2 - expected_bayes)) < 0.15
    assert res["gap_c2_vs_bayes"]["ci95_lo"] > 0.7


def test_covered_mask_excludes_unmapped_neper_padding() -> None:
    """Zero-length donor span marks receiver frames uncovered so -16.0 never leaks into MSE."""
    n_fr = 20
    rec_spans = np.asarray([[0, 10], [10, 20]], dtype=int)
    # Donor second span is collapsed (10, 10), so rec frames [10, 20) are uncovered!
    don_spans = np.asarray([[0, 10], [10, 10]], dtype=int)

    env_val = -2.0
    rec_env = np.full((n_fr, N_BINS), env_val, dtype=np.float64)
    don_env = np.full((n_fr, N_BINS), env_val + 1.0 / DB_PER_NEPER, dtype=np.float64)
    f0 = np.full(n_fr, 180.0, dtype=np.float64)
    voiced = np.ones(n_fr, dtype=bool)
    bap = np.full((n_fr, N_BAP), 0.1, dtype=np.float64)

    rec_ref = LarynxControl(f0.copy(), voiced.copy(), rec_env, bap.copy(), n_samples=n_fr * HOP)
    don_ref = LarynxControl(f0.copy(), voiced.copy(), don_env, bap.copy(), n_samples=n_fr * HOP)
    speech_mask = np.ones(n_fr, dtype=bool)
    submasks = _dummy_submasks(n_fr, speech_mask)

    out = evaluate_clock_direction(
        rec_ref,
        rec_spans,
        speech_mask,
        submasks,
        rec_env.copy(),
        rec_env.copy(),
        f0.copy(),
        voiced.copy(),
        don_ref,
        don_spans,
    )
    assert out["n_eval_frames"] == 10
    assert abs(out["covered_frac"] - 0.5) < 1e-9
    # Exactly +1.0 dB difference on the 10 covered frames; -16.0 neper padding excluded cleanly.
    assert abs(math.sqrt(out["human"]["total_mse"]) - 1.0) < 1e-6


def test_prompt_equal_weighting_bootstrap_and_stop_rule() -> None:
    """Verify 66-pair prompt has equal weight to 1-pair prompt and stop-rule threshold behaves."""
    pairs = []
    # Prompt A has 66 pairs with tiny error (MSE=4 -> Bayes ~1.41, C2 ~2.0)
    for _ in range(66):
        pairs.append(_dummy_pair_record("warren header", hh_mse=4.0, s10_mse=9.0, c2_mse=4.0))
    # Prompts B..G have 1 pair each with larger gap (MSE_hh=4 -> Bayes ~1.41, C2 MSE=25 -> RMSE=5.0)
    for k in range(6):
        pairs.append(_dummy_pair_record(f"prose sentence {k}", hh_mse=4.0, s10_mse=36.0, c2_mse=25.0))

    sub1 = summarize_prompt_subset(pairs, n_boot=1000, boot_seed=2026)
    sub2 = summarize_prompt_subset(pairs, n_boot=1000, boot_seed=2026)
    assert sub1["n_prompts"] == 7
    assert sub1["n_pairs"] == 72

    # Mean C2 MSE must be (4 + 6*25)/7 = 22.0 -> RMSE=sqrt(22)=4.6904 (NOT pair-weighted ~2.22!)
    expected_c2_rmse = math.sqrt((4.0 + 6.0 * 25.0) / 7.0)
    assert abs(sub1["metrics"]["env"]["c2_rmse"] - expected_c2_rmse) < 1e-9
    # Reproducible under fixed seed
    assert sub1["metrics"]["env"]["gap_c2_vs_bayes"] == sub2["metrics"]["env"]["gap_c2_vs_bayes"]

    # Check PASS case (lo95 > 1.0 dB on >=5 unseen prompts and all prompts)
    verdict_pass = apply_stop_rule({"unseen_neither_in_train": sub1, "all_independent": sub1})
    assert verdict_pass["passes_headroom_gate"] is True
    assert verdict_pass["verdict"] == HEADROOM_VERDICT_PASS

    # Check FREEZE case when Bayes floor >= C2 RMSE (gap <= 0)
    at_floor = [_dummy_pair_record(f"p{k}", hh_mse=36.0, s10_mse=18.0, c2_mse=18.0) for k in range(6)]
    sub_floor = summarize_prompt_subset(at_floor, n_boot=500, boot_seed=2026)
    verdict_freeze = apply_stop_rule({"unseen_neither_in_train": sub_floor, "all_independent": sub_floor})
    assert verdict_freeze["passes_headroom_gate"] is False
    assert verdict_freeze["verdict"] == HEADROOM_VERDICT_FREEZE


def test_p1_script_no_utmos_no_dtw_alignment() -> None:
    """Static guard ensuring P1 never imports UTMOS22 and never uses DTW for clock alignment."""
    src = Path(__file__).with_name("p1_human_bayes_floor.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name.lower() for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported.append(node.module.lower())
            imported.extend(alias.name.lower() for alias in node.names)
    assert all("utmos" not in name for name in imported)
    assert "_dtw_mean_l2" not in imported
    assert "_dtw_mean_l2" not in src
    assert "write_json(" in src
