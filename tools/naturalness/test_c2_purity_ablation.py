"""Unit tests for C2-Text purity_ok, unpenalized intercept, and fricative-break ablation."""

from __future__ import annotations

import numpy as np

from exp_20_pybot_larynx import N_BINS
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.crossling.en_prosody_stage10 import get_en_prosody_stage10_model
from tools.naturalness.c1a_error_attribution import DB_PER_NEPER
from tools.naturalness.c2_oracle_ceiling import N_LOW, SQRT_BINS
from tools.naturalness.c2_purity_ablation import (
    ABLAT_VERDICT_FREEZE,
    ARM_SPECS,
    evaluate_ablation_gate,
    select_active_token_mask,
    solve_hier_ridge_grams,
    synthesize_c2_mlpg_env,
)
from tools.naturalness.c2_text_mlpg import C2Bundle, extract_c2_features


def test_unpenalized_intercept_eliminates_negative_mean_shrinkage_bias() -> None:
    """With target mean -40 and lam=60, penalized intercept biases high; unpenalized has <1e-3 bias."""
    rng = np.random.default_rng(13)
    n, d_x = 80, 12
    X = np.zeros((n, d_x), dtype=np.float64)
    X[:, 0] = 1.0  # intercept
    X[:, 1:] = rng.normal(0.0, 1.0, size=(n, d_x - 1))
    Y = np.full((n, 2), -40.0, dtype=np.float64) + rng.normal(0.0, 0.5, size=(n, 2))

    grams_b = {"s": [(X.T @ X, X.T @ Y, n)]}
    wb_pen, _, _ = solve_hier_ridge_grams(grams_b, {}, {}, None, lam=60.0, d_x=d_x, unpenalized_intercept=False)
    wb_unpen, _, _ = solve_hier_ridge_grams(grams_b, {}, {}, None, lam=60.0, d_x=d_x, unpenalized_intercept=True)

    bias_pen = float(np.mean(X @ wb_pen["s"] - Y))
    bias_unpen = float(np.mean(X @ wb_unpen["s"] - Y))
    assert bias_pen > 5.0  # shrunk toward 0 -> systematic positive bias
    assert abs(bias_unpen) < 1e-3


def test_purity_filter_fallback_keeps_all_base_ipas() -> None:
    """purity_only excludes impure tokens when >=10 pure exist, else falls back per base IPA."""
    bases = ["s"] * 12 + ["θ"] * 10
    purity_ok = np.array([True] * 10 + [False] * 2 + [True] * 4 + [False] * 6, dtype=bool)
    m_all = select_active_token_mask(bases, purity_ok, purity_only=False)
    assert int(m_all.sum()) == 22

    m_pur = select_active_token_mask(bases, purity_ok, purity_only=True)
    # "s" has 10 pure -> keep only the 10 pure; "θ" has 4 (<10) -> fall back to all 10!
    assert list(m_pur[:12]) == [True] * 10 + [False] * 2
    assert list(m_pur[12:]) == [True] * 10


def test_fricative_break_isolates_fricative_level_from_adjacent_vowels() -> None:
    """fricative_breaks=True keeps quiet fricative target isolated from loud neighboring vowels."""
    plan = plan_en_v2("ah sah")
    phones = [dict(p) for p in plan["phones"]]
    for p in phones:
        p["is_question"] = False

    ipa_vocab = tuple(sorted({str(p["ipa"]).replace("_coda", "").strip() for p in phones}))
    vowel_vocab = tuple(sorted({str(p["ipa"]).replace("_coda", "").strip() for p in phones if p.get("is_vowel")}))
    pros_mdl = get_en_prosody_stage10_model()

    X, _, _ = extract_c2_features(
        phones,
        ipa_vocab=ipa_vocab,
        vowel_vocab=vowel_vocab,
        p_start_proto16={},
        p_end_proto16={},
        pros_mdl=pros_mdl,
    )
    d_x = X.shape[1]

    # Put a 4-frame fricative 's' between two 10-frame loud vowels
    spans = []
    cur = 0
    s_idx = None
    for i, ph in enumerate(phones):
        b_ipa = str(ph["ipa"]).replace("_coda", "").strip()
        nf = 4 if b_ipa == "s" else 10
        if b_ipa == "s":
            s_idx = (cur, cur + nf)
        spans.append((cur, cur + nf))
        cur += nf
    assert s_idx is not None
    n_fr = cur

    def _w_const(cep0_val: float) -> np.ndarray:
        w = np.zeros((d_x, 3 * 3 * N_LOW), dtype=np.float64)
        mu = np.zeros((3, N_LOW), dtype=np.float64)
        mu[:, 0] = cep0_val
        arr = np.stack([mu, np.zeros_like(mu), np.zeros_like(mu)], axis=0).reshape(-1)
        w[0, :] = arr
        return w

    w_base = {ipa: _w_const(60.0 if ipa in vowel_vocab else -40.0) for ipa in ipa_vocab}
    bundle = C2Bundle(
        ref_log_amp=-5.0,
        ipa_vocab=ipa_vocab,
        vowel_vocab=vowel_vocab,
        p_start_proto16={},
        p_end_proto16={},
        w_stop_glob=np.zeros(d_x),
        w_stop_base={},
        w_stop_phone={},
        mlpg_w_base=w_base,
        mlpg_w_phone={},
        mlpg_w_ps={},
        mlpg_d_pns={},
        mlpg_w1=1.0,
        mlpg_w2=0.5,
        qta_w_base={},
        qta_w_phone={},
        qta_w_ps={},
        qta_tau_ms=16.0,
    )
    base_cep64 = np.zeros((n_fr, 64), dtype=np.float64)
    spans_arr = np.asarray(spans, dtype=int)

    env_cont, _ = synthesize_c2_mlpg_env(phones, spans_arr, base_cep64, n_fr, bundle, fricative_breaks=False)
    env_brk, _ = synthesize_c2_mlpg_env(phones, spans_arr, base_cep64, n_fr, bundle, fricative_breaks=True)

    a, b = s_idx
    lvl_cont = float(np.mean(env_cont[a:b]) * DB_PER_NEPER)
    lvl_brk = float(np.mean(env_brk[a:b]) * DB_PER_NEPER)
    # Continuous MLPG smears +60 cep0 from vowels into 's'; isolated fricative stays close to -5 - 40/sqrt(513) neper!
    assert lvl_brk < lvl_cont - 5.0


def test_evaluate_ablation_gate_rules() -> None:
    """Gate fails arms with fricative/level regression and passes only when all 6 checks hold."""
    s10_u20 = {"pooled_level_rmse_db": 9.0, "subevent_rmse_db": {"fricatives": 12.0}}

    def _mk_arm(env_drop: float, lvl: float, fric: float, lsd_lo: float, p1_gap: float) -> dict:
        return {
            "unseen20": {
                "pooled_level_rmse_db": lvl,
                "subevent_rmse_db": {"fricatives": fric},
                "paired_delta_vs_s10": {
                    "env_rmse_drop": {"mean": env_drop, "lo95": env_drop - 0.1},
                    "mel_lsd_drop": {"mean": lsd_lo + 0.1, "lo95": lsd_lo},
                },
            },
            "p1_unseen": {"metrics": {"env": {"gap_c2_vs_bayes": {"mean": p1_gap}}}},
        }

    # All non-base arms fail at least one condition (e.g. fric > 12.0 or lvl > 9.0)
    arms_fail = {s["name"]: _mk_arm(0.6, 9.2, 11.8, 0.1, 1.5) for s in ARM_SPECS}
    arms_fail["c2_base"] = _mk_arm(-0.2, 9.5, 14.0, 0.2, 2.18)
    g1 = evaluate_ablation_gate(s10_u20=s10_u20, arm_results=arms_fail)
    assert g1["verdict"] == ABLAT_VERDICT_FREEZE

    # Promote c2_unpen_fbreak to pass all 6 checks
    arms_pass = dict(arms_fail)
    arms_pass["c2_unpen_fbreak"] = _mk_arm(0.75, 8.7, 11.5, 0.15, 1.40)
    g2 = evaluate_ablation_gate(s10_u20=s10_u20, arm_results=arms_pass)
    assert g2["verdict"] == "ARM_PASSED_GATE_c2_unpen_fbreak"
    assert g2["passed_arms"] == ["c2_unpen_fbreak"]
