"""Unit tests for C1-B atomic 3-bug source fix verification."""

from __future__ import annotations

import numpy as np

from exp_20_pybot_larynx import N_BAP
from exp_20_pybot_larynx.crossling.en_articulation import VOICELESS_OBSTRUENTS
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.crossling.en_prosody_stage10 import (
    compute_phone_prosody_context,
    get_en_prosody_stage10_model,
)
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import N_EN_BINS
from tools.naturalness.c1b_source_fix import (
    D_BAP_FEAT,
    D_VOI_FEAT,
    BapModel,
    F0Model,
    VoicingModel,
    descaled_voiced_bap5,
    extract_c1b_f0_features,
    extract_voicing_features,
    predict_c1b_source,
)


def test_descaled_voiced_bap5_exact_recovery() -> None:
    bap_true_v1 = np.array([
        [0.02, 0.20, 0.45, 0.72, 0.88, 0.94],
        [0.04, 0.30, 0.55, 0.80, 0.90, 0.96],
        [0.08, 0.35, 0.60, 0.82, 0.92, 0.97],
        [0.12, 0.40, 0.65, 0.84, 0.93, 0.97],
        [0.05, 0.25, 0.50, 0.76, 0.89, 0.95],
    ], dtype=np.float64)
    vp = np.array([1.0, 0.80, 0.50, 0.25, 0.10], dtype=np.float64)
    bap_stored = vp[:, None] * (0.50 * bap_true_v1) + (1.0 - vp[:, None]) * 1.0

    rec, valid = descaled_voiced_bap5(bap_stored, vp)
    assert np.array_equal(valid, np.array([True, True, True, True, False]))
    assert float(np.max(np.abs(rec[:4] - bap_true_v1[:4]))) < 1e-12


def test_extract_c1b_f0_features_phrase_and_content_flags() -> None:
    text = "The quick fox, I think, jumped away."
    plan = plan_en_v2(text)
    phones = [dict(p) for p in plan["phones"]]
    for p in phones:
        p["is_question"] = False
    ctxs = compute_phone_prosody_context(phones, is_clause_final=True)
    durs = [70.0] * len(ctxs)
    pros_mdl = get_en_prosody_stage10_model()

    Xv = extract_voicing_features(ctxs, durs)
    assert Xv.shape == (len(ctxs), D_VOI_FEAT)
    assert np.all(np.isfinite(Xv))

    Xf, meta = extract_c1b_f0_features(ctxs, durs, pros_mdl)
    assert Xf.shape[0] == len(ctxs)
    assert Xf.shape[1] > 100
    assert np.all(np.isfinite(Xf))

    # First phrase ends with comma ("fox,"), last phrase ends with period ("away.")
    by_word = {c["word_lower"]: meta[i] for i, c in enumerate(ctxs)}
    assert by_word["fox"]["punct_cls"] == 1
    assert by_word["fox"]["is_last_content_word"] is True
    assert by_word["quick"]["is_first_content_word"] is True
    assert by_word["away"]["punct_cls"] == 3


def test_predict_c1b_source_control_invariants() -> None:
    pros_mdl = get_en_prosody_stage10_model()
    text = "Peter picked a peck."
    plan = plan_en_v2(text)
    phones = [dict(p) for p in plan["phones"]]
    for p in phones:
        p["is_question"] = False
    ctxs = compute_phone_prosody_context(phones, is_clause_final=True)
    Xf, _ = extract_c1b_f0_features(ctxs, [65.0] * len(ctxs), pros_mdl)

    w_vp = np.zeros((D_VOI_FEAT, N_EN_BINS), dtype=np.float64)
    w_vp[0, :] = 0.85
    voi_mdl = VoicingModel(w_vp, {}, {}, 0.40, 0.45, 0.45)

    w_bap = np.zeros((D_BAP_FEAT, N_EN_BINS * N_BAP), dtype=np.float64)
    w_bap[0, :] = np.tile(np.array([0.03, 0.25, 0.50, 0.78, 0.90, 0.95]), N_EN_BINS)
    bap_mdl = BapModel(w_bap, {}, {}, {})

    w_f0 = np.zeros((Xf.shape[1], 5), dtype=np.float64)
    w_f0[0, :] = 0.5
    f0_mdl = F0Model(mode="1stage", lam=10.0, w_f0_5=w_f0, w_word_f0=None, tau_macro_ms=55.0, cal_gain=1.0)

    ctrl, spans, out_phones = predict_c1b_source(
        text, seed=2026, base_f0_hz=175.0, voi_mdl=voi_mdl, bap_mdl=bap_mdl, f0_mdl=f0_mdl
    )
    assert len(spans) == len(out_phones)
    assert np.array_equal(ctrl.voiced, ctrl.f0_hz > 0.0)
    assert np.all((ctrl.bap >= 0.008) & (ctrl.bap <= 0.995))

    # Every voiceless obstruent frame must be strictly unvoiced with f0=0 and bap=0.995
    for p, (a, b) in zip(out_phones, spans):
        if p["ipa"] in VOICELESS_OBSTRUENTS and b > a:
            assert not np.any(ctrl.voiced[a:b])
            assert np.all(ctrl.f0_hz[a:b] == 0.0)
            assert np.allclose(ctrl.bap[a:b], 0.995)
