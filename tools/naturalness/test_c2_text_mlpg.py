"""Unit tests for Stage 3B (C2-Text) pure-DSP 3-state MLPG & stop burst predictor."""

from __future__ import annotations

import math

import numpy as np

from exp_20_pybot_larynx import N_BINS, N_CEP
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.crossling.en_prosody_stage10 import get_en_prosody_stage10_model
from tools.naturalness.c2_oracle_ceiling import N_LOW, SQRT_BINS
from tools.naturalness.c2_text_mlpg import (
    N_PROTO_C2,
    C2Bundle,
    extract_c2_features,
    predict_stop_split_frame,
    synthesize_c2_log_envs_for_spans,
)


def test_extract_c2_features_vtov_and_boundaries() -> None:
    text = "The strict fox, jumped."
    plan = plan_en_v2(text)
    phones = [dict(p) for p in plan["phones"]]
    for p in phones:
        p["is_question"] = False

    ipa_vocab = tuple(sorted({str(p["ipa"]).replace("_coda", "").strip() for p in phones}))
    vowel_vocab = tuple(sorted({str(p["ipa"]).replace("_coda", "").strip() for p in phones if p.get("is_vowel")}))
    pros_mdl = get_en_prosody_stage10_model()

    X, ctxs, durs = extract_c2_features(
        phones,
        ipa_vocab=ipa_vocab,
        vowel_vocab=vowel_vocab,
        p_start_proto16={},
        p_end_proto16={},
        pros_mdl=pros_mdl,
    )
    assert X.shape[0] == len(phones)
    assert len(durs) == len(phones)
    assert np.all(np.isfinite(X))
    assert np.all(durs >= 20.0)

    # Verify prev_ipa / next_ipa one-hot active inside interior consonant cluster
    # Columns start after 41 scalars + 4 stress + 3 ws + 5 p_cls = 53
    offset_prev = 41 + 4 + 3 + 5
    offset_next = offset_prev + len(ipa_vocab) + 1
    assert np.allclose(np.sum(X[:, offset_prev : offset_prev + len(ipa_vocab) + 1], axis=1), 1.0)
    assert np.allclose(np.sum(X[:, offset_next : offset_next + len(ipa_vocab) + 1], axis=1), 1.0)


def test_predict_stop_split_frame_bounds() -> None:
    assert predict_stop_split_frame(10, 11, 25.0) == 10
    sp = predict_stop_split_frame(10, 26, 25.0)  # len=16, rel=5fr -> split=21
    assert 10 <= sp < 26 and sp == 21
    assert predict_stop_split_frame(0, 10, 200.0) == 0


def test_synthesize_c2_log_envs_pause_and_stop_isolation() -> None:
    text = "Cat, dog."
    plan = plan_en_v2(text)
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

    # Build spans with an explicit pause gap after "Cat,"
    spans = []
    cur = 0
    for ph in phones:
        nf = 12
        spans.append((cur, cur + nf))
        cur += nf
        if float(ph.get("pause_after_ms", 0.0)) >= 45.0:
            cur += 6  # pause gap [cur-6, cur)
    n_fr = cur
    spans_arr = np.asarray(spans, dtype=int)

    w_stop = np.zeros(d_x, dtype=np.float64)
    w_stop[0] = 25.0  # 5 frames release -> 7 frames closure for 12-frame stop

    mlpg_wb = {}
    qta_wb = {}
    for b_ipa in ipa_vocab:
        w_m = np.zeros((d_x, 3 * 3 * N_LOW), dtype=np.float64)
        w_q = np.zeros((d_x, 3 * N_LOW), dtype=np.float64)
        if b_ipa in ("k", "kʰ", "t", "tʰ", "d", "ɡ", "g"):
            # Distinct low energy on closure state 0 (-40 in cep0) vs release states 1,2 (+10 in cep0)
            m_tgt = np.zeros((3, 3, N_LOW), dtype=np.float64)
            m_tgt[0, 0, 0] = -40.0
            m_tgt[0, 1, 0] = 10.0
            m_tgt[0, 2, 0] = 10.0
            w_m[0] = m_tgt.ravel()
            q_tgt = np.zeros((3, N_LOW), dtype=np.float64)
            q_tgt[0, 0] = -40.0
            q_tgt[1, 0] = 10.0
            q_tgt[2, 0] = 10.0
            w_q[0] = q_tgt.ravel()
        mlpg_wb[b_ipa] = w_m
        qta_wb[b_ipa] = w_q

    bundle = C2Bundle(
        ref_log_amp=-5.0,
        ipa_vocab=ipa_vocab,
        vowel_vocab=vowel_vocab,
        p_start_proto16={},
        p_end_proto16={},
        w_stop_glob=w_stop,
        w_stop_base={},
        w_stop_phone={},
        mlpg_w_base=mlpg_wb,
        mlpg_w_phone={},
        mlpg_w_ps={},
        mlpg_d_pns={},
        mlpg_w1=1.0,
        mlpg_w2=0.5,
        qta_w_base=qta_wb,
        qta_w_phone={},
        qta_w_ps={},
        qta_tau_ms=16.0,
    )

    base_cep64 = np.zeros((n_fr, N_CEP), dtype=np.float64)
    envs, splits = synthesize_c2_log_envs_for_spans(phones, spans_arr, base_cep64, n_fr, bundle)
    assert len(splits) == len(phones)

    speech_mask = np.zeros(n_fr, dtype=bool)
    for a, b in spans_arr:
        speech_mask[a:b] = True

    for name in ("c2_text_qta_1target", "c2_text_mlpg_3state"):
        env = envs[name]
        assert env.shape == (n_fr, N_BINS)
        assert np.all(np.isfinite(env))
        assert np.all((env >= -16.0) & (env <= 6.0))
        assert np.allclose(env[~speech_mask], -16.0)

    # First phone is /kʰ/ [0, 12) with split=7: closure mean energy must remain far lower than burst!
    assert float(np.mean(envs["c2_text_qta_1target"][0:7])) < float(np.mean(envs["c2_text_qta_1target"][7:12])) - 1.5
    assert float(np.mean(envs["c2_text_mlpg_3state"][0:7])) < float(np.mean(envs["c2_text_mlpg_3state"][7:12])) - 1.5
