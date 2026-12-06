"""Unit tests for B2b full-speech 10-bin feature extraction, fitting, and inference."""

import numpy as np

from exp_20_pybot_larynx import HOP, N_BINS, N_CEP, SR
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from tools.naturalness.b2b_env10 import (
    D_B2B_FEAT,
    MODEL_NAMES,
    N_BINS_10,
    extract_b2b_features,
    fit_b2b_models,
    predict_utterance_log_envs,
)


def _make_tok(uid: str, phone_idx: int, ipa: str, pause_after: float = 0.0, dur_ms: float = 50.0):
    return {
        "utt_id": uid,
        "phone_idx": phone_idx,
        "ipa": ipa,
        "allophone": ipa,
        "stress": 1 if ipa == "æ" else None,
        "is_func": False,
        "word_idx": 0,
        "phone_in_word_idx": phone_idx,
        "word_n_phones": 3,
        "is_word_initial": phone_idx == 0,
        "is_word_final": phone_idx == 2,
        "is_phrase_final": phone_idx == 2,
        "is_utterance_final": phone_idx == 2,
        "is_in_phrase_final_word": phone_idx == 2,
        "cluster_len": 1,
        "pause_after_ms": pause_after,
        "dur_ms": dur_ms,
        "f0_med_st": 1.0,
        "f0_st_5": np.array([0.0, 0.5, 1.0, 1.2, 0.8]),
        "purity_ok": True,
    }


def test_extract_b2b_features_shape_and_sensitivity():
    p8 = {"a": np.ones(8), "s": -np.ones(8)}
    p16 = {"a": np.full(16, 2.0), "s": np.full(16, -2.0)}
    common = dict(
        prev_cls=8,
        next_cls=2,
        stress=1,
        pos_id=1,
        word_pos=2,
        is_func_word=False,
        is_coda=False,
        same_word_prev=True,
        same_word_next=True,
        dur_ms=75.0,
        f3_st=(-1.0, 0.0, 1.5),
        pause_prev_ms=0.0,
        pause_after_ms=0.0,
        prev_phone="a",
        next_phone="s",
        prev_base_ipa="a",
        next_base_ipa="s",
        is_phrase_final=False,
        is_utterance_final=False,
        is_in_phrase_final_word=True,
        pre_fortis=True,
        cluster_len=2,
        phone_in_word_idx=1,
        word_n_phones=3,
        p_end_proto8=p8,
        p_start_proto8=p8,
        p_end_proto16=p16,
        p_start_proto16=p16,
    )
    x1 = extract_b2b_features(**common)
    assert x1.shape == (D_B2B_FEAT,)
    assert np.all(np.isfinite(x1))

    changed = dict(common, next_phone="sil", next_base_ipa="sil", dur_ms=140.0, pre_fortis=False)
    x2 = extract_b2b_features(**changed)
    assert not np.allclose(x1, x2)


def test_b2b_fit_and_predict_four_models_end_to_end():
    rng = np.random.default_rng(123)
    seq = [("k", 0.0), ("æ", 0.0), ("t", 120.0)]
    tokens = []
    cep_list = []
    for u in range(12):
        uid = f"U{u:02d}"
        for pi, (ipa, pa) in enumerate(seq):
            dur = 45.0 + 3.0 * u
            tok = _make_tok(uid, pi, ipa, pause_after=pa, dur_ms=dur)
            tokens.append(tok)
            base_cep = rng.normal(0.0, 0.3, size=(N_BINS_10, N_CEP))
            base_cep[:, 0] = -1.5 + 0.05 * u if ipa == "æ" else -3.5
            base_cep[:, 1:6] += 0.4 if ipa == "æ" else -0.4
            cep_list.append(base_cep.astype(np.float16))

    cep10_all = np.stack(cep_list, axis=0)
    purity = np.ones(len(tokens), dtype=bool)
    bundle = fit_b2b_models(
        tokens,
        cep10_all,
        purity,
        ref_log_amp=-5.0,
        sil_cep64=np.zeros(N_CEP, dtype=np.float64),
        min_n_pns=4,
        min_n_ps=4,
        min_n_phone=4,
        k_max=4,
    )

    phones = [
        {"ipa": "k", "word_idx": 0, "phone_in_word_idx": 0, "word_n_phones": 3, "is_word_initial": True, "is_word_final": False, "cluster_len": 1, "pause_after_ms": 0.0, "is_func": False},
        {"ipa": "æ", "word_idx": 0, "phone_in_word_idx": 1, "word_n_phones": 3, "is_word_initial": False, "is_word_final": False, "stress": 1, "cluster_len": 1, "pause_after_ms": 0.0, "is_func": False},
        {"ipa": "t", "word_idx": 0, "phone_in_word_idx": 2, "word_n_phones": 3, "is_word_initial": False, "is_word_final": True, "cluster_len": 1, "pause_after_ms": 100.0, "is_func": False},
    ]
    spans = np.array([[4, 12], [12, 26], [26, 36]])
    n_fr = 42
    voiced = np.zeros(n_fr, dtype=bool)
    voiced[12:26] = True
    f0 = np.where(voiced, 180.0, 0.0)

    envs = predict_utterance_log_envs(phones, spans, f0, voiced, bundle, ref_f0=180.0)
    assert set(envs.keys()) == set(MODEL_NAMES)

    for m, env in envs.items():
        assert env.shape == (n_fr, N_BINS)
        assert np.all(np.isfinite(env))
        np.testing.assert_allclose(env[:4], -16.0)
        np.testing.assert_allclose(env[36:], -16.0)
        assert not np.allclose(env[12:26], -16.0)
        ctrl = LarynxControl(
            f0_hz=f0,
            voiced=voiced,
            log_env=env,
            bap=np.full((n_fr, 6), 0.25, dtype=np.float64),
            n_samples=n_fr * HOP,
            sr=SR,
            hop=HOP,
        )
        wav = synthesize_larynx_v2(ctrl, seed=42)
        assert wav.shape == (n_fr * HOP,) and np.all(np.isfinite(wav)) and float(np.max(np.abs(wav))) > 0.0
