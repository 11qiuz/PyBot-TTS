"""Unit tests for Stage P7 Track 3A: Cross-Phoneme Linear Eigen-Vocal-Tract Prior."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from exp_20_pybot_larynx import N_BAP, N_BINS, SR
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile, extract_clone_profile
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.multilingual.renderer import MandarinFrontend
from tools.naturalness.zh_nat_p6_bank import collect_p6_zh_excluded_texts, normalize_zh_cjk
from tools.naturalness.zh_p7_eigenvtract_prior import (
    AISHELL3_SUBSET_DIR,
    CEP_DIM,
    DEFAULT_PRIOR_PATH,
    EIGEN_PHONE_CLASSES,
    EIGEN_PRESETS,
    LSF_DIM,
    N_EIGEN_CLASSES,
    _P73AEigenPatch,
    _apply_3band_tilt_anchor,
    _compute_bandsplit_weights,
    _solve_eigenvtract_templates,
    align_events_to_buckets,
    apply_eigenvtract_spectral,
    classify_frames_acoustic,
    enroll_speaker_eigenvtract,
    fit_eigenvtract_prior_from_features,
    get_excluded_speakers_set,
    ipa_to_eigen_class,
    load_eigenvtract_prior,
)
from tools.naturalness.zh_p7_phase2_clone import build_same_domain_source_stats


def _make_synthetic_prior(n_spk: int = 36, seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    base_cep = rng.normal(0.0, 0.35, size=(N_EIGEN_CLASSES, CEP_DIM))
    base_lsf = np.linspace(0.18, 2.85, LSF_DIM)[None, :] + rng.normal(0.0, 0.04, size=(N_EIGEN_CLASSES, LSF_DIM))
    base_lsf = np.sort(np.clip(base_lsf, 0.05, np.pi - 0.05), axis=1)

    u_cep = rng.normal(0.0, 0.22, size=(6, N_EIGEN_CLASSES, CEP_DIM))
    u_lsf = rng.normal(0.0, 0.045, size=(6, N_EIGEN_CLASSES, LSF_DIM))
    z = rng.normal(0.0, 1.0, size=(n_spk, 6))

    spk_cep = base_cep[None, :, :] + np.einsum("sr,rkd->skd", z, u_cep) + rng.normal(0.0, 0.02, size=(n_spk, N_EIGEN_CLASSES, CEP_DIM))
    spk_lsf = base_lsf[None, :, :] + np.einsum("sr,rkd->skd", z, u_lsf) + rng.normal(0.0, 0.005, size=(n_spk, N_EIGEN_CLASSES, LSF_DIM))
    spk_lsf = np.sort(np.clip(spk_lsf, 0.02, np.pi - 0.02), axis=2)
    spk_cnt = np.full((n_spk, N_EIGEN_CLASSES), 40.0, dtype=np.float64)

    feat_mu = rng.normal(0.0, 1.0, size=(N_EIGEN_CLASSES, 14))
    feat_var = np.full((N_EIGEN_CLASSES, 14), 0.65, dtype=np.float64)
    return fit_eigenvtract_prior_from_features(
        spk_cep,
        spk_lsf,
        spk_cnt,
        feat_mu,
        feat_var,
        speaker_ids=[f"SYN{i:04d}" for i in range(n_spk)],
        n_components=8,
    )


def test_ipa_and_event_bucket_alignment() -> None:
    assert ipa_to_eigen_class("a") == 0
    assert ipa_to_eigen_class("ɑ") == 1
    assert ipa_to_eigen_class("o") == 2
    assert ipa_to_eigen_class("ɤ") == 3
    assert ipa_to_eigen_class("ə") == 4
    assert ipa_to_eigen_class("ɛ") == 5
    assert ipa_to_eigen_class("i") == 6
    assert ipa_to_eigen_class("y") == 7
    assert ipa_to_eigen_class("u") == 8
    assert ipa_to_eigen_class("ɚ") == 9
    assert ipa_to_eigen_class("ɻ̩") == 9
    assert ipa_to_eigen_class("ɹ̩") == 9
    assert ipa_to_eigen_class("j") == 10
    assert ipa_to_eigen_class("w") == 11
    assert ipa_to_eigen_class("ŋ") == 12
    assert ipa_to_eigen_class("ɻ") == 13

    fe = MandarinFrontend()
    evs, f0, v = fe.plan_run("今天天气真好，二胡真好听。", base_f0_hz=135.0)
    hard, soft = align_events_to_buckets(evs, len(f0))
    assert hard.shape == (len(f0),)
    assert soft.shape == (len(f0), N_EIGEN_CLASSES)
    assert np.all((hard >= 0) & (hard < N_EIGEN_CLASSES))
    assert np.allclose(np.sum(soft, axis=1), 1.0, atol=1e-6)

    # Empty events fallback stays deterministic
    fb = np.full(12, 6, dtype=np.int32)
    h_fb, s_fb = align_events_to_buckets((), 12, fallback_classes=fb)
    assert np.array_equal(h_fb, fb)
    assert np.allclose(s_fb[:, 6], 1.0)


def test_missing_class_linear_prediction_beats_naive_mean() -> None:
    prior = _make_synthetic_prior(n_spk=40, seed=101)
    rng = np.random.default_rng(999)
    z_true = np.array([1.4, -0.9, 0.7, -0.5, 0.3, -0.2, 0.0, 0.0])
    true_full = prior["mu_0"] + np.einsum("r,rkd->kd", z_true, prior["u_basis"])
    true_cep = true_full[:, :CEP_DIM]
    true_lsf = np.sort(np.clip(true_full[:, CEP_DIM:], 0.02, np.pi - 0.02), axis=1)

    heldout = [6, 8, 1]  # i, u, open-back ɑ
    obs_cnt = np.full(N_EIGEN_CLASSES, 50.0, dtype=np.float64)
    obs_cnt[heldout] = 0.0
    obs_cep = true_cep + rng.normal(0.0, 0.015, size=true_cep.shape)
    obs_lsf = true_lsf + rng.normal(0.0, 0.004, size=true_lsf.shape)
    obs_cep[heldout] = 0.0
    obs_lsf[heldout] = 0.0

    solved = _solve_eigenvtract_templates(obs_cep, obs_lsf, obs_cnt, prior)
    pred_cep = solved["class_cep64"][heldout]
    pred_lsf = solved["class_lsf48"][heldout]

    obs_mask = obs_cnt > 0
    naive_spk_cep = np.broadcast_to(np.mean(obs_cep[obs_mask], axis=0), pred_cep.shape)
    naive_spk_lsf = np.broadcast_to(np.mean(obs_lsf[obs_mask], axis=0), pred_lsf.shape)
    naive_pop_cep = prior["mu_0"][heldout, :CEP_DIM]
    naive_pop_lsf = prior["mu_0"][heldout, CEP_DIM:]

    mse_eig_cep = float(np.mean((pred_cep - true_cep[heldout]) ** 2))
    mse_spk_cep = float(np.mean((naive_spk_cep - true_cep[heldout]) ** 2))
    mse_pop_cep = float(np.mean((naive_pop_cep - true_cep[heldout]) ** 2))
    assert mse_eig_cep < mse_spk_cep * 0.35
    assert mse_eig_cep < mse_pop_cep * 0.35

    mse_eig_lsf = float(np.mean((pred_lsf - true_lsf[heldout]) ** 2))
    mse_spk_lsf = float(np.mean((naive_spk_lsf - true_lsf[heldout]) ** 2))
    mse_pop_lsf = float(np.mean((naive_pop_lsf - true_lsf[heldout]) ** 2))
    assert mse_eig_lsf < mse_spk_lsf * 0.35
    assert mse_eig_lsf < mse_pop_lsf * 0.35


def test_real_prior_missing_class_prediction_beats_naive_mean() -> None:
    if not DEFAULT_PRIOR_PATH.is_file():
        pytest.skip(f"Offline prior not built yet at {DEFAULT_PRIOR_PATH}")
    from tools.naturalness.zh_nat_p6_bank import _read_24k_pcm
    from tools.naturalness.zh_p7_highorder_clone import OUT_ROOT, _materialize_p7_refs

    prior = load_eigenvtract_prior(DEFAULT_PRIOR_PATH)
    ref_map = _materialize_p7_refs(OUT_ROOT)
    wavs = [_read_24k_pcm(p)[0] for p in ref_map["welt"]]
    tgt_prof = extract_clone_profile(wavs, name="test_real_welt", profile_id="test_real_welt", orig_sr_hint=SR)
    mdl = enroll_speaker_eigenvtract(wavs, tgt_prof, prior)

    # Mask out 3 vowel classes (a, i, u) and verify Eigen-Vocal-Tract beats BOTH naive speaker mean and corpus mean
    heldout = [0, 6, 8]
    obs_cnt = mdl["class_obs_counts"].copy()
    obs_cep = mdl["class_cep64_obs"].copy()
    obs_lsf = mdl["class_lsf48_obs"].copy()
    obs_cnt[heldout] = 0.0
    solved = _solve_eigenvtract_templates(obs_cep, obs_lsf, obs_cnt, prior)

    obs_mask = obs_cnt > 0
    naive_spk_cep = np.broadcast_to(np.mean(obs_cep[obs_mask], axis=0), (len(heldout), CEP_DIM))
    naive_spk_lsf = np.broadcast_to(np.mean(obs_lsf[obs_mask], axis=0), (len(heldout), LSF_DIM))
    naive_pop_cep = prior["mu_0"][heldout, :CEP_DIM]
    naive_pop_lsf = prior["mu_0"][heldout, CEP_DIM:]
    mse_eig_cep = float(np.mean((solved["class_cep64"][heldout] - mdl["class_cep64_obs"][heldout]) ** 2))
    mse_spk_cep = float(np.mean((naive_spk_cep - mdl["class_cep64_obs"][heldout]) ** 2))
    mse_pop_cep = float(np.mean((naive_pop_cep - mdl["class_cep64_obs"][heldout]) ** 2))
    mse_eig_lsf = float(np.mean((solved["class_lsf48"][heldout] - mdl["class_lsf48_obs"][heldout]) ** 2))
    mse_spk_lsf = float(np.mean((naive_spk_lsf - mdl["class_lsf48_obs"][heldout]) ** 2))
    mse_pop_lsf = float(np.mean((naive_pop_lsf - mdl["class_lsf48_obs"][heldout]) ** 2))
    assert mse_eig_cep < mse_spk_cep and mse_eig_cep < mse_pop_cep
    assert mse_eig_lsf < mse_spk_lsf and mse_eig_lsf < mse_pop_lsf


def test_prior_artifact_allow_pickle_false_size_and_zero_leakage() -> None:
    if not DEFAULT_PRIOR_PATH.is_file():
        pytest.skip(f"Offline prior not built yet at {DEFAULT_PRIOR_PATH}")

    size_mb = DEFAULT_PRIOR_PATH.stat().st_size / (1024.0 * 1024.0)
    assert 0.01 < size_mb < 3.0

    # Strict allow_pickle=False enforcement & zero object arrays
    with np.load(DEFAULT_PRIOR_PATH, allow_pickle=False) as d:
        for k in d.files:
            assert d[k].dtype != object

    prior = load_eigenvtract_prior(DEFAULT_PRIOR_PATH)
    assert prior["runtime_neural_weights_mb"] == 0.0
    assert prior["n_classes"] == N_EIGEN_CLASSES
    assert prior["n_speakers"] >= 40
    assert len(prior["class_names"]) == N_EIGEN_CLASSES

    excl_spks = get_excluded_speakers_set()
    for spk in prior["speaker_ids"]:
        low = spk.strip().lower()
        assert low not in excl_spks
        assert low not in {"ssb0073", "ssb0005", "ssb0139", "ssb0966", "ssb0502", "welt", "sparkle"}

    mf_p = AISHELL3_SUBSET_DIR / "manifest_verified.json"
    if mf_p.is_file():
        import json
        excl_texts = collect_p6_zh_excluded_texts()
        mf = json.loads(mf_p.read_text(encoding="utf-8"))
        for it in mf.get("items", []):
            assert normalize_zh_cjk(it.get("hanzi", "")) not in excl_texts


def _synth_voiced_test_wav(f0_hz: float = 120.0, dur_s: float = 1.6) -> np.ndarray:
    t = np.arange(int(SR * dur_s), dtype=np.float64) / SR
    sig = np.zeros_like(t)
    for k in range(1, 95):
        fk = k * f0_hz
        if fk >= SR * 0.45:
            break
        amp = 1.0 / (k ** 1.15)
        f_gain = 1.0 + 1.5 * np.exp(-0.5 * ((fk - 500.0) / 180.0) ** 2) + 1.2 * np.exp(-0.5 * ((fk - 1600.0) / 300.0) ** 2)
        sig += amp * f_gain * np.sin(2.0 * np.pi * fk * t)
    sig *= 0.15 / max(1e-6, float(np.sqrt(np.mean(sig * sig))))
    return sig


def test_enroll_and_apply_identity_power_and_patch_composition() -> None:
    prior = load_eigenvtract_prior(DEFAULT_PRIOR_PATH) if DEFAULT_PRIOR_PATH.is_file() else _make_synthetic_prior()
    wav_tgt = _synth_voiced_test_wav(115.0, dur_s=1.8)
    tgt_prof = extract_clone_profile([wav_tgt], name="test_tgt", profile_id="test_tgt_115", orig_sr_hint=SR)
    tgt_model = enroll_speaker_eigenvtract([wav_tgt], tgt_prof, prior)
    assert tgt_model["class_cep64"].shape == (N_EIGEN_CLASSES, CEP_DIM)
    assert tgt_model["class_lsf48"].shape == (N_EIGEN_CLASSES, LSF_DIM)
    assert np.all(np.isfinite(tgt_model["class_cep64"]))
    assert np.all(np.isfinite(tgt_model["class_lsf48"]))

    fe = MandarinFrontend()
    evs, f0_hz, voiced = fe.plan_run("今天天气真好。", base_f0_hz=140.0)
    n_fr = len(f0_hz)
    rng = np.random.default_rng(7)
    raw_env = -3.0 - 0.004 * np.arange(N_BINS)[None, :] + rng.normal(0.0, 0.12, size=(n_fr, N_BINS))
    v_mask = voiced & (f0_hz > 40.0)
    raw_v = raw_env[v_mask]

    src_prof = extract_clone_profile([_synth_voiced_test_wav(145.0, dur_s=1.8)], name="test_src", profile_id="test_src_145", orig_sr_hint=SR)
    src_stats = {
        "bank_name": "test_src_bank",
        "env": raw_v[:120].copy(),
        "h_voc": np.zeros(N_BINS, dtype=np.float64),
        "prof": src_prof,
        "f0_med_hz": float(src_prof.f0_median_hz),
        "f1_med_hz": float(src_prof.f1_median_hz),
        "f2_med_hz": float(src_prof.f2_median_hz),
        "f3_med_hz": float(src_prof.f3_median_hz),
    }

    # strength=0 exact identity
    out_id = apply_eigenvtract_spectral(raw_v, evs, v_mask, src_stats, tgt_model, strength=0.0)
    assert np.allclose(out_id, raw_v, atol=1e-12)

    # strength=0.90 finite & power-preserving
    out_conv = apply_eigenvtract_spectral(raw_v, evs, v_mask, src_stats, tgt_model, strength=0.90)
    assert out_conv.shape == raw_v.shape
    assert np.all(np.isfinite(out_conv))
    pre_pwr = np.sum(np.exp(2.0 * raw_v), axis=1)
    post_pwr = np.sum(np.exp(2.0 * out_conv), axis=1)
    assert np.allclose(pre_pwr, post_pwr, rtol=1e-3)
    assert float(np.mean(np.abs(out_conv - raw_v))) > 1e-3

    # _P73AEigenPatch respects clone_f0=False and sets p73a_eigenvtract when clone_f0=True
    from exp_20_pybot_larynx.clone import xling_profile as _xp

    ctrl = LarynxControl(
        f0_hz=f0_hz.copy(),
        voiced=voiced.copy(),
        log_env=raw_env.copy(),
        bap=np.full((n_fr, N_BAP), 0.15, dtype=np.float64),
        glottal_tilt_db_per_oct=np.zeros(n_fr, dtype=np.float64),
        rd=np.ones(n_fr, dtype=np.float64),
    )

    def _fake_real_fn(c, *args, **kwargs):
        return c.copy(), None, {"fake": True}

    with patch.object(_xp, "apply_xling_clone_to_control", _fake_real_fn):
        with _P73AEigenPatch(src_stats, tgt_model):
            c_off, _, meta_off = _xp.apply_xling_clone_to_control(ctrl, evs, tgt_prof, clone_f0=False, strength=0.9)
            assert np.allclose(c_off.log_env, raw_env, atol=1e-12)
            assert "p73a_eigenvtract" not in meta_off

            c_on, _, meta_on = _xp.apply_xling_clone_to_control(ctrl, evs, tgt_prof, clone_f0=True, strength=0.9)
            assert meta_on.get("p73a_eigenvtract") is True
            assert np.allclose(c_on.rd, ctrl.rd, atol=1e-12)
            assert np.allclose(c_on.f0_hz, ctrl.f0_hz, atol=1e-12)
            assert not np.allclose(c_on.log_env[v_mask], raw_env[v_mask])


def test_bandsplit_presets_weights_identity_and_power() -> None:
    assert EIGEN_PRESETS == ("default", "bandsplit_crisp", "bandsplit_hi", "natural_smooth")
    freqs = np.fft.rfftfreq(1024, 1.0 / SR)
    for preset in ("bandsplit_crisp", "bandsplit_hi"):
        w_lsf, w_res, _ = _compute_bandsplit_weights(preset, 0.90, n_lsf=LSF_DIM, freqs=freqs)
        assert w_lsf.shape == (LSF_DIM,)
        assert w_res.shape == (len(freqs),)
        assert np.all(np.diff(w_lsf) >= -1e-12)
        assert np.all(np.diff(w_res) >= -1e-12)
        assert float(np.mean(w_lsf[:9])) < 0.55 * float(np.mean(w_lsf[14:]))
        assert float(np.mean(w_res[freqs <= 1400.0])) < 0.55 * float(np.mean(w_res[freqs >= 2200.0]))

    with pytest.raises(ValueError):
        _compute_bandsplit_weights("unknown_preset", 0.90)

    prior = _make_synthetic_prior()
    wav_tgt = _synth_voiced_test_wav(112.0, dur_s=1.6)
    tgt_prof = extract_clone_profile([wav_tgt], name="test_bs", profile_id="test_bs", orig_sr_hint=SR)
    tgt_model = enroll_speaker_eigenvtract([wav_tgt], tgt_prof, prior)
    fe = MandarinFrontend()
    evs, f0_hz, voiced = fe.plan_run("今天天气真好，我们散步吧。", base_f0_hz=138.0)
    n_fr = len(f0_hz)
    rng = np.random.default_rng(19)
    raw_env = -3.0 - 0.004 * np.arange(N_BINS)[None, :] + rng.normal(0.0, 0.10, size=(n_fr, N_BINS))
    v_mask = voiced & (f0_hz > 40.0)
    raw_v = raw_env[v_mask]
    src_prof = extract_clone_profile([_synth_voiced_test_wav(145.0, dur_s=1.6)], name="src_bs", profile_id="src_bs", orig_sr_hint=SR)
    src_stats = {
        "bank_name": "test_bs_bank",
        "env": raw_v[:120].copy(),
        "h_voc": np.zeros(N_BINS, dtype=np.float64),
        "prof": src_prof,
        "f0_med_hz": float(src_prof.f0_median_hz),
        "f1_med_hz": float(src_prof.f1_median_hz),
        "f2_med_hz": float(src_prof.f2_median_hz),
        "f3_med_hz": float(src_prof.f3_median_hz),
    }

    pre_pwr = np.sum(np.exp(2.0 * raw_v), axis=1)
    for preset in ("bandsplit_crisp", "bandsplit_hi"):
        out_id = apply_eigenvtract_spectral(raw_v, evs, v_mask, src_stats, tgt_model, strength=0.0, preset=preset)
        assert np.allclose(out_id, raw_v, atol=1e-12)
        out_bs = apply_eigenvtract_spectral(raw_v, evs, v_mask, src_stats, tgt_model, strength=0.90, preset=preset)
        assert out_bs.shape == raw_v.shape
        assert np.all(np.isfinite(out_bs))
        assert np.allclose(pre_pwr, np.sum(np.exp(2.0 * out_bs), axis=1), rtol=1e-3)

    from exp_20_pybot_larynx.clone import xling_profile as _xp
    ctrl = LarynxControl(
        f0_hz=f0_hz.copy(),
        voiced=voiced.copy(),
        log_env=raw_env.copy(),
        bap=np.full((n_fr, N_BAP), 0.15, dtype=np.float64),
        glottal_tilt_db_per_oct=np.zeros(n_fr, dtype=np.float64),
        rd=np.ones(n_fr, dtype=np.float64),
    )
    with patch.object(_xp, "apply_xling_clone_to_control", lambda c, *a, **kw: (c.copy(), None, {})):
        with _P73AEigenPatch(src_stats, tgt_model, preset="bandsplit_crisp"):
            _, _, meta = _xp.apply_xling_clone_to_control(ctrl, evs, tgt_prof, clone_f0=True, strength=0.9)
            assert meta.get("p73a_preset") == "bandsplit_crisp"


def test_natural_smooth_tilt_anchor_identity_power_and_bap() -> None:
    from exp_20_pybot_larynx.clone.profile import normalize_env_shared_band
    from exp_20_pybot_larynx.clone import xling_profile as _xp

    freqs = np.fft.rfftfreq(1024, 1.0 / SR)
    m_lo = (freqs >= 100.0) & (freqs <= 1200.0)
    m_hi = (freqs >= 2800.0) & (freqs <= 7500.0)

    # Synthetic dark target vs bright input (+0.65 Np excess hi-lo tilt)
    tgt_mean = -0.00055 * freqs
    tgt_mean = normalize_env_shared_band(tgt_mean[None, :], freqs)[0]
    y_bright = normalize_env_shared_band((tgt_mean + 0.65 * (freqs / 7500.0))[None, :].repeat(20, axis=0), freqs)
    y_anchored = _apply_3band_tilt_anchor(y_bright, tgt_mean, strength=0.90, freqs=freqs)
    y_norm = np.mean(normalize_env_shared_band(y_anchored, freqs), axis=0)
    hi_lo_err = abs((float(np.mean(y_norm[m_hi])) - float(np.mean(y_norm[m_lo]))) - (float(np.mean(tgt_mean[m_hi])) - float(np.mean(tgt_mean[m_lo]))))
    assert hi_lo_err < 0.12

    prior = _make_synthetic_prior()
    wav_tgt = _synth_voiced_test_wav(105.0, dur_s=1.6)
    tgt_prof = extract_clone_profile([wav_tgt], name="test_ns", profile_id="test_ns_105", orig_sr_hint=SR)
    tgt_model = enroll_speaker_eigenvtract([wav_tgt], tgt_prof, prior)
    fe = MandarinFrontend()
    evs, f0_hz, voiced = fe.plan_run("今天天气真好，我们散步吧。", base_f0_hz=110.0)
    n_fr = len(f0_hz)
    rng = np.random.default_rng(29)
    raw_env = -2.0 - 0.0002 * freqs[None, :] + rng.normal(0.0, 0.08, size=(n_fr, N_BINS))
    v_mask = voiced & (f0_hz > 40.0)
    raw_v = raw_env[v_mask]
    src_prof = extract_clone_profile([_synth_voiced_test_wav(110.0, dur_s=1.6)], name="src_ns", profile_id="src_ns", orig_sr_hint=SR)
    src_stats = {
        "bank_name": "test_ns_bank",
        "env": raw_v[:120].copy(),
        "h_voc": np.zeros(N_BINS, dtype=np.float64),
        "prof": src_prof,
        "f0_med_hz": float(src_prof.f0_median_hz),
        "f1_med_hz": float(src_prof.f1_median_hz),
        "f2_med_hz": float(src_prof.f2_median_hz),
        "f3_med_hz": float(src_prof.f3_median_hz),
    }

    # strength=0 exact identity
    out_id = apply_eigenvtract_spectral(raw_v, evs, v_mask, src_stats, tgt_model, strength=0.0, preset="natural_smooth")
    assert np.allclose(out_id, raw_v, atol=1e-12)

    # strength=0.90 finite, power-preserving, and |hi_lo_err| < 0.20 Np on realistic +0.65 Np glare
    # (uses high-F0 source/target so vocoder bass bias isn't added in direct spectral check)
    tgt_prof_hi = extract_clone_profile([_synth_voiced_test_wav(180.0, dur_s=1.6)], name="test_ns_hi", profile_id="test_ns_180", orig_sr_hint=SR)
    tgt_model_hi = enroll_speaker_eigenvtract([_synth_voiced_test_wav(180.0, dur_s=1.6)], tgt_prof_hi, prior)
    rng = np.random.default_rng(29)
    raw_bright = np.clip(
        normalize_env_shared_band(
            (tgt_model_hi["env_mean"] + 0.65 * (freqs / 7500.0))[None, :] + rng.normal(0.0, 0.05, size=(n_fr, N_BINS)),
            freqs,
        )
        - 3.5,
        -14.0,
        2.0,
    )
    raw_vb = raw_bright[v_mask]
    src_stats_b = {**src_stats, "env": raw_vb[:120].copy()}
    out_ns = apply_eigenvtract_spectral(raw_vb, evs, v_mask, src_stats_b, tgt_model_hi, strength=0.90, preset="natural_smooth")
    assert np.all(np.isfinite(out_ns))
    pre_pwr = np.sum(np.exp(2.0 * raw_vb), axis=1)
    assert np.allclose(pre_pwr, np.sum(np.exp(2.0 * out_ns), axis=1), rtol=1e-3)
    out_mean = np.mean(normalize_env_shared_band(out_ns, freqs), axis=0)
    tgt_em = tgt_model_hi["env_mean"]
    err_ns = abs((float(np.mean(out_mean[m_hi])) - float(np.mean(out_mean[m_lo]))) - (float(np.mean(tgt_em[m_hi])) - float(np.mean(tgt_em[m_lo]))))
    assert err_ns < 0.12

    # Dark low-F0 (<145 Hz) BAP[2:] damping and zero-mean glottal tilt under _P73AEigenPatch(..., preset="natural_smooth")
    ctrl = LarynxControl(
        f0_hz=f0_hz.copy(),
        voiced=voiced.copy(),
        log_env=raw_bright.copy(),
        bap=np.full((n_fr, N_BAP), 0.30, dtype=np.float64),
        glottal_tilt_db_per_oct=np.full(n_fr, 1.22, dtype=np.float64),
        rd=np.ones(n_fr, dtype=np.float64),
    )
    with patch.object(_xp, "apply_xling_clone_to_control", lambda c, *a, **kw: (c.copy(), None, {})):
        with _P73AEigenPatch(src_stats, tgt_model, blend_bap=False, preset="natural_smooth"):
            c_ns, _, meta_ns = _xp.apply_xling_clone_to_control(ctrl, evs, tgt_prof, clone_f0=True, strength=1.0)
            assert meta_ns.get("p73a_preset") == "natural_smooth"
            assert np.allclose(c_ns.bap[v_mask, :2], 0.30, atol=1e-12)
            assert np.allclose(c_ns.bap[v_mask, 2:], 0.30 * 0.82, atol=1e-6)
            assert abs(float(np.mean(c_ns.glottal_tilt_db_per_oct[v_mask]))) < 1e-6
