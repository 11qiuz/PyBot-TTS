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
    _AW2,
    _BANDSPLIT_CFG,
    _P73AEigenPatch,
    _a_weight_sq,
    _apply_3band_tilt_anchor,
    _compute_bandsplit_weights,
    _solve_eigenvtract_templates,
    _uv_centroid_hz,
    align_events_to_buckets,
    apply_eigenvtract_spectral,
    apply_eigenvtract_unvoiced,
    apply_eigenvtract_unvoiced_ltas3b,
    apply_eigenvtract_unvoiced_traj,
    apply_micro_prosody_and_breathy_tail,
    apply_voiced_bap_hi_transfer,
    apply_voiced_cep_std_restore,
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
    assert EIGEN_PRESETS == (
        "default",
        "bandsplit_crisp",
        "bandsplit_hi",
        "natural_smooth",
        "natural_smooth_aw",
        "manifold_balanced",
        "manifold_hi",
        "clean_traj",
        "manifold_traj",
    )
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


def test_a_weighting_manifold_presets_identity_power_bap_and_zero_ml() -> None:
    from exp_20_pybot_larynx.clone import xling_profile as _xp
    from exp_20_pybot_larynx.clone.profile import normalize_env_shared_band
    import tools.naturalness.zh_p7_eigenvtract_prior as _mod_a

    # 1. Zero ML imports check
    src_txt = Path(_mod_a.__file__).read_text(encoding="utf-8")
    for line in src_txt.splitlines():
        st = line.strip()
        if st.startswith(("import ", "from ")):
            for ml_mod in ("torch", "torchaudio", "onnxruntime", "transformers", "safetensors", "tensorflow"):
                assert f" {ml_mod}" not in f" {st}" and f"from {ml_mod}" not in st

    # 2. _AW2 normalized to 1.0 at 1000 Hz
    assert abs(float(_a_weight_sq(np.array([1000.0]))[0]) - 1.0) < 1e-12
    assert _AW2.shape == (N_BINS,)
    assert float(_AW2[0]) == 0.0
    assert float(np.max(_AW2)) > 1.0

    # 3. manifold_balanced & manifold_hi: strength=0 identity, finite output, A-weighted energy norm, BAP & tilt
    prior = _make_synthetic_prior()
    wav_tgt = _synth_voiced_test_wav(110.0, dur_s=1.6)
    tgt_prof = extract_clone_profile([wav_tgt], name="test_man", profile_id="test_man", orig_sr_hint=SR)
    tgt_model = enroll_speaker_eigenvtract([wav_tgt], tgt_prof, prior)
    assert tgt_model["uv_env_pool"].ndim == 2 and tgt_model["uv_env_pool"].shape[1] == N_BINS
    assert tgt_model["pool_f_mel24"].shape == (len(tgt_model["env"]), 24)
    assert tgt_model["bap_pool_full"].shape == tgt_model["bap_pool"].shape
    assert np.allclose(tgt_model["bap_pool"], np.clip(0.50 * tgt_model["bap_pool_full"], 0.004, 0.985))

    # Verify bap_pool_full captures full 1.0-scale high-band aperiodicity (> 0.6 on noisy high-band voiced clip)
    rng_bap = np.random.default_rng(12)
    from scipy.signal import butter, sosfilt
    sos_hi = butter(4, 4200.0 / (0.5 * SR), btype="highpass", output="sos")
    hf_noise = sosfilt(sos_hi, rng_bap.normal(0.0, 0.08, size=len(wav_tgt)))
    wav_hf_aper = wav_tgt + hf_noise
    m_aper = enroll_speaker_eigenvtract([wav_hf_aper], tgt_prof, prior)
    assert float(np.mean(m_aper["bap_pool_full"][:, 4:])) > 0.60

    fe = MandarinFrontend()
    evs, f0_hz, voiced = fe.plan_run("今天天气真好，我们散步吧。", base_f0_hz=118.0)
    n_fr = len(f0_hz)
    freqs = np.fft.rfftfreq(1024, 1.0 / SR)
    rng = np.random.default_rng(42)
    raw_env = normalize_env_shared_band(-0.0004 * freqs[None, :] + rng.normal(0.0, 0.08, size=(n_fr, N_BINS)), freqs) - 3.0
    v_mask = voiced & (f0_hz > 40.0)
    raw_v = raw_env[v_mask]
    src_prof = extract_clone_profile([_synth_voiced_test_wav(125.0, dur_s=1.6)], name="src_man", profile_id="src_man", orig_sr_hint=SR)
    src_stats = {
        "bank_name": "test_man_bank",
        "env": raw_v[:120].copy(),
        "h_voc": np.zeros(N_BINS, dtype=np.float64),
        "prof": src_prof,
        "f0_med_hz": float(src_prof.f0_median_hz),
        "f1_med_hz": float(src_prof.f1_median_hz),
        "f2_med_hz": float(src_prof.f2_median_hz),
        "f3_med_hz": float(src_prof.f3_median_hz),
    }

    assert _BANDSPLIT_CFG["manifold_balanced"]["env_w_lo"] == 0.0
    assert _BANDSPLIT_CFG["manifold_balanced"]["bap_w"] == 0.0
    aw_pre = np.sum(np.exp(2.0 * raw_v) * _AW2[None, :], axis=1)
    for preset in ("natural_smooth_aw", "manifold_balanced", "manifold_hi"):
        out_id = apply_eigenvtract_spectral(raw_v, evs, v_mask, src_stats, tgt_model, strength=0.0, preset=preset)
        assert np.allclose(out_id, raw_v, atol=1e-12)
        out_m = apply_eigenvtract_spectral(raw_v, evs, v_mask, src_stats, tgt_model, strength=0.90, preset=preset)
        assert out_m.shape == raw_v.shape
        assert np.all(np.isfinite(out_m))
        aw_post = np.sum(np.exp(2.0 * out_m) * _AW2[None, :], axis=1)
        assert np.allclose(aw_pre, aw_post, rtol=1e-3)

    ctrl = LarynxControl(
        f0_hz=f0_hz.copy(),
        voiced=voiced.copy(),
        log_env=raw_env.copy(),
        bap=np.full((n_fr, N_BAP), 0.35, dtype=np.float64),
        glottal_tilt_db_per_oct=np.full(n_fr, 1.15, dtype=np.float64),
        rd=np.ones(n_fr, dtype=np.float64),
    )
    with patch.object(_xp, "apply_xling_clone_to_control", lambda c, *a, **kw: (c.copy(), None, {})):
        for p_chk in ("natural_smooth_aw", "manifold_balanced"):
            with _P73AEigenPatch(src_stats, tgt_model, blend_bap=True, preset=p_chk):
                c_m, _, meta_m = _xp.apply_xling_clone_to_control(ctrl, evs, tgt_prof, clone_f0=True, strength=1.0)
                assert meta_m.get("p73a_preset") == p_chk
                assert abs(float(np.mean(c_m.glottal_tilt_db_per_oct[v_mask]))) < 1e-6
                assert np.allclose(c_m.bap[v_mask, 0], 0.35, atol=1e-12)
                assert not np.allclose(c_m.bap[v_mask, 1:], 0.35)
                # Confirm dark low-F0 (<145 Hz) 0.82x damping on bap[v_mask, 2:] relative to blend_bap=False unscaled vs scaled
        with _P73AEigenPatch(src_stats, tgt_model, blend_bap=False, preset="manifold_balanced"):
            c_nd, _, _ = _xp.apply_xling_clone_to_control(ctrl, evs, tgt_prof, clone_f0=True, strength=1.0)
            assert np.allclose(c_nd.bap[v_mask, :2], 0.35, atol=1e-12)
            assert np.allclose(c_nd.bap[v_mask, 2:], 0.35 * 0.82, atol=1e-6)


def test_unvoiced_manifold_centroid_preservation_and_pause_invariance() -> None:
    from exp_20_pybot_larynx.clone.profile import log_env_to_mel_dct, normalize_env_shared_band
    from exp_20_pybot_larynx.multilingual.schema import PhoneEvent

    freqs = np.fft.rfftfreq(1024, 1.0 / SR)
    rng = np.random.default_rng(77)

    # Build target unvoiced pool with distinct /s/ (~6.8 kHz) and /sh/ (~3.2 kHz) spectral clusters
    s_shape = -5.5 + 3.2 * np.exp(-0.5 * ((freqs - 6800.0) / 1100.0) ** 2)
    sh_shape = -5.5 + 3.2 * np.exp(-0.5 * ((freqs - 3200.0) / 900.0) ** 2)
    uv_raw = np.vstack([
        s_shape[None, :] + rng.normal(0.0, 0.08, size=(20, N_BINS)),
        sh_shape[None, :] + rng.normal(0.0, 0.08, size=(20, N_BINS)),
    ])
    uv_pool = normalize_env_shared_band(uv_raw, freqs)
    uv_mel16 = log_env_to_mel_dct(uv_pool, n_dim=48, sr=SR)[:, 1:17]
    tgt_uv_model = {
        "uv_env_pool": uv_pool,
        "uv_mel16": uv_mel16,
        "uv_mel16_mu": np.mean(uv_mel16, axis=0),
        "uv_mel16_sd": np.maximum(np.std(uv_mel16, axis=0), 0.05),
        "uv_centroid_hz": _uv_centroid_hz(uv_pool),
        "uv_env_mean": np.mean(uv_pool, axis=0),
    }

    # Construct 60 frames: [0:15]=voiced, [15:25]=pause, [25:35]=silence(-15 Np), [35:48]=active /s/, [48:60]=active /sh/
    n_fr = 60
    ctrl_env = np.full((n_fr, N_BINS), -15.0, dtype=np.float64)
    ctrl_env[:15] = -3.0 - 0.0005 * freqs[None, :]
    ctrl_env[15:25] = -10.5 + rng.normal(0.0, 0.05, size=(10, N_BINS))  # pause frame slightly above -11
    ctrl_env[35:48] = s_shape[None, :] + 0.5 + rng.normal(0.0, 0.05, size=(13, N_BINS))
    ctrl_env[48:60] = sh_shape[None, :] + 0.5 + rng.normal(0.0, 0.05, size=(12, N_BINS))

    v_mask = np.zeros(n_fr, dtype=bool)
    v_mask[:15] = True
    evs = [
        PhoneEvent(ipa="a", allophone="a", lang="zh", phone_key="zh:a", prosody_tag=0, start_fr=0, end_fr=15, is_pause=False),
        PhoneEvent(ipa="sp", allophone="sp", lang="zh", phone_key="zh:sp", prosody_tag=0, start_fr=15, end_fr=25, is_pause=True),
        PhoneEvent(ipa="s", allophone="s", lang="zh", phone_key="zh:s", prosody_tag=0, start_fr=35, end_fr=48, is_pause=False),
        PhoneEvent(ipa="ʂ", allophone="ʂ", lang="zh", phone_key="zh:ʂ", prosody_tag=0, start_fr=48, end_fr=60, is_pause=False),
    ]

    # strength=0 exact identity
    out_id = apply_eigenvtract_unvoiced(ctrl_env, evs, v_mask, tgt_uv_model, strength=0.0, uv_alpha=0.85)
    assert np.allclose(out_id, ctrl_env, atol=1e-12)

    out_uv = apply_eigenvtract_unvoiced(ctrl_env, evs, v_mask, tgt_uv_model, strength=0.90, uv_alpha=0.85)
    assert np.all(np.isfinite(out_uv))
    # Voiced, pause, and silent frames remain bit-exact untouched
    assert np.array_equal(out_uv[:15], ctrl_env[:15])
    assert np.array_equal(out_uv[15:25], ctrl_env[15:25])
    assert np.array_equal(out_uv[25:35], ctrl_env[25:35])
    # Active /s/ & /sh/ frames preserve A-weighted power & >= 1800 Hz centroid separation
    assert np.allclose(
        np.sum(np.exp(2.0 * ctrl_env[35:]) * _AW2[None, :], axis=1),
        np.sum(np.exp(2.0 * out_uv[35:]) * _AW2[None, :], axis=1),
        rtol=1e-3,
    )
    s_cent_med = float(np.median(_uv_centroid_hz(out_uv[35:48])))
    sh_cent_med = float(np.median(_uv_centroid_hz(out_uv[48:60])))
    assert (s_cent_med - sh_cent_med) >= 1800.0

    # Also verify apply_eigenvtract_unvoiced_ltas3b (natural_smooth_aw)
    out_l0 = apply_eigenvtract_unvoiced_ltas3b(ctrl_env, evs, v_mask, tgt_uv_model, strength=0.0, uv_ltas_w=0.75)
    assert np.allclose(out_l0, ctrl_env, atol=1e-12)
    out_l = apply_eigenvtract_unvoiced_ltas3b(ctrl_env, evs, v_mask, tgt_uv_model, strength=0.90, uv_ltas_w=0.75)
    assert np.all(np.isfinite(out_l))
    assert np.array_equal(out_l[:15], ctrl_env[:15])
    assert np.array_equal(out_l[15:25], ctrl_env[15:25])
    assert np.array_equal(out_l[25:35], ctrl_env[25:35])
    assert np.allclose(
        np.sum(np.exp(2.0 * ctrl_env[35:]) * _AW2[None, :], axis=1),
        np.sum(np.exp(2.0 * out_l[35:]) * _AW2[None, :], axis=1),
        rtol=1e-3,
    )
    assert (float(np.median(_uv_centroid_hz(out_l[35:48]))) - float(np.median(_uv_centroid_hz(out_l[48:60])))) >= 1800.0


def test_phase38_traj_presets_cep_std_bap_uv_and_micro_prosody() -> None:
    from exp_20_pybot_larynx.clone import xling_profile as _xp
    from exp_20_pybot_larynx.clone.profile import log_env_to_mel_dct, normalize_env_shared_band
    from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
    from exp_20_pybot_larynx.multilingual.schema import PhoneEvent
    import tools.naturalness.zh_p7_eigenvtract_prior as _mod_a

    # 1. Zero ML imports invariant still holds
    src_txt = Path(_mod_a.__file__).read_text(encoding="utf-8")
    for line in src_txt.splitlines():
        st = line.strip()
        if st.startswith(("import ", "from ")):
            for ml_mod in ("torch", "torchaudio", "onnxruntime", "transformers", "safetensors", "tensorflow"):
                assert f" {ml_mod}" not in f" {st}" and f"from {ml_mod}" not in st

    # 2. Enrollment extracts Phase 3.8 dynamics fields & presets preserve identity/finite/_AW2 power
    prior = _make_synthetic_prior()
    wav_tgt = _synth_voiced_test_wav(112.0, dur_s=1.6)
    tgt_prof = extract_clone_profile([wav_tgt], name="test_p38", profile_id="test_p38", orig_sr_hint=SR)
    tgt_model = enroll_speaker_eigenvtract([wav_tgt], tgt_prof, prior)
    for k in ("uv_traj_bank", "edge_uv_mean", "v_ratio", "f0_std_st", "v_cep32_sd", "v_bap_pool", "v_mel16_z"):
        assert k in tgt_model

    fe = MandarinFrontend()
    evs, f0_hz, voiced = fe.plan_run("今天天气真好，我们散步吧。", base_f0_hz=118.0)
    n_fr = len(f0_hz)
    freqs = np.fft.rfftfreq(1024, 1.0 / SR)
    rng = np.random.default_rng(101)
    raw_env = normalize_env_shared_band(-0.0004 * freqs[None, :] + rng.normal(0.0, 0.08, size=(n_fr, N_BINS)), freqs) - 3.0
    v_mask = voiced & (f0_hz > 40.0)
    raw_v = raw_env[v_mask]
    src_prof = extract_clone_profile([_synth_voiced_test_wav(125.0, dur_s=1.6)], name="src_p38", profile_id="src_p38", orig_sr_hint=SR)
    src_stats = {
        "bank_name": "test_p38_bank",
        "env": raw_v[:120].copy(),
        "h_voc": np.zeros(N_BINS, dtype=np.float64),
        "prof": src_prof,
        "f0_med_hz": float(src_prof.f0_median_hz),
        "f1_med_hz": float(src_prof.f1_median_hz),
        "f2_med_hz": float(src_prof.f2_median_hz),
        "f3_med_hz": float(src_prof.f3_median_hz),
    }

    aw_pre = np.sum(np.exp(2.0 * raw_v) * _AW2[None, :], axis=1)
    for preset in ("clean_traj", "manifold_traj"):
        assert preset in EIGEN_PRESETS
        out_id = apply_eigenvtract_spectral(raw_v, evs, v_mask, src_stats, tgt_model, strength=0.0, preset=preset)
        assert np.allclose(out_id, raw_v, atol=1e-12)
        out_p = apply_eigenvtract_spectral(raw_v, evs, v_mask, src_stats, tgt_model, strength=0.90, preset=preset)
        assert out_p.shape == raw_v.shape
        assert np.all(np.isfinite(out_p))
        assert np.allclose(aw_pre, np.sum(np.exp(2.0 * out_p) * _AW2[None, :], axis=1), rtol=1e-3)

    # 3. apply_voiced_bap_hi_transfer leaves bap[:, 0] bit-exact and shifts bap[v_mask, 1:]
    bap_in = np.full((n_fr, N_BAP), 0.12, dtype=np.float64)
    bap_in[:, 0] = 0.0375
    bap_out = apply_voiced_bap_hi_transfer(
        bap_in, raw_v, v_mask, np.zeros(N_BINS, dtype=np.float64),
        {**tgt_model, "v_bap_pool": np.full_like(tgt_model["bap_pool_full"], 0.80)},
        strength=0.90,
        bap_w=0.60,
    )
    assert np.array_equal(bap_out[:, 0], bap_in[:, 0])
    assert float(np.mean(bap_out[v_mask, 1:])) > float(np.mean(bap_in[v_mask, 1:])) + 0.10

    # 4. apply_voiced_cep_std_restore: upward-only no-op when sd_cur >= sd_ref, boosts when compressed, preserves _AW2
    c_raw = log_env_to_cep(raw_v, n_cep=32)
    sd_raw = np.maximum(np.std(c_raw[:, 1:24], axis=0), 0.05)
    out_noop = apply_voiced_cep_std_restore(raw_v, np.zeros(N_BINS), {"v_cep32_sd": sd_raw * 0.90}, strength=0.90, cep_std_w=0.65)
    assert np.allclose(out_noop, raw_v, atol=1e-12)
    out_boost = apply_voiced_cep_std_restore(raw_v, np.zeros(N_BINS), {"v_cep32_sd": sd_raw * 1.45}, strength=0.90, cep_std_w=0.65)
    assert np.allclose(aw_pre, np.sum(np.exp(2.0 * out_boost) * _AW2[None, :], axis=1), rtol=1e-3)
    sd_after = np.std(log_env_to_cep(normalize_env_shared_band(out_boost, freqs), n_cep=32)[:, 1:24], axis=0)
    assert float(np.mean(sd_after)) > float(np.mean(sd_raw))

    # 5. apply_eigenvtract_unvoiced_traj: pause/silence untouched, _AW2 conserved, pool-richness gate, & s-sh preserved
    s_shape = -5.5 + 3.2 * np.exp(-0.5 * ((freqs - 6800.0) / 1100.0) ** 2)
    sh_shape = -5.5 + 3.2 * np.exp(-0.5 * ((freqs - 3200.0) / 900.0) ** 2)
    h_shape = -5.5 + 3.2 * np.exp(-0.5 * ((freqs - 1800.0) / 700.0) ** 2)
    uv_pool = normalize_env_shared_band(np.vstack([
        s_shape[None, :] + 0.35 + rng.normal(0.0, 0.05, size=(12, N_BINS)),
        sh_shape[None, :] + 0.35 + rng.normal(0.0, 0.05, size=(12, N_BINS)),
        h_shape[None, :] + 0.35 + rng.normal(0.0, 0.05, size=(12, N_BINS)),
    ]), freqs)
    uv_m12 = log_env_to_mel_dct(uv_pool, n_dim=48, sr=SR)[:, 1:13]
    uv_mu = np.mean(uv_m12, axis=0)
    uv_sd = np.maximum(np.std(uv_m12, axis=0), 0.05)
    uv_mz = (uv_m12 - uv_mu[None, :]) / uv_sd[None, :]
    win_descs = np.vstack([np.concatenate([uv_mz[i], uv_mz[i], uv_mz[i]]) for i in range(len(uv_mz))])
    base_uv_bank = {
        "envs": uv_pool,
        "mu": uv_mu,
        "sd": uv_sd,
        "win_starts": np.arange(len(uv_mz), dtype=np.int32),
        "win_ends": np.arange(len(uv_mz), dtype=np.int32) + 1,
        "win_descs": win_descs,
        "win_n2": np.sum(win_descs * win_descs, axis=1),
        "win_cent": _uv_centroid_hz(uv_pool),
    }
    ctrl_uv = np.full((72, N_BINS), -15.0, dtype=np.float64)
    ctrl_uv[:15] = -3.0 - 0.0005 * freqs[None, :]
    ctrl_uv[15:25] = -10.0 + rng.normal(0.0, 0.05, size=(10, N_BINS))  # pause
    ctrl_uv[35:48] = s_shape[None, :] - 0.35 + rng.normal(0.0, 0.03, size=(13, N_BINS))
    ctrl_uv[48:60] = sh_shape[None, :] - 0.35 + rng.normal(0.0, 0.03, size=(12, N_BINS))
    ctrl_uv[60:72] = h_shape[None, :] - 0.35 + rng.normal(0.0, 0.03, size=(12, N_BINS))
    vm_uv = np.zeros(72, dtype=bool)
    vm_uv[:15] = True
    evs_uv = [
        PhoneEvent(ipa="a", allophone="a", lang="zh", phone_key="zh:a", prosody_tag=0, start_fr=0, end_fr=15, is_pause=False),
        PhoneEvent(ipa="sp", allophone="sp", lang="zh", phone_key="zh:sp", prosody_tag=0, start_fr=15, end_fr=25, is_pause=True),
        PhoneEvent(ipa="s", allophone="s", lang="zh", phone_key="zh:s", prosody_tag=0, start_fr=35, end_fr=48, is_pause=False),
        PhoneEvent(ipa="ʂ", allophone="ʂ", lang="zh", phone_key="zh:ʂ", prosody_tag=0, start_fr=48, end_fr=60, is_pause=False),
        PhoneEvent(ipa="h", allophone="h", lang="zh", phone_key="zh:h", prosody_tag=0, start_fr=60, end_fr=72, is_pause=False),
    ]
    mdl_sparse = {"uv_traj_bank": {**base_uv_bank, "n_uv_frames": 300}, "uv_env_pool": np.zeros((0, N_BINS))}
    mdl_rich = {"uv_traj_bank": {**base_uv_bank, "n_uv_frames": 2200}, "uv_env_pool": np.zeros((0, N_BINS))}
    out_sparse = apply_eigenvtract_unvoiced_traj(ctrl_uv, evs_uv, vm_uv, mdl_sparse, strength=0.90, uv_alpha=0.90)
    out_rich = apply_eigenvtract_unvoiced_traj(ctrl_uv, evs_uv, vm_uv, mdl_rich, strength=0.90, uv_alpha=0.90)
    assert np.array_equal(out_sparse, ctrl_uv)  # n_uv_frames < 450 & empty uv_env_pool
    assert np.array_equal(out_rich[:15], ctrl_uv[:15])
    assert np.array_equal(out_rich[15:25], ctrl_uv[15:25])
    assert np.array_equal(out_rich[25:35], ctrl_uv[25:35])
    # Sibilants untouched by trajectory overlay when uv_env_pool empty, while non-sibilant /h/ shifts under rich pool
    assert np.array_equal(out_rich[35:60], ctrl_uv[35:60])
    assert float(np.mean(np.abs(out_rich[60:72] - ctrl_uv[60:72]))) > 1e-3
    assert (float(np.median(_uv_centroid_hz(out_rich[35:48]))) - float(np.median(_uv_centroid_hz(out_rich[48:60])))) >= 1800.0
    assert np.allclose(
        np.sum(np.exp(2.0 * ctrl_uv[60:72]) * _AW2[None, :], axis=1),
        np.sum(np.exp(2.0 * out_rich[60:72]) * _AW2[None, :], axis=1),
        rtol=1e-3,
    )

    # 6. apply_micro_prosody_and_breathy_tail: median F0 invariant & voicing-duty-cycle gate
    f0_mp = np.concatenate([np.full(24, 110.0) + np.linspace(-8.0, 8.0, 24), np.zeros(16)])
    vm_mp = f0_mp > 40.0
    env_mp = np.full((40, N_BINS), -4.0, dtype=np.float64)
    # Decaying trailing frames 20..23 (>4.5 dB below run peak)
    env_mp[20:24] -= 0.70
    ctrl_no_dv = LarynxControl(f0_hz=f0_mp.copy(), voiced=vm_mp.copy(), log_env=env_mp.copy(), bap=np.full((40, N_BAP), 0.25))
    med_before = float(np.median(ctrl_no_dv.f0_hz[vm_mp]))
    apply_micro_prosody_and_breathy_tail(
        ctrl_no_dv,
        {"f0_std_st": 4.2, "v_ratio": 0.60, "edge_uv_mean": np.zeros(N_BINS)},
        strength=0.90,
        f0_std_w=0.70,
        devoice_tail=0.22,
    )
    assert abs(float(np.median(ctrl_no_dv.f0_hz[ctrl_no_dv.voiced])) - med_before) < 0.05
    assert np.array_equal(ctrl_no_dv.voiced, vm_mp)  # cur_vr=0.60 <= 0.60+0.08 -> no devoicing

    ctrl_dv = LarynxControl(f0_hz=f0_mp.copy(), voiced=vm_mp.copy(), log_env=env_mp.copy(), bap=np.full((40, N_BAP), 0.25))
    apply_micro_prosody_and_breathy_tail(
        ctrl_dv,
        {"f0_std_st": 4.2, "v_ratio": 0.30, "edge_uv_mean": np.zeros(N_BINS)},
        strength=0.90,
        f0_std_w=0.70,
        devoice_tail=0.22,
    )
    assert int(np.count_nonzero(ctrl_dv.voiced)) < int(np.count_nonzero(vm_mp))
    assert float(np.sum(ctrl_dv.f0_hz[~ctrl_dv.voiced])) == 0.0

    # End-to-end _P73AEigenPatch on clean_traj protects bap[:, 0]
    ctrl_full = LarynxControl(
        f0_hz=f0_hz.copy(),
        voiced=voiced.copy(),
        log_env=raw_env.copy(),
        bap=np.full((n_fr, N_BAP), 0.30, dtype=np.float64),
        glottal_tilt_db_per_oct=np.full(n_fr, 1.1, dtype=np.float64),
        rd=np.ones(n_fr, dtype=np.float64),
    )
    ctrl_full.bap[:, 0] = 0.025
    with patch.object(_xp, "apply_xling_clone_to_control", lambda c, *a, **kw: (c.copy(), None, {})):
        with _P73AEigenPatch(src_stats, tgt_model, blend_bap=True, preset="clean_traj"):
            c_ct, _, meta_ct = _xp.apply_xling_clone_to_control(ctrl_full, evs, tgt_prof, clone_f0=True, strength=0.90)
            assert meta_ct.get("p73a_preset") == "clean_traj"
            assert np.array_equal(c_ct.bap[:, 0], ctrl_full.bap[:, 0])
            assert np.all(np.isfinite(c_ct.log_env))
