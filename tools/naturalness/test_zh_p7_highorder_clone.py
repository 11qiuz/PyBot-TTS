"""Unit tests for Stage P7 high-order zero-ML cloning primitives."""

from __future__ import annotations

import numpy as np

from exp_20_pybot_larynx import N_BINS, N_FFT
from exp_20_pybot_larynx.clone.lsf_ops import enforce_lsf_spacing, env_to_lpc, lpc_to_log_env, lpc_to_lsf_fast, lsf_to_lpc_batch
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
from tools.naturalness.zh_p7_highorder_clone import (
    P7_PHASE1_MODES,
    apply_monge_ot,
    apply_p7_highorder_spectral,
    fit_monge_ot,
    fit_p7_pair_model,
)


def _synth_synthetic_envelopes(n_frames: int, seed: int, shift_db: float = 0.0, scale_sd: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = np.zeros((n_frames, 64), dtype=np.float64)
    c[:, 0] = 0.5
    c[:, 1:25] = rng.normal(0.0, 0.35 * scale_sd, size=(n_frames, 24)) + shift_db * 0.1
    c[:, 25:64] = rng.normal(0.0, 0.12 * scale_sd, size=(n_frames, 39)) - shift_db * 0.05
    return cep_to_log_env(c, n_bins=N_BINS)


def test_fit_monge_ot_matches_mean_and_covariance_with_clamped_eigs() -> None:
    rng = np.random.default_rng(42)
    xs = rng.normal(loc=1.0, scale=0.8, size=(400, 12))
    xt = rng.normal(loc=-0.5, scale=1.4, size=(350, 12))
    mu_s, mu_t, a_ot = fit_monge_ot(xs, xt, reg=0.05, max_eig_ratio=2.8)
    assert np.allclose(a_ot, a_ot.T, atol=1e-8)
    eigs = np.linalg.eigvalsh(a_ot)
    assert np.min(eigs) >= (1.0 / 2.8) - 1e-6
    assert np.max(eigs) <= 2.8 + 1e-6

    mapped = apply_monge_ot(xs, mu_s, mu_t, a_ot, blend=1.0)
    assert np.allclose(np.mean(mapped, axis=0), mu_t, atol=1e-6)
    id_mapped = apply_monge_ot(xs, mu_s, mu_t, a_ot, blend=0.0)
    assert np.allclose(id_mapped, xs)


def test_lpc48_lsf_roundtrip_is_finite_and_ordered() -> None:
    env = _synth_synthetic_envelopes(40, seed=7)
    a48, g48 = env_to_lpc(env, order=48, n_fft=N_FFT)
    lsf = lpc_to_lsf_fast(a48, grid_n=384)
    assert lsf.shape == (40, 48)
    assert np.all(np.isfinite(lsf))
    assert np.all(np.diff(lsf, axis=1) > 0.0)

    lsf_sp = enforce_lsf_spacing(lsf, min_sep=0.007)
    a_rec = lsf_to_lpc_batch(lsf_sp)
    env_rec = lpc_to_log_env(a_rec, g48, n_fft=N_FFT)
    assert np.all(np.isfinite(env_rec))
    assert float(np.sqrt(np.mean((env - env_rec) ** 2))) < 0.8


def test_apply_p7_highorder_spectral_all_modes_preserve_power_and_sanity() -> None:
    src_env = _synth_synthetic_envelopes(60, seed=11)
    tgt_env = _synth_synthetic_envelopes(60, seed=29, shift_db=1.5, scale_sd=1.2)
    a_t, g_t = env_to_lpc(tgt_env, order=48, n_fft=N_FFT)
    res_t = tgt_env - lpc_to_log_env(a_t, g_t, n_fft=N_FFT)
    src_stats = {"env": src_env, "f1_med_hz": 480.0, "f2_med_hz": 1600.0, "f3_med_hz": 2700.0}
    tgt_stats = {
        "env": tgt_env,
        "env_mean": np.mean(tgt_env, axis=0),
        "cep64": log_env_to_cep(tgt_env, n_cep=64),
        "lsf": lpc_to_lsf_fast(a_t, grid_n=384),
        "res": res_t,
        "res_mean": np.mean(res_t, axis=0),
        "res_cep64": log_env_to_cep(res_t, n_cep=64),
        "mel14": np.random.default_rng(3).normal(size=(60, 14)),
        "bap_pool": np.full((60, 6), 0.12, dtype=np.float64),
        "bap_med": np.full(6, 0.12, dtype=np.float64),
        "f1_med_hz": 440.0,
        "f2_med_hz": 1520.0,
        "f3_med_hz": 2580.0,
    }
    pair = fit_p7_pair_model(src_stats, tgt_stats)

    q_env = _synth_synthetic_envelopes(24, seed=99)
    v_mask = np.zeros(30, dtype=bool)
    v_mask[2:14] = True
    v_mask[16:28] = True
    pre_pwr = np.sum(np.exp(2.0 * q_env), axis=1)

    same_zero, b0 = apply_p7_highorder_spectral(q_env, pair, mode="p7_m3_lpc48_ot_res64", strength=0.0, v_mask=v_mask)
    assert b0 is None
    assert np.allclose(same_zero, q_env)

    for mode in P7_PHASE1_MODES:
        out, opt_b = apply_p7_highorder_spectral(q_env, pair, mode=mode, strength=0.90, v_mask=v_mask)
        assert out.shape == q_env.shape
        assert np.all(np.isfinite(out))
        assert float(np.min(out)) >= -16.0 and float(np.max(out)) <= 5.0
        post_pwr = np.sum(np.exp(2.0 * out), axis=1)
        assert np.allclose(post_pwr, pre_pwr, rtol=1e-2)
        if opt_b is not None:
            assert opt_b.shape == (len(q_env), 5)
