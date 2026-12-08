"""Unit tests for Stage P7 Phase 1.5/2 same-domain H_voc and 12-class Viterbi cloning."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from exp_20_pybot_larynx import N_BINS, N_FFT, SR
from exp_20_pybot_larynx.clone.lsf_ops import compute_lsf_formant_gap_med_2band, env_to_lpc, lpc_to_lsf_fast
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    compute_canonical_voiced_coords,
    log_env_to_mel_dct,
    normalize_env_shared_band,
    voiced_anchor_weights,
)
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
from tools.naturalness.zh_p7_phase2_clone import (
    P72_MODES,
    apply_p72_spectral_split,
    fit_p72_pair_model,
)

_FREQS = np.fft.rfftfreq(N_FFT, 1.0 / SR)


def _make_synth_env(n: int, seed: int, tilt: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = np.zeros((n, 64), dtype=np.float64)
    c[:, 0] = 0.4
    c[:, 1:25] = rng.normal(0.0, 0.32, size=(n, 24))
    c[:, 25:64] = rng.normal(0.0, 0.10, size=(n, 39))
    raw = cep_to_log_env(c, n_bins=N_BINS)
    if tilt != 0.0:
        raw = raw + tilt * np.linspace(-0.5, 0.5, N_BINS)[None, :]
    return normalize_env_shared_band(raw, _FREQS)


def _make_prof(f0: float, f1: float, f2: float, f3: float) -> Any:
    return SimpleNamespace(
        profile_id="syn",
        name="syn",
        f0_median_hz=f0,
        f1_median_hz=f1,
        f2_median_hz=f2,
        f3_median_hz=f3,
        n_formant_frames=500,
    )


def test_hvoc_exact_identity_when_source_equals_target() -> None:
    src_re = _make_synth_env(80, seed=5)
    h_voc = -0.35 * np.linspace(-1.0, 1.0, N_BINS)
    prof = _make_prof(130.0, 450.0, 1550.0, 2650.0)
    a_t, g_t = env_to_lpc(src_re, order=48, n_fft=N_FFT)
    from exp_20_pybot_larynx.clone.lsf_ops import lpc_to_log_env

    lsf = lpc_to_lsf_fast(a_t, grid_n=384)
    res = src_re - lpc_to_log_env(a_t, g_t, n_fft=N_FFT)
    raw_art = compute_canonical_voiced_coords(src_re, _FREQS, 450.0, 1550.0, 2650.0)
    z_art = (raw_art - np.mean(raw_art, axis=0)) / np.maximum(np.std(raw_art, axis=0), 0.08)
    tgt_pool = {
        "prof": prof,
        "env": src_re,
        "env_mean": np.mean(src_re, axis=0),
        "cep64": log_env_to_cep(src_re, n_cep=64),
        "lsf": lsf,
        "res": res,
        "mel14": log_env_to_mel_dct(src_re, n_dim=48, sr=SR)[:, 1:15],
        "bap_pool": np.full((80, 6), 0.1, dtype=np.float64),
        "bap_med": np.full(6, 0.1, dtype=np.float64),
        "next_idx": np.array([i + 1 if i % 20 != 19 else -1 for i in range(80)], dtype=np.int32),
        "gap_med_2b": compute_lsf_formant_gap_med_2band(lsf, sr=SR),
        "f1_med_hz": 450.0,
        "f2_med_hz": 1550.0,
        "f3_med_hz": 2650.0,
        "art_mu": np.mean(raw_art, axis=0),
        "art_sd": np.maximum(np.std(raw_art, axis=0), 0.08),
        "z_art": z_art,
        "w12": voiced_anchor_weights(z_art),
    }
    src_stats = {"env": src_re, "h_voc": h_voc, "prof": prof, "f1_med_hz": 450.0, "f2_med_hz": 1550.0, "f3_med_hz": 2650.0}
    pair = fit_p72_pair_model(src_stats, tgt_pool)

    # Synthesized ctrl frame is `src_re + h_voc`; p72_a1 at strength=1.0 should recover `ctrl_q` nearly identically
    ctrl_q = src_re[:20] + h_voc[None, :]
    out, _, _ = apply_p72_spectral_split(ctrl_q, pair, mode="p72_a1_samedom_cep64_ot", strength=1.0)
    assert np.sqrt(np.mean((out - ctrl_q) ** 2)) < 0.15


def test_p72_all_modes_finite_power_preserving_and_zero_strength_identity() -> None:
    src_re = _make_synth_env(80, seed=11, tilt=0.3)
    tgt_re = _make_synth_env(80, seed=29, tilt=-0.4)
    src_prof = _make_prof(140.0, 440.0, 1650.0, 2800.0)
    tgt_prof = _make_prof(105.0, 375.0, 1800.0, 2870.0)
    a_t, g_t = env_to_lpc(tgt_re, order=48, n_fft=N_FFT)
    from exp_20_pybot_larynx.clone.lsf_ops import lpc_to_log_env

    lsf = lpc_to_lsf_fast(a_t, grid_n=384)
    res = tgt_re - lpc_to_log_env(a_t, g_t, n_fft=N_FFT)
    raw_art = compute_canonical_voiced_coords(tgt_re, _FREQS, 375.0, 1800.0, 2870.0)
    z_art = (raw_art - np.mean(raw_art, axis=0)) / np.maximum(np.std(raw_art, axis=0), 0.08)
    tgt_pool = {
        "prof": tgt_prof,
        "env": tgt_re,
        "env_mean": np.mean(tgt_re, axis=0),
        "cep64": log_env_to_cep(tgt_re, n_cep=64),
        "lsf": lsf,
        "res": res,
        "mel14": log_env_to_mel_dct(tgt_re, n_dim=48, sr=SR)[:, 1:15],
        "bap_pool": np.full((80, 6), 0.12, dtype=np.float64),
        "bap_med": np.full(6, 0.12, dtype=np.float64),
        "next_idx": np.array([i + 1 if i % 20 != 19 else -1 for i in range(80)], dtype=np.int32),
        "gap_med_2b": compute_lsf_formant_gap_med_2band(lsf, sr=SR),
        "f1_med_hz": 375.0,
        "f2_med_hz": 1800.0,
        "f3_med_hz": 2870.0,
        "art_mu": np.mean(raw_art, axis=0),
        "art_sd": np.maximum(np.std(raw_art, axis=0), 0.08),
        "z_art": z_art,
        "w12": voiced_anchor_weights(z_art),
    }
    src_stats = {"env": src_re, "h_voc": np.zeros(N_BINS, dtype=np.float64), "prof": src_prof, "f1_med_hz": 440.0, "f2_med_hz": 1650.0, "f3_med_hz": 2800.0}
    pair = fit_p72_pair_model(src_stats, tgt_pool)

    q = _make_synth_env(24, seed=77, tilt=0.2)
    v_mask = np.zeros(30, dtype=bool)
    v_mask[2:14] = True
    v_mask[16:28] = True
    pre_pwr = np.sum(np.exp(2.0 * q), axis=1)

    z_out, z_b, _ = apply_p72_spectral_split(q, pair, mode="p72_a4_class12_cep64_viterbi", strength=0.0, v_mask=v_mask)
    assert z_b is None and np.allclose(z_out, q)

    for m in P72_MODES:
        out, opt_b, bw = apply_p72_spectral_split(q, pair, mode=m, strength=0.90, v_mask=v_mask)
        assert out.shape == q.shape and np.all(np.isfinite(out))
        assert float(np.min(out)) >= -16.0 and float(np.max(out)) <= 5.0
        post_pwr = np.sum(np.exp(2.0 * out), axis=1)
        assert np.allclose(post_pwr, pre_pwr, rtol=1e-2)
        if opt_b is not None:
            assert opt_b.shape == (len(q), 5) and 0.0 < bw <= 1.0
