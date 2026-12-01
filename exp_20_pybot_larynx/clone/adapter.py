"""Zero-ML voice cloning trajectory adapter for Stage 5 LarynxControl."""
from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
import math
from typing import Any

import numpy as np
from scipy.fft import rfftfreq
from scipy.interpolate import CubicSpline, PchipInterpolator

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.clone.lsf_ops import (
    compute_lsf_formant_gap_med,
    compute_lsf_formant_gap_med_2band,
    enforce_lsf_spacing,
    env_to_lpc,
    lpc_to_log_env,
    lpc_to_lsf_fast,
    lsf_to_lpc_batch,
    sharpen_lsf_formant_gaps,
    sharpen_lsf_formant_gaps_2band,
)
from exp_20_pybot_larynx.clone.profile import (
    CHEST_BANDS_HZ,
    CHEST_CENTERS_HZ,
    N_UV_STRATA,
    N_VOICED_ANCHORS,
    VoiceCloneProfile,
    _dequantize_cep_int8,
    compute_canonical_voiced_coords,
    compute_uv_norm_and_centroids,
    decode_manifold_codebook_b64,
    decode_manifold_codebook_with_format_b64,
    log_env_to_mel_dct,
    mel_dct_to_log_env,
    voiced_anchor_weights,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env, log_env_to_cep
from exp_v6_vocoder import cloner as v6_cloner
from exp_v9_timbre_v3.eq_decoupler import (
    DB_PER_NP,
    decompose_envelope_eq,
    linear_tilt_fit,
    normalize_env_shared_band,
)
from exp_v9_timbre_v3.timbre_cloner_v3 import (
    MANNER_NAMES,
    _apply_bri_contrast,
    _ceps_decode,
    classify_acoustic_manner,
)

_VTLN_PIVOT_HZ = 7500.0


def _naturalize_highband_bap_untouched_b0(
    bap_v: np.ndarray,
    tgt_bap_med: np.ndarray,
    strength: float,
    alpha_hi: tuple[float, float, float, float, float] = (0.35, 0.55, 0.78, 0.88, 0.88),
) -> np.ndarray:
    """Shift voiced high-band BAP (1-12 kHz) toward true-scale target medians with Band 0 untouched.

    Codebook voiced BAP frames were extracted with `bap_scale=0.50`, whereas `tgt.bap6_voiced_median`
    records the speaker's true `bap_scale=1.0` aperiodicity medians. Keeping Band 0 (0-1 kHz) bit-exact
    prevents adding low-frequency noise to clean voices while restoring natural HF phase/noise blend.
    """
    out_b = np.asarray(bap_v, dtype=np.float64).copy()
    n_v = len(out_b)
    if n_v < 4 or out_b.shape[1] != N_BAP or len(tgt_bap_med) != N_BAP:
        return out_b
    s_eff = float(np.clip(strength, 0.0, 1.0)) * (float(n_v) / (float(n_v) + 24.0))
    if s_eff <= 1e-4:
        return out_b
    cur_med = np.median(out_b[:, 1:], axis=0)
    tgt_hi = np.clip(np.asarray(tgt_bap_med[1:], dtype=np.float64), 0.005, 0.985)
    alphas = np.asarray(alpha_hi, dtype=np.float64) * s_eff
    shift = alphas * (tgt_hi - cur_med)
    out_b[:, 1:] = np.clip(out_b[:, 1:] + shift[None, :], 0.005, 0.985)
    return out_b

# Stage 14c/V9 ceiling-release preset. Keep every knob in one place so V9, V8 (`ceiling="v8"`),
# and pre-14c (`ceiling="baseline"`) remain directly comparable and reversible.
_CEILING_PRESET: dict[str, float] = {
    "vtln_deadzone": 0.015,     # was 0.04 (too many near-pitch speakers fell back to identity)
    "vtln_shrink_c": 90.0,      # was 180.0 (w_f = n_eff / (n_eff + c))
    "w_tilt_lo": 0.18,          # clone_f0=True tilt transfer floor
    "w_tilt_hi": 0.40,          # clone_f0=True tilt transfer ceiling
    "bap0_ceiling": 0.10,       # first BAP band hard cap for clean targets
    "hnr_w_gain": 0.0,          # disabled: Stage 14c HNR push worsened HNR error by +0.1 dB; medoid bap6 handles it cleanly
    "hnr_bap_cap": 0.0,
    "formant_xfer": 0.0,        # deprecated linear cepstral blending (split formants past 0.5)
    "v9_trueharm": 1.0,         # V9 TrueHarmEnv corpus-anchored Mel-600 LSF OT + z-scored medoid pipeline
    "lsf_xfer": 0.72,           # V9 TrueHarmEnv LSF medoid blend weight
    "lsf_ot_weight": 0.68,      # V9 corpus-anchored 1D LSF Optimal Transport shift
    "lsf_k_top": 5.0,           # V9 smooth top-5 medoid neighborhood
    "lsf_temp_scale": 0.44,     # V9 softmax temperature scale
    "lsf_res_weight": 0.75,     # V9 non-all-pole residual transfer weight
    "lsf_gap_sharpen": 1.20,    # V9 2-band target-calibrated F2 + F3-F4 bandwidth restoration
    "lsf_cep_contrast_w": 0.0,  # V9 disabled: dynamic contrast handled by donor + medoids without Mel-LSD bloat
    "post_lsf_chest_w": 0.0,    # disabled in V9 (corpus Mel-600 EQ already matches 80-350 Hz directly)
    "husky_bap_boost": 0.50,    # V6 husky throat-rasp restoration gated on HNR < 12.5 dB
    "husky_bap0_boost": 1.25,   # V7 naturalize 0-1 kHz periodic buzz toward ~20-21 dB HIR on husky males
    "husky_mid_bap_scale": 0.85,# V7 keep 1-4 kHz harmonic formants clear on husky males
    "low_f0_rd_floor": 1.02,    # V7 prevent harsh pressed buzzsaw Rd on low-F0 males (<165 Hz)
    "dyn_rd_gain": 0.14,        # V6 utterance-centered energy-conditioned Rd breathiness modulation
    "coral_k_cand": 16.0,       # CORAL-Viterbi candidate pool shortlist per frame
    "coral_lam_slope": 0.60,    # CORAL-Viterbi temporal slope delta weight (high weight blocks rapid frame hopping)
    "coral_beta_contig": 2.8,   # CORAL-Viterbi contiguous run jump reward
    "coral_lsf_xfer": 0.18,     # CORAL-Viterbi gentle LSF blend weight (avoids frame-swap warble)
    "coral_res_weight": 0.08,   # CORAL-Viterbi minimal residual blend (prevents metallic comb shimmer)
    "coral_gap_sharpen": 0.18,  # CORAL-Viterbi gentle post-Viterbi 2-band gap sharpen
    "coral_cep_contrast_w": 0.08,# CORAL-Viterbi light post-Viterbi cep[6:28] contrast match
}

_V8_PRESET: dict[str, float] = {
    **_CEILING_PRESET,
    "v9_trueharm": 0.0,
    "lsf_xfer": 0.30,
    "lsf_ot_weight": 0.65,
    "lsf_k_top": 3.0,
    "lsf_temp_scale": 0.39,
    "lsf_res_weight": 0.68,
    "lsf_gap_sharpen": 1.05,
    "lsf_cep_contrast_w": 0.58,
    "post_lsf_chest_w": 0.85,
}

_BASELINE_PRESET: dict[str, float] = {
    "vtln_deadzone": 0.04,
    "vtln_shrink_c": 180.0,
    "w_tilt_lo": 0.12,
    "w_tilt_hi": 0.32,
    "bap0_ceiling": 0.08,
    "hnr_w_gain": 0.0,          # baseline: no HNR migration at all
    "hnr_bap_cap": 0.0,
    "formant_xfer": 0.0,        # baseline: cep[4:16] frozen to base voice
    "v9_trueharm": 0.0,
    "lsf_xfer": 0.0,
    "lsf_ot_weight": 0.0,
    "lsf_k_top": 6.0,
    "lsf_temp_scale": 0.55,
    "lsf_res_weight": 0.70,
    "lsf_gap_sharpen": 0.0,
    "lsf_cep_contrast_w": 0.0,
    "post_lsf_chest_w": 0.0,
    "husky_bap_boost": 0.0,
    "husky_bap0_boost": 0.0,
    "husky_mid_bap_scale": 1.0,
    "low_f0_rd_floor": 0.0,
    "dyn_rd_gain": 0.0,
}


@lru_cache(maxsize=4)
def _cached_chest_debox_mats(n_fft: int, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute projection & interpolation basis matrices for 8-band sub-1.35kHz chest correction."""
    freqs = rfftfreq(n_fft, 1.0 / sr)
    n_bins = len(freqs)
    n_ch = len(CHEST_BANDS_HZ)
    chest_proj = np.zeros((n_bins, n_ch), dtype=np.float64)
    for j, (lo, hi) in enumerate(CHEST_BANDS_HZ):
        m_b = (freqs >= lo) & (freqs < hi)
        if np.any(m_b):
            chest_proj[m_b, j] = 1.0 / float(np.count_nonzero(m_b))
        else:
            chest_proj[int(np.argmin(np.abs(freqs - 0.5 * (lo + hi)))), j] = 1.0
    m_ref = (freqs >= 450.0) & (freqs <= 1800.0)
    ref_w = np.zeros(n_bins, dtype=np.float64)
    ref_w[m_ref] = 1.0 / float(max(1, int(np.count_nonzero(m_ref))))

    kx = np.array([0.0, *CHEST_CENTERS_HZ, 1550.0, 0.5 * sr], dtype=np.float64)
    w_taper = np.clip((freqs - 60.0) / 35.0, 0.0, 1.0) * (
        1.0 - 0.5 * (1.0 - np.cos(math.pi * np.clip((freqs - 950.0) / 600.0, 0.0, 1.0)))
    )
    chest_basis = np.zeros((n_ch, n_bins), dtype=np.float64)
    for j in range(n_ch):
        ky = np.zeros(n_ch + 3, dtype=np.float64)
        ky[j + 1] = 1.0
        if j == 0:
            ky[0] = 1.0
        chest_basis[j] = np.interp(freqs, kx, ky) * w_taper
    return chest_proj, ref_w, chest_basis


@lru_cache(maxsize=16)
def _cached_codebook_lsf(
    b64_str: str,
    n_fft: int = N_FFT,
    sr: int = SR,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    tuple[float, float], np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    """Decode target codebook (PBM4/PBM5) and precompute LSF poles, lookup matrices & V9 stats (cached)."""
    cb_v_raw, cb_v_bap, cb_u_cep, tv_std_4_16, is_mel = decode_manifold_codebook_with_format_b64(b64_str)
    n_bins = n_fft // 2 + 1
    if len(cb_v_raw) == 0:
        return (
            cb_v_raw,
            cb_v_bap,
            cb_u_cep,
            tv_std_4_16,
            np.zeros((0, n_bins), dtype=np.float64),
            np.zeros((0, 24), dtype=np.float64),
            np.zeros((0, n_bins), dtype=np.float64),
            np.zeros(n_bins, dtype=np.float64),
            np.ones(14, dtype=np.float64),
            np.zeros(14, dtype=np.float64),
            np.ones(14, dtype=np.float64),
            np.zeros((0, 28), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            (0.0, 0.0),
            np.zeros(0, dtype=np.float64),
            np.zeros(16, dtype=np.float64),
            np.ones(16, dtype=np.float64),
            np.zeros(14, dtype=np.float64),
            np.ones(14, dtype=np.float64),
            np.zeros((0, 28), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
        )
    if is_mel:
        cb_v_env = mel_dct_to_log_env(cb_v_raw, n_bins=n_bins, sr=sr)
        cb_v_mel = cb_v_raw
        cb_v_cep = log_env_to_cep(cb_v_env, n_cep=48)
    else:
        cb_v_env = cep_to_log_env(cb_v_raw, n_bins=n_bins)
        cb_v_cep = cb_v_raw
        cb_v_mel = log_env_to_mel_dct(cb_v_env, n_dim=48, sr=sr)

    a_cb, g_cb = env_to_lpc(cb_v_env, order=24, n_fft=n_fft)
    lsf_cb = lpc_to_lsf_fast(a_cb)
    res_cb = cb_v_env - lpc_to_log_env(a_cb, g_cb, n_fft=n_fft)
    cb_v_env_mean = np.mean(cb_v_env, axis=0)
    sd_lsf = np.maximum(np.std(lsf_cb[:, :14], axis=0), 0.02)
    mu_cep_k = np.mean(cb_v_cep[:, 2:16], axis=0)
    sd_cep_k = np.maximum(np.std(cb_v_cep[:, 2:16], axis=0), 0.04)
    f_cb = np.hstack([lsf_cb[:, :14] / sd_lsf, ((cb_v_cep[:, 2:16] - mu_cep_k) / sd_cep_k) * 0.65])
    f_cb_norm2 = np.sum(f_cb * f_cb, axis=1)
    cb_gap_med_2b = compute_lsf_formant_gap_med_2band(lsf_cb, sr=sr)
    cb_std_6_28 = np.std(cb_v_cep[:, 6:28], axis=0) if cb_v_cep.shape[1] >= 28 else np.zeros(0, dtype=np.float64)

    t_lsf_mu_16 = np.mean(lsf_cb[:, :16], axis=0)
    t_lsf_sd_16 = np.maximum(np.std(lsf_cb[:, :16], axis=0), 0.025)
    t_mel_mu_14 = np.mean(cb_v_mel[:, 1:15], axis=0)
    t_mel_sd_14 = np.maximum(np.std(cb_v_mel[:, 1:15], axis=0), 0.05)
    f_cb_v9 = np.hstack([
        (lsf_cb[:, :14] - t_lsf_mu_16[:14]) / t_lsf_sd_16[:14],
        ((cb_v_mel[:, 1:15] - t_mel_mu_14) / t_mel_sd_14) * 0.65,
    ])
    f_cb_v9_norm2 = np.sum(f_cb_v9 * f_cb_v9, axis=1)
    return (
        cb_v_cep, cb_v_bap, cb_u_cep, tv_std_4_16, cb_v_env, lsf_cb, res_cb,
        cb_v_env_mean, sd_lsf, mu_cep_k, sd_cep_k, f_cb, f_cb_norm2,
        cb_gap_med_2b, cb_std_6_28,
        t_lsf_mu_16, t_lsf_sd_16, t_mel_mu_14, t_mel_sd_14, f_cb_v9, f_cb_v9_norm2,
    )


@lru_cache(maxsize=32)
def _cached_v9_src_stats(
    src_cb_b64: str,
    src_mean_mel32_t: tuple[float, ...],
    tgt_mean_mel32_t: tuple[float, ...],
    out_k_t: tuple[float, ...],
    src_k_t: tuple[float, ...],
    strength_r: float,
    n_fft: int,
    sr: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute warped corpus static EQ & warped source LSF/Mel-DCT moments for V9 (cached)."""
    n_bins = n_fft // 2 + 1
    freqs = rfftfreq(n_fft, 1.0 / sr)
    out_k = np.asarray(out_k_t, dtype=np.float64)
    src_k = np.asarray(src_k_t, dtype=np.float64)
    src_mean_env = mel_dct_to_log_env(np.asarray(src_mean_mel32_t, dtype=np.float64), n_bins=n_bins, sr=sr)
    tgt_mean_env = mel_dct_to_log_env(np.asarray(tgt_mean_mel32_t, dtype=np.float64), n_bins=n_bins, sr=sr)
    w_src_mean = _warp_log_env_3formant(src_mean_env[None, :], out_k, src_k, sr=sr, n_fft=n_fft)[0]

    taper = np.where(freqs <= 7500.0, 1.0, np.clip(1.0 - (freqs - 7500.0) / 3000.0, 0.25, 1.0))
    eq_curve = np.clip((tgt_mean_env - w_src_mean) * taper, -1.6, 1.6) * float(strength_r)

    cb_v_raw, _, _, _, is_mel = decode_manifold_codebook_with_format_b64(src_cb_b64)
    src_cb_env = (
        mel_dct_to_log_env(cb_v_raw, n_bins=n_bins, sr=sr)
        if is_mel
        else cep_to_log_env(cb_v_raw, n_bins=n_bins)
    )
    w_src_cb_eq = _warp_log_env_3formant(src_cb_env, out_k, src_k, sr=sr, n_fft=n_fft) + eq_curve[None, :]
    a_ws, _ = env_to_lpc(w_src_cb_eq, order=24, n_fft=n_fft)
    lsf_ws = lpc_to_lsf_fast(a_ws)
    mel_ws = log_env_to_mel_dct(w_src_cb_eq, n_dim=48, sr=sr)[:, 1:15]
    s_lsf_mu = np.mean(lsf_ws[:, :16], axis=0)
    s_lsf_sd = np.maximum(np.std(lsf_ws[:, :16], axis=0), 0.025)
    s_mel_mu = np.mean(mel_ws, axis=0)
    s_mel_sd = np.maximum(np.std(mel_ws, axis=0), 0.05)
    return eq_curve, s_lsf_mu, s_lsf_sd, s_mel_mu, s_mel_sd


_VOICED_POOL_CACHE: OrderedDict[tuple[str, int, int], dict[str, Any]] = OrderedDict()
_CORAL_CACHE: OrderedDict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()


def _coral_transform(
    x_src: np.ndarray,
    x_tgt: np.ndarray,
    reg: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Regularized CORAL covariance alignment (zero ML weights)."""
    xs = np.asarray(x_src, dtype=np.float64)
    xt = np.asarray(x_tgt, dtype=np.float64)
    ms = np.mean(xs, axis=0)
    mt = np.mean(xt, axis=0)
    d = xs.shape[1]
    cs = np.cov((xs - ms).T) + reg * np.eye(d, dtype=np.float64)
    ct = np.cov((xt - mt).T) + reg * np.eye(d, dtype=np.float64)
    es, vs = np.linalg.eigh(cs)
    et, vt = np.linalg.eigh(ct)
    w = ((vs * (np.maximum(es, 1e-4) ** -0.5)) @ vs.T) @ ((vt * (np.maximum(et, 1e-4) ** 0.5)) @ vt.T)
    return ms.astype(np.float64), mt.astype(np.float64), w.astype(np.float64)


def _viterbi_select_pool(
    d2: np.ndarray,
    pool_f: np.ndarray,
    q_f: np.ndarray,
    pool_next: np.ndarray,
    *,
    k_cand: int = 16,
    lam_slope: float = 0.35,
    beta_contig: float = 1.5,
) -> np.ndarray:
    """Slope-preserving, contiguity-rewarded Viterbi DP over uncompressed full frame pool."""
    t_len = len(q_f)
    if t_len == 0:
        return np.zeros(0, dtype=np.int32)
    k = min(int(k_cand), len(pool_f))
    cand = np.argpartition(d2, k - 1, axis=1)[:, :k]
    emit = np.take_along_axis(d2, cand, axis=1)
    if t_len == 1:
        b0 = int(np.argmin(emit[0]))
        return np.array([int(cand[0, b0])], dtype=np.int32)
    dp = np.zeros((t_len, k), dtype=np.float64)
    bp = np.zeros((t_len, k), dtype=np.int32)
    dp[0] = emit[0]
    for t in range(1, t_len):
        dq = q_f[t] - q_f[t - 1]
        cp = cand[t - 1]
        cc = cand[t]
        de = pool_f[cc][None, :, :] - pool_f[cp][:, None, :]
        sc = lam_slope * np.sum((de - dq[None, None, :]) ** 2, axis=2)
        cg = (pool_next[cp][:, None] == cc[None, :]).astype(np.float64)
        tot = dp[t - 1][:, None] + (sc - beta_contig * cg)
        best_p = np.argmin(tot, axis=0)
        bp[t] = best_p
        dp[t] = emit[t] + tot[best_p, np.arange(k)]
    pk = np.zeros(t_len, dtype=np.int32)
    pk[-1] = int(np.argmin(dp[-1]))
    for t in range(t_len - 2, -1, -1):
        pk[t] = bp[t + 1, pk[t + 1]]
    return cand[np.arange(t_len), pk].astype(np.int32)


def _get_cached_voiced_pool_lsf(
    pool: dict[str, Any],
    n_fft: int = N_FFT,
    sr: int = SR,
) -> dict[str, Any]:
    """Decode target uncompressed voiced frame pool and cache LSF, residual, and normalized query keys."""
    key = (str(pool["pool_hash"]), int(n_fft), int(sr))
    hit = _VOICED_POOL_CACHE.get(key)
    if hit is not None:
        _VOICED_POOL_CACHE.move_to_end(key)
        return hit

    n_bins = n_fft // 2 + 1
    mel48 = _dequantize_cep_int8(pool["mel48_mid"], pool["mel48_half"], pool["mel48_q"])
    env_pool = mel_dct_to_log_env(mel48, n_bins=n_bins, sr=sr)
    a_p, g_p = env_to_lpc(env_pool, order=24, n_fft=n_fft)
    lsf_pool = enforce_lsf_spacing(lpc_to_lsf_fast(a_p), min_sep=0.010).astype(np.float32)
    res_pool = (env_pool - lpc_to_log_env(a_p, g_p, n_fft=n_fft)).astype(np.float32)
    bap_pool = np.clip(np.asarray(pool["bap6_q"], dtype=np.float32) / 255.0, 0.004, 0.985)
    next_idx = np.asarray(pool["next_idx"], dtype=np.int32)

    lsf64 = lsf_pool.astype(np.float64)
    t_lsf_mu_16 = np.mean(lsf64[:, :16], axis=0)
    t_lsf_sd_16 = np.maximum(np.std(lsf64[:, :16], axis=0), 0.025)
    t_mel_mu_14 = np.mean(mel48[:, 1:15], axis=0)
    t_mel_sd_14 = np.maximum(np.std(mel48[:, 1:15], axis=0), 0.05)
    pool_f = np.hstack([
        (lsf64[:, :14] - t_lsf_mu_16[:14]) / t_lsf_sd_16[:14],
        ((mel48[:, 1:15] - t_mel_mu_14) / t_mel_sd_14) * 0.65,
    ]).astype(np.float32)
    pool_f_n2 = np.sum(pool_f * pool_f, axis=1).astype(np.float32)
    cb_gap_med_2b = compute_lsf_formant_gap_med_2band(lsf64, sr=sr)
    cep_p = log_env_to_cep(env_pool, n_cep=32)
    cb_std_6_28 = np.std(cep_p[:, 6:28], axis=0)

    val = {
        "lsf_pool": lsf_pool,
        "res_pool": res_pool,
        "bap_pool": bap_pool,
        "next_idx": next_idx,
        "t_lsf_mu_16": t_lsf_mu_16,
        "t_lsf_sd_16": t_lsf_sd_16,
        "t_mel_mu_14": t_mel_mu_14,
        "t_mel_sd_14": t_mel_sd_14,
        "pool_f": pool_f,
        "pool_f_n2": pool_f_n2,
        "cb_gap_med_2b": cb_gap_med_2b,
        "cb_std_6_28": cb_std_6_28,
        "n_clips": int(pool.get("n_clips", 1)),
    }
    _VOICED_POOL_CACHE[key] = val
    while len(_VOICED_POOL_CACHE) > 16:
        _VOICED_POOL_CACHE.popitem(last=False)
    return val


def _get_cached_coral_transform(
    src: VoiceCloneProfile,
    src_cb_b64: str,
    tgt_pool_hash: str,
    pool_f: np.ndarray,
    eq_curve: np.ndarray,
    s_lsf_mu: np.ndarray,
    s_lsf_sd: np.ndarray,
    s_mel_mu: np.ndarray,
    s_mel_sd: np.ndarray,
    out_k: np.ndarray,
    src_k: np.ndarray,
    strength_r: float,
    n_fft: int,
    sr: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute and cache source->target regularized CORAL covariance alignment (reg=0.45)."""
    src_pool = getattr(src, "voiced_pool", None)
    src_tag = f"pool:{src_pool['pool_hash']}" if (isinstance(src_pool, dict) and "pool_hash" in src_pool) else f"cb:{hash(src_cb_b64)}"
    key = (
        src_tag,
        tgt_pool_hash,
        tuple(round(float(x), 3) for x in out_k),
        tuple(round(float(x), 3) for x in src_k),
        round(float(strength_r), 4),
        int(n_fft),
        int(sr),
    )
    hit = _CORAL_CACHE.get(key)
    if hit is not None:
        _CORAL_CACHE.move_to_end(key)
        return hit

    n_bins = n_fft // 2 + 1
    if isinstance(src_pool, dict) and "mel48_q" in src_pool:
        mel48_s = _dequantize_cep_int8(src_pool["mel48_mid"], src_pool["mel48_half"], src_pool["mel48_q"])
        src_env = mel_dct_to_log_env(mel48_s, n_bins=n_bins, sr=sr)
    else:
        cb_v_raw, _, _, _, is_mel = decode_manifold_codebook_with_format_b64(src_cb_b64)
        src_env = (
            mel_dct_to_log_env(cb_v_raw, n_bins=n_bins, sr=sr)
            if is_mel
            else cep_to_log_env(cb_v_raw, n_bins=n_bins)
        )

    w_src_eq = _warp_log_env_3formant(src_env, out_k, src_k, sr=sr, n_fft=n_fft) + eq_curve[None, :]
    a_ws, _ = env_to_lpc(w_src_eq, order=24, n_fft=n_fft)
    lsf_ws = lpc_to_lsf_fast(a_ws)
    mel_ws = log_env_to_mel_dct(w_src_eq, n_dim=48, sr=sr)[:, 1:15]
    x_src = np.hstack([
        (lsf_ws[:, :14] - s_lsf_mu[:14]) / s_lsf_sd[:14],
        ((mel_ws - s_mel_mu) / s_mel_sd) * 0.65,
    ])
    res = _coral_transform(x_src, pool_f.astype(np.float64), reg=0.45)
    _CORAL_CACHE[key] = res
    while len(_CORAL_CACHE) > 32:
        _CORAL_CACHE.popitem(last=False)
    return res


def _ceiling_cfg(ceiling: str | None) -> dict[str, float]:
    """Resolve an ablation preset name into a concrete knob dict."""
    if ceiling in (None, "release", "14c", "v9"):
        return dict(_CEILING_PRESET)
    if ceiling == "v8":
        return dict(_V8_PRESET)
    if ceiling == "baseline":
        return dict(_BASELINE_PRESET)
    raise ValueError(f"unknown ceiling preset: {ceiling!r} (use None/'release', 'v8', or 'baseline')")


def _warp_log_env_pivot(log_env: np.ndarray, alpha: float, *, sr: int = SR, n_fft: int = N_FFT) -> np.ndarray:
    """Vectorized piecewise-linear VTLN spectral warping matching `engine._warp_log_env`."""
    if abs(alpha - 1.0) < 1e-4 or log_env.shape[0] == 0:
        return log_env.copy()
    scale = float(np.clip(alpha, 0.78, 1.22))
    freqs = rfftfreq(n_fft, 1.0 / sr)
    nyq = 0.5 * sr
    if scale <= 1.0:
        f_out_mid = _VTLN_PIVOT_HZ * scale
        f_src_mid = _VTLN_PIVOT_HZ
    else:
        f_out_mid = _VTLN_PIVOT_HZ
        f_src_mid = _VTLN_PIVOT_HZ / scale

    f_src = np.interp(freqs, (0.0, f_out_mid, nyq), (0.0, f_src_mid, nyq))
    bin_pos = np.clip(f_src * (n_fft / float(sr)), 0.0, float(N_BINS - 1))
    i0 = np.floor(bin_pos).astype(np.intp)
    i1 = np.minimum(N_BINS - 1, i0 + 1)
    w = (bin_pos - i0)[None, :]
    return (1.0 - w) * log_env[:, i0] + w * log_env[:, i1]


def estimate_clone_vtln(
    src: VoiceCloneProfile,
    tgt: VoiceCloneProfile,
    cfg: dict[str, float] | None = None,
) -> tuple[float, dict[str, Any]]:
    """Estimate anatomically regularized VTLN scale from F1/F2/F3 ratios + F0 prior."""
    cfg = cfg or _CEILING_PRESET
    r1 = float(np.clip(tgt.f1_median_hz / max(100.0, src.f1_median_hz), 0.5, 2.0))
    r2 = float(np.clip(tgt.f2_median_hz / max(300.0, src.f2_median_hz), 0.5, 2.0))
    r3 = float(np.clip(tgt.f3_median_hz / max(1200.0, src.f3_median_hz), 0.5, 2.0))
    alpha_fmt = math.exp(0.25 * math.log(r1) + 0.35 * math.log(r2) + 0.40 * math.log(r3))

    f0_st_diff = 12.0 * math.log2(max(50.0, tgt.f0_median_hz) / max(50.0, src.f0_median_hz))
    alpha_prior = float(np.clip((tgt.f0_median_hz / max(50.0, src.f0_median_hz)) ** 0.14, 0.84, 1.14))
    n_eff = min(int(src.n_formant_frames), int(tgt.n_formant_frames))
    w_f = float(n_eff / (n_eff + cfg["vtln_shrink_c"])) if n_eff > 0 else 0.0

    if abs(f0_st_diff) < 4.5:
        shrunk = 1.0 + w_f * (alpha_fmt - 1.0)
        deadzone = cfg["vtln_deadzone"]
        alpha = 1.0 if abs(shrunk - 1.0) < deadzone else float(np.clip(shrunk, 0.84, 1.16))
    else:
        alpha = w_f * alpha_fmt + (1.0 - w_f) * alpha_prior
        if f0_st_diff <= -4.5:
            alpha = min(alpha, 0.955)
        elif f0_st_diff >= 4.5:
            alpha = max(alpha, 1.025)
        alpha = float(np.clip(alpha, 0.78, 1.22))

    return round(alpha, 4), {
        "alpha": round(alpha, 4),
        "alpha_fmt": round(alpha_fmt, 4),
        "alpha_prior": round(alpha_prior, 4),
        "f0_st_diff": round(f0_st_diff, 2),
        "w_fmt": round(w_f, 4),
        "n_eff": n_eff,
    }


def _warp_log_env_3formant(
    log_env: np.ndarray,
    out_knots: np.ndarray,
    src_knots: np.ndarray,
    *,
    sr: int = SR,
    n_fft: int = N_FFT,
) -> np.ndarray:
    """Monotonic 3-formant piecewise PCHIP VTLN with vectorized Catmull-Rom cubic bin interpolation."""
    if log_env.shape[0] == 0:
        return log_env.copy()
    freqs = rfftfreq(n_fft, 1.0 / sr)
    pchip = PchipInterpolator(out_knots, src_knots, extrapolate=True)
    f_src = np.clip(pchip(freqs), 0.0, 0.5 * sr)
    m_bins = log_env.shape[1]
    df = float(sr) / float(n_fft)
    u = np.clip(f_src / df, 0.0, float(m_bins - 1))
    i1 = np.minimum(np.floor(u).astype(np.intp), m_bins - 2)
    t = u - i1
    t2 = t * t
    t3 = t2 * t
    w0 = 0.5 * (-t + 2.0 * t2 - t3)
    w1 = 0.5 * (2.0 - 5.0 * t2 + 3.0 * t3)
    w2 = 0.5 * (t + 4.0 * t2 - 3.0 * t3)
    w3 = 0.5 * (-t2 + t3)
    i0 = np.maximum(i1 - 1, 0)
    i2 = i1 + 1
    i3 = np.minimum(i1 + 2, m_bins - 1)
    return (
        log_env[:, i0] * w0[None, :]
        + log_env[:, i1] * w1[None, :]
        + log_env[:, i2] * w2[None, :]
        + log_env[:, i3] * w3[None, :]
    )


def _build_3formant_knots(
    src: VoiceCloneProfile,
    tgt: VoiceCloneProfile,
    alpha_raw: float,
    strength: float,
    *,
    sr: int = SR,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build monotonic (out_knots, src_knots) across F1/F2/F3 when both speakers have valid formants."""
    n_eff = min(int(src.n_formant_frames), int(tgt.n_formant_frames))
    if n_eff < 40:
        return None
    sf1, sf2, sf3 = float(src.f1_median_hz), float(src.f2_median_hz), float(src.f3_median_hz)
    tf1, tf2, tf3 = float(tgt.f1_median_hz), float(tgt.f2_median_hz), float(tgt.f3_median_hz)
    vals = (sf1, sf2, sf3, tf1, tf2, tf3)
    if not all(math.isfinite(v) for v in vals):
        return None
    if not (220.0 <= sf1 <= 950.0 and 900.0 <= sf2 <= 2900.0 and 2000.0 <= sf3 <= 4600.0):
        return None
    if not (220.0 <= tf1 <= 950.0 and 900.0 <= tf2 <= 2900.0 and 2000.0 <= tf3 <= 4600.0):
        return None
    if (sf2 - sf1) < 300.0 or (sf3 - sf2) < 450.0 or (tf2 - tf1) < 300.0 or (tf3 - tf2) < 450.0:
        return None
    if abs(tf1 - sf1) < 1e-3 and abs(tf2 - sf2) < 1e-3 and abs(tf3 - sf3) < 1e-3:
        return None

    w_f = float(n_eff / (n_eff + 180.0))
    ratios = []
    for sf, tf in ((sf1, tf1), (sf2, tf2), (sf3, tf3)):
        r_raw = float(np.clip(tf / sf, 0.72, 1.38))
        r_shrunk = alpha_raw + w_f * (r_raw - alpha_raw)
        ratios.append(float(np.clip(r_shrunk, 0.76, 1.32)))

    nyq = 0.5 * sr
    r_hi = float(np.clip(ratios[2], 0.76, 1.24))
    if r_hi <= 1.0:
        src_top, tgt_top = 7500.0, max(float(sf3 * ratios[2]) + 400.0, 7500.0 * r_hi)
    else:
        src_top, tgt_top = max(sf3 + 400.0, 7500.0 / r_hi), 7500.0
    src_knots = np.array([0.0, sf1, sf2, sf3, src_top, nyq], dtype=np.float64)
    raw_tgt_knots = np.array([0.0, sf1 * ratios[0], sf2 * ratios[1], sf3 * ratios[2], tgt_top, nyq], dtype=np.float64)
    for k in (1, 2, 3):
        if raw_tgt_knots[k] < raw_tgt_knots[k - 1] + 220.0:
            return None
    if raw_tgt_knots[3] > 6300.0:
        return None

    out_knots = src_knots + float(strength) * (raw_tgt_knots - src_knots)
    if float(np.max(np.abs(out_knots - src_knots))) < 8.0:
        return None
    return out_knots, src_knots


def _build_4formant_knots(
    src: VoiceCloneProfile,
    tgt: VoiceCloneProfile,
    strength: float,
    *,
    sr: int = SR,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build monotonic 4-formant PCHIP VTLN knots with proportionally scaled upper-tube anchor."""
    sf_l = getattr(src, "true_f14_hz", [])
    tf_l = getattr(tgt, "true_f14_hz", [])
    if len(sf_l) != 4 or len(tf_l) != 4:
        return None
    if sf_l == tf_l and (
        abs(float(src.f2_median_hz) - float(tgt.f2_median_hz)) > 10.0
        or abs(float(src.f3_median_hz) - float(tgt.f3_median_hz)) > 10.0
    ):
        return None
    sf = np.asarray(sf_l, dtype=np.float64)
    tf = np.asarray(tf_l, dtype=np.float64)
    if not (np.all(np.isfinite(sf)) and np.all(np.isfinite(tf))):
        return None
    if sf[0] < 120.0 or tf[0] < 120.0 or sf[3] >= 5500.0 or tf[3] >= 5500.0:
        return None
    if np.any(np.diff(sf) < 200.0) or np.any(np.diff(tf) < 200.0):
        return None

    raw_r = np.clip(tf / np.maximum(sf, 150.0), 0.72, 1.32)
    f0_st = abs(12.0 * math.log2(max(50.0, float(tgt.f0_median_hz)) / max(50.0, float(src.f0_median_hz))))
    w_f0_gate = float(np.clip((f0_st - 1.5) / 3.0, 0.0, 1.0))
    ratios = 1.0 + w_f0_gate * (raw_r - 1.0)
    eff_r = 1.0 + float(strength) * (ratios - 1.0)
    eff_tf = sf * eff_r
    for k in range(1, 4):
        eff_tf[k] = max(eff_tf[k], eff_tf[k - 1] + 220.0)
    r_hi = float(np.clip(0.5 * eff_r[2] + 0.5 * eff_r[3], 0.76, 1.24))
    if r_hi <= 1.0:
        src_top, tgt_top = 7500.0, max(float(eff_tf[3]) + 400.0, 7500.0 * r_hi)
    else:
        src_top, tgt_top = max(float(sf[3]) + 400.0, 7500.0 / r_hi), 7500.0
    nyq = 0.5 * sr
    src_knots = np.array([0.0, sf[0], sf[1], sf[2], sf[3], src_top, nyq], dtype=np.float64)
    out_knots = np.array([0.0, eff_tf[0], eff_tf[1], eff_tf[2], eff_tf[3], tgt_top, nyq], dtype=np.float64)
    return out_knots, src_knots


def _restore_q8_24_sharpness(ve: np.ndarray, target_q8: float, *, n_fft: int = N_FFT) -> np.ndarray:
    """Restore softened mid-quefrency formant contrast with exact per-frame linear-power conservation."""
    if len(ve) < 4:
        return ve
    cep = log_env_to_cep(ve, n_cep=28)
    q_med = float(np.median(np.sqrt(np.sum(cep[:, 8:24] ** 2, axis=1))))
    if q_med >= target_q8 or q_med < 1.0:
        return ve
    ratio = float(np.clip(target_q8 / q_med, 1.0, 1.28))
    gain = ratio - 1.0
    w_q = np.zeros(28, dtype=np.float64)
    w_q[8:24] = np.sin(np.linspace(0.25 * math.pi, 0.85 * math.pi, 16, dtype=np.float64))
    w_q[24:26] = 0.30
    delta_env = cep_to_log_env(cep * (gain * w_q)[None, :], n_bins=n_fft // 2 + 1)
    pre_p = np.sum(np.exp(2.0 * ve), axis=1)
    env_s = ve + delta_env
    post_p = np.sum(np.exp(2.0 * env_s), axis=1)
    env_s += (0.5 * np.log(np.maximum(pre_p, 1e-18) / np.maximum(post_p, 1e-18)))[:, None]
    return np.clip(env_s, -16.0, 5.0)


def apply_clone_to_control(
    ctrl: LarynxControl,
    src: VoiceCloneProfile,
    tgt: VoiceCloneProfile,
    *,
    strength: float = 0.85,
    clone_f0: bool = True,
    clone_glottal: bool = True,
    base_coherent_phasor: np.ndarray | None = None,
    ceiling: str | None = None,
    lsf_xfer_scale: float = 1.0,
) -> tuple[LarynxControl, np.ndarray | None, dict[str, Any]]:
    """Transform Stage 5 LarynxControl timbre, F0, glottal waveshape/phase, and BAP toward `tgt`.

    `ceiling` selects the similarity-ceiling preset: None/'release' (Stage 14c, default)
    or 'baseline' (pre-14c conservative behaviour) for A/B ablation.
    """
    out = ctrl.copy()
    cfg = _ceiling_cfg(ceiling)
    s = float(np.clip(strength, 0.0, 1.0))
    n_fr = len(out.f0_hz)
    if s <= 1e-4 or n_fr == 0:
        return out, base_coherent_phasor, {"strength": 0.0, "alpha": 1.0}

    sr = int(out.sr)
    n_fft = int(out.n_fft)
    freqs = rfftfreq(n_fft, 1.0 / sr)
    v_mask = out.voiced & (out.f0_hz > 40.0)
    u_mask = ~v_mask
    f0_st_diff_glob = 12.0 * math.log2(max(50.0, float(tgt.f0_median_hz)) / max(50.0, float(src.f0_median_hz)))
    xgen_male_w = (
        float(np.clip((-f0_st_diff_glob - 7.0) / 5.0, 0.0, 1.0))
        if (clone_f0 and ceiling != "baseline" and not (src.profile_id == tgt.profile_id))
        else 0.0
    )
    same_gender_male_w = (
        float(np.clip((175.0 - max(float(src.f0_median_hz), float(tgt.f0_median_hz))) / 25.0, 0.0, 1.0))
        if (clone_f0 and ceiling != "baseline" and not (src.profile_id == tgt.profile_id))
        else 0.0
    )

    # 1. Asymmetric quantile F0 transfer (captures skewed lively high peaks OR steady deep lows)
    if clone_f0 and np.any(v_mask):
        src_f0_ref = max(50.0, float(src.f0_median_hz))
        tgt_f0_ref = max(55.0, float(tgt.f0_median_hz))
        log_f0_src = np.log(out.f0_hz[v_mask])
        utt_med_log = float(np.median(log_f0_src)) if log_f0_src.size >= 16 else math.log(src_f0_ref)
        anchor_log = 0.30 * math.log(src_f0_ref) + 0.70 * utt_med_log
        s_f0 = min(1.0, s / 0.85)
        tgt_med_log = anchor_log + s_f0 * (math.log(tgt_f0_ref) - anchor_log)

        s_p10 = float(getattr(src, "f0_p10_hz", 0.0))
        s_p90 = float(getattr(src, "f0_p90_hz", 0.0))
        t_p10 = float(getattr(tgt, "f0_p10_hz", 0.0))
        t_p90 = float(getattr(tgt, "f0_p90_hz", 0.0))
        s_lo = math.log(src_f0_ref / s_p10) if (s_p10 > 40.0 and src_f0_ref > s_p10) else 1.28 * max(0.05, float(src.f0_log_std))
        s_hi = math.log(s_p90 / src_f0_ref) if (s_p90 > src_f0_ref) else 1.28 * max(0.05, float(src.f0_log_std))
        t_lo = math.log(tgt_f0_ref / t_p10) if (t_p10 > 40.0 and tgt_f0_ref > t_p10) else 1.28 * max(0.05, float(tgt.f0_log_std))
        t_hi = math.log(t_p90 / tgt_f0_ref) if (t_p90 > tgt_f0_ref) else 1.28 * max(0.05, float(tgt.f0_log_std))
        if src.profile_id == tgt.profile_id and abs(tgt_f0_ref - src_f0_ref) < 1e-3:
            r_lo = 1.0
            r_hi = 1.0
        else:
            if log_f0_src.size >= 24:
                utt_lo = max(0.06, anchor_log - float(np.percentile(log_f0_src, 10)))
                utt_hi = max(0.06, float(np.percentile(log_f0_src, 90)) - anchor_log)
                s_lo_eff = 0.35 * s_lo + 0.65 * utt_lo
                s_hi_eff = 0.35 * s_hi + 0.65 * utt_hi
            else:
                s_lo_eff, s_hi_eff = s_lo, s_hi
            r_lo = float(np.clip(t_lo / max(0.06, s_lo_eff), 0.55, 1.65))
            r_hi = float(np.clip(t_hi / max(0.06, s_hi_eff), 0.55, 1.65))
            if xgen_male_w > 0.05:
                r_hi = min(r_hi, 1.05)

        delta_f0 = log_f0_src - anchor_log
        scale_f0 = np.where(delta_f0 < 0.0, 1.0 + s_f0 * (r_lo - 1.0), 1.0 + s_f0 * (r_hi - 1.0))
        log_f0_new = tgt_med_log + scale_f0 * delta_f0

        # V3 Prosody style: F0 agility smoothing & breath-group declination (zero change when src == tgt)
        src_ag = float(getattr(src, "f0_agility_st", 0.0))
        tgt_ag = float(getattr(tgt, "f0_agility_st", 0.0))
        log_f0_full = np.zeros(n_fr, dtype=np.float64)
        log_f0_full[v_mask] = log_f0_new
        if xgen_male_w > 0.05:
            w_calm = 0.22 * s_f0 * xgen_male_w
            k_calm = np.hanning(7)[1:-1]
            k_calm /= np.sum(k_calm)
            v_int = v_mask.astype(np.int8)
            dv = np.diff(np.pad(v_int, (1, 1)))
            for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
                if e_i - s_i >= 9:
                    seg = log_f0_full[s_i:e_i]
                    pad_seg = np.pad(seg, (2, 2), mode="edge")
                    sm_seg = np.convolve(pad_seg, k_calm, mode="valid")
                    log_f0_full[s_i:e_i] = (1.0 - w_calm) * seg + w_calm * sm_seg
        if src_ag > 0.01 and tgt_ag > 0.01 and abs(tgt_ag - src_ag) > 0.005:
            ag_ratio = tgt_ag / src_ag
            if ag_ratio < 0.92:
                w_sm = s_f0 * float(np.clip((0.95 - ag_ratio) / 0.45, 0.0, 0.55))
                k_sm = np.hanning(7)
                k_sm /= np.sum(k_sm)
                v_int = v_mask.astype(np.int8)
                dv = np.diff(np.pad(v_int, (1, 1)))
                for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
                    if e_i - s_i >= 9:
                        seg = log_f0_full[s_i:e_i]
                        pad_seg = np.pad(seg, (3, 3), mode="edge")
                        sm_seg = np.convolve(pad_seg, k_sm, mode="valid")
                        log_f0_full[s_i:e_i] = (1.0 - w_sm) * seg + w_sm * sm_seg

        src_dec = float(getattr(src, "phrase_declin_st_per_s", 0.0))
        tgt_dec = float(getattr(tgt, "phrase_declin_st_per_s", 0.0))
        if abs(src_dec) > 1e-4 and abs(tgt_dec) > 1e-4 and abs(tgt_dec - src_dec) > 0.15:
            d_slope_np_s = s_f0 * float(np.clip(tgt_dec - src_dec, -2.0, 1.5)) * 0.55 * (math.log(2.0) / 12.0)
            v_int = v_mask.astype(np.int8)
            dv = np.diff(np.pad(v_int, (1, 1)))
            v_starts = np.where(dv == 1)[0]
            v_ends = np.where(dv == -1)[0]
            bridged = v_mask.copy()
            for s_g, e_g in zip(v_ends[:-1], v_starts[1:]):
                if (e_g - s_g) <= 36:
                    bridged[s_g:e_g] = True
            bi = np.diff(np.pad(bridged.astype(np.int8), (1, 1)))
            max_shift_np = 1.8 * math.log(2.0) / 12.0
            for bs, be in zip(np.where(bi == 1)[0], np.where(bi == -1)[0]):
                if (be - bs) * HOP / float(sr) >= 0.45:
                    sub_idx = np.where(v_mask[bs:be])[0] + bs
                    if sub_idx.size >= 16:
                        t_s = sub_idx * (HOP / float(sr))
                        t_mid = float(np.mean(t_s))
                        shift_np = np.clip(d_slope_np_s * (t_s - t_mid), -max_shift_np, max_shift_np)
                        log_f0_full[sub_idx] += shift_np

        log_f0_v = log_f0_full[v_mask]
        if (
            not (src.profile_id == tgt.profile_id and abs(tgt_f0_ref - src_f0_ref) < 1e-3)
            and tgt_f0_ref < 0.82 * src_f0_ref
            and t_p90 > tgt_f0_ref
            and log_f0_v.size >= 24
            and float(cfg.get("lsf_gap_sharpen", 0.0)) > 0.0
        ):
            med_lf = float(np.median(log_f0_v))
            hi_d = log_f0_v - med_lf
            out_hi_p90 = float(np.percentile(hi_d, 90))
            tgt_hi_p90 = math.log(t_p90 / tgt_f0_ref)
            if out_hi_p90 > tgt_hi_p90 * 1.03:
                comp = s_f0 * (1.0 - float(np.clip(tgt_hi_p90 / max(1e-4, out_hi_p90), 0.45, 1.0)))
                log_f0_v = np.where(hi_d > 0.0, med_lf + hi_d * (1.0 - comp), log_f0_v)

        out.f0_hz[v_mask] = np.clip(np.exp(log_f0_v), 58.0, 480.0)

    # 2. Check V9 TrueHarmEnv fast-path eligibility before VTLN/V3 steps
    raw_v_env = out.log_env[v_mask].copy() if np.any(v_mask) else np.zeros((0, n_fft // 2 + 1), dtype=np.float64)
    tgt_cb_b64 = str(getattr(tgt, "manifold_codebook_b64", "") or "")
    src_cb_b64 = str(getattr(src, "source_codebook_b64", "") or getattr(src, "manifold_codebook_b64", "") or "")
    is_self_clone = (
        src.profile_id == tgt.profile_id
        and abs(float(tgt.f0_median_hz) - float(src.f0_median_hz)) < 1e-3
        and float(np.max(np.abs(tgt.voiced_env_mean - src.voiced_env_mean))) < 0.02
    )
    knots_4f = _build_4formant_knots(src, tgt, s, sr=sr) if (clone_f0 and np.any(v_mask)) else None
    use_v9 = bool(
        cfg.get("v9_trueharm", 0.0) > 0.5
        and clone_f0
        and s > 0.15
        and np.any(v_mask)
        and not is_self_clone
        and tgt_cb_b64
        and src_cb_b64
        and len(getattr(src, "true_env_mel_q32", [])) == 32
        and len(getattr(tgt, "true_env_mel_q32", [])) == 32
        and knots_4f is not None
    )

    # 3-formant/4-formant piecewise PCHIP + cubic VTLN warp for voice cloning (`clone_f0=True`),
    # preserving Stage 10/12 uniform pivot calibration when called purely for cross-lingual EQ (`clone_f0=False`)
    alpha_raw, vtln_info = estimate_clone_vtln(src, tgt, cfg)
    alpha_eff = 1.0 + s * (alpha_raw - 1.0)
    pre_q8_24 = 0.0
    vtln_mode = "identity"
    did_warp = False
    knots_3f: tuple[np.ndarray, np.ndarray] | None = None
    if use_v9:
        vtln_mode = "3formant_pchip"
        did_warp = True
    else:
        if np.any(v_mask):
            pre_cep = log_env_to_cep(out.log_env[v_mask], n_cep=26)
            pre_q8_24 = float(np.median(np.sqrt(np.sum(pre_cep[:, 8:24] ** 2, axis=1))))

        knots_3f = _build_3formant_knots(src, tgt, alpha_raw, s, sr=sr) if (clone_f0 and np.any(v_mask)) else None
        if knots_3f is not None and np.any(v_mask):
            out_knots, src_knots = knots_3f
            out.log_env[v_mask] = _warp_log_env_3formant(out.log_env[v_mask], out_knots, src_knots, sr=sr, n_fft=n_fft)
            vtln_mode = "3formant_pchip"
            did_warp = True
        elif abs(alpha_eff - 1.0) >= 1e-4 and np.any(v_mask):
            out.log_env[v_mask] = _warp_log_env_pivot(out.log_env[v_mask], alpha_eff, sr=sr, n_fft=n_fft)
            vtln_mode = "uniform_pivot"
            did_warp = True

    # 3. Voiced LTAS + adaptive tilt + chest sub-500Hz + OPE + 12-anchor manifold (or legacy 3-manner) + BRI
    eq_diag: dict[str, Any] = {}
    manner_weights: dict[str, float] = {}
    manifold_mode = "legacy_3manner"
    anchor_w_v: np.ndarray | None = None
    anchor_shrink_v: np.ndarray | None = None
    d_ope_db = 0.0
    w_tilt = 0.0
    hnr_w = 0.0
    if use_v9:
        d_ope_db = float(np.clip(tgt.ope_h1_h2_db - src.ope_h1_h2_db, -8.0, 8.0))
        if abs(d_ope_db) > 1e-4 and out.rd is not None:
            out.rd[v_mask] = np.clip(
                out.rd[v_mask] + s * float(np.clip(0.042 * d_ope_db, -0.32, 0.35)),
                0.55,
                2.05,
            )
    elif np.any(v_mask):
        src_env_unwarped = src.voiced_env_mean
        src_env_warped = src_env_unwarped
        warp_tilt_delta_db = 0.0
        if knots_3f is not None:
            out_knots, src_knots = knots_3f
            src_env_warped = _warp_log_env_3formant(src_env_unwarped[None, :], out_knots, src_knots, sr=sr, n_fft=n_fft)[0]
            s_unw, _ = linear_tilt_fit(normalize_env_shared_band(src_env_unwarped, freqs), freqs)
            s_wrp, _ = linear_tilt_fit(normalize_env_shared_band(src_env_warped, freqs), freqs)
            warp_tilt_delta_db = (s_wrp - s_unw) * DB_PER_NP
        elif abs(alpha_eff - 1.0) >= 1e-4:
            src_env_warped = _warp_log_env_pivot(src_env_unwarped[None, :], alpha_eff, sr=sr, n_fft=n_fft)[0]
            s_unw, _ = linear_tilt_fit(normalize_env_shared_band(src_env_unwarped, freqs), freqs)
            s_wrp, _ = linear_tilt_fit(normalize_env_shared_band(src_env_warped, freqs), freqs)
            warp_tilt_delta_db = (s_wrp - s_unw) * DB_PER_NP

        f0_shift_oct = abs(math.log2(max(50.0, tgt.f0_median_hz) / max(50.0, src.f0_median_hz)))
        if clone_f0:
            w_tilt_hi = cfg["w_tilt_hi"]
            w_tilt_lo = cfg["w_tilt_lo"]
            w_tilt = float(np.clip(w_tilt_hi - (w_tilt_hi - w_tilt_lo) * min(1.0, f0_shift_oct / 0.85), w_tilt_lo, w_tilt_hi))
            if xgen_male_w > 0.0:
                w_tilt = max(w_tilt, 0.18 + 0.16 * xgen_male_w)
            q_timb = 20
            c_lim = 1.45
            ridge_damp = 0.15
        else:
            w_tilt = float(np.clip(0.55 - 0.35 * min(1.0, f0_shift_oct / 0.85), 0.20, 0.55))
            q_timb = 18
            c_lim = 1.10
            ridge_damp = 0.65

        base_curve, eq_diag = decompose_envelope_eq(
            src_env=src_env_warped,
            tgt_env=tgt.voiced_env_mean,
            freqs=freqs,
            src_tilt_db_oct=src.tilt_db_per_oct + warp_tilt_delta_db,
            tgt_tilt_db_oct=tgt.tilt_db_per_oct,
            n_fft=n_fft,
            q_timbre=q_timb,
            tilt_anchor_weight=w_tilt,
            eq_mode="blind_tilt_anchor",
            channel_ridge_damp=ridge_damp,
            clip_lim=c_lim,
        )

        # Wideband extension (>7.2 kHz): keep genuine 24 kHz HF timbre differences instead of flat clamp
        if tgt.effective_bw_hz >= 9000.0:
            src_n = normalize_env_shared_band(src_env_warped, freqs)
            tgt_n = normalize_env_shared_band(tgt.voiced_env_mean, freqs)
            wb_sm = v6_cloner._cepstral_smooth_1d(tgt_n - src_n, n_fft=n_fft, q_max=18)
            wb_sm = np.clip(wb_sm, -1.10, 1.10)
            u_wb = np.clip((freqs - 7200.0) / 1400.0, 0.0, 1.0)
            hi_taper = np.where(freqs > 9500.0, np.clip(1.0 - (freqs - 9500.0) / 2200.0, 0.0, 1.0), 1.0)
            w_wb = 0.5 * (1.0 - np.cos(math.pi * u_wb)) * hi_taper
            base_curve = (1.0 - w_wb) * base_curve + w_wb * wb_sm

        # Glottal open quotient shelf (OPE) + LF Rd shift
        ope_lim = 8.0 if clone_f0 else 4.5
        d_ope_db = float(np.clip(tgt.ope_h1_h2_db - src.ope_h1_h2_db, -ope_lim, ope_lim))
        if abs(d_ope_db) > 1e-4:
            u_ope = np.clip((freqs - 400.0) / 1100.0, 0.0, 1.0)
            ope_shelf = (1.0 - 0.5 * (1.0 - np.cos(math.pi * u_ope))) * float(
                np.clip(0.18 * d_ope_db / DB_PER_NP, -0.22 if clone_f0 else -0.16, 0.22 if clone_f0 else 0.16)
            )
            base_curve = np.clip(base_curve + ope_shelf, -1.35 if clone_f0 else -1.15, 1.35 if clone_f0 else 1.15)
            if out.rd is not None:
                rd_gain = 0.042 if clone_f0 else 0.035
                rd_lo, rd_hi = (-0.32, 0.35) if clone_f0 else (-0.18, 0.22)
                out.rd[v_mask] = np.clip(
                    out.rd[v_mask] + s * float(np.clip(rd_gain * d_ope_db, rd_lo, rd_hi)),
                    0.55,
                    2.05,
                )

        pre_pwr = np.sum(np.exp(2.0 * out.log_env[v_mask]), axis=1)
        env_shifted = out.log_env[v_mask] + (s * base_curve)[None, :]

        # V3 8-band sub-500 Hz chest resonance residual (captures 100-450 Hz male chest fullness)
        src_chest = getattr(src, "chest_band_rel_np_8", [])
        tgt_chest = getattr(tgt, "chest_band_rel_np_8", [])
        if clone_f0 and len(src_chest) == 8 and len(tgt_chest) == 8:
            raw_diff_c = np.asarray(tgt_chest, dtype=np.float64) - np.asarray(src_chest, dtype=np.float64)
            if float(np.max(np.abs(raw_diff_c))) > 1e-5:
                m_450_1800 = (freqs >= 450.0) & (freqs <= 1800.0)
                base_rel_c = np.interp(
                    np.asarray(CHEST_CENTERS_HZ, dtype=np.float64),
                    freqs,
                    base_curve - float(np.mean(base_curve[m_450_1800])),
                )
                resid_c = np.clip(raw_diff_c - base_rel_c, -1.25, 1.25)
                knots_x = np.array([0.0, *CHEST_CENTERS_HZ, 1500.0, 0.5 * sr], dtype=np.float64)
                knots_y = np.array([resid_c[0], *resid_c, 0.0, 0.0], dtype=np.float64)
                chest_raw = np.interp(freqs, knots_x, knots_y)
                w_chest = np.clip((freqs - 65.0) / 40.0, 0.0, 1.0) * (
                    1.0 - 0.5 * (1.0 - np.cos(math.pi * np.clip((freqs - 520.0) / 520.0, 0.0, 1.0)))
                )
                chest_curve = np.clip(chest_raw * w_chest, -1.10, 1.10)
                env_shifted = env_shifted + (s * chest_curve)[None, :]

        # V3 12-Anchor Canonical Voiced Manifold Transfer (fallback to legacy 3-manner if unavailable or clone_f0=False)
        src_anc = getattr(src, "voiced_anchor_ceps_q18", [])
        tgt_anc = getattr(tgt, "voiced_anchor_ceps_q18", [])
        src_cm = getattr(src, "voiced_coord_mean", [])
        src_cs = getattr(src, "voiced_coord_std", [])
        src_cnt = getattr(src, "voiced_anchor_counts", [])
        tgt_cnt = getattr(tgt, "voiced_anchor_counts", [])
        has_v3_manifold = (
            clone_f0
            and len(src_anc) == N_VOICED_ANCHORS
            and len(tgt_anc) == N_VOICED_ANCHORS
            and len(src_cm) == 4
            and len(src_cs) == 4
            and len(src_cnt) == N_VOICED_ANCHORS
            and len(tgt_cnt) == N_VOICED_ANCHORS
        )
        if has_v3_manifold:
            manifold_mode = "v3_12anchor"
            raw_c = compute_canonical_voiced_coords(
                normalize_env_shared_band(ctrl.log_env[v_mask], freqs),
                freqs,
                src.f1_median_hz,
                src.f2_median_hz,
                src.f3_median_hz,
            )
            src_cm_arr = np.asarray(src_cm, dtype=np.float64)
            src_cs_arr = np.maximum(np.asarray(src_cs, dtype=np.float64), 0.08)
            c_center = (0.35 * np.mean(raw_c, axis=0) + 0.65 * src_cm_arr) if len(raw_c) >= 16 else src_cm_arr
            z_v = (raw_c - c_center[None, :]) / src_cs_arr[None, :]
            anchor_w_v = voiced_anchor_weights(z_v)

            band_taper = np.clip((freqs - 95.0) / 120.0, 0.0, 1.0) * np.where(
                freqs > 7600.0, np.clip(1.0 - (freqs - 7600.0) / 1800.0, 0.0, 1.0), 1.0
            )
            anchor_deltas = np.zeros((N_VOICED_ANCHORS, n_fft // 2 + 1), dtype=np.float64)
            anchor_shrink_v = np.zeros(N_VOICED_ANCHORS, dtype=np.float64)
            active_k: list[int] = []
            for k in range(N_VOICED_ANCHORS):
                n_eff_k = min(int(src_cnt[k]), int(tgt_cnt[k]))
                w_k = float(n_eff_k / (n_eff_k + 35.0)) if n_eff_k > 0 else 0.0
                anchor_shrink_v[k] = w_k
                if w_k >= 0.03:
                    active_k.append(k)
            if active_k:
                d_src_mat = np.stack([_ceps_decode(src_anc[k], n_fft=n_fft) for k in active_k], axis=0)
                if knots_3f is not None:
                    d_src_mat = _warp_log_env_3formant(d_src_mat, knots_3f[0], knots_3f[1], sr=sr, n_fft=n_fft)
                elif abs(alpha_eff - 1.0) >= 1e-4:
                    d_src_mat = _warp_log_env_pivot(d_src_mat, alpha_eff, sr=sr, n_fft=n_fft)
                for idx_k, k in enumerate(active_k):
                    d_tgt_k = _ceps_decode(tgt_anc[k], n_fft=n_fft)
                    diff_k = normalize_env_shared_band(d_tgt_k - d_src_mat[idx_k], freqs)
                    anchor_deltas[k] = anchor_shrink_v[k] * np.clip(diff_k, -0.85, 0.85) * band_taper

            env_shifted = env_shifted + s * (anchor_w_v @ anchor_deltas)
        else:
            # Legacy shrunk 3-manner q=14 offset deltas
            m_labels = classify_acoustic_manner(ctrl.log_env, ctrl.voiced, ctrl.f0_hz, freqs)
            v_labels = m_labels[np.where(v_mask)[0]]
            for cls_id, cls_name in zip((1, 2, 3), MANNER_NAMES):
                cls_pos = np.where(v_labels == cls_id)[0]
                if cls_pos.size == 0:
                    manner_weights[cls_name] = 0.0
                    continue
                n_eff = min(int(src.manner_counts.get(cls_name, 0)), int(tgt.manner_counts.get(cls_name, 0)))
                w_c = float(n_eff / (n_eff + 260.0)) if n_eff > 0 else 0.0
                manner_weights[cls_name] = round(w_c, 4)
                if w_c < 0.04:
                    continue
                d_src_c = _ceps_decode(src.manner_deltas_q14[cls_name], n_fft=n_fft)
                if abs(alpha_eff - 1.0) >= 1e-4:
                    d_src_c = _warp_log_env_pivot(d_src_c[None, :], alpha_eff, sr=sr, n_fft=n_fft)[0]
                d_tgt_c = _ceps_decode(tgt.manner_deltas_q14[cls_name], n_fft=n_fft)
                extra_c = s * w_c * np.clip(normalize_env_shared_band(d_tgt_c - d_src_c, freqs), -0.35, 0.35)
                env_shifted[cls_pos] += extra_c[None, :]

        # Formant peak sharpness contrast (BRI, q=8..28)
        n_bri = min(int(src.n_formant_frames), int(tgt.n_formant_frames))
        w_bri = float(n_bri / (n_bri + 320.0)) if n_bri > 0 else 0.0
        raw_bri = tgt.bri_formant_sharp_db / max(1.0, src.bri_formant_sharp_db)
        bri_ratio = 1.0 + s * w_bri * float(np.clip(raw_bri - 1.0, -0.12, 0.12))
        env_shifted = _apply_bri_contrast(env_shifted, bri_ratio=bri_ratio, n_fft=n_fft)

        post_pwr = np.sum(np.exp(2.0 * env_shifted), axis=1)
        gain_adj = 0.5 * np.log(np.maximum(pre_pwr, 1e-18) / np.maximum(post_pwr, 1e-18))
        env_shifted = env_shifted + gain_adj[:, None]

        # Power-preserving q8_24 formant contrast restoration if VTLN warp softened formants
        if clone_f0 and did_warp and float(np.max(np.abs(tgt.voiced_env_mean - src.voiced_env_mean))) > 0.05 and len(env_shifted) >= 4:
            tgt_q8_raw = float(getattr(tgt, "q8_24_median", 0.0))
            q_ref = tgt_q8_raw * 0.96 if tgt_q8_raw > 1.0 else pre_q8_24 * 0.96
            q_tgt = min(11.6, max(pre_q8_24 * 0.96, q_ref))
            env_shifted = _restore_q8_24_sharpness(env_shifted, q_tgt, n_fft=n_fft)

        out.log_env[v_mask] = env_shifted

    # 4. V3 6-stratum unvoiced consonant manifold + mild VTLN (fallback to legacy slope/level)
    uv_mode = "legacy_uv_slope"
    src_uv_ceps = getattr(src, "uv_strata_ceps_q16", [])
    tgt_uv_ceps = getattr(tgt, "uv_strata_ceps_q16", [])
    src_uv_cents = getattr(src, "uv_strata_centroids_hz", [])
    n_uv_eff = min(int(getattr(src, "uv_strata_count", 0)), int(getattr(tgt, "uv_strata_count", 0)))
    has_v3_uv = (
        clone_f0
        and n_uv_eff >= 12
        and len(src_uv_ceps) == N_UV_STRATA
        and len(tgt_uv_ceps) == N_UV_STRATA
        and len(src_uv_cents) == N_UV_STRATA
    )
    if np.any(u_mask):
        if has_v3_uv:
            uv_mode = "v3_6stratum"
            m_ue = (freqs >= 400.0) & (freqs <= 8500.0)
            u_lvl_track = np.mean(out.log_env[:, m_ue], axis=1)
            max_u_lvl = float(np.max(u_lvl_track[u_mask]))
            u_act = u_mask & (u_lvl_track > max(-12.5, max_u_lvl - 5.5))
            uv_alpha = float(np.clip(1.0 + 0.55 * (alpha_eff - 1.0), 0.82, 1.18))
            uv_identical = (
                abs(uv_alpha - 1.0) < 1e-4
                and np.allclose(src_uv_ceps, tgt_uv_ceps, atol=1e-5)
                and abs(tgt.unvoiced_rel_level_np - src.unvoiced_rel_level_np) < 1e-5
            )
            if np.any(u_act) and not uv_identical:
                _, c_u = compute_uv_norm_and_centroids(out.log_env[u_act], freqs)
                pre_u_pwr = np.sum(np.exp(2.0 * out.log_env[u_act]), axis=1)
                if abs(uv_alpha - 1.0) >= 1e-4:
                    u_env = _warp_log_env_pivot(out.log_env[u_act], uv_alpha, sr=sr, n_fft=n_fft)
                else:
                    u_env = out.log_env[u_act].copy()

                src_cents = np.maximum(400.0, np.asarray(src_uv_cents, dtype=np.float64))
                d_oct = np.log2(np.maximum(400.0, c_u)[:, None] / src_cents[None, :])
                logits_u = -0.5 * (d_oct / 0.30) ** 2
                logits_u -= np.max(logits_u, axis=1, keepdims=True)
                ex_u = np.exp(logits_u)
                w_u = ex_u / np.maximum(np.sum(ex_u, axis=1, keepdims=True), 1e-12)

                u_bp = np.clip((freqs - 350.0) / 350.0, 0.0, 1.0) * np.where(
                    freqs > 7600.0, np.clip(1.0 - (freqs - 7600.0) / 2000.0, 0.0, 1.0), 1.0
                )
                d_uv = np.zeros((N_UV_STRATA, n_fft // 2 + 1), dtype=np.float64)
                for r in range(N_UV_STRATA):
                    su = _ceps_decode(src_uv_ceps[r], n_fft=n_fft)
                    if abs(uv_alpha - 1.0) >= 1e-4:
                        su = _warp_log_env_pivot(su[None, :], uv_alpha, sr=sr, n_fft=n_fft)[0]
                    tu = _ceps_decode(tgt_uv_ceps[r], n_fft=n_fft)
                    d_uv[r] = np.clip(tu - su, -1.25, 1.25) * u_bp

                w_uv = float(n_uv_eff / (n_uv_eff + 24.0))
                u_env = u_env + (s * w_uv) * (w_u @ d_uv)
                post_u_pwr = np.sum(np.exp(2.0 * u_env), axis=1)
                u_env += (0.5 * np.log(np.maximum(pre_u_pwr, 1e-18) / np.maximum(post_u_pwr, 1e-18)))[:, None]
                d_u_lvl = float(np.clip(tgt.unvoiced_rel_level_np - src.unvoiced_rel_level_np, -0.35, 0.35))
                out.log_env[u_act] = np.clip(u_env + (0.35 * s * d_u_lvl), -16.0, 5.0)
        else:
            u_ramp = np.clip((freqs - 800.0) / 800.0, 0.0, 1.0)
            hi_taper = np.where(freqs > 7200.0, np.clip(1.0 - (freqs - 7200.0) / 1800.0, 0.0, 1.0), 1.0)
            d_u_slope = float(np.clip(tgt.unvoiced_tilt_slope - src.unvoiced_tilt_slope, -0.35, 0.35))
            u_shift = np.clip(u_ramp * hi_taper * d_u_slope * np.log2(np.clip(freqs, 1000.0, 7200.0) / 3000.0), -0.30, 0.30)
            d_u_lvl = float(np.clip(tgt.unvoiced_rel_level_np - src.unvoiced_rel_level_np, -0.25, 0.25))
            out.log_env[u_mask] = out.log_env[u_mask] + (s * u_shift)[None, :] + (0.35 * s * d_u_lvl)

    # 5. Per-anchor + global 6-Band Voiced BAP Transfer + natural low-F0 huskiness / creak
    rec_subharm = 0.0
    if np.any(v_mask):
        tgt_bap = np.asarray(tgt.bap6_voiced_median, dtype=np.float64)
        src_bap = np.asarray(src.bap6_voiced_median, dtype=np.float64)
        if len(tgt_bap) == N_BAP and len(src_bap) == N_BAP:
            d_lim = 2.1 if clone_f0 else 1.4
            d_logit_glob = np.clip(v6_cloner._logit(tgt_bap) - v6_cloner._logit(src_bap), -d_lim, d_lim)
            d_logit_frame = np.repeat(d_logit_glob[None, :], int(np.sum(v_mask)), axis=0)

            src_abap = getattr(src, "voiced_anchor_bap6", [])
            tgt_abap = getattr(tgt, "voiced_anchor_bap6", [])
            if (
                clone_f0
                and anchor_w_v is not None
                and anchor_shrink_v is not None
                and len(src_abap) == N_VOICED_ANCHORS
                and len(tgt_abap) == N_VOICED_ANCHORS
            ):
                s_ab = np.clip(np.asarray(src_abap, dtype=np.float64), 0.005, 0.985)
                t_ab = np.clip(np.asarray(tgt_abap, dtype=np.float64), 0.005, 0.985)
                extra_ab = (v6_cloner._logit(t_ab) - v6_cloner._logit(tgt_bap)[None, :]) - (
                    v6_cloner._logit(s_ab) - v6_cloner._logit(src_bap)[None, :]
                )
                d_anchor_bap = anchor_shrink_v[:, None] * np.clip(extra_ab, -0.9, 0.9)
                d_logit_frame = np.clip(d_logit_frame + (anchor_w_v @ d_anchor_bap), -2.4, 2.4)

            bap_scale_s = 0.90 if clone_f0 else 0.75
            out.bap[v_mask] = np.clip(
                v6_cloner._sigmoid(v6_cloner._logit(out.bap[v_mask]) + (bap_scale_s * s) * d_logit_frame),
                0.005,
                0.985,
            )
            if tgt_bap[0] <= 0.04 and float(np.max(np.abs(tgt_bap - src_bap))) > 1e-4:
                out.bap[v_mask, 0] = np.minimum(out.bap[v_mask, 0], cfg["bap0_ceiling"])

        # Stage 14c: HNR / breathiness transfer. `hnr_median_db` was extracted but never
        # migrated. A higher target HNR means a cleaner, less breathy voice: push the 6-band
        # BAP down (logit domain) and reduce jitter/shimmer; a lower target HNR adds breath.
        # Guarded by sample-count shrink so a noisy 1-shot reference cannot dominate.
        hnr_w = 0.0
        if clone_f0 and cfg["hnr_w_gain"] > 0.0:
            src_hnr = float(getattr(src, "hnr_median_db", 0.0) or 0.0)
            tgt_hnr = float(getattr(tgt, "hnr_median_db", 0.0) or 0.0)
            if src_hnr > 1.0 and tgt_hnr > 1.0 and abs(tgt_hnr - src_hnr) > 0.15:
                n_voiced = int(np.count_nonzero(v_mask))
                shrink = n_voiced / (n_voiced + 180.0)
                # dB -> bounded logit delta: ~0.09 per dB, capped by cfg.
                d_hnr_logit = float(np.clip(cfg["hnr_w_gain"] * 0.09 * (src_hnr - tgt_hnr), -cfg["hnr_bap_cap"], cfg["hnr_bap_cap"]))
                hnr_w = s * shrink * d_hnr_logit
                if abs(hnr_w) > 1e-4 and np.any(v_mask):
                    # Broadcast over the 6 bands with a mild high-band emphasis: breath/aspiration
                    # lives mostly above F1, so upper bands receive a slightly larger shift.
                    band_w = np.asarray([0.70, 0.85, 1.00, 1.05, 1.00, 0.90], dtype=np.float64)
                    out.bap[v_mask] = np.clip(
                        v6_cloner._sigmoid(v6_cloner._logit(np.clip(out.bap[v_mask], 1e-4, 1 - 1e-4)) + hnr_w * band_w[None, :]),
                        0.005,
                        0.985,
                    )
                    # Jitter/shimmer follow the same sign as the BAP push: a breathier target
                    # (hnr_w > 0) gets more cycle perturbation, a cleaner target gets less.
                    jit_delta = float(np.clip(0.0022 * hnr_w / max(1e-6, cfg["hnr_bap_cap"]), -0.003, 0.003))
                    shim_delta = float(np.clip(0.0090 * hnr_w / max(1e-6, cfg["hnr_bap_cap"]), -0.012, 0.012))
                    if out.jitter_frac is not None:
                        out.jitter_frac[v_mask] = np.clip(out.jitter_frac[v_mask] + jit_delta, 0.001, 0.03)
                    if out.shimmer_frac is not None:
                        out.shimmer_frac[v_mask] = np.clip(out.shimmer_frac[v_mask] + shim_delta, 0.006, 0.12)

        if clone_f0:
            d_creak = max(0.0, float(getattr(tgt, "creak_subharm_score", 0.0)) - float(getattr(src, "creak_subharm_score", 0.0)))
            rec_subharm = float(np.clip(s * d_creak, 0.0, 0.16))
            if d_creak > 0.02:
                creak_w = min(1.0, d_creak / 0.12)
                low_v = v_mask & (out.f0_hz <= max(70.0, float(tgt.f0_median_hz) * 1.06))
                if np.any(low_v):
                    if out.jitter_frac is not None:
                        out.jitter_frac[low_v] = np.clip(out.jitter_frac[low_v] + 0.0045 * s * creak_w, 0.0, 0.03)
                    if out.shimmer_frac is not None:
                        out.shimmer_frac[low_v] = np.clip(out.shimmer_frac[low_v] + 0.018 * s * creak_w, 0.0, 0.12)

    # 5b. V9 TrueHarmEnv Mel-600 CORAL-Viterbi (Full Pool) / LSF OT+Z-Score Codebook
    codebook_kv = 0
    husky_wt = 0.0
    trueharm_v9 = False
    coral_vit_used = False
    tgt_pool = getattr(tgt, "voiced_pool", None)
    has_tgt_pool = isinstance(tgt_pool, dict) and "next_idx" in tgt_pool and int(len(tgt_pool["next_idx"])) >= 160
    use_coral_vit = bool(
        use_v9
        and same_gender_male_w > 0.25
        and has_tgt_pool
    )
    lsf_xfer = float(cfg.get("lsf_xfer", 0.0)) * max(0.0, float(lsf_xfer_scale))
    lsf_ot_w = float(cfg.get("lsf_ot_weight", 0.0))
    use_v5_lsf = (lsf_xfer > 0.0) or (lsf_ot_w > 0.0)
    if clone_f0 and s > 0.15 and (tgt_cb_b64 or use_coral_vit) and not is_self_clone:
        w_cb = float(np.clip((s - 0.15) / 0.75, 0.0, 1.0))
        if use_v5_lsf or use_v9:
            (
                cb_v_cep, cb_v_bap, cb_u_cep, tv_std_4_16, cb_v_env, lsf_cb, res_cb,
                cb_v_env_mean, sd_lsf, mu_cep_k, sd_cep_k, f_cb, f_cb_norm2,
                cb_gap_med_2b, cb_std_6_28,
                t_lsf_mu_16, t_lsf_sd_16, t_mel_mu_14, t_mel_sd_14, f_cb_v9, f_cb_v9_norm2,
            ) = _cached_codebook_lsf(tgt_cb_b64, n_fft, sr)
        else:
            cb_v_raw, cb_v_bap, cb_u_cep, tv_std_4_16, is_mel_cb = decode_manifold_codebook_with_format_b64(tgt_cb_b64)
            if len(cb_v_raw) > 0 and is_mel_cb:
                cb_v_env = mel_dct_to_log_env(cb_v_raw, n_bins=n_fft // 2 + 1, sr=sr)
                cb_v_cep = log_env_to_cep(cb_v_env, n_cep=48)
            else:
                cb_v_cep = cb_v_raw
                cb_v_env = cep_to_log_env(cb_v_cep, n_bins=n_fft // 2 + 1) if len(cb_v_cep) > 0 else np.zeros((0, n_fft // 2 + 1))
            cb_v_env_mean = np.mean(cb_v_env, axis=0) if len(cb_v_env) > 0 else np.zeros(n_fft // 2 + 1)
            lsf_cb = np.zeros((0, 24), dtype=np.float64)
            res_cb = np.zeros((0, n_fft // 2 + 1), dtype=np.float64)
            cb_gap_med_2b = (0.0, 0.0)
            cb_std_6_28 = np.zeros(0, dtype=np.float64)
        codebook_kv = int(len(cb_v_cep))

        if np.any(v_mask) and (use_coral_vit or codebook_kv >= 8):
            if use_v9 and knots_4f is not None and (use_coral_vit or len(lsf_cb) == codebook_kv):
                trueharm_v9 = True
                pre_pwr_v9 = np.sum(np.exp(2.0 * raw_v_env), axis=1)
                env_v_n = normalize_env_shared_band(raw_v_env, freqs)

                out_k, src_k = knots_4f
                w_v = _warp_log_env_3formant(env_v_n, out_k, src_k, sr=sr, n_fft=n_fft)
                eq_curve, s_lsf_mu, s_lsf_sd, s_mel_mu, s_mel_sd = _cached_v9_src_stats(
                    src_cb_b64,
                    tuple(round(float(x), 4) for x in src.true_env_mel_q32),
                    tuple(round(float(x), 4) for x in tgt.true_env_mel_q32),
                    tuple(round(float(x), 3) for x in out_k),
                    tuple(round(float(x), 3) for x in src_k),
                    round(s, 4),
                    n_fft,
                    sr,
                )
                w_v_eq = w_v + eq_curve[None, :]
                a_q, g_q = env_to_lpc(w_v_eq, order=24, n_fft=n_fft)
                lsf_q = lpc_to_lsf_fast(a_q)
                res_q = w_v_eq - lpc_to_log_env(a_q, g_q, n_fft=n_fft)
                mel_q = log_env_to_mel_dct(w_v_eq, n_dim=48, sr=sr)[:, 1:15]
                z_q_lsf = (lsf_q[:, :16] - s_lsf_mu) / s_lsf_sd

                if use_coral_vit:
                    manifold_mode = "v9_coral_viterbi"
                    coral_vit_used = True
                    p_dat = _get_cached_voiced_pool_lsf(tgt_pool, n_fft=n_fft, sr=sr)
                    lsf_ot = lsf_q.copy()
                    if lsf_ot_w > 1e-4:
                        lsf_q_map = p_dat["t_lsf_mu_16"] + z_q_lsf * p_dat["t_lsf_sd_16"]
                        lsf_ot[:, :16] = (1.0 - lsf_ot_w) * lsf_q[:, :16] + lsf_ot_w * lsf_q_map
                        lsf_ot = enforce_lsf_spacing(lsf_ot, min_sep=0.012)

                    f_q = np.hstack([z_q_lsf[:, :14], ((mel_q - s_mel_mu) / s_mel_sd) * 0.65])
                    ms_c, mt_c, w_coral = _get_cached_coral_transform(
                        src,
                        src_cb_b64,
                        str(tgt_pool["pool_hash"]),
                        p_dat["pool_f"],
                        eq_curve,
                        s_lsf_mu,
                        s_lsf_sd,
                        s_mel_mu,
                        s_mel_sd,
                        out_k,
                        src_k,
                        round(s, 4),
                        n_fft,
                        sr,
                    )
                    fq_coral = mt_c + (f_q - ms_c) @ w_coral
                    pool_f64 = p_dat["pool_f"].astype(np.float64)
                    pool_fn2 = p_dat["pool_f_n2"].astype(np.float64)
                    d2 = np.maximum(
                        np.sum(fq_coral * fq_coral, axis=1, keepdims=True)
                        + pool_fn2[None, :]
                        - 2.0 * (fq_coral @ pool_f64.T),
                        0.0,
                    )

                    k_cand = max(4, int(round(float(cfg.get("coral_k_cand", 16.0)))))
                    lam_slope = float(cfg.get("coral_lam_slope", 0.35))
                    beta_contig = float(cfg.get("coral_beta_contig", 1.5))
                    pool_next = p_dat["next_idx"]

                    idx_sel = np.zeros(len(fq_coral), dtype=np.int32)
                    vi = v_mask.astype(np.int8)
                    dv = np.diff(np.pad(vi, (1, 1)))
                    seg_pos = 0
                    for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
                        seg_len = int(e_i - s_i)
                        idx_sel[seg_pos : seg_pos + seg_len] = _viterbi_select_pool(
                            d2[seg_pos : seg_pos + seg_len],
                            pool_f64,
                            fq_coral[seg_pos : seg_pos + seg_len],
                            pool_next,
                            k_cand=k_cand,
                            lam_slope=lam_slope,
                            beta_contig=beta_contig,
                        )
                        seg_pos += seg_len

                    pool_lsf = p_dat["lsf_pool"].astype(np.float64)
                    pool_res = p_dat["res_pool"].astype(np.float64)
                    pool_bap = p_dat["bap_pool"].astype(np.float64)

                    c_xfer = float(np.clip(float(cfg.get("coral_lsf_xfer", 0.72)) * max(0.0, float(lsf_xfer_scale)) * min(1.05, s / 0.90), 0.0, 0.88))
                    c_res_w = float(np.clip(float(cfg.get("coral_res_weight", 0.75)), 0.0, 0.88))
                    lsf_out = (1.0 - c_xfer) * lsf_ot + c_xfer * pool_lsf[idx_sel]

                    # Gentle seam bridge ONLY on non-contiguous jumps inside a voiced run
                    seg_pos = 0
                    for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
                        seg_len = int(e_i - s_i)
                        if seg_len >= 3:
                            seg_idx = idx_sel[seg_pos : seg_pos + seg_len]
                            seg_raw = lsf_out[seg_pos : seg_pos + seg_len].copy()
                            for j in range(1, seg_len - 1):
                                if pool_next[seg_idx[j - 1]] != seg_idx[j] or pool_next[seg_idx[j]] != seg_idx[j + 1]:
                                    lsf_out[seg_pos + j] = (
                                        0.12 * seg_raw[j - 1] + 0.76 * seg_raw[j] + 0.12 * seg_raw[j + 1]
                                    )
                        seg_pos += seg_len
                    lsf_out = enforce_lsf_spacing(lsf_out, min_sep=0.012)

                    c_gap_sh = float(cfg.get("coral_gap_sharpen", 0.0))
                    if c_gap_sh > 0.0:
                        v9_gap_meds = (p_dat["cb_gap_med_2b"][0] * 0.90, p_dat["cb_gap_med_2b"][1] * 0.86)
                        lsf_out = sharpen_lsf_formant_gaps_2band(
                            lsf_out, pool_lsf, sr=sr, strength=c_gap_sh, min_sep=0.0115,
                            ref_gap_meds=v9_gap_meds,
                        )

                    a_out = lsf_to_lpc_batch(lsf_out)
                    recon_v = lpc_to_log_env(a_out, g_q, n_fft=n_fft) + (
                        (1.0 - c_res_w) * res_q + c_res_w * pool_res[idx_sel]
                    )
                    c_cep_cw = float(cfg.get("coral_cep_contrast_w", 0.0)) * s
                    if c_cep_cw > 0.0 and len(recon_v) >= 16 and len(p_dat["cb_std_6_28"]) == 22:
                        c_rec = log_env_to_cep(recon_v, n_cep=32)
                        sd_rec = np.maximum(np.std(c_rec[:, 6:28], axis=0), 0.015)
                        mu_rec = np.mean(c_rec[:, 6:28], axis=0)
                        g_raw = np.clip(p_dat["cb_std_6_28"] / sd_rec, 1.0, 1.38)
                        g_eff = 1.0 + c_cep_cw * (g_raw - 1.0)
                        dc = np.zeros_like(c_rec)
                        dc[:, 6:28] = (c_rec[:, 6:28] - mu_rec) * (g_eff - 1.0)[None, :]
                        recon_v = recon_v + cep_to_log_env(dc, n_bins=n_fft // 2 + 1)

                    post_pv9 = np.sum(np.exp(2.0 * recon_v), axis=1)
                    recon_v += (0.5 * np.log(np.maximum(pre_pwr_v9, 1e-18) / np.maximum(post_pv9, 1e-18)))[:, None]
                    w_v_eq_pv = w_v_eq.copy()
                    post_wv = np.sum(np.exp(2.0 * w_v_eq_pv), axis=1)
                    w_v_eq_pv += (0.5 * np.log(np.maximum(pre_pwr_v9, 1e-18) / np.maximum(post_wv, 1e-18)))[:, None]
                    v_final = (1.0 - w_cb) * w_v_eq_pv + w_cb * recon_v
                    out.log_env[v_mask] = np.clip(v_final, -16.0, 5.0)

                    v_bap_in = out.bap[v_mask].copy()
                    bap0_before = v_bap_in[:, 0].copy()
                    n_c_eff = max(1, int(getattr(tgt, "n_clips", p_dat["n_clips"])))
                    w_hi = np.asarray([0.35, 0.55, 0.78, 0.88, 0.88], dtype=np.float64) * (n_c_eff / (n_c_eff + 2.0)) * w_cb
                    b_ex = pool_bap[idx_sel]
                    b_ex_hi = b_ex[:, 1:] * np.asarray([0.78, 0.85, 0.94, 0.98, 0.98], dtype=np.float64)[None, :]
                    bap_cb = v_bap_in.copy()
                    bap_cb[:, 1:] = np.clip(w_hi[None, :] * b_ex_hi + (1.0 - w_hi[None, :]) * v_bap_in[:, 1:], 0.005, 0.99)
                    tgt_bap_arr = np.asarray(tgt.bap6_voiced_median, dtype=np.float64)
                    src_bap_arr = np.asarray(src.bap6_voiced_median, dtype=np.float64)
                    if (
                        len(tgt_bap_arr) == N_BAP
                        and len(src_bap_arr) == N_BAP
                        and abs(float(tgt_bap_arr[0]) - float(src_bap_arr[0])) > 1e-4
                        and float(tgt_bap_arr[0]) > 0.12
                    ):
                        bap_cb[:, 0] = np.minimum(bap0_before, min(0.32, 0.85 * float(tgt_bap_arr[0])))
                    else:
                        bap_cb[:, 0] = bap0_before
                    out.bap[v_mask] = bap_cb
                else:
                    manifold_mode = "v5_lsf_medoid"
                    lsf_ot = lsf_q.copy()
                    if lsf_ot_w > 1e-4:
                        lsf_q_map = t_lsf_mu_16 + z_q_lsf * t_lsf_sd_16
                        lsf_ot[:, :16] = (1.0 - lsf_ot_w) * lsf_q[:, :16] + lsf_ot_w * lsf_q_map
                        lsf_ot = enforce_lsf_spacing(lsf_ot, min_sep=0.012)

                    f_q = np.hstack([z_q_lsf[:, :14], ((mel_q - s_mel_mu) / s_mel_sd) * 0.65])
                    d2 = np.maximum(
                        np.sum(f_q * f_q, axis=1, keepdims=True) + f_cb_v9_norm2[None, :] - 2.0 * (f_q @ f_cb_v9.T),
                        0.0,
                    )
                    k_top = min(
                        max(2, int(round(float(cfg.get("lsf_k_top", 5.0)) - 2.0 * same_gender_male_w))),
                        codebook_kv,
                    )
                    temp_scale = float(cfg.get("lsf_temp_scale", 0.44)) * (1.0 - 0.22 * same_gender_male_w)
                    res_w = float(cfg.get("lsf_res_weight", 0.75))

                    ik = np.argpartition(d2, k_top - 1, axis=1)[:, :k_top]
                    d2k = np.take_along_axis(d2, ik, axis=1)
                    tau = max(1.0, float(np.median(d2k)) * temp_scale)
                    logits_cb = -(d2k - np.min(d2k, axis=1, keepdims=True)) / tau
                    wk = np.exp(logits_cb)
                    wk /= np.maximum(np.sum(wk, axis=1, keepdims=True), 1e-12)

                    lsf_ex = np.einsum("nk,nkp->np", wk, lsf_cb[ik])
                    res_ex = np.einsum("nk,nkb->nb", wk, res_cb[ik])
                    ex_b = np.einsum("nk,nkb->nb", wk, cb_v_bap[ik])

                    eff_xfer = float(np.clip(lsf_xfer * min(1.05, s / 0.90) + 0.06 * xgen_male_w - 0.06 * same_gender_male_w, 0.0, 0.84))
                    eff_res_w = float(np.clip(float(res_w) + 0.07 * xgen_male_w - 0.05 * same_gender_male_w, 0.0, 0.85))
                    lsf_out = (1.0 - eff_xfer) * lsf_ot + eff_xfer * lsf_ex
                    vi = v_mask.astype(np.int8)
                    dv = np.diff(np.pad(vi, (1, 1)))
                    seg_pos = 0
                    for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
                        seg_len = int(e_i - s_i)
                        if seg_len >= 3:
                            seg_l = lsf_out[seg_pos : seg_pos + seg_len]
                            pad_l = np.pad(seg_l, ((1, 1), (0, 0)), mode="edge")
                            lsf_out[seg_pos : seg_pos + seg_len] = (
                                0.06 * pad_l[:-2] + 0.88 * pad_l[1:-1] + 0.06 * pad_l[2:]
                            )
                        seg_pos += seg_len
                    lsf_out = enforce_lsf_spacing(lsf_out, min_sep=0.012)
                    lsf_gap_sh = float(cfg.get("lsf_gap_sharpen", 0.0))
                    if lsf_gap_sh > 0.0:
                        v9_gap_meds = (cb_gap_med_2b[0] * 0.90, cb_gap_med_2b[1] * 0.86)
                        lsf_out = sharpen_lsf_formant_gaps_2band(
                            lsf_out, lsf_cb, sr=sr, strength=lsf_gap_sh, min_sep=0.0115,
                            ref_gap_meds=v9_gap_meds,
                        )

                    a_out = lsf_to_lpc_batch(lsf_out)
                    recon_v = lpc_to_log_env(a_out, g_q, n_fft=n_fft) + (
                        (1.0 - eff_res_w) * res_q + eff_res_w * res_ex
                    )
                    lsf_cep_cw = float(cfg.get("lsf_cep_contrast_w", 0.0))
                    if xgen_male_w > 0.05:
                        lsf_cep_cw = max(lsf_cep_cw, 0.22 * s * xgen_male_w)
                    if same_gender_male_w > 0.05:
                        lsf_cep_cw = max(lsf_cep_cw, 0.55 * s * same_gender_male_w)
                    if lsf_cep_cw > 0.0 and len(recon_v) >= 16 and len(cb_std_6_28) == 22:
                        c_rec = log_env_to_cep(recon_v, n_cep=32)
                        sd_rec = np.maximum(np.std(c_rec[:, 6:28], axis=0), 0.015)
                        mu_rec = np.mean(c_rec[:, 6:28], axis=0)
                        g_raw = np.clip(cb_std_6_28 / sd_rec, 1.0, 1.38)
                        g_eff = 1.0 + lsf_cep_cw * (g_raw - 1.0)
                        dc = np.zeros_like(c_rec)
                        dc[:, 6:28] = (c_rec[:, 6:28] - mu_rec) * (g_eff - 1.0)[None, :]
                        recon_v = recon_v + cep_to_log_env(dc, n_bins=n_fft // 2 + 1)
                    if xgen_male_w > 0.05 and len(recon_v) >= 4:
                        tgt_chest_v9 = getattr(tgt, "chest_band_rel_np_8", [])
                        if len(tgt_chest_v9) == len(CHEST_BANDS_HZ):
                            chest_proj, ref_w, chest_basis = _cached_chest_debox_mats(n_fft, sr)
                            band_vals = (recon_v @ chest_proj) - (recon_v @ ref_w)[:, None]
                            cur_c = np.median(band_vals, axis=0)
                            err_c = np.clip(np.asarray(tgt_chest_v9, dtype=np.float64) - cur_c, -1.20, 1.20)
                            corr_c = (0.45 * s * xgen_male_w * err_c) @ chest_basis
                            recon_v = recon_v + corr_c[None, :]
                    post_pv9 = np.sum(np.exp(2.0 * recon_v), axis=1)
                    recon_v += (0.5 * np.log(np.maximum(pre_pwr_v9, 1e-18) / np.maximum(post_pv9, 1e-18)))[:, None]
                    w_v_eq_pv = w_v_eq.copy()
                    post_wv = np.sum(np.exp(2.0 * w_v_eq_pv), axis=1)
                    w_v_eq_pv += (0.5 * np.log(np.maximum(pre_pwr_v9, 1e-18) / np.maximum(post_wv, 1e-18)))[:, None]
                    v_final = (1.0 - w_cb) * w_v_eq_pv + w_cb * recon_v
                    out.log_env[v_mask] = np.clip(v_final, -16.0, 5.0)

                    v_bap_in = out.bap[v_mask]
                    bap_target = 0.30 * v_bap_in + 0.70 * ex_b
                    bap_cb = np.clip((1.0 - w_cb) * v_bap_in + w_cb * bap_target, 0.005, 0.985)
                    tgt_bap_arr = np.asarray(tgt.bap6_voiced_median, dtype=np.float64)
                    if len(tgt_bap_arr) == N_BAP and tgt_bap_arr[0] <= 0.04:
                        bap_cb[:, 0] = np.minimum(bap_cb[:, 0], cfg["bap0_ceiling"])
                    out.bap[v_mask] = bap_cb
            else:
                m_n_cb = (freqs >= 250.0) & (freqs <= 7200.0)
                v_env_in = out.log_env[v_mask]
                v_bap_in = out.bap[v_mask]
                q_v3 = v_env_in - np.mean(v_env_in[:, m_n_cb], axis=1, keepdims=True)
                n_cv = int(cb_v_cep.shape[1])

                # Smooth true-harmonic LTAS difference (broad resolution on very short clips to protect vowel peaks)
                ltas_raw = np.clip(cb_v_env_mean - np.mean(q_v3, axis=0), -1.35, 1.35)
                q_ltas_ord = 20 if len(q_v3) >= 120 else 12
                ltas_sm = cep_to_log_env(log_env_to_cep(ltas_raw[None, :], n_cep=q_ltas_ord), n_bins=n_fft // 2 + 1)[0]
                hi_t = np.where(freqs > 8500.0, np.clip(1.0 - (freqs - 8500.0) / 2200.0, 0.0, 1.0), 1.0)
                q_ltas = q_v3 + (0.92 * np.clip(ltas_sm, -1.35, 1.35) * hi_t)[None, :]
                c_q = log_env_to_cep(q_ltas, n_cep=n_cv)

                if use_v5_lsf and len(lsf_cb) == codebook_kv:
                    manifold_mode = "v5_lsf_medoid"
                    a_q, g_q = env_to_lpc(q_ltas, order=24, n_fft=n_fft)
                    lsf_q = lpc_to_lsf_fast(a_q)
                    res_q = q_ltas - lpc_to_log_env(a_q, g_q, n_fft=n_fft)

                    lsf_q_ot = lsf_q
                    w_ot_eff = lsf_ot_w * float(np.clip((len(lsf_q) - 12) / 60.0, 0.0, 1.0))
                    if w_ot_eff > 1e-4 and len(lsf_q) >= 16:
                        mu_q, sd_q = np.mean(lsf_q, axis=0), np.maximum(np.std(lsf_q, axis=0), 0.015)
                        mu_c, sd_c = np.mean(lsf_cb, axis=0), np.maximum(np.std(lsf_cb, axis=0), 0.015)
                        sd_rat = np.clip(sd_c / sd_q, 0.72, 1.40)
                        d_lsf = (mu_c - mu_q)[None, :] + (sd_rat - 1.0)[None, :] * (lsf_q - mu_q[None, :])
                        lsf_q_ot = enforce_lsf_spacing(
                            np.sort(np.clip(lsf_q + w_ot_eff * np.clip(d_lsf, -0.26, 0.26), 0.01, math.pi - 0.01), axis=1),
                            min_sep=0.012,
                        )

                    if len(c_q) >= 16:
                        mu_qk = 0.5 * np.mean(c_q[:, 2:16], axis=0) + 0.5 * mu_cep_k
                        sd_qk = np.maximum(0.5 * np.std(c_q[:, 2:16], axis=0) + 0.5 * sd_cep_k, 0.04)
                    else:
                        mu_qk, sd_qk = mu_cep_k, sd_cep_k
                    f_q = np.hstack([lsf_q_ot[:, :14] / sd_lsf, ((c_q[:, 2:16] - mu_qk) / sd_qk) * 0.65])
                    d2 = np.sum(f_q * f_q, axis=1, keepdims=True) + f_cb_norm2[None, :] - 2.0 * (f_q @ f_cb.T)

                    lsf_k_top = max(2, int(round(float(cfg.get("lsf_k_top", 3.0)))))
                    lsf_temp_scale = float(cfg.get("lsf_temp_scale", 0.39))
                    lsf_res_w = float(cfg.get("lsf_res_weight", 0.68))
                    lsf_cep_contrast_w = float(cfg.get("lsf_cep_contrast_w", 0.0))
                    post_lsf_chest_w = float(cfg.get("post_lsf_chest_w", 0.0))

                    k_top = min(lsf_k_top, codebook_kv)
                    ik = np.argpartition(d2, k_top - 1, axis=1)[:, :k_top]
                    d2k = np.take_along_axis(d2, ik, axis=1)
                    temp = max(1.0, float(np.median(d2k[:, 0])) * lsf_temp_scale)
                    logits_cb = -(d2k - np.min(d2k, axis=1, keepdims=True)) / temp
                    wk = np.exp(logits_cb)
                    wk /= np.maximum(np.sum(wk, axis=1, keepdims=True), 1e-12)

                    lsf_ex = np.einsum("nk,nkp->np", wk, lsf_cb[ik])
                    res_ex = np.einsum("nk,nkb->nb", wk, res_cb[ik])
                    ex_b = np.einsum("nk,nkb->nb", wk, cb_v_bap[ik])

                    lsf_out = (1.0 - lsf_xfer) * lsf_q_ot + lsf_xfer * lsf_ex
                    vi = v_mask.astype(np.int8)
                    dv = np.diff(np.pad(vi, (1, 1)))
                    seg_pos = 0
                    for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
                        seg_len = int(e_i - s_i)
                        if seg_len >= 4:
                            seg_l = lsf_out[seg_pos : seg_pos + seg_len]
                            pad_l = np.pad(seg_l, ((1, 1), (0, 0)), mode="edge")
                            lsf_out[seg_pos : seg_pos + seg_len] = (
                                0.06 * pad_l[:-2] + 0.88 * pad_l[1:-1] + 0.06 * pad_l[2:]
                            )
                        seg_pos += seg_len
                    lsf_out = enforce_lsf_spacing(lsf_out, min_sep=0.012)
                    lsf_gap_sh = float(cfg.get("lsf_gap_sharpen", 0.0))
                    if lsf_gap_sh > 0.0:
                        lsf_out = sharpen_lsf_formant_gaps_2band(
                            lsf_out, lsf_cb, sr=sr, strength=lsf_gap_sh, min_sep=0.013,
                            ref_gap_meds=cb_gap_med_2b,
                        )
                    a_out = lsf_to_lpc_batch(lsf_out)
                    recon_v = lpc_to_log_env(a_out, g_q, n_fft=n_fft) + (
                        (1.0 - lsf_res_w) * res_q + lsf_res_w * res_ex
                    )
                    if lsf_cep_contrast_w > 0.0 and len(recon_v) >= 16 and len(cb_std_6_28) == 22:
                        c_rec = log_env_to_cep(recon_v, n_cep=32)
                        sd_rec = np.maximum(np.std(c_rec[:, 6:28], axis=0), 0.015)
                        mu_rec = np.mean(c_rec[:, 6:28], axis=0)
                        g_raw = np.clip(cb_std_6_28 / sd_rec, 1.0, 1.55)
                        g_eff = 1.0 + lsf_cep_contrast_w * (g_raw - 1.0)
                        dc = np.zeros_like(c_rec)
                        dc[:, 6:28] = (c_rec[:, 6:28] - mu_rec) * (g_eff - 1.0)[None, :]
                        recon_v = recon_v + cep_to_log_env(dc, n_bins=n_fft // 2 + 1)
                    if (
                        post_lsf_chest_w > 0.0
                        and len(tgt_chest) == len(CHEST_BANDS_HZ)
                        and len(recon_v) >= 4
                    ):
                        chest_proj, ref_w, chest_basis = _cached_chest_debox_mats(n_fft, sr)
                        band_vals = (recon_v @ chest_proj) - (recon_v @ ref_w)[:, None]
                        cur_c = np.median(band_vals, axis=0)
                        err_c = np.clip(np.asarray(tgt_chest, dtype=np.float64) - cur_c, -1.35, 1.35)
                        corr_c = (post_lsf_chest_w * err_c) @ chest_basis
                        recon_v = recon_v + corr_c[None, :]
                    bap_w_ex = 0.70
                else:
                    manifold_mode = "v4_medoid_codebook"
                    mu_k = np.mean(cb_v_cep[:, 2:16], axis=0)
                    sd_k = np.maximum(np.std(cb_v_cep[:, 2:16], axis=0), 0.04)
                    z_q = (c_q[:, 2:16] - mu_k) / sd_k
                    z_cb = (cb_v_cep[:, 2:16] - mu_k) / sd_k
                    d2 = np.sum(z_q * z_q, axis=1, keepdims=True) + np.sum(z_cb * z_cb, axis=1)[None, :] - 2.0 * (z_q @ z_cb.T)

                    k_top = min(8, codebook_kv)
                    ik = np.argpartition(d2, k_top - 1, axis=1)[:, :k_top]
                    d2k = np.take_along_axis(d2, ik, axis=1)
                    temp = max(1.5, float(np.median(d2k[:, 0])) * 0.60)
                    logits_cb = -(d2k - np.min(d2k, axis=1, keepdims=True)) / temp
                    wk = np.exp(logits_cb)
                    wk /= np.maximum(np.sum(wk, axis=1, keepdims=True), 1e-12)

                    ex_cep = np.einsum("nk,nkc->nc", wk, cb_v_cep[ik])
                    ex_b = np.einsum("nk,nkb->nb", wk, cb_v_bap[ik])

                    cep_out = c_q.copy()
                    cep_out[:, :4] = 0.35 * c_q[:, :4] + 0.65 * ex_cep[:, :4]
                    if len(c_q) >= 12 and len(tv_std_4_16) == 12 and float(np.max(tv_std_4_16)) > 0.01:
                        sd_cq = np.maximum(np.std(c_q[:, 4:16], axis=0), 0.02)
                        mu_cq = np.mean(c_q[:, 4:16], axis=0)
                        contrast_g = np.clip(tv_std_4_16 / sd_cq, 0.85, 1.25)
                        cep_out[:, 4:16] = mu_cq + (c_q[:, 4:16] - mu_cq) * contrast_g[None, :]
                    n_wall = min(42, n_cv)
                    if n_wall > 16:
                        cep_out[:, 16:n_wall] = 0.30 * c_q[:, 16:n_wall] + 0.70 * ex_cep[:, 16:n_wall]
                    recon_v = cep_to_log_env(cep_out, n_bins=n_fft // 2 + 1)
                    bap_w_ex = 0.65

                post_pv = np.sum(np.exp(2.0 * recon_v), axis=1)
                recon_v += (0.5 * np.log(np.maximum(pre_pwr, 1e-18) / np.maximum(post_pv, 1e-18)))[:, None]
                v_final = (1.0 - w_cb) * v_env_in + w_cb * recon_v
                out.log_env[v_mask] = np.clip(v_final, -16.0, 5.0)

                if not use_v5_lsf:
                    vi = v_mask.astype(np.int8)
                    dv = np.diff(np.pad(vi, (1, 1)))
                    for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
                        if e_i - s_i >= 5:
                            seg = out.log_env[s_i:e_i]
                            pad_s = np.pad(seg, ((1, 1), (0, 0)), mode="edge")
                            out.log_env[s_i:e_i] = 0.12 * pad_s[:-2] + 0.76 * pad_s[1:-1] + 0.12 * pad_s[2:]

                bap_target = (1.0 - bap_w_ex) * v_bap_in + bap_w_ex * ex_b
                bap_cb = np.clip((1.0 - w_cb) * v_bap_in + w_cb * bap_target, 0.005, 0.985)
                tgt_bap_arr = np.asarray(tgt.bap6_voiced_median, dtype=np.float64)
                if len(tgt_bap_arr) == N_BAP and tgt_bap_arr[0] <= 0.04:
                    bap_cb[:, 0] = np.minimum(bap_cb[:, 0], cfg["bap0_ceiling"])
                out.bap[v_mask] = bap_cb

        if len(cb_u_cep) >= 4 and np.any(u_mask):
            m_ua_cb = (freqs >= 400.0) & (freqs <= 8500.0)
            u_lvl_track = np.mean(out.log_env[:, m_ua_cb], axis=1)
            u_act_cb = u_mask & (u_lvl_track > max(-12.5, float(np.max(u_lvl_track[u_mask])) - 5.5))
            if np.any(u_act_cb):
                uv_mode = "v4_medoid_uv"
                qu_v3 = out.log_env[u_act_cb] - np.mean(out.log_env[u_act_cb][:, m_ua_cb], axis=1, keepdims=True)
                c_uq = log_env_to_cep(qu_v3, n_cep=12)[:, 1:10]
                mu_uk = np.mean(cb_u_cep[:, 1:10], axis=0)
                sd_uk = np.maximum(np.std(cb_u_cep[:, 1:10], axis=0), 0.04)
                zu_q = (c_uq - mu_uk) / sd_uk
                zu_cb = (cb_u_cep[:, 1:10] - mu_uk) / sd_uk
                du2 = np.sum(zu_q * zu_q, axis=1, keepdims=True) + np.sum(zu_cb * zu_cb, axis=1)[None, :] - 2.0 * (zu_q @ zu_cb.T)

                ku_top = min(4, len(cb_u_cep))
                iu = np.argpartition(du2, ku_top - 1, axis=1)[:, :ku_top]
                du2k = np.take_along_axis(du2, iu, axis=1)
                wu = np.exp(-(du2k - np.min(du2k, axis=1, keepdims=True)) / max(0.8, float(np.median(du2k[:, 0])) * 0.5))
                wu /= np.maximum(np.sum(wu, axis=1, keepdims=True), 1e-12)

                ex_u_cep = np.einsum("nk,nkc->nc", wu, cb_u_cep[iu])
                ex_u = cep_to_log_env(ex_u_cep, n_bins=n_fft // 2 + 1)
                u_w_ex = 0.65
                recon_u = u_w_ex * ex_u + (1.0 - u_w_ex) * qu_v3
                pre_pu = np.sum(np.exp(2.0 * out.log_env[u_act_cb]), axis=1)
                post_pu = np.sum(np.exp(2.0 * recon_u), axis=1)
                recon_u += (0.5 * np.log(np.maximum(pre_pu, 1e-18) / np.maximum(post_pu, 1e-18)))[:, None]
                u_final = (1.0 - w_cb) * out.log_env[u_act_cb] + w_cb * recon_u
                out.log_env[u_act_cb] = np.clip(u_final, -16.0, 5.0)

    hi_bap_applied = False
    if clone_f0 and s > 0.15 and np.any(v_mask) and not is_self_clone:
        low_f0_rd_cfg = float(cfg.get("low_f0_rd_floor", 0.0))
        if low_f0_rd_cfg > 0.0 and out.rd is not None:
            low_f0_w = float(np.clip((165.0 - float(tgt.f0_median_hz)) / 50.0, 0.0, 1.0))
            if low_f0_w > 0.0:
                rd_floor = 0.85 + (low_f0_rd_cfg - 0.85) * low_f0_w * s
                out.rd[v_mask] = np.maximum(out.rd[v_mask], rd_floor)

        tgt_hnr_val = float(getattr(tgt, "hnr_median_db", 0.0) or 0.0)
        husky_boost_cfg = float(cfg.get("husky_bap_boost", 0.0))
        husky_bap0_cfg = float(cfg.get("husky_bap0_boost", 0.0))
        husky_mid_cfg = float(cfg.get("husky_mid_bap_scale", 1.0))
        hnr_thresh = 9.2 if trueharm_v9 else 12.5
        if (husky_boost_cfg > 0.0 or husky_bap0_cfg > 0.0) and not coral_vit_used and 1.0 < tgt_hnr_val < hnr_thresh:
            husky_wt = float(np.clip((hnr_thresh - tgt_hnr_val) / (2.6 if trueharm_v9 else 6.0), 0.0, 1.0))
            bap_h = out.bap[v_mask].copy()
            tgt_bap_arr = np.asarray(tgt.bap6_voiced_median, dtype=np.float64)
            if husky_bap0_cfg > 0.0:
                b0_gain = s * husky_bap0_cfg * husky_wt
                b0_boosted = bap_h[:, 0] * (1.0 + b0_gain)
                if len(tgt_bap_arr) == N_BAP and tgt_bap_arr[0] > 0.08:
                    b0_mul = 1.45
                    b0_cap = 0.46
                    b0_boosted = np.maximum(b0_boosted, s * min(b0_cap, tgt_bap_arr[0] * b0_mul) * husky_wt)
                bap_h[:, 0] = np.minimum(b0_boosted, 0.55)
                bap_h[:, 1:3] = bap_h[:, 1:3] * (1.0 - s * (1.0 - husky_mid_cfg) * husky_wt)
                bap_h[:, 3:] = bap_h[:, 3:] * (1.0 + 0.20 * s * husky_boost_cfg * husky_wt)
            else:
                band_h = np.asarray([0.85, 1.05, 1.15, 1.10, 0.95, 0.80], dtype=np.float64)
                bap_h = bap_h * (1.0 + s * husky_boost_cfg * husky_wt * band_h[None, :])
            bap_h = np.clip(bap_h, 0.005, 0.985)
            if len(tgt_bap_arr) == N_BAP and tgt_bap_arr[0] <= 0.04:
                bap_h[:, 0] = np.minimum(bap_h[:, 0], cfg["bap0_ceiling"])
            out.bap[v_mask] = bap_h

        if ceiling != "baseline" and not coral_vit_used:
            tgt_bap_arr = np.asarray(tgt.bap6_voiced_median, dtype=np.float64)
            if len(tgt_bap_arr) == N_BAP and np.all(np.isfinite(tgt_bap_arr)):
                out.bap[v_mask] = _naturalize_highband_bap_untouched_b0(
                    out.bap[v_mask],
                    tgt_bap_arr,
                    strength=s,
                )
                hi_bap_applied = True

        dyn_rd_gain = float(cfg.get("dyn_rd_gain", 0.0))
        if dyn_rd_gain > 0.0 and out.rd is not None and np.count_nonzero(v_mask) >= 4:
            m_e_rd = (freqs >= 120.0) & (freqs <= 4500.0)
            e_fr = np.mean(out.log_env[v_mask][:, m_e_rd], axis=1)
            e_rel = np.clip(e_fr - float(np.median(e_fr)), -1.5, 1.5)
            out.rd[v_mask] = np.clip(out.rd[v_mask] - s * dyn_rd_gain * e_rel, 0.55, 2.05)

    # 6. Target speaker chest-band coherent glottal phase blend
    eff_phasor = base_coherent_phasor
    w_ph = 0.0
    if clone_glottal and tgt.glottal_phase_frames >= 8:
        tgt_ph = tgt.reconstruct_coherent_phasor(n_fft=n_fft, sr=sr)
        w_ph = s * float(tgt.glottal_phase_frames / (tgt.glottal_phase_frames + 20.0))
        if base_coherent_phasor is not None and len(base_coherent_phasor) == len(tgt_ph):
            b_ph = np.asarray(base_coherent_phasor, dtype=np.complex128)
            b_ph = b_ph / np.maximum(np.abs(b_ph), 1e-8)
            comb = w_ph * tgt_ph + (1.0 - w_ph) * b_ph
            eff_phasor = comb / np.maximum(np.abs(comb), 1e-8)
        else:
            eff_phasor = tgt_ph

    return out, eff_phasor, {
        "strength": round(s, 3),
        "alpha_eff": round(alpha_eff, 4),
        "vtln_mode": vtln_mode,
        "manifold_mode": manifold_mode,
        "trueharm_v9": trueharm_v9,
        "uv_mode": uv_mode,
        "codebook_kv": codebook_kv,
        "recommended_subharm_strength": round(rec_subharm, 4),
        "hnr_w": round(hnr_w, 5),
        "husky_wt": round(husky_wt, 3),
        "formant_xfer": float(cfg.get("formant_xfer", 0.0)),
        "lsf_xfer": lsf_xfer,
        "lsf_ot_weight": lsf_ot_w,
        "ceiling": ceiling or "release",
        "vtln_info": vtln_info,
        "w_tilt": round(w_tilt if np.any(v_mask) else 0.0, 3),
        "d_ope_db": round(d_ope_db, 3),
        "w_phasor": round(w_ph, 3),
        "manner_weights": manner_weights,
        "highband_bap_naturalized": bool(hi_bap_applied),
        "eq_diag": eq_diag,
    }
