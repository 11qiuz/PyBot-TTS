"""Zero-ML compact speaker voice clone profile extraction and base Stage 5 calibration."""
from __future__ import annotations

import base64
from dataclasses import dataclass, field, fields
from datetime import datetime
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import struct
from typing import Any, Iterable
import uuid
import zlib

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.fft import dct, idct, rfft, rfftfreq
from scipy.signal import butter, sosfiltfilt

from exp_20_pybot_larynx import EXP_DIR, HOP, N_BAP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.clone.audio_io import load_wav_file_to_24k_mono
from exp_20_pybot_larynx.clone.lsf_ops import env_to_lpc
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
from exp_v5_eval import metrics as eval_m
from exp_v9_clarity_pro.hnm_v9 import analyze_v9
from exp_v9_timbre_v3.eq_decoupler import DB_PER_NP, normalize_env_shared_band
from exp_v9_timbre_v3.timbre_cloner_v3 import (
    MANNER_NAMES,
    Q_ENV_STORE,
    Q_MANNER_STORE,
    _ceps_decode,
    _ceps_encode,
    _measure_bri_stats,
    _measure_h1_h2_db,
    classify_acoustic_manner,
)
from exp_v12_natural_vocoder.v12_bank import _patch_unsmoothed_uv_env
from exp_v12_natural_vocoder.vocoder_v12 import _compute_lpc_and_residual

BASE_SPEAKER_PROFILE_PATH = EXP_DIR / "clone" / "base_speaker_profile.json"
BASE_MALE_SPEAKER_PROFILE_PATH = EXP_DIR / "clone" / "base_speaker_profile_male.json"
EN_SOURCE_PROFILE_PATH = EXP_DIR / "crossling_data" / "en_source_profile.json"
_N_PHASE_CTRL = 32
_PHASE_CTRL_HZ = 3000.0

N_VOICED_ANCHORS = 12
Q_ANCHOR_STORE = 18
N_UV_STRATA = 6
Q_UV_STORE = 16
CHEST_BANDS_HZ: tuple[tuple[float, float], ...] = (
    (80.0, 130.0),
    (130.0, 190.0),
    (190.0, 260.0),
    (260.0, 350.0),
    (350.0, 480.0),
    (480.0, 650.0),
    (650.0, 900.0),
    (900.0, 1300.0),
)
CHEST_CENTERS_HZ = tuple(0.5 * (lo + hi) for lo, hi in CHEST_BANDS_HZ)

# Fixed 12 articulatory prototypes in standardized speaker-invariant 4D coordinates:
# [sonorant_oral, F1_openness, F2_frontness, F3_brightness]
CANONICAL_VOICED_ANCHORS_12 = np.array(
    [
        [-1.5, -0.7, -0.5, -0.8],  # 0: nasal / dark sonorant
        [-1.3, -0.5, +0.7, -0.3],  # 1: nasal / front sonorant
        [+0.1, -1.2, -1.3, -1.0],  # 2: close-back rounded /u/
        [+0.6, -1.1, +1.4, +0.8],  # 3: close-front /i/
        [+0.2, -1.1, +0.9, -0.7],  # 4: close-front rounded /v,ü/
        [+0.3, -0.1, -1.1, -0.5],  # 5: mid-back /o,ɤ/
        [+0.1, +0.0, +0.0, +0.0],  # 6: mid-central /ə/
        [+0.6, +0.1, +1.0, +0.4],  # 7: mid-front /e/
        [+0.5, +1.2, -0.9, -0.3],  # 8: open-back /ɑ/
        [+0.7, +1.3, +0.0, +0.3],  # 9: open-central /a/
        [+0.8, +1.0, +0.9, +0.7],  # 10: open-front /æ,ai/
        [+0.4, +0.2, -0.2, +1.3],  # 11: retroflex / bright sonorant
    ],
    dtype=np.float64,
)


def compute_canonical_voiced_coords(
    env_norm: np.ndarray,
    freqs: np.ndarray,
    f1_med_hz: float,
    f2_med_hz: float,
    f3_med_hz: float,
) -> np.ndarray:
    """Project speaker-normalized voiced frames onto 4 speaker-invariant articulatory axes."""
    n_fr = len(env_norm)
    if n_fr == 0:
        return np.zeros((0, 4), dtype=np.float64)
    rel = env_norm - np.mean(env_norm, axis=0, keepdims=True)
    f1 = float(np.clip(f1_med_hz if math.isfinite(f1_med_hz) else 480.0, 260.0, 820.0))
    f2 = float(np.clip(f2_med_hz if math.isfinite(f2_med_hz) else 1850.0, 1100.0, 2600.0))
    f3 = float(np.clip(f3_med_hz if math.isfinite(f3_med_hz) else 3000.0, 2100.0, 4400.0))

    def _band(lo: float, hi: float) -> np.ndarray:
        m = (freqs >= lo) & (freqs <= max(lo + 40.0, hi))
        if not np.any(m):
            idx = int(np.argmin(np.abs(freqs - 0.5 * (lo + hi))))
            return rel[:, idx]
        return np.mean(rel[:, m], axis=1)

    b_f1_lo = _band(max(90.0, 0.30 * f1), max(180.0, 0.98 * f1))
    b_f1_hi = _band(1.02 * f1, min(1450.0, 2.25 * f1))
    b_f2_lo = _band(max(650.0, 0.48 * f2), max(800.0, 0.94 * f2))
    b_f2_hi = _band(0.96 * f2, min(3600.0, 1.50 * f2))
    b_oral = _band(min(1000.0, 0.55 * f2), min(4500.0, 1.40 * f3))
    b_hf = _band(0.92 * f3, min(7200.0, 1.95 * f3))

    return np.column_stack(
        [
            b_oral - b_f1_lo,
            b_f1_hi - b_f1_lo,
            b_f2_hi - b_f2_lo,
            b_hf - b_f2_lo,
        ]
    )


def voiced_anchor_weights(z: np.ndarray, tau: float = 1.15) -> np.ndarray:
    """Compute soft (N, 12) assignment weights in canonical 4D articulatory space."""
    if len(z) == 0:
        return np.zeros((0, N_VOICED_ANCHORS), dtype=np.float64)
    diff = z[:, None, :] - CANONICAL_VOICED_ANCHORS_12[None, :, :]
    d2 = np.sum(diff * diff, axis=2)
    logits = -d2 / (2.0 * max(0.25, float(tau)) ** 2)
    logits -= np.max(logits, axis=1, keepdims=True)
    ex = np.exp(logits)
    return ex / np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-12)


def compute_uv_norm_and_centroids(
    log_env_uv: np.ndarray,
    freqs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize unvoiced spectra over [400, 9500] Hz and compute 400-10000 Hz centroids."""
    if len(log_env_uv) == 0:
        return np.zeros_like(log_env_uv), np.zeros(0, dtype=np.float64)
    m_lvl = (freqs >= 400.0) & (freqs <= 9500.0)
    lvl = np.mean(log_env_uv[:, m_lvl], axis=1, keepdims=True)
    u_norm = log_env_uv - lvl
    m_c = (freqs >= 400.0) & (freqs <= 10000.0)
    mag = np.exp(np.clip(u_norm[:, m_c], -6.0, 4.0))
    cent = (mag @ freqs[m_c]) / np.maximum(np.sum(mag, axis=1), 1e-12)
    return u_norm, cent


def _compute_chest_band_rel_np_8(env_voiced: np.ndarray, freqs: np.ndarray) -> list[float]:
    """Measure median voiced log_env across 8 sub-1.3 kHz bands relative to [450, 1800] Hz."""
    if len(env_voiced) == 0:
        return []
    m_ref = (freqs >= 450.0) & (freqs <= 1800.0)
    ref = np.mean(env_voiced[:, m_ref], axis=1)
    out: list[float] = []
    for lo, hi in CHEST_BANDS_HZ:
        m_b = (freqs >= lo) & (freqs < hi)
        if not np.any(m_b):
            idx = int(np.argmin(np.abs(freqs - 0.5 * (lo + hi))))
            val = float(np.median(env_voiced[:, idx] - ref))
        else:
            val = float(np.median(np.mean(env_voiced[:, m_b], axis=1) - ref))
        out.append(round(float(np.clip(val, -4.5, 4.5)), 3))
    return out


def _estimate_creak_subharm_score(
    f0_all: np.ndarray,
    bap6_all: np.ndarray,
    hnr_med: float,
) -> float:
    """Estimate natural low-F0 subharmonic vocal fry / huskiness score in [0.0, 0.16]."""
    if len(f0_all) < 8:
        return 0.0
    f0_med = float(np.median(f0_all))
    if f0_med > 165.0 and float(np.percentile(f0_all, 15)) > 140.0:
        return 0.0
    f0_thresh = min(145.0, max(95.0, float(np.percentile(f0_all, 35))))
    low_m = f0_all <= f0_thresh
    if int(np.sum(low_m)) < 6:
        return 0.0
    bap0_low = float(np.median(bap6_all[low_m, 0]))
    pitch_wt = float(np.clip((165.0 - f0_med) / 65.0, 0.0, 1.0))
    bap_term = float(np.clip((bap0_low - 0.06) / 0.28, 0.0, 1.0))
    hnr_term = float(np.clip((12.5 - float(hnr_med)) / 8.0, 0.0, 1.0))
    score = 0.14 * pitch_wt * (0.55 * bap_term + 0.45 * hnr_term)
    return round(float(np.clip(score, 0.0, 0.16)), 4)


def _compute_true_harmonic_voiced_env(
    wav: np.ndarray,
    f0_hz: np.ndarray,
    v_mask: np.ndarray,
    *,
    sr: int = SR,
    hop: int = HOP,
    n_fft: int = N_FFT,
) -> np.ndarray:
    """Extract CheapTrick-style true harmonic peak envelope on voiced frames without re-running analyze_v9."""
    n_fr = len(f0_hz)
    freqs = rfftfreq(n_fft, 1.0 / sr)
    n_bins = len(freqs)
    out_env = np.zeros((n_fr, n_bins), dtype=np.float64)
    arr = np.asarray(wav, dtype=np.float64).ravel()
    if n_fr == 0 or len(arr) == 0 or not np.any(v_mask):
        return out_env

    pad = 512
    xp = np.pad(arr, (pad, pad))
    nf_h = 2048
    for i in np.where(v_mask)[0]:
        f0 = float(f0_hz[i])
        if f0 <= 45.0:
            continue
        c = int(i * hop + pad)
        wlen = int(np.clip(round(3.0 * sr / f0), 288, 900))
        s0 = max(0, min(len(xp) - wlen, c - wlen // 2))
        seg = xp[s0 : s0 + wlen]
        w = np.hanning(wlen)
        w_rms = float(np.sum(w * w))
        if w_rms <= 1e-18:
            continue
        w = w / math.sqrt(w_rms)
        xw = (seg - float(np.mean(seg))) * w
        mag = np.abs(rfft(xw, n=nf_h))

        k_max = int((sr * 0.49) // f0)
        if k_max < 1:
            continue
        hf = [0.0]
        hm = [1e-9]
        for k in range(1, k_max + 1):
            fk = k * f0
            b0 = max(1, int(math.floor((fk - 0.28 * f0) * nf_h / sr)))
            b1 = min(len(mag) - 1, int(math.ceil((fk + 0.28 * f0) * nf_h / sr)))
            pk = float(np.max(mag[b0 : b1 + 1])) if b1 >= b0 else float(mag[min(len(mag) - 1, int(round(fk * nf_h / sr)))])
            hf.append(fk)
            hm.append(max(pk, 1e-9))
        hf.append(sr * 0.5)
        hm.append(hm[-1])
        hm[0] = max(1e-9, hm[1] * 0.15)

        env_log = np.interp(freqs, hf, np.log(hm))
        frame_pow = float(np.sum(xw * xw))
        el = np.exp(env_log)
        env_pow = float(el[0] ** 2 + 2.0 * np.sum(el[1 : n_bins - 1] ** 2) + el[-1] ** 2) / n_fft
        if env_pow > 1e-18 and frame_pow > 1e-18:
            env_log += 0.5 * math.log(frame_pow / env_pow)
        out_env[i] = env_log
    return out_env


def _quantize_cep_int8(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c_min = np.min(mat, axis=0)
    c_max = np.max(mat, axis=0)
    mid = (0.5 * (c_min + c_max)).astype(np.float16)
    half = np.maximum(0.5 * (c_max - c_min), 1e-4).astype(np.float16)
    q = np.clip(
        np.round((mat - mid.astype(np.float64)) / half.astype(np.float64) * 127.0),
        -127,
        127,
    ).astype(np.int8)
    return mid, half, q


def _dequantize_cep_int8(mid: np.ndarray, half: np.ndarray, q: np.ndarray) -> np.ndarray:
    return mid.astype(np.float64)[None, :] + (q.astype(np.float64) / 127.0) * half.astype(np.float64)[None, :]


def voiced_pool_path_for(profile_json_path: Path | str) -> Path:
    """Return the compact `<stem>_pool.npz` sidecar path matching a clone profile JSON."""
    p = Path(profile_json_path)
    return p.with_name(f"{p.stem}_pool.npz")


def build_voiced_pool_from_clip_frames(
    clip_envs: list[np.ndarray],
    clip_baps_1x: list[np.ndarray],
    clip_v_indices: list[np.ndarray],
    *,
    max_frames: int = 4096,
    sr: int = SR,
) -> dict[str, Any] | None:
    """Build a quantized, contiguity-preserving full voiced frame pool (0.0 MB ML weights)."""
    freqs = rfftfreq(N_FFT, 1.0 / sr)
    runs: list[tuple[np.ndarray, np.ndarray]] = []
    for env_c, bap_c, idx_c in zip(clip_envs, clip_baps_1x, clip_v_indices):
        env_arr = normalize_env_shared_band(np.asarray(env_c, dtype=np.float64), freqs)
        bap_arr = np.asarray(bap_c, dtype=np.float64)
        idx_arr = np.asarray(idx_c, dtype=np.int32).ravel()
        n_c = len(idx_arr)
        if n_c == 0 or len(env_arr) != n_c or len(bap_arr) != n_c:
            continue
        split_pts = np.flatnonzero(np.diff(idx_arr) != 1) + 1
        bounds = np.concatenate([[0], split_pts, [n_c]])
        for r0, r1 in zip(bounds[:-1], bounds[1:]):
            if r1 > r0:
                runs.append((env_arr[r0:r1], bap_arr[r0:r1]))

    if not runs:
        return None
    total_frames = sum(len(r[0]) for r in runs)
    if total_frames < 16:
        return None

    selected_runs = runs
    if total_frames > max_frames:
        # Select evenly spaced whole voiced runs so next_idx continuity never breaks inside a run.
        n_r = len(runs)
        taken = np.zeros(n_r, dtype=bool)
        chosen: list[int] = []
        acc = 0
        for count in (n_r,):
            stride = max(1, total_frames // max_frames)
            for idx_r in range(0, count, stride):
                rl = len(runs[idx_r][0])
                if acc + rl <= max_frames or acc == 0:
                    chosen.append(idx_r)
                    taken[idx_r] = True
                    acc += min(rl, max_frames) if acc == 0 else rl
                if acc >= max_frames:
                    break
            if acc < max_frames:
                for idx_r in range(count):
                    if taken[idx_r]:
                        continue
                    rl = len(runs[idx_r][0])
                    if acc + rl <= max_frames:
                        chosen.append(idx_r)
                        taken[idx_r] = True
                        acc += rl
                    if acc >= max_frames:
                        break
        chosen.sort()
        selected_runs = []
        for idx_r in chosen:
            e_r, b_r = runs[idx_r]
            if len(chosen) == 1 and len(e_r) > max_frames:
                e_r = e_r[:max_frames]
                b_r = b_r[:max_frames]
            selected_runs.append((e_r, b_r))

    env_cat = np.vstack([r[0] for r in selected_runs])
    bap_cat = np.vstack([r[1] for r in selected_runs])
    n_tot = len(env_cat)
    if n_tot < 16:
        return None

    next_idx = np.full(n_tot, -1, dtype=np.int32)
    pos = 0
    for e_r, _ in selected_runs:
        L = len(e_r)
        if L > 1:
            next_idx[pos : pos + L - 1] = np.arange(pos + 1, pos + L, dtype=np.int32)
        pos += L

    mel48 = log_env_to_mel_dct(env_cat, n_dim=48, sr=sr)
    mel48_mid, mel48_half, mel48_q = _quantize_cep_int8(mel48)
    bap6_q = np.clip(np.round(np.clip(bap_cat, 0.004, 0.985) * 255.0), 0, 255).astype(np.uint8)

    h = hashlib.sha256()
    for arr in (mel48_mid, mel48_half, mel48_q, bap6_q, next_idx):
        h.update(np.ascontiguousarray(arr).tobytes())
    pool_hash = h.hexdigest()[:16]

    return {
        "mel48_mid": mel48_mid,
        "mel48_half": mel48_half,
        "mel48_q": mel48_q,
        "bap6_q": bap6_q,
        "next_idx": next_idx,
        "n_clips": int(len(clip_envs)),
        "pool_hash": pool_hash,
    }


def save_voiced_pool(path: Path | str, pool: dict[str, Any]) -> None:
    """Atomically save a quantized voiced frame pool to `.npz` (`allow_pickle=False`)."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f"{out_p.name}.tmp")
    with open(tmp_p, "wb") as f:
        np.savez_compressed(
            f,
            mel48_mid=np.asarray(pool["mel48_mid"], dtype=np.float16),
            mel48_half=np.asarray(pool["mel48_half"], dtype=np.float16),
            mel48_q=np.asarray(pool["mel48_q"], dtype=np.int8),
            bap6_q=np.asarray(pool["bap6_q"], dtype=np.uint8),
            next_idx=np.asarray(pool["next_idx"], dtype=np.int32),
            n_clips=np.array([int(pool.get("n_clips", 1))], dtype=np.int32),
            pool_hash=np.array([str(pool["pool_hash"])], dtype="<U16"),
        )
    os.replace(tmp_p, out_p)


def load_voiced_pool(path: Path | str) -> dict[str, Any] | None:
    """Load a quantized voiced frame pool `.npz` (`allow_pickle=False`), returning None if missing/invalid."""
    p = Path(path)
    if not p.exists():
        return None
    req = ("mel48_mid", "mel48_half", "mel48_q", "bap6_q", "next_idx", "n_clips", "pool_hash")
    try:
        with np.load(p, allow_pickle=False) as d:
            if any(k not in d for k in req):
                return None
            mel48_mid = d["mel48_mid"].astype(np.float16)
            mel48_half = d["mel48_half"].astype(np.float16)
            mel48_q = d["mel48_q"].astype(np.int8)
            bap6_q = d["bap6_q"].astype(np.uint8)
            next_idx = d["next_idx"].astype(np.int32)
            n_clips = int(np.asarray(d["n_clips"]).ravel()[0])
            pool_hash = str(np.asarray(d["pool_hash"]).ravel()[0])
    except Exception:
        return None

    n_fr = len(next_idx)
    if (
        n_fr < 16
        or mel48_mid.shape != (48,)
        or mel48_half.shape != (48,)
        or mel48_q.shape != (n_fr, 48)
        or bap6_q.shape != (n_fr, N_BAP)
        or not np.all(np.isfinite(mel48_mid))
        or not np.all(np.isfinite(mel48_half))
    ):
        return None
    return {
        "mel48_mid": mel48_mid,
        "mel48_half": mel48_half,
        "mel48_q": mel48_q,
        "bap6_q": bap6_q,
        "next_idx": next_idx,
        "n_clips": n_clips,
        "pool_hash": pool_hash,
    }


@lru_cache(maxsize=8)
def _mel600_dct_mats(
    n_dim: int = 48,
    n_bins: int = N_BINS,
    sr: int = SR,
    m_grid: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Build invertible Mel-600 warped DCT-II encode `(n_bins, n_dim)` & decode `(n_dim, n_bins)` matrices."""
    n_fft = (n_bins - 1) * 2
    freqs = rfftfreq(n_fft, 1.0 / sr)
    z_lin = np.log(1.0 + freqs / 600.0)
    u_lin = (z_lin - z_lin[0]) / max(1e-9, float(z_lin[-1] - z_lin[0]))
    u_grid = np.linspace(0.0, 1.0, m_grid, dtype=np.float64)
    f_grid = np.interp(u_grid, u_lin, freqs)

    w_l2b = np.zeros((m_grid, n_bins), dtype=np.float64)
    for i, fg in enumerate(f_grid):
        idx = int(np.searchsorted(freqs, fg))
        if idx <= 0:
            w_l2b[i, 0] = 1.0
        elif idx >= n_bins:
            w_l2b[i, n_bins - 1] = 1.0
        else:
            t = (fg - freqs[idx - 1]) / max(1e-12, freqs[idx] - freqs[idx - 1])
            w_l2b[i, idx - 1] = 1.0 - t
            w_l2b[i, idx] = t

    w_b2l = np.zeros((n_bins, m_grid), dtype=np.float64)
    for i, u in enumerate(u_lin):
        pos = u * (m_grid - 1)
        j = int(math.floor(pos))
        if j >= m_grid - 1:
            w_b2l[i, m_grid - 1] = 1.0
        else:
            t = pos - j
            w_b2l[i, j] = 1.0 - t
            w_b2l[i, j + 1] = t

    d_fwd = dct(np.eye(m_grid, dtype=np.float64), type=2, norm="ortho", axis=0)[:n_dim, :]
    d_inv = idct(np.eye(n_dim, m_grid, dtype=np.float64), type=2, norm="ortho", axis=1).T
    return (d_fwd @ w_l2b).T, (w_b2l @ d_inv).T


def log_env_to_mel_dct(log_env: np.ndarray, *, n_dim: int = 48, sr: int = SR) -> np.ndarray:
    """Project linear-frequency `(T, N_BINS)` or `(N_BINS,)` log-envelopes onto Mel-600 DCT basis."""
    arr = np.asarray(log_env, dtype=np.float64)
    is_1d = arr.ndim == 1
    mat = arr[None, :] if is_1d else arr
    enc, _ = _mel600_dct_mats(n_dim=n_dim, n_bins=mat.shape[1], sr=sr)
    out = mat @ enc
    return out[0] if is_1d else out


def mel_dct_to_log_env(coeffs: np.ndarray, *, n_bins: int = N_BINS, sr: int = SR) -> np.ndarray:
    """Reconstruct `(T, n_bins)` or `(n_bins,)` log-envelopes from `D <= 48` Mel-600 DCT coeffs."""
    arr = np.asarray(coeffs, dtype=np.float64)
    is_1d = arr.ndim == 1
    mat = arr[None, :] if is_1d else arr
    n_c = mat.shape[1]
    _, dec = _mel600_dct_mats(n_dim=max(48, n_c), n_bins=n_bins, sr=sr)
    out = mat @ dec[:n_c, :]
    return out[0] if is_1d else out


def extract_trueharm_f14_hz(
    envs: np.ndarray,
    f0_median_hz: float,
    *,
    sr: int = SR,
    n_fft: int = N_FFT,
    lpc_order: int = 24,
    bw_max: float = 680.0,
) -> list[float]:
    """Extract F0-adaptive TrueHarmEnv LPC-24 median F1..F4 frequencies (Hz)."""
    arr = np.asarray(envs, dtype=np.float64)
    if arr.ndim != 2 or len(arr) < 8:
        return []
    freqs = rfftfreq(n_fft, 1.0 / sr)
    hi_mask = freqs > 7500.0
    m_ref = (freqs >= 5500.0) & (freqs <= 7500.0)
    s = float(np.clip((max(65.0, float(f0_median_hz)) / 180.0) ** 0.22, 0.80, 1.16))
    bands = (
        (180.0 * s, 860.0 * s),
        (760.0 * s, 2380.0 * s),
        (2050.0 * s, 3450.0 * s),
        (3050.0 * s, 4550.0 * s),
    )

    step = max(1, len(arr) // 240)
    sub = arr[::step].copy()
    if np.any(hi_mask) and np.any(m_ref):
        hi_cap = (np.mean(sub[:, m_ref], axis=1) - 2.0)[:, None]
        sub[:, hi_mask] = np.minimum(sub[:, hi_mask], hi_cap)

    a_lpc, _ = env_to_lpc(sub, order=lpc_order, n_fft=n_fft)
    f_lists: list[list[float]] = [[], [], [], []]
    for row in a_lpc:
        roots = np.roots(row)
        roots = roots[np.imag(roots) > 1e-4]
        if len(roots) == 0:
            continue
        frq = np.arctan2(np.imag(roots), np.real(roots)) * (sr / (2.0 * math.pi))
        bw = -np.log(np.clip(np.abs(roots), 1e-6, 0.9999)) * (sr / math.pi)
        valid = (bw > 20.0) & (bw < bw_max) & (frq >= 150.0) & (frq <= 5000.0)
        cand = sorted(zip(frq[valid], bw[valid]), key=lambda x: x[0])
        if len(cand) < 3:
            continue
        last_f = 0.0
        for bi, (lo_b, hi_b) in enumerate(bands):
            in_b = [(float(f), float(b)) for f, b in cand if max(lo_b, last_f + 220.0) <= f <= hi_b]
            if not in_b:
                continue
            mid = 0.5 * (lo_b + hi_b)
            best_f, _ = min(in_b, key=lambda x: x[1] + 0.12 * abs(x[0] - mid))
            f_lists[bi].append(best_f)
            last_f = best_f

    if any(len(fl) < 5 for fl in f_lists):
        return []
    return [round(float(np.median(fl)), 1) for fl in f_lists]


def encode_manifold_codebook_b64(
    cb_v_cep: np.ndarray,
    cb_v_bap6: np.ndarray,
    cb_u_cep: np.ndarray,
    tv_std_4_16: np.ndarray,
    *,
    magic: bytes = b"PBM5",
) -> str:
    """Serialize compact int8-quantized medoid codebook with pure stdlib struct+zlib+base64 (zero pickle)."""
    if magic not in (b"PBM4", b"PBM5"):
        raise ValueError(f"Unsupported manifold codebook magic: {magic!r}")
    kv, n_cv = int(cb_v_cep.shape[0]), int(cb_v_cep.shape[1]) if cb_v_cep.size else 48
    ku = int(cb_u_cep.shape[0]) if cb_u_cep.size else 0
    n_cu = int(cb_u_cep.shape[1]) if cb_u_cep.size else 28
    chunks = [struct.pack("<4sHHHH", magic, kv, n_cv, ku, n_cu)]

    if kv > 0:
        mv, hv, qv = _quantize_cep_int8(np.asarray(cb_v_cep, dtype=np.float64))
        qb = np.clip(np.round(np.asarray(cb_v_bap6, dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)
        sd_f16 = np.asarray(tv_std_4_16, dtype=np.float16)
        chunks.extend([mv.tobytes(), hv.tobytes(), np.ascontiguousarray(qv).tobytes(), np.ascontiguousarray(qb).tobytes(), sd_f16.tobytes()])

    if ku > 0:
        mu_u, hu_u, qu_u = _quantize_cep_int8(np.asarray(cb_u_cep, dtype=np.float64))
        chunks.extend([mu_u.tobytes(), hu_u.tobytes(), np.ascontiguousarray(qu_u).tobytes()])

    raw = b"".join(chunks)
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


@lru_cache(maxsize=16)
def decode_manifold_codebook_with_format_b64(
    b64_str: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Decode `PBM4` (linear cep48) or `PBM5` (Mel-600 DCT48) codebook into `(cb_v, cb_b, cb_u, tv_std, is_mel)`."""
    if not b64_str:
        return (
            np.zeros((0, 48), dtype=np.float64),
            np.zeros((0, N_BAP), dtype=np.float64),
            np.zeros((0, 28), dtype=np.float64),
            np.zeros(12, dtype=np.float64),
            False,
        )
    raw = zlib.decompress(base64.b64decode(b64_str.encode("ascii")))
    magic, kv, n_cv, ku, n_cu = struct.unpack_from("<4sHHHH", raw, 0)
    if magic not in (b"PBM4", b"PBM5"):
        raise ValueError(f"Unsupported manifold codebook header: {magic!r}")
    is_mel_warped = magic == b"PBM5"
    pos = 12
    if kv > 0:
        mv = np.frombuffer(raw, dtype=np.float16, count=n_cv, offset=pos)
        pos += n_cv * 2
        hv = np.frombuffer(raw, dtype=np.float16, count=n_cv, offset=pos)
        pos += n_cv * 2
        qv = np.frombuffer(raw, dtype=np.int8, count=kv * n_cv, offset=pos).reshape(kv, n_cv)
        pos += kv * n_cv
        cb_v = _dequantize_cep_int8(mv, hv, qv)
        qb = np.frombuffer(raw, dtype=np.uint8, count=kv * N_BAP, offset=pos).reshape(kv, N_BAP)
        pos += kv * N_BAP
        cb_b = np.clip(qb.astype(np.float64) / 255.0, 0.004, 0.985)
        tv_std = np.frombuffer(raw, dtype=np.float16, count=12, offset=pos).astype(np.float64).copy()
        pos += 12 * 2
    else:
        cb_v = np.zeros((0, 48), dtype=np.float64)
        cb_b = np.zeros((0, N_BAP), dtype=np.float64)
        tv_std = np.zeros(12, dtype=np.float64)

    if ku > 0:
        mu_u = np.frombuffer(raw, dtype=np.float16, count=n_cu, offset=pos)
        pos += n_cu * 2
        hu_u = np.frombuffer(raw, dtype=np.float16, count=n_cu, offset=pos)
        pos += n_cu * 2
        qu_u = np.frombuffer(raw, dtype=np.int8, count=ku * n_cu, offset=pos).reshape(ku, n_cu)
        cb_u = _dequantize_cep_int8(mu_u, hu_u, qu_u)
    else:
        cb_u = np.zeros((0, 28), dtype=np.float64)

    return cb_v, cb_b, cb_u, tv_std, is_mel_warped


@lru_cache(maxsize=16)
def decode_manifold_codebook_b64(b64_str: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode compact V4/V5 medoid codebook into `(cb_v_coeffs, cb_v_bap6, cb_u_cep, tv_std_4_16)`."""
    cb_v, cb_b, cb_u, tv_std, _ = decode_manifold_codebook_with_format_b64(b64_str)
    return cb_v, cb_b, cb_u, tv_std


@lru_cache(maxsize=2)
def _syl_band_sos(sr: int = SR) -> np.ndarray:
    return butter(4, [300.0, min(3000.0, sr * 0.45)], btype="band", fs=float(sr), output="sos")


def _estimate_syllable_rate_hz(waves_24k: list[np.ndarray], sr: int = SR) -> float:
    """Estimate active syllable rate (Hz) via smoothed 300-3000 Hz envelope prominent peaks."""
    sos = _syl_band_sos(sr)
    step = max(1, int(round(0.010 * sr)))  # 10 ms step
    win = max(step, int(round(0.025 * sr)))  # 25 ms RMS window
    k_sm = np.hanning(10)  # ~90 ms syllable-envelope smoothing prevents pitch-ripple false peaks
    k_sm /= np.sum(k_sm)

    tot_peaks = 0
    tot_active_s = 0.0
    for wav in waves_24k:
        arr = np.asarray(wav, dtype=np.float64).ravel()
        if len(arr) < win * 6:
            continue
        bp = sosfiltfilt(sos, arr)
        n_fr = 1 + (len(bp) - win) // step
        if n_fr < 15:
            continue
        idx = np.arange(n_fr)[:, None] * step + np.arange(win)[None, :]
        rms = np.sqrt(np.mean(bp[idx] ** 2, axis=1) + 1e-18)
        sm = np.convolve(rms, k_sm, mode="same")
        p95 = float(np.percentile(sm, 95))
        if p95 <= 1e-6:
            continue
        tot_active_s += float(np.sum(sm > 0.12 * p95)) * (step / float(sr))

        min_val = 0.24 * p95
        min_prom = 0.08 * p95
        last_pk = -100
        for j in range(1, len(sm) - 1):
            if sm[j] >= min_val and sm[j] > sm[j - 1] and sm[j] >= sm[j + 1]:
                loc_min = float(np.min(sm[max(0, j - 6) : min(len(sm), j + 7)]))
                if (sm[j] - loc_min) >= min_prom and (j - last_pk >= 13):  # >= 130 ms spacing
                    tot_peaks += 1
                    last_pk = j

    if tot_active_s < 0.8 or tot_peaks < 2:
        return 4.3
    return round(float(np.clip(tot_peaks / tot_active_s, 2.2, 6.2)), 3)


def _extract_chest_glottal_phasor_32(
    wav: np.ndarray,
    f0_hz: np.ndarray,
    voiced: np.ndarray,
    bap6: np.ndarray,
    *,
    sr: int = SR,
    hop: int = HOP,
    n_fft: int = N_FFT,
    max_frames: int = 80,
) -> tuple[np.ndarray, int]:
    """Extract normalized 32-point complex glottal phase over 0..3000 Hz from clean periodic cycles."""
    res = _compute_lpc_and_residual(wav, order=26, frame_len=600, hop=hop)
    n = len(wav)
    n_fr = len(f0_hz)
    freqs = rfftfreq(n_fft, 1.0 / sr)
    ctrl_f = np.linspace(0.0, _PHASE_CTRL_HZ, _N_PHASE_CTRL)
    bins_norm = np.arange(n_fft // 2 + 1, dtype=np.float64) / float(n_fft)

    bap01 = np.mean(bap6[:, :2], axis=1)
    v_cand = voiced & (f0_hz > 50.0)
    bap_thr = (
        max(0.34, min(0.65, float(np.percentile(bap01[v_cand], 30)) + 0.08))
        if np.any(v_cand)
        else 0.34
    )
    valid = []
    for i in range(2, max(2, n_fr - 2)):
        if (
            voiced[i - 1]
            and voiced[i]
            and voiced[i + 1]
            and f0_hz[i] > 50.0
            and float(bap01[i]) < bap_thr
        ):
            valid.append(i)

    if not valid:
        return np.ones(_N_PHASE_CTRL, dtype=np.complex128), 0

    if len(valid) > max_frames:
        sel = np.linspace(0, len(valid) - 1, max_frames, dtype=int)
        valid = [valid[k] for k in sel]

    phasors: list[np.ndarray] = []
    for i in valid:
        f0 = float(f0_hz[i])
        t0 = int(np.clip(round(sr / f0), 48, 360))
        c = i * hop
        s0 = max(0, c - t0 // 2)
        s1 = min(n, c + t0 // 2 + 1)
        if s1 <= s0 + 4:
            continue
        w_search = res[s0:s1]
        gci = s0 + int(np.argmax(np.abs(w_search)))
        sign = 1.0 if res[gci] >= 0.0 else -1.0

        L = min(n_fft - 4, max(32, int(round(1.15 * t0))))
        if L % 2 == 1:
            L += 1
        half = L // 2
        g0 = gci - half
        g1 = gci + half
        cyc = np.zeros(L, dtype=np.float64)
        o0 = max(0, g0)
        o1 = min(n, g1)
        if o1 > o0:
            cyc[o0 - g0 : o1 - g0] = res[o0:o1] * sign
        cyc *= np.hanning(L)

        if 1 <= gci < n - 1:
            ym, y0, yp = res[gci - 1] * sign, res[gci] * sign, res[gci + 1] * sign
            den = ym - 2.0 * y0 + yp
            delta = float(np.clip(0.5 * (ym - yp) / den, -0.5, 0.5)) if abs(den) > 1e-12 else 0.0
        else:
            delta = 0.0

        c_pad = np.zeros(n_fft, dtype=np.float64)
        c_pad[: L - half] = cyc[half:]
        if half > 0:
            c_pad[-half:] = cyc[:half]
        sp = rfft(c_pad)
        sp_al = sp * np.exp(1j * math.tau * bins_norm * delta)
        sp_al = sp_al / np.maximum(np.abs(sp_al), 1e-8)

        re_32 = np.interp(ctrl_f, freqs, sp_al.real)
        im_32 = np.interp(ctrl_f, freqs, sp_al.imag)
        ph_32 = re_32 + 1j * im_32
        ph_32 /= np.maximum(np.abs(ph_32), 1e-8)
        phasors.append(ph_32)

    if not phasors:
        return np.ones(_N_PHASE_CTRL, dtype=np.complex128), 0

    mean_ph = np.mean(np.stack(phasors, axis=0), axis=0)
    mean_ph /= np.maximum(np.abs(mean_ph), 1e-8)
    return mean_ph, len(phasors)


@dataclass
class VoiceCloneProfile:
    """Compact (~4 KB JSON) physically grounded zero-ML voice clone profile."""

    profile_id: str
    name: str
    created_at: str
    n_clips: int
    total_voiced_s: float
    effective_bw_hz: float
    f0_median_hz: float
    f0_log_std: float
    f0_iqr_st: float
    syllable_rate_hz: float
    f1_median_hz: float
    f2_median_hz: float
    f3_median_hz: float
    n_formant_frames: int
    tilt_db_per_oct: float
    hnr_median_db: float
    ope_h1_h2_db: float
    bri_formant_sharp_db: float
    bap6_voiced_median: list[float]
    voiced_ceps_q32: list[float]
    manner_deltas_q14: dict[str, list[float]]
    manner_counts: dict[str, int]
    unvoiced_tilt_slope: float
    unvoiced_rel_level_np: float
    glottal_phase_re: list[float]
    glottal_phase_im: list[float]
    glottal_phase_frames: int
    f0_p10_hz: float = 0.0
    f0_p90_hz: float = 0.0
    q8_24_median: float = 0.0
    voiced_coord_mean: list[float] = field(default_factory=list)
    voiced_coord_std: list[float] = field(default_factory=list)
    voiced_anchor_ceps_q18: list[list[float]] = field(default_factory=list)
    voiced_anchor_bap6: list[list[float]] = field(default_factory=list)
    voiced_anchor_counts: list[int] = field(default_factory=list)
    chest_band_rel_np_8: list[float] = field(default_factory=list)
    uv_strata_ceps_q16: list[list[float]] = field(default_factory=list)
    uv_strata_centroids_hz: list[float] = field(default_factory=list)
    uv_strata_count: int = 0
    creak_subharm_score: float = 0.0
    f0_agility_st: float = 0.0
    phrase_declin_st_per_s: float = 0.0
    pause_ratio: float = 0.0
    mean_pause_ms: float = 0.0
    manifold_codebook_b64: str = ""
    true_f14_hz: list[float] = field(default_factory=list)
    true_env_mel_q32: list[float] = field(default_factory=list)
    source_codebook_b64: str = ""
    speaking_habit: dict[str, Any] = field(default_factory=dict)
    voiced_pool: dict[str, Any] | None = field(default=None, repr=False, compare=False)
    p7_data: dict[str, Any] | None = field(default=None, repr=False, compare=False)

    @property
    def voiced_env_mean(self) -> np.ndarray:
        return _ceps_decode(self.voiced_ceps_q32, n_fft=N_FFT)

    def reconstruct_coherent_phasor(self, n_fft: int = N_FFT, sr: int = SR) -> np.ndarray:
        """Reconstruct a unit-magnitude `(n_fft//2+1,)` chest-band glottal phasor."""
        n_bins = n_fft // 2 + 1
        if (
            self.glottal_phase_frames < 1
            or len(self.glottal_phase_re) != _N_PHASE_CTRL
            or len(self.glottal_phase_im) != _N_PHASE_CTRL
        ):
            return np.ones(n_bins, dtype=np.complex128)

        freqs = rfftfreq(n_fft, 1.0 / sr)
        ctrl_f = np.linspace(0.0, _PHASE_CTRL_HZ, _N_PHASE_CTRL)
        re = np.interp(freqs, ctrl_f, np.asarray(self.glottal_phase_re, dtype=np.float64), left=1.0, right=1.0)
        im = np.interp(freqs, ctrl_f, np.asarray(self.glottal_phase_im, dtype=np.float64), left=0.0, right=0.0)
        ph = re + 1j * im

        # Smooth cosine roll to neutral (1+0j) over 2400..3000 Hz so HF dispersion stays crisp
        u = np.clip((freqs - 2400.0) / 600.0, 0.0, 1.0)
        w = 0.5 * (1.0 + np.cos(math.pi * u))
        ph = w * ph + (1.0 - w) * 1.0
        return ph / np.maximum(np.abs(ph), 1e-8)

    def to_dict(self) -> dict[str, Any]:
        import copy as _copy

        d = {
            f.name: _copy.deepcopy(getattr(self, f.name))
            for f in fields(self)
            if f.name not in ("voiced_pool", "p7_data")
        }
        raw_sh = d.get("speaking_habit")
        if isinstance(raw_sh, dict) and raw_sh:
            from exp_20_pybot_larynx.clone.speaking_habit import SpeakingHabitProfile

            d["speaking_habit"] = SpeakingHabitProfile.from_dict(raw_sh).to_compact_dict()
        return d

    @classmethod
    def from_dict(cls, doc: dict[str, Any]) -> VoiceCloneProfile:
        raw_sh = doc.get("speaking_habit")
        if isinstance(raw_sh, dict) and raw_sh:
            if "s" in raw_sh and "b" in raw_sh:
                from exp_20_pybot_larynx.clone.speaking_habit import SpeakingHabitProfile

                speaking_habit_doc = SpeakingHabitProfile.from_dict(raw_sh).to_dict()
            else:
                speaking_habit_doc = dict(raw_sh)
        else:
            speaking_habit_doc = {}
        return cls(
            profile_id=str(doc["profile_id"]),
            name=str(doc["name"]),
            created_at=str(doc.get("created_at", "")),
            n_clips=int(doc["n_clips"]),
            total_voiced_s=float(doc["total_voiced_s"]),
            effective_bw_hz=float(doc.get("effective_bw_hz", 11000.0)),
            f0_median_hz=float(doc["f0_median_hz"]),
            f0_log_std=float(doc["f0_log_std"]),
            f0_iqr_st=float(doc["f0_iqr_st"]),
            syllable_rate_hz=float(doc.get("syllable_rate_hz", 4.3)),
            f1_median_hz=float(doc["f1_median_hz"]),
            f2_median_hz=float(doc["f2_median_hz"]),
            f3_median_hz=float(doc["f3_median_hz"]),
            n_formant_frames=int(doc["n_formant_frames"]),
            tilt_db_per_oct=float(doc["tilt_db_per_oct"]),
            hnr_median_db=float(doc["hnr_median_db"]),
            ope_h1_h2_db=float(doc["ope_h1_h2_db"]),
            bri_formant_sharp_db=float(doc["bri_formant_sharp_db"]),
            bap6_voiced_median=[float(x) for x in doc["bap6_voiced_median"]],
            voiced_ceps_q32=[float(x) for x in doc["voiced_ceps_q32"]],
            manner_deltas_q14={str(k): [float(x) for x in v] for k, v in doc["manner_deltas_q14"].items()},
            manner_counts={str(k): int(v) for k, v in doc["manner_counts"].items()},
            unvoiced_tilt_slope=float(doc["unvoiced_tilt_slope"]),
            unvoiced_rel_level_np=float(doc["unvoiced_rel_level_np"]),
            glottal_phase_re=[float(x) for x in doc["glottal_phase_re"]],
            glottal_phase_im=[float(x) for x in doc["glottal_phase_im"]],
            glottal_phase_frames=int(doc.get("glottal_phase_frames", 0)),
            f0_p10_hz=float(doc.get("f0_p10_hz", 0.0)),
            f0_p90_hz=float(doc.get("f0_p90_hz", 0.0)),
            q8_24_median=float(doc.get("q8_24_median", 0.0)),
            voiced_coord_mean=[float(x) for x in doc.get("voiced_coord_mean", [])],
            voiced_coord_std=[float(x) for x in doc.get("voiced_coord_std", [])],
            voiced_anchor_ceps_q18=[[float(x) for x in row] for row in doc.get("voiced_anchor_ceps_q18", [])],
            voiced_anchor_bap6=[[float(x) for x in row] for row in doc.get("voiced_anchor_bap6", [])],
            voiced_anchor_counts=[int(x) for x in doc.get("voiced_anchor_counts", [])],
            chest_band_rel_np_8=[float(x) for x in doc.get("chest_band_rel_np_8", [])],
            uv_strata_ceps_q16=[[float(x) for x in row] for row in doc.get("uv_strata_ceps_q16", [])],
            uv_strata_centroids_hz=[float(x) for x in doc.get("uv_strata_centroids_hz", [])],
            uv_strata_count=int(doc.get("uv_strata_count", 0)),
            creak_subharm_score=float(doc.get("creak_subharm_score", 0.0)),
            f0_agility_st=float(doc.get("f0_agility_st", 0.0)),
            phrase_declin_st_per_s=float(doc.get("phrase_declin_st_per_s", 0.0)),
            pause_ratio=float(doc.get("pause_ratio", 0.0)),
            mean_pause_ms=float(doc.get("mean_pause_ms", 0.0)),
            manifold_codebook_b64=str(doc.get("manifold_codebook_b64", "")),
            true_f14_hz=[float(x) for x in doc.get("true_f14_hz", [])],
            true_env_mel_q32=[float(x) for x in doc.get("true_env_mel_q32", [])],
            source_codebook_b64=str(doc.get("source_codebook_b64", "")),
            speaking_habit=speaking_habit_doc,
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str) -> VoiceCloneProfile:
        return cls.from_dict(json.loads(raw))

    def serialized_size_bytes(self) -> int:
        return len(self.to_json().encode("utf-8"))

    def summary_dict(self) -> dict[str, Any]:
        if self.f0_median_hz < 155.0:
            hint = f"偏低男声 ({self.f0_median_hz:.0f} Hz)"
        elif self.f0_median_hz < 195.0:
            hint = f"中性/柔润嗓 ({self.f0_median_hz:.0f} Hz)"
        elif self.f0_median_hz < 265.0:
            hint = f"清亮女声 ({self.f0_median_hz:.0f} Hz)"
        else:
            hint = f"高音/童声 ({self.f0_median_hz:.0f} Hz)"
        return {
            "profile_id": self.profile_id,
            "name": self.name,
            "created_at": self.created_at,
            "n_clips": self.n_clips,
            "total_voiced_s": round(self.total_voiced_s, 2),
            "f0_median_hz": round(self.f0_median_hz, 1),
            "hnr_median_db": round(self.hnr_median_db, 2),
            "tilt_db_per_oct": round(self.tilt_db_per_oct, 2),
            "syllable_rate_hz": round(self.syllable_rate_hz, 2),
            "effective_bw_hz": round(self.effective_bw_hz, 0),
            "size_bytes": self.serialized_size_bytes(),
            "p7_ready": bool(self.p7_data is not None),
            "voice_hint": hint,
        }


def extract_clone_profile(
    waves_24k: Iterable[np.ndarray],
    *,
    name: str = "自定义音色",
    profile_id: str | None = None,
    orig_sr_hint: int = SR,
    include_codebook: bool = True,
    max_kv: int = 128,
) -> VoiceCloneProfile:
    """Extract a compact (< 8 KB JSON) Stage-5-compatible voice clone profile from 1+ 24 kHz clips."""
    wave_list = [np.asarray(w, dtype=np.float64).ravel() for w in waves_24k if np.asarray(w).size > 0]
    if not wave_list:
        raise ValueError("没有可用于提取音色的有效音频片段。")

    freqs = rfftfreq(N_FFT, 1.0 / SR)
    f0_list: list[np.ndarray] = []
    env_list: list[np.ndarray] = []
    bap6_list: list[np.ndarray] = []
    tv_true_list: list[np.ndarray] = []
    tb_true_list: list[np.ndarray] = []
    tb_pool_1x_list: list[np.ndarray] = []
    tv_pool_vidx_list: list[np.ndarray] = []
    tu_true_list: list[np.ndarray] = []
    manner_env_bins: dict[int, list[np.ndarray]] = {1: [], 2: [], 3: []}
    tilts: list[float] = []
    hnrs: list[float] = []
    f1s: list[tuple[float, int]] = []
    f2s: list[tuple[float, int]] = []
    f3s: list[tuple[float, int]] = []
    h1_h2s: list[float] = []
    sharps: list[float] = []
    u_slopes: list[float] = []
    u_rels: list[float] = []
    u_act_norm_list: list[np.ndarray] = []
    u_act_cent_list: list[np.ndarray] = []
    agility_runs: list[float] = []
    declin_slopes: list[float] = []
    pause_frames_tot = 0
    active_span_tot = 0
    pause_ms_list: list[float] = []
    phase_vecs: list[np.ndarray] = []
    phase_counts: list[int] = []
    n_fmt_total = 0

    m_act_band = (freqs >= 150.0) & (freqs <= 7500.0)
    max_ph_per_clip = max(24, 80 // max(1, len(wave_list)))
    pre_habit_frames: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for wav in wave_list:
        feats, b_gt8 = analyze_v9(wav, sr=SR, hop_ms=5.0, n_fft=N_FFT)
        feats_uv = _patch_unsmoothed_uv_env(wav, feats, sr=SR, n_fft=N_FFT)
        bap6 = np.clip(np.concatenate([feats.bap[:, :4], b_gt8], axis=1), 0.005, 0.99)
        assert bap6.shape[1] == N_BAP

        v_mask = feats.voiced & (feats.f0_hz > 40.0)
        u_mask = ~v_mask
        habit_env = feats_uv.log_env.copy()
        if np.any(v_mask):
            f0_list.append(feats.f0_hz[v_mask])
            ve_norm = normalize_env_shared_band(feats.log_env[v_mask], freqs)
            env_list.append(ve_norm)
            bap6_list.append(bap6[v_mask])
            v_true_env = _compute_true_harmonic_voiced_env(wav, feats.f0_hz, v_mask, sr=SR, hop=HOP, n_fft=N_FFT)
            habit_env[v_mask] = v_true_env[v_mask]
            v_true_norm = normalize_env_shared_band(v_true_env[v_mask], freqs)
            tv_true_list.append(v_true_norm)
            if include_codebook:
                tb_true_list.append(np.clip(bap6[v_mask] * 0.50, 0.004, 0.985))
                tb_pool_1x_list.append(np.clip(bap6[v_mask], 0.004, 0.985))
                tv_pool_vidx_list.append(np.flatnonzero(v_mask).astype(np.int32))
            h1_h2s.append(_measure_h1_h2_db(wav, feats.f0_hz, v_mask, sr=SR, hop_samples=HOP))
            sh_db, _ = _measure_bri_stats(feats.log_env, v_mask, N_FFT, freqs)
            sharps.append(sh_db)

            m_labels = classify_acoustic_manner(feats.log_env, feats.voiced, feats.f0_hz, freqs)
            full_norm = normalize_env_shared_band(feats.log_env, freqs)
            for cls_id in (1, 2, 3):
                c_mask = m_labels == cls_id
                if np.any(c_mask):
                    manner_env_bins[cls_id].append(full_norm[c_mask])

            ph32, n_ph = _extract_chest_glottal_phasor_32(
                wav, feats.f0_hz, feats.voiced, bap6, sr=SR, hop=HOP, n_fft=N_FFT, max_frames=max_ph_per_clip
            )
            if n_ph > 0:
                phase_vecs.append(ph32 * float(n_ph))
                phase_counts.append(n_ph)

            # Frame-to-frame F0 agility and breath-group phrase declination
            v_int = v_mask.astype(np.int8)
            dv = np.diff(np.pad(v_int, (1, 1)))
            v_starts = np.where(dv == 1)[0]
            v_ends = np.where(dv == -1)[0]
            for s_i, e_i in zip(v_starts, v_ends):
                if e_i - s_i >= 6:
                    abs_df0 = np.abs(np.diff(12.0 * np.log2(feats.f0_hz[s_i:e_i])))
                    if abs_df0.size >= 4:
                        agility_runs.append(float(np.percentile(abs_df0, 80)))

            # Bridge short gaps <= 180 ms (36 frames) to measure breath-group declination
            bridged = v_mask.copy()
            for s_g, e_g in zip(v_ends[:-1], v_starts[1:]):
                if (e_g - s_g) <= 36:
                    bridged[s_g:e_g] = True
            bi = np.diff(np.pad(bridged.astype(np.int8), (1, 1)))
            for bs, be in zip(np.where(bi == 1)[0], np.where(bi == -1)[0]):
                if (be - bs) * HOP / float(SR) >= 0.45:
                    sub_idx = np.where(v_mask[bs:be])[0] + bs
                    if sub_idx.size >= 24:
                        t_s = sub_idx * (HOP / float(SR))
                        y_st = 12.0 * np.log2(feats.f0_hz[sub_idx])
                        slope_st_s, _ = np.polyfit(t_s - float(np.mean(t_s)), y_st, 1)
                        if math.isfinite(float(slope_st_s)):
                            declin_slopes.append(float(slope_st_s))

            # Internal pause ratio & mean pause duration inside active utterance boundaries
            e_frame = np.mean(feats.log_env[:, m_act_band], axis=1)
            v_ref_lvl = float(np.median(e_frame[v_mask]))
            noise_lvl = float(np.percentile(e_frame, 10))
            active_m = v_mask | (e_frame > max(v_ref_lvl - 4.8, noise_lvl + 1.0))
            act_idx = np.where(active_m)[0]
            if act_idx.size >= 20:
                a0, a1 = int(act_idx[0]), int(act_idx[-1]) + 1
                active_span_tot += a1 - a0
                sil_sub = (~active_m[a0:a1]).astype(np.int8)
                ds = np.diff(np.pad(sil_sub, (1, 1)))
                for ps, pe in zip(np.where(ds == 1)[0], np.where(ds == -1)[0]):
                    plen = int(pe - ps)
                    if 12 <= plen <= 200:  # 60 ms .. 1000 ms
                        pause_frames_tot += plen
                        pause_ms_list.append(plen * 1000.0 * HOP / float(SR))

        if int(np.sum(u_mask)) >= 3 and int(np.sum(v_mask)) >= 3:
            u_mean = np.mean(feats.log_env[u_mask], axis=0)
            m_hi = (freqs >= 1000.0) & (freqs <= 7200.0)
            slope_np, _ = np.polyfit(np.log2(freqs[m_hi]), u_mean[m_hi], 1)
            m_uv_lvl = (freqs >= 250.0) & (freqs <= 7200.0)
            v_lvl = float(np.median(np.mean(feats.log_env[v_mask][:, m_uv_lvl], axis=1)))
            u_lvl = float(np.median(np.mean(feats.log_env[u_mask][:, m_uv_lvl], axis=1)))
            u_slopes.append(float(slope_np))
            u_rels.append(float(np.clip(u_lvl - v_lvl, -3.5, 0.5)))

            # Active unvoiced consonant frames (excluding silence) for 6-stratum manifold
            m_uv_act = (freqs >= 400.0) & (freqs <= 8500.0)
            e_uv = np.mean(feats_uv.log_env[:, m_uv_act], axis=1)
            v_uv_ref = float(np.median(e_uv[v_mask]))
            n_uv_fl = float(np.percentile(e_uv, 10))
            u_act_mask = u_mask & (e_uv > max(v_uv_ref - 4.5, n_uv_fl + 1.0))
            if int(np.sum(u_act_mask)) >= 2:
                u_norm, u_cent = compute_uv_norm_and_centroids(feats_uv.log_env[u_act_mask], freqs)
                u_act_norm_list.append(u_norm)
                u_act_cent_list.append(u_cent)
                if include_codebook:
                    u_env_sub = feats_uv.log_env[u_act_mask]
                    tu_true_list.append(u_env_sub - np.mean(u_env_sub[:, m_uv_act], axis=1, keepdims=True))

        lt = eval_m.compute_ltas_metrics(wav, sr=SR)
        if lt and lt.get("tilt_db_oct") is not None and math.isfinite(float(lt["tilt_db_oct"])):
            tilts.append(float(lt["tilt_db_oct"]))
        f0_m = eval_m.compute_f0_hnr_metrics(wav, sr=SR)
        if f0_m and f0_m.get("hnr_db_median") is not None and math.isfinite(float(f0_m["hnr_db_median"])):
            hnrs.append(float(f0_m["hnr_db_median"]))
        fm = eval_m.compute_formant_metrics(wav, sr=SR)
        nf = int(fm.get("n_formant_frames", 0)) if fm else 0
        if fm and nf > 0 and fm.get("f1_median_hz") is not None and fm.get("f2_median_hz") is not None:
            f1s.append((float(fm["f1_median_hz"]), nf))
            f2s.append((float(fm["f2_median_hz"]), nf))
            if fm.get("f3_median_hz") is not None:
                f3s.append((float(fm["f3_median_hz"]), nf))
            n_fmt_total += nf
        pre_habit_frames.append((habit_env, feats.f0_hz, feats.voiced, bap6))

    f0_all = np.concatenate(f0_list) if f0_list else np.zeros(0, dtype=np.float64)
    total_voiced_s = float(len(f0_all) * HOP / float(SR))
    if total_voiced_s < 0.5:
        raise ValueError("参考音频中有效人声不足，请提供至少 1 秒清晰语音。")

    log_f0 = np.log(f0_all)
    f0_med = float(np.median(f0_all))
    f0_p10 = round(float(np.percentile(f0_all, 10)), 2) if len(f0_all) > 4 else 0.0
    f0_p90 = round(float(np.percentile(f0_all, 90)), 2) if len(f0_all) > 4 else 0.0
    f0_std = float(np.clip(np.std(log_f0), 0.05, 0.45)) if len(log_f0) > 2 else 0.14
    iqr_st = (
        float(12.0 * (np.percentile(log_f0, 75) - np.percentile(log_f0, 25)) / math.log(2.0))
        if len(log_f0) > 4
        else 3.0
    )

    env_all = np.concatenate(env_list, axis=0)
    cep_v = log_env_to_cep(env_all, n_cep=28) if len(env_all) > 0 else np.zeros((0, 28), dtype=np.float64)
    q8_24_med = round(float(np.median(np.sqrt(np.sum(cep_v[:, 8:24] ** 2, axis=1)))), 3) if len(cep_v) > 0 else 0.0
    voiced_env_raw = normalize_env_shared_band(np.mean(env_all, axis=0), freqs)
    voiced_ceps_q32 = _ceps_encode(voiced_env_raw, n_fft=N_FFT, q_max=Q_ENV_STORE)
    voiced_env_smooth = _ceps_decode(voiced_ceps_q32, n_fft=N_FFT)

    m_mid = (freqs >= 2000.0) & (freqs <= 5000.0)
    m_uhi = (freqs >= 7800.0) & (freqs <= 11000.0)
    bw_drop = float(np.mean(voiced_env_raw[m_uhi]) - np.mean(voiced_env_raw[m_mid]))
    effective_bw_hz = 7200.0 if (int(orig_sr_hint) <= 16500 or bw_drop < -2.6) else 11000.0

    bap6_all = np.concatenate(bap6_list, axis=0)
    bap6_med = [round(float(x), 4) for x in np.clip(np.median(bap6_all, axis=0), 0.005, 0.985)]

    manner_deltas_q14: dict[str, list[float]] = {}
    manner_counts: dict[str, int] = {}
    for cls_id, cls_name in zip((1, 2, 3), MANNER_NAMES):
        chunks = manner_env_bins[cls_id]
        if chunks:
            arr = np.concatenate(chunks, axis=0)
            manner_counts[cls_name] = int(len(arr))
            cls_diff = normalize_env_shared_band(np.mean(arr, axis=0) - voiced_env_smooth, freqs)
            manner_deltas_q14[cls_name] = _ceps_encode(cls_diff, n_fft=N_FFT, q_max=Q_MANNER_STORE)
        else:
            manner_counts[cls_name] = 0
            manner_deltas_q14[cls_name] = [0.0] * (Q_MANNER_STORE + 1)

    tot_ph_frames = int(sum(phase_counts))
    if tot_ph_frames > 0:
        ph_sum = np.sum(np.stack(phase_vecs, axis=0), axis=0)
        ph_mean = ph_sum / np.maximum(np.abs(ph_sum), 1e-8)
    else:
        ph_mean = np.ones(_N_PHASE_CTRL, dtype=np.complex128)

    pid = profile_id or uuid.uuid4().hex[:10]
    syl_rate = _estimate_syllable_rate_hz(wave_list, sr=SR)
    f1_med = round(float(np.average([v for v, _ in f1s], weights=[w for _, w in f1s])) if f1s else 500.0, 1)
    f2_med = round(float(np.average([v for v, _ in f2s], weights=[w for _, w in f2s])) if f2s else 1750.0, 1)
    f3_med = round(float(np.average([v for v, _ in f3s], weights=[w for _, w in f3s])) if f3s else 2900.0, 1)
    hnr_med = round(float(np.median(hnrs)) if hnrs else 14.0, 2)

    # V3 speaker-agnostic 12-anchor voiced manifold & per-anchor BAP6
    voiced_coord_mean_l: list[float] = []
    voiced_coord_std_l: list[float] = []
    voiced_anchor_ceps_q18: list[list[float]] = []
    voiced_anchor_bap6: list[list[float]] = []
    voiced_anchor_counts: list[int] = []
    if len(env_all) >= 16:
        raw_coords = compute_canonical_voiced_coords(env_all, freqs, f1_med, f2_med, f3_med)
        c_mean = np.mean(raw_coords, axis=0)
        c_std = np.maximum(np.std(raw_coords, axis=0), 0.08)
        z_coords = (raw_coords - c_mean[None, :]) / c_std[None, :]
        w_anc = voiced_anchor_weights(z_coords)
        w_sums = np.sum(w_anc, axis=0)
        resid_all = env_all - voiced_env_smooth[None, :]

        voiced_coord_mean_l = [round(float(x), 4) for x in c_mean]
        voiced_coord_std_l = [round(float(x), 4) for x in c_std]
        voiced_anchor_counts = [int(round(float(x))) for x in w_sums]
        for k in range(N_VOICED_ANCHORS):
            wk = float(w_sums[k])
            if wk >= 1.0:
                dk = normalize_env_shared_band((w_anc[:, k] @ resid_all) / wk, freqs)
                bk = np.clip((w_anc[:, k] @ bap6_all) / wk, 0.005, 0.985)
            else:
                dk = np.zeros_like(voiced_env_smooth)
                bk = np.asarray(bap6_med, dtype=np.float64)
            ceps_k = _ceps_encode(dk, n_fft=N_FFT, q_max=Q_ANCHOR_STORE)
            voiced_anchor_ceps_q18.append([round(float(x), 3) for x in ceps_k])
            voiced_anchor_bap6.append([round(float(x), 3) for x in bk])

    # V3 8-band sub-1.3 kHz chest profile & V9 TrueHarmEnv descriptors
    tv_cat = np.concatenate(tv_true_list, axis=0) if tv_true_list else None
    if tv_cat is not None and len(tv_cat) >= 16:
        chest_band_rel_np_8 = _compute_chest_band_rel_np_8(tv_cat, freqs)
        true_f14_hz = extract_trueharm_f14_hz(tv_cat, f0_med, sr=SR, n_fft=N_FFT)
        c_mel_all = log_env_to_mel_dct(tv_cat, n_dim=48, sr=SR)
        true_env_mel_q32 = [round(float(x), 4) for x in np.mean(c_mel_all[:, :32], axis=0)]
    else:
        chest_band_rel_np_8 = _compute_chest_band_rel_np_8(env_all, freqs)
        true_f14_hz = []
        c_mel_all = np.zeros((0, 48), dtype=np.float64)
        true_env_mel_q32 = []

    # V3 6-stratum centroid-ordered unvoiced consonant manifold
    uv_strata_ceps_q16: list[list[float]] = []
    uv_strata_centroids_hz: list[float] = []
    uv_strata_count = 0
    if u_act_norm_list:
        u_all = np.concatenate(u_act_norm_list, axis=0)
        c_all = np.concatenate(u_act_cent_list)
        uv_strata_count = int(len(c_all))
        if uv_strata_count >= 12:
            order = np.argsort(c_all)
            bins = np.array_split(order, N_UV_STRATA)
            for b_idx in bins:
                if b_idx.size == 0:
                    uv_strata_ceps_q16.append([0.0] * (Q_UV_STORE + 1))
                    uv_strata_centroids_hz.append(3000.0)
                else:
                    ceps_u = _ceps_encode(np.mean(u_all[b_idx], axis=0), n_fft=N_FFT, q_max=Q_UV_STORE)
                    uv_strata_ceps_q16.append([round(float(x), 3) for x in ceps_u])
                    uv_strata_centroids_hz.append(round(float(np.median(c_all[b_idx])), 1))

    # V3 source huskiness / low-F0 creak & prosody style descriptors
    creak_score = _estimate_creak_subharm_score(f0_all, bap6_all, hnr_med)
    f0_agility = round(float(np.median(agility_runs)), 4) if agility_runs else 0.0
    phrase_declin = round(float(np.clip(np.median(declin_slopes), -8.0, 4.0)), 3) if declin_slopes else 0.0
    pause_ratio_v = round(float(np.clip(pause_frames_tot / max(1, active_span_tot), 0.0, 0.45)), 4) if active_span_tot > 0 else 0.0
    mean_pause_v = round(float(np.median(pause_ms_list)), 1) if pause_ms_list else 0.0

    # V5/V9 True-Harmonic Mel-600 Medoid Codebook (`Kv<=128` voiced, `Ku<=20` unvoiced)
    manifold_cb_b64 = ""
    if include_codebook and tv_cat is not None and len(tv_cat) >= 64:
        tv_mat = tv_cat
        tb_mat = np.concatenate(tb_true_list, axis=0)
        c_tv_cep = log_env_to_cep(tv_mat, n_cep=16)
        tv_std_4_16 = np.std(c_tv_cep[:, 4:16], axis=0)
        c_key = c_mel_all[:, 1:17]
        z_tv = (c_key - np.mean(c_key, axis=0)) / np.maximum(np.std(c_key, axis=0), 0.04)
        kv = min(int(max_kv), max(16, len(tv_mat) // 12))
        init_v = z_tv[np.linspace(0, len(z_tv) - 1, kv, dtype=int)]
        cent_v, lab_v = kmeans2(z_tv, init_v, iter=14, minit="matrix", missing="warn")
        med_v_idx: list[int] = []
        for k in range(kv):
            members = np.where(lab_v == k)[0]
            if len(members) == 0:
                continue
            d_m = np.sum((z_tv[members] - cent_v[k]) ** 2, axis=1)
            med_v_idx.append(int(members[int(np.argmin(d_m))]))
        cb_v_mel48 = c_mel_all[med_v_idx] if med_v_idx else c_mel_all[:kv]
        cb_v_bap6 = tb_mat[med_v_idx] if med_v_idx else tb_mat[:kv]

        cb_u_cep28 = np.zeros((0, 28), dtype=np.float64)
        if tu_true_list:
            tu_mat = np.concatenate(tu_true_list, axis=0)
            if len(tu_mat) >= 18:
                c_tu_all = log_env_to_cep(tu_mat, n_cep=28)
                cu_key = c_tu_all[:, 1:10]
                z_tu = (cu_key - np.mean(cu_key, axis=0)) / np.maximum(np.std(cu_key, axis=0), 0.04)
                ku = min(20, max(6, len(tu_mat) // 24))
                init_u = z_tu[np.linspace(0, len(z_tu) - 1, ku, dtype=int)]
                cent_u, lab_u = kmeans2(z_tu, init_u, iter=12, minit="matrix", missing="warn")
                med_u_idx: list[int] = []
                for k in range(ku):
                    members = np.where(lab_u == k)[0]
                    if len(members) == 0:
                        continue
                    d_m = np.sum((z_tu[members] - cent_u[k]) ** 2, axis=1)
                    med_u_idx.append(int(members[int(np.argmin(d_m))]))
                if med_u_idx:
                    cb_u_cep28 = c_tu_all[med_u_idx]

        manifold_cb_b64 = encode_manifold_codebook_b64(
            cb_v_mel48, cb_v_bap6, cb_u_cep28, tv_std_4_16, magic=b"PBM5"
        )

    voiced_pool_obj: dict[str, Any] | None = None
    if include_codebook and tv_true_list and sum(len(x) for x in tv_true_list) >= 64:
        voiced_pool_obj = build_voiced_pool_from_clip_frames(
            tv_true_list,
            tb_pool_1x_list,
            tv_pool_vidx_list,
            max_frames=4096,
            sr=SR,
        )

    from exp_20_pybot_larynx.clone.speaking_habit import extract_speaking_habit

    speaking_habit_dict = extract_speaking_habit(
        wave_list, sr=SR, precomputed_frames=pre_habit_frames
    ).to_dict()

    return VoiceCloneProfile(
        profile_id=str(pid),
        name=str(name).strip() or "自定义音色",
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        n_clips=len(wave_list),
        total_voiced_s=round(total_voiced_s, 3),
        effective_bw_hz=float(effective_bw_hz),
        f0_median_hz=round(f0_med, 2),
        f0_log_std=round(f0_std, 4),
        f0_iqr_st=round(float(np.clip(iqr_st, 1.0, 9.0)), 3),
        syllable_rate_hz=syl_rate,
        f1_median_hz=f1_med,
        f2_median_hz=f2_med,
        f3_median_hz=f3_med,
        n_formant_frames=int(n_fmt_total),
        tilt_db_per_oct=round(float(np.median(tilts)) if tilts else -3.6, 3),
        hnr_median_db=hnr_med,
        ope_h1_h2_db=round(float(np.median(h1_h2s)) if h1_h2s else 4.0, 3),
        bri_formant_sharp_db=round(float(np.median(sharps)) if sharps else 4.0, 3),
        bap6_voiced_median=bap6_med,
        voiced_ceps_q32=[round(float(x), 4) for x in voiced_ceps_q32],
        manner_deltas_q14={k: [round(float(x), 4) for x in v] for k, v in manner_deltas_q14.items()},
        manner_counts=manner_counts,
        unvoiced_tilt_slope=round(float(np.median(u_slopes)) if u_slopes else 0.0, 4),
        unvoiced_rel_level_np=round(float(np.median(u_rels)) if u_rels else -1.2, 4),
        glottal_phase_re=[round(float(x), 5) for x in ph_mean.real],
        glottal_phase_im=[round(float(x), 5) for x in ph_mean.imag],
        glottal_phase_frames=tot_ph_frames,
        f0_p10_hz=f0_p10,
        f0_p90_hz=f0_p90,
        q8_24_median=q8_24_med,
        voiced_coord_mean=voiced_coord_mean_l,
        voiced_coord_std=voiced_coord_std_l,
        voiced_anchor_ceps_q18=voiced_anchor_ceps_q18,
        voiced_anchor_bap6=voiced_anchor_bap6,
        voiced_anchor_counts=voiced_anchor_counts,
        chest_band_rel_np_8=chest_band_rel_np_8,
        uv_strata_ceps_q16=uv_strata_ceps_q16,
        uv_strata_centroids_hz=uv_strata_centroids_hz,
        uv_strata_count=uv_strata_count,
        creak_subharm_score=creak_score,
        f0_agility_st=f0_agility,
        phrase_declin_st_per_s=phrase_declin,
        pause_ratio=pause_ratio_v,
        mean_pause_ms=mean_pause_v,
        manifold_codebook_b64=manifold_cb_b64,
        true_f14_hz=true_f14_hz,
        true_env_mel_q32=true_env_mel_q32,
        speaking_habit=speaking_habit_dict,
        voiced_pool=voiced_pool_obj,
    )


def extract_clone_profile_from_wavs(
    wav_paths: Iterable[Path | str],
    *,
    name: str = "自定义音色",
    profile_id: str | None = None,
) -> VoiceCloneProfile:
    """Load WAV files from disk, convert to 24 kHz mono, and extract `VoiceCloneProfile`."""
    waves: list[np.ndarray] = []
    sr_hints: list[int] = []
    for p in wav_paths:
        w, info = load_wav_file_to_24k_mono(p)
        waves.append(w)
        sr_hints.append(int(info["orig_sr"]))
    return extract_clone_profile(
        waves,
        name=name,
        profile_id=profile_id,
        orig_sr_hint=min(sr_hints) if sr_hints else SR,
    )


def _populate_source_trueharm_fields(
    prof: VoiceCloneProfile,
    ctrl_envs: list[np.ndarray],
    ctrl_baps: list[np.ndarray],
    ctrl_f0s: list[np.ndarray],
    *,
    max_kv: int = 32,
    ctrl_v_indices: list[np.ndarray] | None = None,
) -> VoiceCloneProfile:
    """Attach synthesis-domain TrueHarmEnv F1-4, Mel-32 mean, and compact PBM5 calibration codebook."""
    from dataclasses import replace as dc_replace

    if not ctrl_envs:
        return prof
    env_mat = np.concatenate(ctrl_envs, axis=0)
    bap_mat = np.concatenate(ctrl_baps, axis=0)
    f0_cat = np.concatenate(ctrl_f0s)
    if len(env_mat) < 32:
        return prof
    f0_m = float(np.median(f0_cat)) if len(f0_cat) > 0 else float(prof.f0_median_hz)
    f14 = extract_trueharm_f14_hz(env_mat, f0_m, sr=SR, n_fft=N_FFT)
    c_mel = log_env_to_mel_dct(env_mat, n_dim=48, sr=SR)
    mel_q32 = [round(float(x), 4) for x in np.mean(c_mel[:, :32], axis=0)]

    kv = min(int(max_kv), max(16, len(env_mat) // 16))
    c_key = c_mel[:, 1:17]
    z = (c_key - np.mean(c_key, axis=0)) / np.maximum(np.std(c_key, axis=0), 0.04)
    init = z[np.linspace(0, len(z) - 1, kv, dtype=int)]
    cent, lab = kmeans2(z, init, iter=14, minit="matrix", missing="warn")
    med_idx = [
        int(members[int(np.argmin(np.sum((z[members] - cent[k]) ** 2, axis=1)))])
        for k in range(kv)
        for members in (np.where(lab == k)[0],)
        if len(members) > 0
    ]
    cb_mel = c_mel[med_idx] if med_idx else c_mel[:kv]
    cb_bap = bap_mat[med_idx] if med_idx else bap_mat[:kv]
    tv_std = np.std(log_env_to_cep(env_mat, n_cep=16)[:, 4:16], axis=0)
    cb_b64 = encode_manifold_codebook_b64(
        cb_mel, cb_bap, np.zeros((0, 28), dtype=np.float64), tv_std, magic=b"PBM5"
    )
    src_pool: dict[str, Any] | None = prof.voiced_pool
    if ctrl_v_indices is not None and len(ctrl_v_indices) == len(ctrl_envs):
        src_pool = build_voiced_pool_from_clip_frames(
            ctrl_envs,
            ctrl_baps,
            ctrl_v_indices,
            max_frames=4096,
            sr=SR,
        )
    return dc_replace(
        prof,
        true_f14_hz=f14 if len(f14) == 4 else prof.true_f14_hz,
        true_env_mel_q32=mel_q32,
        source_codebook_b64=cb_b64,
        voiced_pool=src_pool,
    )


def build_base_speaker_profile(
    out_path: Path = BASE_SPEAKER_PROFILE_PATH,
    *,
    n_utts: int = 12,
) -> VoiceCloneProfile:
    """Build analyzer-matched Stage 7/5 base speaker profile strictly from `TRAIN_IDS`."""
    from exp_20_pybot_larynx.acoustics.knowledge import get_splits, load_v15_index_cached
    from exp_20_pybot_larynx.acoustics.knowledge_stage5 import AcousticKnowledgeStage5
    from exp_20_pybot_larynx.acoustics.knowledge_stage7 import (
        DEFAULT_UV_LEVEL_BOOST_DB_S7,
        STAGE7_KNOWLEDGE_PATH,
        AcousticKnowledgeStage7,
    )
    from exp_20_pybot_larynx.arbiter import Arbiter
    from exp_20_pybot_larynx.frontend.prosody_stage5 import render_stage5_utterance
    from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
    from exp_20_pybot_larynx.rules import default_stage5_rules
    from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm
    from exp_v15_bznsyp_tts.index_bznsyp_v15 import load_speaker_assets_v15

    train_ids, dev_60, held_20 = get_splits()
    assert not (set(train_ids) & set(dev_60)) and not (set(train_ids) & set(held_20))
    idx_doc = load_v15_index_cached()
    metas = idx_doc["train_utt_metas"]

    picked: list[str] = []
    step = max(1, min(len(train_ids), 1500) // max(1, n_utts))
    for uid in train_ids[::step]:
        m = metas.get(uid)
        if m and m.get("text"):
            picked.append(uid)
        if len(picked) >= n_utts:
            break

    arbiter = Arbiter()
    rules5 = default_stage5_rules()
    freqs = rfftfreq(N_FFT, 1.0 / SR)
    waves: list[np.ndarray] = []
    ctrl_envs: list[np.ndarray] = []
    ctrl_baps: list[np.ndarray] = []
    ctrl_f0s: list[np.ndarray] = []

    if STAGE7_KNOWLEDGE_PATH.exists():
        from pybot_webui.crossling import build_zh_run_control
        from pybot_webui.presets import VoiceParams

        kb7 = AcousticKnowledgeStage7.load(STAGE7_KNOWLEDGE_PATH)
        coh = np.asarray(load_speaker_assets_v15()["glottal_bank"].coherent_phasor, dtype=np.complex128)
        for idx_u, uid in enumerate(picked):
            txt = str(metas[uid]["text"])
            vp = VoiceParams(seed=7000 + idx_u)
            ctrl, _ = build_zh_run_control(txt, f"base_prof_{uid}", kb7, arbiter, rules5, vp)
            vm = ctrl.voiced & (ctrl.f0_hz > 40.0)
            if np.any(vm):
                ctrl_envs.append(normalize_env_shared_band(ctrl.log_env[vm], freqs))
                ctrl_baps.append(np.clip(ctrl.bap[vm], 0.004, 0.985))
                ctrl_f0s.append(ctrl.f0_hz[vm])
            wav = synthesize_larynx_v2(
                ctrl,
                glottal_mode="dynamic_coherent",
                coherent_phasor=coh,
                uv_level_boost_db=DEFAULT_UV_LEVEL_BOOST_DB_S7,
                seed=7000 + idx_u,
            )
            waves.append(_rms_norm(wav, target_dbfs=-20.0))
    else:
        kb5 = AcousticKnowledgeStage5.load()
        for idx_u, uid in enumerate(picked):
            txt = str(metas[uid]["text"])
            wav, ctrl = render_stage5_utterance(
                txt,
                f"base_prof_{uid}",
                kb5,
                arbiter=arbiter,
                rules=rules5,
                glottal_mode="parametric_lf",
                seed=7000 + idx_u,
            )
            vm = ctrl.voiced & (ctrl.f0_hz > 40.0)
            if np.any(vm):
                ctrl_envs.append(normalize_env_shared_band(ctrl.log_env[vm], freqs))
                ctrl_baps.append(np.clip(ctrl.bap[vm], 0.004, 0.985))
                ctrl_f0s.append(ctrl.f0_hz[vm])
            waves.append(_rms_norm(wav, target_dbfs=-20.0))

    prof = extract_clone_profile(
        waves,
        name="BZNSYP_STAGE5_BASE",
        profile_id="base_stage5",
        orig_sr_hint=SR,
        include_codebook=False,
    )
    prof = _populate_source_trueharm_fields(prof, ctrl_envs, ctrl_baps, ctrl_f0s, max_kv=24)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(prof.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    load_base_speaker_profile.cache_clear()
    return prof


@lru_cache(maxsize=2)
def load_base_speaker_profile(path: Path | str = BASE_SPEAKER_PROFILE_PATH) -> VoiceCloneProfile:
    """Load the cached analyzer-matched Stage 5/7 base speaker profile (building if absent)."""
    p = Path(path)
    if not p.exists():
        return build_base_speaker_profile(p)
    return VoiceCloneProfile.from_json(p.read_text(encoding="utf-8"))


@lru_cache(maxsize=2)
def load_base_male_speaker_profile(
    path: Path | str = BASE_MALE_SPEAKER_PROFILE_PATH,
) -> VoiceCloneProfile | None:
    """Load cached Chinese male Stage 7 base speaker profile and optional voiced pool sidecar."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        prof = VoiceCloneProfile.from_json(p.read_text(encoding="utf-8"))
        prof.voiced_pool = load_voiced_pool(voiced_pool_path_for(p))
        return prof
    except Exception:
        return None


_EN_SOURCE_CAL_TEXTS: tuple[str, ...] = (
    "The quick brown fox jumps over the lazy dog near the quiet river.",
    "Bright lanterns glowed along the harbor as cool autumn winds drifted inland.",
    "Clear communication helps every team finish difficult engineering projects on schedule.",
    "Warm coffee and fresh toasted bread filled the small kitchen every morning.",
    "Scientists carefully measured the wooden acoustic chamber before recording each phrase.",
    "Several musicians tuned their strings quietly while the audience waited patiently.",
    "Modern digital filters shape resonant frequencies without needing heavy neural networks.",
    "Heavy rain tapped steadily against the tall glass windows throughout the afternoon.",
)


def build_en_source_profile(out_path: Path = EN_SOURCE_PROFILE_PATH) -> VoiceCloneProfile:
    """Build single-pass native Stage 10 EN source profile strictly from calibration sentences."""
    from exp_20_pybot_larynx.acoustics.knowledge_stage7 import DEFAULT_UV_LEVEL_BOOST_DB_S7
    from exp_20_pybot_larynx.crossling.en_stage10_renderer import build_stage10_en_control
    from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
    from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm
    from exp_v15_bznsyp_tts.index_bznsyp_v15 import load_speaker_assets_v15
    from pybot_webui.presets import VoiceParams

    coh = np.asarray(load_speaker_assets_v15()["glottal_bank"].coherent_phasor, dtype=np.complex128)
    freqs = rfftfreq(N_FFT, 1.0 / SR)
    waves: list[np.ndarray] = []
    ctrl_envs: list[np.ndarray] = []
    ctrl_baps: list[np.ndarray] = []
    ctrl_f0s: list[np.ndarray] = []

    for idx_u, txt in enumerate(_EN_SOURCE_CAL_TEXTS):
        vp = VoiceParams(seed=8200 + idx_u)
        ctrl, _ = build_stage10_en_control(txt, 205.0, vp, project_to_zh_speaker=False)
        vm = ctrl.voiced & (ctrl.f0_hz > 40.0)
        if np.any(vm):
            ctrl_envs.append(normalize_env_shared_band(ctrl.log_env[vm], freqs))
            ctrl_baps.append(np.clip(ctrl.bap[vm], 0.004, 0.985))
            ctrl_f0s.append(ctrl.f0_hz[vm])
        wav = synthesize_larynx_v2(
            ctrl,
            glottal_mode="dynamic_coherent",
            coherent_phasor=coh,
            uv_level_boost_db=DEFAULT_UV_LEVEL_BOOST_DB_S7,
            seed=8200 + idx_u,
        )
        waves.append(_rms_norm(wav, target_dbfs=-20.0))

    prof = extract_clone_profile(
        waves,
        name="STAGE10_EN_NATIVE",
        profile_id="en_stage10_native",
        orig_sr_hint=SR,
        include_codebook=False,
    )
    prof = _populate_source_trueharm_fields(prof, ctrl_envs, ctrl_baps, ctrl_f0s, max_kv=24)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(prof.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    load_en_source_profile.cache_clear()
    return prof


@lru_cache(maxsize=2)
def load_en_source_profile(path: Path | str = EN_SOURCE_PROFILE_PATH) -> VoiceCloneProfile | None:
    """Load cached native Stage 10 EN source profile if present and valid."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        return VoiceCloneProfile.from_json(p.read_text(encoding="utf-8"))
    except Exception:
        return None
