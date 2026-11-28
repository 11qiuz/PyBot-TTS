"""Fast vectorized minimum-phase LPC <-> Line Spectral Frequencies (LSF) conversion (zero ML)."""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
from scipy.fft import irfft, rfft

from exp_20_pybot_larynx import N_FFT, SR


def env_to_lpc(
    log_env: np.ndarray,
    *,
    order: int = 24,
    n_fft: int = N_FFT,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract minimum-phase LPC `(a, gain)` from `(N, n_bins)` log-magnitude spectra via Levinson-Durbin."""
    arr = np.asarray(log_env, dtype=np.float64)
    n_fr = arr.shape[0]
    p = int(order)
    if n_fr == 0:
        return np.zeros((0, p + 1), dtype=np.float64), np.zeros(0, dtype=np.float64)

    pwr = np.exp(2.0 * np.clip(arr, -16.0, 5.0))
    r = irfft(pwr.astype(np.float32, copy=False), n=n_fft, axis=1)[:, : p + 1].astype(np.float64)
    # Tiny diagonal noise floor guarantees strict Toeplitz positive-definiteness and pole stability
    r[:, 0] = np.maximum(r[:, 0], 1e-12) * (1.0 + 1e-4)

    a = np.zeros((n_fr, p + 1), dtype=np.float64)
    a[:, 0] = 1.0
    e = r[:, 0].copy()
    for m in range(1, p + 1):
        acc = r[:, m].copy()
        if m > 1:
            acc += np.sum(a[:, 1:m] * r[:, m - 1 : 0 : -1], axis=1)
        k = np.clip(-acc / np.maximum(e, 1e-15), -0.995, 0.995)
        if m > 1:
            a_prev = a[:, 1:m].copy()
            a[:, 1:m] = a_prev + k[:, None] * a_prev[:, ::-1]
        a[:, m] = k
        e = np.maximum(e * (1.0 - k * k), 1e-15)

    return a, np.sqrt(e)


def enforce_lsf_spacing(lsf: np.ndarray, *, min_sep: float = 0.012) -> np.ndarray:
    """Enforce strictly ascending LSF angles in `[0.01, pi - 0.01]` with minimum spacing `min_sep`."""
    out = np.asarray(lsf, dtype=np.float64).copy()
    if out.size == 0:
        return out
    n_fr, p = out.shape
    lo = 0.01
    hi = math.pi - 0.01
    sep = float(min(min_sep, (hi - lo) / max(1, p + 1)))
    out = np.clip(out, lo, hi)
    # Forward pass ensures ascending spacing >= sep
    out[:, 0] = np.minimum(out[:, 0], hi - sep * max(0, p - 1))
    for j in range(1, p):
        out[:, j] = np.maximum(out[:, j], out[:, j - 1] + sep)
    # Backward pass clamps top below `hi` while preserving `sep`
    out[:, -1] = np.minimum(out[:, -1], hi)
    for j in range(p - 2, -1, -1):
        out[:, j] = np.minimum(out[:, j], out[:, j + 1] - sep)
    out[:, 0] = np.maximum(out[:, 0], lo)
    return out


@lru_cache(maxsize=8)
def _cheb_grid(half: int, grid_n: int) -> tuple[np.ndarray, float, np.ndarray]:
    """Precompute Chebyshev cosine evaluation grid and basis matrix."""
    w_grid = np.linspace(1e-4, math.pi - 1e-4, int(grid_n))
    dw = float(w_grid[1] - w_grid[0])
    m_idx = np.arange(1, half + 1, dtype=np.float64)[:, None]
    cos_mat = 2.0 * np.cos(m_idx * w_grid[None, :])
    return w_grid, dw, cos_mat


def lpc_to_lsf_fast(a: np.ndarray, *, grid_n: int = 192) -> np.ndarray:
    """Convert `(N, order+1)` even-order LPC coefficients to ascending `(N, order)` LSF angles (rad)."""
    arr = np.asarray(a, dtype=np.float64)
    n_fr, p1 = arr.shape
    p = p1 - 1
    if n_fr == 0:
        return np.zeros((0, p), dtype=np.float64)
    if p % 2 != 0 or p < 2:
        raise ValueError(f"LPC order must be an even integer >= 2, got {p}")

    half = p // 2
    P = np.zeros((n_fr, p + 2), dtype=np.float64)
    Q = np.zeros((n_fr, p + 2), dtype=np.float64)
    P[:, : p + 1] = arr
    P[:, 1:] += arr[:, ::-1]
    Q[:, : p + 1] = arr
    Q[:, 1:] -= arr[:, ::-1]

    # Exact synthetic division of trivial roots z = -1 from P and z = +1 from Q
    pr = np.zeros((n_fr, p + 1), dtype=np.float64)
    qr = np.zeros((n_fr, p + 1), dtype=np.float64)
    pr[:, 0] = P[:, 0]
    qr[:, 0] = Q[:, 0]
    for k in range(1, p + 1):
        pr[:, k] = P[:, k] - pr[:, k - 1]
        qr[:, k] = Q[:, k] + qr[:, k - 1]

    # Evaluate zero-phase Chebyshev cosine polynomials across a frequency grid (100% vectorized root extraction)
    w_grid, dw, cos_mat = _cheb_grid(half, int(grid_n))
    cp = pr[:, half : half + 1] + pr[:, half - 1 :: -1] @ cos_mat
    cq = qr[:, half : half + 1] + qr[:, half - 1 :: -1] @ cos_mat

    out = np.zeros((n_fr, p), dtype=np.float64)
    for mat, offset, red_poly in ((cp, 0, pr), (cq, 1, qr)):
        sc = (mat[:, :-1] * mat[:, 1:]) <= 0.0
        counts = np.count_nonzero(sc, axis=1)
        ok_mask = counts == half
        if np.any(ok_mask):
            m_ok = mat[ok_mask]
            _, c_idx = np.nonzero(sc[ok_mask])
            r_idx = np.repeat(np.arange(m_ok.shape[0]), half)
            y0 = m_ok[r_idx, c_idx].reshape(-1, half)
            y1 = m_ok[r_idx, c_idx + 1].reshape(-1, half)
            denom = y1 - y0
            frac = np.clip(-y0 / np.where(np.abs(denom) > 1e-15, denom, 1e-15), 0.0, 1.0)
            out[ok_mask, offset::2] = w_grid[c_idx.reshape(-1, half)] + frac * dw

        if not np.all(ok_mask):
            for i in np.flatnonzero(~ok_mask):
                r = np.roots(red_poly[i])
                upper = np.angle(r[np.imag(r) >= -1e-7])
                upper = upper[(upper > 1e-5) & (upper < math.pi - 1e-5)]
                if len(upper) >= half:
                    ang = np.sort(upper)[:half]
                else:
                    ang = np.sort(np.abs(np.angle(r)))[::2][:half]
                if len(ang) < half:
                    ang = np.linspace(0.05, math.pi - 0.05, half)
                out[i, offset::2] = ang

    return np.sort(np.clip(out, 1e-4, math.pi - 1e-4), axis=1)


def lsf_to_lpc_batch(lsf: np.ndarray) -> np.ndarray:
    """Reconstruct stable `(N, order+1)` LPC coefficients from `(N, order)` LSF angles (rad)."""
    arr = np.asarray(lsf, dtype=np.float64)
    n_fr, p = arr.shape
    if n_fr == 0:
        return np.zeros((0, p + 1), dtype=np.float64)
    if p % 2 != 0 or p < 2:
        raise ValueError(f"LSF order must be an even integer >= 2, got {p}")

    half = p // 2
    P = np.zeros((n_fr, p + 1), dtype=np.float64)
    Q = np.zeros((n_fr, p + 1), dtype=np.float64)
    P[:, 0] = 1.0
    Q[:, 0] = 1.0
    pn = np.empty_like(P)
    qn = np.empty_like(Q)
    for k in range(half):
        cp = -2.0 * np.cos(arr[:, 2 * k])
        cq = -2.0 * np.cos(arr[:, 2 * k + 1])
        deg = 2 * k
        np.copyto(pn, P)
        pn[:, 1 : deg + 2] += cp[:, None] * P[:, 0 : deg + 1]
        pn[:, 2 : deg + 3] += P[:, 0 : deg + 1]
        P, pn = pn, P

        np.copyto(qn, Q)
        qn[:, 1 : deg + 2] += cq[:, None] * Q[:, 0 : deg + 1]
        qn[:, 2 : deg + 3] += Q[:, 0 : deg + 1]
        Q, qn = qn, Q

    pf = np.zeros((n_fr, p + 2), dtype=np.float64)
    qf = np.zeros((n_fr, p + 2), dtype=np.float64)
    pf[:, : p + 1] = P
    pf[:, 1:] += P
    qf[:, : p + 1] = Q
    qf[:, 1:] -= Q
    return 0.5 * (pf + qf)[:, : p + 1]


def lpc_to_log_env(a: np.ndarray, gain: np.ndarray, *, n_fft: int = N_FFT) -> np.ndarray:
    """Evaluate all-pole log-magnitude spectra `log(gain / |A(w)|)` across `(n_fft//2 + 1)` bins."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_g = np.asarray(gain, dtype=np.float64)
    if len(arr_a) == 0:
        return np.zeros((0, n_fft // 2 + 1), dtype=np.float64)
    H = rfft(arr_a.astype(np.float32, copy=False), n=n_fft, axis=1)
    mag2 = H.real.astype(np.float64) ** 2 + H.imag.astype(np.float64) ** 2
    return np.log(np.maximum(arr_g[:, None], 1e-12)) - 0.5 * np.log(np.maximum(mag2, 1e-18))


def _lsf_local_min_stats(
    arr: np.ndarray,
    *,
    sr: int = SR,
    f_lo: float = 800.0,
    f_hi: float = 5200.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    w_lo = float(f_lo) * (2.0 * math.pi / float(sr))
    w_hi = float(f_hi) * (2.0 * math.pi / float(sr))
    d = np.diff(arr, axis=1)
    mid = 0.5 * (arr[:, :-1] + arr[:, 1:])
    pad = np.pad(d, ((0, 0), (1, 1)), mode="edge")
    is_min = (
        (d <= pad[:, :-2])
        & (d <= pad[:, 2:])
        & (d < 0.90 * 0.5 * (pad[:, :-2] + pad[:, 2:]))
        & (mid >= w_lo)
        & (mid <= w_hi)
    )
    vals = d[is_min]
    med = float(np.median(vals)) if vals.size >= 6 else 0.0
    return d, is_min, med


def compute_lsf_formant_gap_med(
    lsf: np.ndarray,
    *,
    sr: int = SR,
    f_lo: float = 800.0,
    f_hi: float = 5200.0,
) -> float:
    """Compute median prominent local-minimum LSF pair spacing in `[f_lo, f_hi]`."""
    arr = np.asarray(lsf, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    _, _, med = _lsf_local_min_stats(arr, sr=sr, f_lo=f_lo, f_hi=f_hi)
    return med


def compute_lsf_formant_gap_med_2band(
    lsf: np.ndarray,
    *,
    sr: int = SR,
) -> tuple[float, float]:
    """Compute median prominent LSF pair spacings separately for F2 `(720-2300 Hz)` and F3-F4 `(2300-5200 Hz)`."""
    arr = np.asarray(lsf, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    _, _, g_f2 = _lsf_local_min_stats(arr, sr=sr, f_lo=720.0, f_hi=2300.0)
    _, _, g_f34 = _lsf_local_min_stats(arr, sr=sr, f_lo=2300.0, f_hi=5200.0)
    return g_f2, g_f34


def sharpen_lsf_formant_gaps_2band(
    lsf: np.ndarray,
    lsf_ref: np.ndarray,
    *,
    sr: int = SR,
    strength: float = 1.05,
    min_sep: float = 0.013,
    ref_gap_meds: tuple[float, float] | None = None,
) -> np.ndarray:
    """Restore target-calibrated F2 and F3-F4 pole-pair bandwidths independently without touching F1 (<720 Hz)."""
    if len(lsf) == 0 or (ref_gap_meds is None and len(lsf_ref) == 0) or float(strength) <= 1e-4:
        return np.asarray(lsf, dtype=np.float64)
    g_refs = (
        ref_gap_meds
        if ref_gap_meds is not None
        else compute_lsf_formant_gap_med_2band(lsf_ref, sr=sr)
    )
    out = np.asarray(lsf, dtype=np.float64).copy()
    for (f_lo, f_hi), g_tgt in zip(((720.0, 2300.0), (2300.0, 5200.0)), g_refs):
        d_cur, is_min_cur, g_cur = _lsf_local_min_stats(out, sr=sr, f_lo=f_lo, f_hi=f_hi)
        if g_cur <= 1e-4 or g_tgt <= 1e-4 or g_cur <= g_tgt * 1.02:
            continue
        ratio = float(np.clip(g_tgt / g_cur, 0.40, 1.0))
        eff_r = max(0.25, 1.0 - float(strength) * (1.0 - ratio))
        sh = 0.5 * (1.0 - eff_r) * d_cur * is_min_cur
        out[:, :-1] += sh
        out[:, 1:] -= sh
    return enforce_lsf_spacing(out, min_sep=min_sep)


def sharpen_lsf_formant_gaps(
    lsf: np.ndarray,
    lsf_ref: np.ndarray,
    *,
    sr: int = SR,
    f_lo: float = 800.0,
    f_hi: float = 5200.0,
    strength: float = 0.90,
    min_sep: float = 0.014,
    ref_gap_med: float | None = None,
) -> np.ndarray:
    """Restore target-calibrated F2-F4 pole-pair bandwidths without shifting formant midpoints."""
    if len(lsf) == 0 or (ref_gap_med is None and len(lsf_ref) == 0) or float(strength) <= 1e-4:
        return np.asarray(lsf, dtype=np.float64)
    out = np.asarray(lsf, dtype=np.float64).copy()
    d_cur, is_min_cur, g_cur = _lsf_local_min_stats(out, sr=sr, f_lo=f_lo, f_hi=f_hi)
    g_tgt = (
        float(ref_gap_med)
        if ref_gap_med is not None
        else compute_lsf_formant_gap_med(lsf_ref, sr=sr, f_lo=f_lo, f_hi=f_hi)
    )
    if g_cur <= 1e-4 or g_tgt <= 1e-4 or g_cur <= g_tgt * 1.03:
        return out
    ratio = float(np.clip(g_tgt / g_cur, 0.45, 1.0))
    eff_r = max(0.25, 1.0 - float(strength) * (1.0 - ratio))
    sh = 0.5 * (1.0 - eff_r) * d_cur * is_min_cur
    out[:, :-1] += sh
    out[:, 1:] -= sh
    return enforce_lsf_spacing(out, min_sep=min_sep)
