"""Pure-DSP cross-lingual seam jump metrics (numpy/scipy only)."""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.fft import dct, rfft, rfftfreq


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def _mel_filterbank(sr: int, n_fft: int, n_mels: int = 40, fmin: float = 60.0, fmax: float | None = None) -> np.ndarray:
    if fmax is None:
        fmax = min(8000.0, 0.5 * float(sr))
    freqs = rfftfreq(n_fft, 1.0 / float(sr))
    mel_pts = np.linspace(float(_hz_to_mel(fmin)), float(_hz_to_mel(fmax)), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float64)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        if center > left:
            up = (freqs - left) / (center - left)
            fb[m] = np.maximum(fb[m], np.where((freqs >= left) & (freqs <= center), up, 0.0))
        if right > center:
            down = (right - freqs) / (right - center)
            fb[m] = np.maximum(fb[m], np.where((freqs >= center) & (freqs <= right), down, 0.0))
    return fb


def _estimate_window_f0_hz(
    win: np.ndarray,
    sr: int,
    fmin: float = 60.0,
    fmax: float = 500.0,
    voicing_thresh: float = 0.40,
) -> float:
    """Normalized autocorrelation F0 estimate over a short analysis window; NaN if unvoiced."""
    if len(win) < int(0.020 * sr):
        return float("nan")
    x = np.asarray(win, dtype=np.float64) - float(np.mean(win))
    rms = float(np.sqrt(np.mean(x * x)))
    if rms < 1e-5:
        return float("nan")

    min_lag = max(2, int(math.floor(sr / fmax)))
    max_lag = min(len(x) // 2, int(math.ceil(sr / fmin)))
    if max_lag <= min_lag + 1:
        return float("nan")

    best_lag = -1
    best_r = -1.0
    corrs = np.empty(max_lag - min_lag + 1, dtype=np.float64)
    for idx, lag in enumerate(range(min_lag, max_lag + 1)):
        a = x[:-lag]
        b = x[lag:]
        denom = math.sqrt(float(np.dot(a, a) * np.dot(b, b)))
        r = float(np.dot(a, b) / denom) if denom > 1e-12 else 0.0
        corrs[idx] = r
        if r > best_r:
            best_r = r
            best_lag = lag

    if best_r < voicing_thresh or best_lag <= 0:
        return float("nan")

    # Prefer earliest strong octave sub-peak (>= 0.90 of global max) to avoid octave-halving.
    for idx, lag in enumerate(range(min_lag, max_lag + 1)):
        if corrs[idx] >= 0.92 * best_r and corrs[idx] >= voicing_thresh:
            if (idx == 0 or corrs[idx] >= corrs[idx - 1]) and (idx == len(corrs) - 1 or corrs[idx] >= corrs[idx + 1]):
                best_lag = lag
                break

    # Parabolic interpolation around best_lag.
    i = best_lag - min_lag
    if 0 < i < len(corrs) - 1:
        y0, y1, y2 = corrs[i - 1], corrs[i], corrs[i + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            shift = 0.5 * (y0 - y2) / denom
            frac_lag = best_lag + float(np.clip(shift, -0.5, 0.5))
            return float(sr / frac_lag)
    return float(sr / best_lag)


def _window_mfcc(win: np.ndarray, sr: int, fb: np.ndarray, n_fft: int, n_ceps: int = 13) -> np.ndarray:
    x = np.asarray(win, dtype=np.float64)
    w = np.hanning(len(x))
    spec = np.abs(rfft(x * w, n=n_fft)) ** 2
    raw_mel = fb @ spec
    floor = max(1e-12, 1e-6 * float(np.max(raw_mel)))
    mel_e = np.maximum(raw_mel, floor)
    log_mel = np.log(mel_e)
    c = dct(log_mel, type=2, norm="ortho")
    return c[1 : 1 + n_ceps]


def _p90(values: list[float]) -> float | None:
    finite = [float(v) for v in values if math.isfinite(v)]
    if not finite:
        return None
    return float(np.percentile(np.asarray(finite, dtype=np.float64), 90.0))


def seam_metrics(
    wav: np.ndarray,
    sr: int,
    switch_times_s: Sequence[float],
    *,
    window_ms: float = 60.0,
) -> dict[str, Any]:
    """Measure level (dB), F0 (semitones), and log-mel MCD jumps across 60 ms seam windows."""
    x = np.asarray(wav, dtype=np.float64).ravel()
    win_n = max(16, int(round(window_ms * 1e-3 * float(sr))))
    n_fft = 1
    while n_fft < max(1024, win_n):
        n_fft *= 2
    fb = _mel_filterbank(sr, n_fft)

    level_jumps: list[float] = []
    f0_jumps: list[float] = []
    mcd_jumps: list[float] = []
    used_times: list[float] = []

    mcd_scale = 10.0 / math.log(10.0)
    for t_s in switch_times_s:
        idx = int(round(float(t_s) * float(sr)))
        if idx - win_n < 0 or idx + win_n > len(x):
            continue
        pre = x[idx - win_n : idx]
        post = x[idx : idx + win_n]
        used_times.append(float(t_s))

        rms_pre = math.sqrt(float(np.mean(pre * pre)))
        rms_post = math.sqrt(float(np.mean(post * post)))
        lvl_jump = abs(20.0 * math.log10((rms_post + 1e-8) / (rms_pre + 1e-8)))
        level_jumps.append(float(lvl_jump))

        f0_pre = _estimate_window_f0_hz(pre, sr)
        f0_post = _estimate_window_f0_hz(post, sr)
        if math.isfinite(f0_pre) and math.isfinite(f0_post) and f0_pre > 0.0 and f0_post > 0.0:
            f0_jumps.append(abs(12.0 * math.log2(f0_post / f0_pre)))
        else:
            f0_jumps.append(float("nan"))

        c_pre = _window_mfcc(pre, sr, fb, n_fft)
        c_post = _window_mfcc(post, sr, fb, n_fft)
        diff = c_post - c_pre
        mcd = mcd_scale * math.sqrt(2.0 * float(np.dot(diff, diff)))
        mcd_jumps.append(float(mcd))

    return {
        "n_switches": len(used_times),
        "switch_times_s": used_times,
        "level_jumps_db": level_jumps,
        "f0_jumps_st": f0_jumps,
        "mcd_jumps_db": mcd_jumps,
        "seam_level_db_p90": _p90(level_jumps),
        "seam_f0_st_p90": _p90(f0_jumps),
        "seam_mcd_p90": _p90(mcd_jumps),
    }
