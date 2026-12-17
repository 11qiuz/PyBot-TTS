"""Cycle coherence of generated sound and analysis targets, independent of the 8-band score.

Measure normalized autocorrelation in real time around one, two and three
periods. Compare a guided lag to a free local search around it. No waveform
samples, complex spectra or per-frame phase are emitted by this instrument.
"""

from __future__ import annotations
from functools import lru_cache

import numpy as np
from scipy.fft import rfft, irfft, next_fast_len
from scipy.ndimage import distance_transform_edt
from scipy.signal import butter, sosfiltfilt
from .control import SR, HOP, DB, level

LIMITS = ((110, 400), (400, 1400), (1400, 3200), (3500, 7500))
LABELS = ("low", "mid", "upper", "high")
Q = np.array([1, 2, 3])


def interior(c, *, floor=26):
    db = level(c.log_env) / DB
    active = (db > np.percentile(db, 90) - floor) & c.voiced & (c.f0_hz > 55.0)
    period = SR / np.maximum(c.f0_hz, 55.0)
    border = distance_transform_edt(np.r_[False, c.voiced, False])[1:-1]
    return active & (border * HOP >= 3.2 * period + HOP)


@lru_cache(maxsize=8)
def filters(edges=LIMITS):
    return tuple(butter(4, band, btype="bandpass", fs=SR, output="sos") for band in edges)


def correlations(frames, lengths, max_lag):
    """Unbiased-overlap normalization on zero-padded real windows, batched."""
    n = frames.shape[-1]
    if np.any(lengths <= max_lag) or np.any(lengths > n):
        raise ValueError("Lag not inside all windows")
    w = next_fast_len(n + max_lag, real=True)
    ac = irfft(abs(rfft(frames, n=w)) ** 2, n=w)[:, : max_lag + 1]
    p = np.cumsum(np.column_stack((np.zeros(len(lengths)), frames**2)), axis=1)
    lag = np.arange(max_lag + 1)
    i = np.arange(len(lengths))
    first = p[i[:, None], lengths[:, None] - lag]
    second = p[i, lengths][:, None] - p[:, : max_lag + 1]
    den = np.sqrt(np.maximum(first * second, 0.0))
    return np.clip(ac / den.clip(1.0e-20), -1.0, 1.0)


def _one_batch(signals, center, period):
    half = np.rint(period * 3).astype(int)
    n = 2 * half.max()
    g = np.arange(n)
    keep = g[None, :] < (2 * half)[:, None]
    loc = center[:, None] - half[:, None] + g[None, :]
    if (loc[keep] < 0).any() or (loc[keep] >= signals.shape[1]).any():
        raise ValueError("Frame outside waveform")
    seq = signals[:, loc.clip(0, signals.shape[1] - 1)] * keep
    lengths = np.tile(2 * half, len(signals))
    pc = np.tile(period, len(signals))
    target = pc[:, None] * Q
    radius = target * 0.075
    hi = int(np.ceil((target + radius).max())) + 2
    ac = correlations(seq.reshape(-1, n), lengths, hi)
    row = np.arange(len(pc))[:, None]

    def quad(j, d):
        prev, peak, nxt = ac[row, j - 1], ac[row, j], ac[row, j + 1]
        slope = 0.5 * (nxt - prev)
        curve = 0.5 * (prev + nxt) - peak
        if d is None:
            d = np.where(curve < 0, -0.5 * slope / np.minimum(curve, -1.0e-16), 0).clip(-0.5, 0.5)
        return (peak + d * (slope + d * curve)).clip(-1, 1), j + d

    nearest = np.rint(target).astype(int)
    guided, _ = quad(nearest, target - nearest)
    offsets = np.arange(-int(np.ceil(radius.max())) - 1, int(np.ceil(radius.max())) + 2)
    j = nearest[:, :, None] + offsets
    valid = abs(j - target[:, :, None]) <= radius[:, :, None]
    score = np.where(valid, ac[row[:, :, None], j.clip(0, hi)], -2.0)
    peak = nearest + offsets[np.argmax(score, axis=-1)]
    free, lag = quad(peak, None)
    result = np.stack((guided, free, lag / target - 1.0), axis=-1)
    # pitch centres x filter bands x cycle lag x (guided, local best, fractional lag error)
    return result.reshape(len(signals), len(center), len(Q), 3).transpose(1, 0, 2, 3)


def measure(wave, center, pitch, *, edges=LIMITS):
    if len(pitch) == 0 or np.shape(center) != np.shape(pitch) or not np.isfinite(pitch).all():
        raise ValueError("Missing pitch or centres")
    if np.min(pitch) <= 55 or np.max(pitch) > 900:
        raise ValueError("Unusable pitch")
    signals = np.stack([sosfiltfilt(sos, wave) for sos in filters(edges)])
    # Sorting restricts the ratio of largest to smallest period in FFT batches.
    # Widths below 20 percent make every compared lag shorter than every window.
    order = np.argsort(pitch)
    result = np.empty((len(pitch), len(edges), len(Q), 3))
    i = 0
    while i < len(order):
        j = min(i + 64, int(np.searchsorted(pitch[order], 1.20 * pitch[order[i]], side="right")))
        ix = order[i:j]
        result[ix] = _one_batch(signals, center[ix].astype(int), SR / pitch[ix])
        i = j
    if not np.isfinite(result).all():
        raise ValueError("Invalid coherence")
    return result
