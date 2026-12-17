"""Spectral dynamics in coordinates of the curve traced out across frequency.

Let L(t,f) be log magnitude at fixed relative times. Remove each column's
time mean. Walking from low to high frequency then traces a vector curve.
Arc-length sampling removes any increasing re-parameterization of f. Remove
its centroid to cancel a varying global level.

Invariance is exact in the continuous model. It is not exact for smoothing,
non-linear filtering before measurement or discrete harmonic spectra.
"""

from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import SR, HOP
from . import meter

COUNT = 17
FREQ = np.fft.rfftfreq(1024, 1 / SR)
REGION = (FREQ >= 85) & (FREQ <= 6300)


def motion(x):
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2 or not np.all(np.isfinite(x)):
        raise ValueError("Invalid time-frequency grid")
    return x - x.mean(axis=0)


def sample(q, n=COUNT):
    if type(n) is not int or n < 2:
        raise ValueError("Invalid arc length")
    d = motion(q)
    lengths = np.linalg.norm(np.diff(d, axis=1), axis=0)
    pos = np.r_[0.0, np.cumsum(lengths)]
    if pos[-1] < 1.0e-8:
        return np.zeros((len(d), n))
    sel = np.r_[True, np.diff(pos) > 0]
    pts = pos[-1] * (np.arange(n) + 0.5) / n
    result = np.stack([np.interp(pts, pos[sel], row[sel]) for row in d])
    return result - result.mean(axis=1, keepdims=True)


def regular(q):
    d = motion(q)
    loc = np.linspace(0, d.shape[1] - 1, COUNT)
    out = np.stack([np.interp(loc, np.arange(len(row)), row) for row in d])
    return out - out.mean(axis=1, keepdims=True)


def measure(y, span):
    a, b = np.asarray(span, dtype=np.int64)[1:] * HOP
    if a < 0 or b <= a or b > len(y) + HOP or y.ndim != 1:
        raise ValueError("Rime interval")
    x = y[a:b].astype(np.float64)
    table = meter.windows(x / max(float(abs(x).max()), 1e-12), SR)
    e = abs(np.fft.rfft(table, n=1024, axis=1)) ** 2
    p = gaussian_filter1d(e, 125 / (SR / 1024), axis=1, mode="nearest")
    return 10 * np.log10(p[:, REGION].clip(1e-10))


def shifted(table, amount=0.80):
    # Use the complete frequency interval, never crop a band.
    # A synthetic coordinate change with fixed endpoints for the null.
    p = np.linspace(0, 1, table.shape[1])
    f = amount * p + (1 - amount) * p**3
    return np.stack([np.interp(p, f, x) for x in table])
