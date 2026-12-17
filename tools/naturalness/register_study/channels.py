"""Interventions on the two generated sources. No access to reference audio."""

from __future__ import annotations

from dataclasses import replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import SR, DB
from ..c0_dynamics.excitation import HZ


def fade(x):
    a = np.clip(x, 0.0, 1.0)
    return a * a * (3.0 - 2.0 * a)


def filter_db(hz, cut, order):
    """Positive loss in dB of a digital Butterworth high-pass, forward and backward."""
    if not 0 <= cut < SR / 2 or order not in (2, 4):
        raise ValueError("Unsupported high-pass")
    x = np.asarray(hz, dtype=float)
    if np.any((x < 1) | (x >= SR / 2)):
        raise ValueError("Invalid frequency")
    r = np.tan(np.pi * cut / SR) / np.tan(np.pi * x / SR)
    return np.log1p(r ** (2 * order)) / DB


def loss(src, pitch):
    a = filter_db(pitch, src.highpass, 4) if src.cfg.f0_adaptive_hpf else 0.0
    b = filter_db(pitch, src.cfg.room_air_hpf_hz, 2) if src.cfg.room_air_dbfs is not None else 0.0
    return a + b


def harmonics(f):
    """Three overlapping F0-tracked bases. They peak at the first three partials."""
    ratio = HZ[None, :] / f[:, None]
    a = fade(2.0 - ratio)
    b = fade(3.0 - ratio)
    c = fade(4.0 - ratio)
    return a, b - a, c - b


def tilt(src, *, hdb=0.0, ndb=0.0, balance=0.0):
    """balance is the change of N/H in dB at constant model H²+N² per frame and bin."""
    h = src.magnitude_h
    n = src.magnitude_n
    voiced = src.control.voiced & (src.control.f0_hz > 55)

    def field(x):
        a = np.asarray(x, float)
        if not np.isfinite(a).all() or np.max(abs(a)) > 18.0:
            raise ValueError("Invalid gain")
        return np.broadcast_to(a, h.shape)[voiced]

    a = h[voiced]
    b = n[voiced]
    r = np.exp(DB * field(balance))
    prev = a * a + b * b
    nxt = a * a + (b * r) ** 2
    t = np.sqrt(np.divide(prev, nxt, out=np.ones_like(nxt), where=nxt > 0))
    x, y = h.copy(), n.copy()
    x[voiced] = a * t * np.exp(DB * field(hdb))
    y[voiced] = b * r * t * np.exp(DB * field(ndb))
    return replace(src, magnitude_h=x, magnitude_n=y)


def compensate(src):
    f = np.maximum(src.control.f0_hz.astype(float), 60.0)
    w = harmonics(f)[0]
    g = np.minimum(loss(src, f), 4.5)
    return tilt(src, hdb=w * g[:, None])


def cycle(src, extra=0.016):
    if not 0.0 <= extra <= 0.04:
        raise ValueError("Unsupported irregularity")
    c = src.control.copy()
    x = c.jitter_frac.astype(float).copy()
    x[c.voiced] = np.minimum(0.045, np.hypot(x[c.voiced], extra))
    c.jitter_frac = x
    return replace(src, control=c)


def noise(src):
    w = np.interp(
        HZ, [0, 300, 450, 800, 1450, 2000, 2750, 3500, 12000], [0, 0, 4, 6, 4.5, 2.5, 2, 0, 0]
    )
    return tilt(src, balance=w)


def within(x, voiced, width):
    """Gaussian smoothing that never crosses an unvoiced interval."""
    out = np.array(x, dtype=float, copy=True)
    edges = np.flatnonzero(np.diff(np.r_[False, voiced, False])).reshape(-1, 2)
    for a, b in edges:
        if b - a > 1:
            out[a:b] = gaussian_filter1d(out[a:b], width, axis=0, mode="nearest")
    return out
