"""Independent six-window endpoint using two separated frequency ranges."""

from __future__ import annotations

import numpy as np
from scipy.fft import rfft, irfft
from ..c0_dynamics.control import SR
from .cycle_space import Projection
from .cycle_labels import locations


def windows(n):
    """These real windows have exactly disjoint support on the FFT grid."""
    f = np.fft.rfftfreq(n, 1.0 / SR)

    def taper(a, b):
        z = (np.minimum(f - a, b - f) / 280.0).clip(0.0, 1.0)
        return (1.0 - np.cos(np.pi * z)) / 2.0

    return taper(2750.0, 4770.0), taper(5330.0, 8120.0), taper(8710.0, 9710.0)


def cross_terms(first, second):
    """Real cross-moments with no stored phase, no relative shift and no lag search."""
    a, b = first
    x, y = second

    def center(u):
        return u - u.mean(1, keepdims=True)

    cov = (center(a) * center(x) + center(b) * center(y)).mean(1)
    delta = 0.5 * (np.diff(a) * np.diff(x) + np.diff(b) * np.diff(y)).mean(1)
    return cov, delta


class Reader:
    def __init__(self, c, origin, samples):
        self.measure = Projection(c, locations(c), origin, samples, warp=True, count=6)
        self.bands = windows(samples)
        if any(np.any(a * b) for i, a in enumerate(self.bands) for b in self.bands[i + 1 :]):
            raise ValueError("Frequency leakage between evaluation bands")

    def read(self, y):
        s = rfft(y)
        a, b, rim = [irfft(s * g, n=len(y)) ** 2 for g in self.bands]
        probe = self.measure
        q = probe.analyze(a + b)[0]
        cells = [probe.analyze(u)[1][:2] for u in (a, b)]
        cross, change = cross_terms(*cells)
        extra, angles = probe.analyze(rim)
        rim_cross, _ = cross_terms(cells[1], angles[:2])
        return dict(
            coherent=q.concentration,
            local=q.local,
            variation=q.variation,
            parallel=q.parallel,
            transverse=q.transverse,
            outside=extra.variation,
            outside_cross=rim_cross,
            cross=cross,
            change=change,
        )


def illustration():
    """Held first moment with either shared, absent, or opposite fluctuations."""
    k = np.arange(512) * 2 * np.pi / 512
    a = np.full((1, 6), 0.35)
    b = 0.25 * (-1.0) ** np.arange(6)[None, :]

    def projections(u, v):
        p = 1.0 + 2 * u[..., None] * np.cos(k) + 2 * v[..., None] * np.sin(k)
        if np.any(p < 0.0):
            raise ValueError("Unphysical power")
        p /= p.sum(2, keepdims=True)
        return p @ np.cos(k), p @ np.sin(k)

    return {
        key: float(cross_terms(projections(a, b), projections(a, r * b))[0][0])
        for key, r in (("same", 1.0), ("absent", 0.0), ("opposite", -1.0))
    }
