"""Relax the pitch period within a narrow interval before encoding a band covariance.

Only the maximum real scalar is kept. The maximizing period is not an
output, and no waveform phase is computed from the observation.
"""

from __future__ import annotations
from dataclasses import replace

import numpy as np
from scipy.fft import rfft

from .control import HOP
from .moments import _windows, Forms, Pair, NFFT, FREQ, WEIGHTS

DELTAS = (0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6)


def best(powers, f0):
    """A single active quadratic constraint per band, reselected after each render."""
    if len(powers) == 1:
        total = powers[0]
    elif len(powers) == 3:
        total = powers[0] + 2 * powers[1] + powers[2]
    else:
        raise ValueError("Expected one power or a two-source Gram matrix")
    index = np.flatnonzero(f0 > 55.0)
    parts = [Pair(u @ WEIGHTS, np.zeros((len(f0), WEIGHTS.shape[1]))) for u in powers]
    phase_grid = (2 * np.pi / f0[index])[:, None] * FREQ
    area = total[index]
    retained = [u[index] for u in powers]
    chosen = [np.zeros((len(index), WEIGHTS.shape[1])) for _ in powers]
    top = np.full_like(chosen[0], -np.inf)
    for q in DELTAS:
        kernel = np.cos((1.0 + q * 0.01) * phase_grid)
        value = (area * kernel) @ WEIGHTS
        if len(powers) == 1:
            top = np.maximum(top, value)
            continue
        keep = value > top
        for v, u in zip(chosen, retained, strict=True):
            v[keep] = ((u * kernel) @ WEIGHTS)[keep]
        top = np.maximum(top, value)
    if len(powers) == 1:
        chosen[0] = top
    out = []
    for p, w in zip(parts, chosen, strict=True):
        result = p.scalar.copy()
        result[index] = w
        out.append(replace(p, scalar=result))
    return out


def describe(wav, f0, *, origin=0):
    z = _windows(wav, origin + HOP * np.arange(len(f0)))
    power = abs(rfft(z, n=NFFT)) ** 2
    return best([power], f0)[0].normalized()


def from_emission(y, f0, origin):
    t = origin + HOP * np.arange(len(f0))
    h = rfft(_windows(y.periodic, t), n=NFFT)
    n = rfft(_windows(y.air, t), n=NFFT)
    return Forms(*best([abs(h) ** 2, (h * n.conjugate()).real, abs(n) ** 2], f0))
