"""Blind clock estimation from homogeneous gain coordinates, with an explicit no-op.

The estimator sees only the current envelope and voicing mask. No clean
trajectory, trial identifier, inverse map or future word boundaries enter.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .coordinates import levels, decompose, weights, move
from .intervention import runs


def motion(level):
    """Bounded 5, 15 and 30 ms changes on a fixed common grid."""
    x = np.pad(level, 3, mode="edge")
    n = len(level)
    out = []
    for a, b, scale in ((0, 1, 1.65), (-1, 2, 3.6), (-3, 3, 5.3)):
        y = x[3 + b : 3 + b + n] - x[3 + a : 3 + a + n]
        out.append(np.tanh(y / scale))
    return np.column_stack(out)


def evidence(x, speaker, *, mode="pooled", voiced=False, shape=None):
    if shape is None:
        shape = x
    _, f = decompose(shape, weights(speaker, voiced=voiced)[mode])
    return motion(x[:, 0]), motion(f)


def cost(a, b, lag):
    i = np.arange(len(a))[:, None] + lag
    z = a[i.clip(0, len(a) - 1)]
    return np.mean((z - b[:, None, :]) ** 2, axis=-1)


def global_estimate(a, b, *, trim=20, radius=9):
    if len(a) <= 2 * trim or trim < radius + 4:
        raise ValueError("Insufficient interior")
    lag = np.arange(-radius, radius + 1)
    t = np.arange(trim, len(a) - trim)
    z = a[t[:, None] + lag, :]
    y = b[t, None, :]
    # A normalized inner product of band-change evidence, not of amplitudes.
    num = np.sum(z * y, axis=(0, 2))
    den = np.sqrt(np.sum(z * z, axis=(0, 2)) * np.sum(y * y)).clip(1.0e-10)
    score = num / den
    pick = np.argmax(score - 0.000001 * abs(lag))
    return int(lag[pick]), float(score[pick] - score[radius]), score


@dataclass(frozen=True)
class Rule:
    bend: float = 0.10
    bias: float = 0.014
    barrier: float = 0.12
    sigma: float = 1.35
    slope: float = 0.67


def path(z, lag, rule):
    """Integer state path with transition cost, followed by bounded interpolation."""
    transition = lag[None, :] - lag[:, None]
    penalty = rule.bend * transition**2
    penalty[abs(transition) > 1] = np.inf
    zero = len(lag) // 2
    value = np.full(len(lag), np.inf)
    value[zero] = 0.0
    parent = np.zeros_like(z, dtype=int)
    reg = rule.bias * abs(lag)
    for i in range(1, len(z)):
        candidates = value[:, None] + penalty
        parent[i] = candidates.argmin(0)
        value = candidates.min(0) + z[i] + reg
    route = np.zeros(len(z), int)
    route[-1] = zero
    for i in range(len(z) - 1, 0, -1):
        route[i - 1] = parent[i, route[i]]
    gain = z[1:, zero].sum() - value[zero]
    if gain < rule.barrier:
        return np.zeros(len(z))
    # A band-limited deviation with nonfolding clocks and fixed endpoints.
    off = gaussian_filter1d(lag[route].astype(float), rule.sigma, mode="constant")
    off[[0, -1]] = 0.0
    for i in range(1, len(off)):
        off[i] = off[i - 1] + np.clip(off[i] - off[i - 1], -rule.slope, rule.slope)
    off[-1] = 0.0
    for i in range(len(off) - 2, -1, -1):
        off[i] = off[i + 1] + np.clip(off[i] - off[i + 1], -rule.slope, rule.slope)
    return off


def local_estimate(a, b, voiced, rule=Rule(), radius=5):
    lag = np.arange(-radius, radius + 1)
    z = cost(a, b, lag)
    d = np.zeros(len(a))
    for start, stop in runs(voiced):
        start += 3
        stop -= 3
        if stop - start < 10:
            continue
        d[start:stop] = path(z[start:stop], lag, rule)
    return d


def recover(c, speaker, *, local, rule=Rule(), mode="pooled"):
    x = levels(c.log_env)
    a, b = evidence(x, speaker, voiced=local, mode=mode)
    if local:
        lag = local_estimate(a, b, c.voiced, rule)
    else:
        lag = np.full(len(x), global_estimate(a, b)[0])
    return move(c, x[:, 0], np.arange(len(x)) + lag), lag
