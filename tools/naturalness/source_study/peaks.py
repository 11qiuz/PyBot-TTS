"""Reconstruct harmonic peak levels from the existing piecewise-linear log envelope.

Only applies to the pre-polish C0 representation or known synthetic hat functions.
No recordings, time-domain samples, or phases enter this module.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ..c0_dynamics.control import SR, DB
from ..c0_dynamics.excitation import HZ

STEP = HZ[1]


@dataclass(frozen=True)
class Corners:
    hz: np.ndarray
    exact: np.ndarray
    fraction: np.ndarray
    left: np.ndarray
    right: np.ndarray
    log_read: np.ndarray
    linear_read: np.ndarray


def linear_sample(x, position):
    if (
        position.ndim != 2
        or x.ndim != 2
        or len(x) != len(position)
        or position.min() < 0.0
        or position.max() >= x.shape[1] - 1
    ):
        raise ValueError("Point outside grid")
    i = np.arange(len(x))[:, None]
    j = position.astype(int)
    a = position - j
    return (1.0 - a) * x[i, j] + a * x[i, j + 1]


def recover(log_env, f, n=12, *, require_exact=True):
    if (
        f.ndim != 1
        or log_env.shape != (len(f), len(HZ))
        or not len(f)
        or n < 1
        or not np.isfinite(log_env).all()
        or not np.isfinite(f).all()
    ):
        raise ValueError("Invalid harmonic data")
    if f.min() <= 2 * STEP or f.max() * (n + 1) >= 0.49 * SR:
        raise ValueError("Insufficient samples on either side of a harmonic")
    hz = f[:, None] * np.arange(1, n + 1)
    u = hz / STEP
    k = u.astype(int)
    a = u - k
    i = np.arange(len(f))[:, None]
    # Continue the two adjacent straight segments to their analytic intersection.
    left = log_env[i, k] + a * (log_env[i, k] - log_env[i, k - 1])
    right = log_env[i, k + 1] + (1.0 - a) * (log_env[i, k + 1] - log_env[i, k + 2])
    if require_exact and np.max(abs(left - right)) > 1.0e-7:
        raise ValueError("Input is not an unsmoothed harmonic interpolation")
    x = 0.5 * (left + right)
    log_read = linear_sample(log_env, u)
    linear_read = np.log(linear_sample(np.exp(log_env), u))
    return Corners(hz, x / DB, a, left / DB, right / DB, log_read / DB, linear_read / DB)


def formula(corner, zero):
    # For identical spacing, the interpolation bias at harmonic k is its
    # second difference times a(1-a) times grid step / harmonic spacing.
    a = corner.fraction[:, :-1]
    f = corner.hz[:, :1]
    if zero.shape != (len(f),):
        raise ValueError("Invalid DC input")
    return a * (1.0 - a) * STEP / f * np.diff(np.column_stack((zero, corner.exact)), n=2, axis=1)
