"""Recover relative time offsets from the circulation of a multichannel polygon.

Let D be the centered first difference on a closed path. A[r,s] = x_r^T D x_s.
If x_k changes by lag[k] g D x_k, with g zero at both endpoints, then
dA[r,s] = (lag[r]-lag[s]) * (D x_r)^T diag(g) D x_s. This gives a graph problem
with signed sensitivities. A global lag is unobservable in this linearization.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.linalg import block_diag
from ..c0_dynamics.corpus import read
from . import corpus, channels, loops as lp

K = 8
L, R = np.triu_indices(K, 1)
EDGE = np.eye(K)[L] - np.eye(K)[R]
N = len(L)
IDENTITY = np.eye(K)
ZERO = np.zeros((K, 0))
CENTER = IDENTITY - np.ones((K, K)) / K
TWO = CENTER @ np.array([0, 0, 0, 0, 0, 1, 1, 1.0])[:, None]
FAMILIES = (("s", "sh", "x"), ("z", "zh", "j"), ("c", "ch", "q"))
BANK = corpus.DOCS / "interband-clocks.json"
MODES = ("two", "one", "clock", "family", "taper", "shrink", "magnitude", "mixed", "total")


def group(onset):
    return next((i for i, names in enumerate(FAMILIES) if onset in names), -1)


def window(n):
    if n <= 1:
        raise ValueError("A handoff needs two endpoints")
    j = np.arange(n)
    return channels.fade(np.minimum(j, j[::-1]) / 4.5)


def gradient(x):
    return 0.5 * (np.roll(x, -1, axis=0) - np.roll(x, 1, axis=0))


def directions(x):
    """Columns of the per-band tangent map in log10 power."""
    if x.ndim != 2 or x.shape[1] != K:
        raise ValueError("Unexpected path")
    g = window(len(x))[:, None]
    time = g * gradient(x)
    amplitude = g * np.linspace(0.48, -0.48, len(x))[:, None] * np.ones((1, K))
    shrink = 0.18 * g * (x.mean(0) - x)
    return time, amplitude, shrink


def area(x):
    return lp.area(x)[L, R]


def jacobian(x):
    d = gradient(x)
    time, amp, width = directions(x)
    m = time.T @ d
    if not np.allclose(m, m.T, atol=1.0e-11):
        raise ValueError("Unbalanced clock sensitivity")
    parts = [m[L, R, None] * EDGE]
    for q in (amp, width):
        z = q.T @ d
        parts.append(z[L, R, None] * IDENTITY[L] - z[R, L, None] * IDENTITY[R])
    return np.column_stack(parts)


def tangent(x, weights):
    a = np.stack(directions(x), 1)
    return np.sum(a * weights[None, :, :], axis=1)


def modes(key):
    time = (
        CENTER
        if key in ("one", "clock", "family", "mixed", "total")
        else TWO if key == "two" else ZERO
    )
    level = IDENTITY if key in ("taper", "magnitude", "mixed", "total") else ZERO
    scale = IDENTITY if key in ("shrink", "magnitude", "total") else ZERO
    if key not in MODES:
        raise ValueError("Unknown clock mode")
    return block_diag(time, level, scale)


@dataclass(frozen=True)
class Material:
    line: np.ndarray
    label: np.ndarray
    jac: np.ndarray
    source: np.ndarray
    target: np.ndarray

    def subset(self, mask):
        return Material(*(getattr(self, k)[mask] for k in Material.__annotations__))


def estimate(data, mode, keep=None, prior=None, weight=0.024):
    W = modes(mode)
    y = data.target - data.source
    mask = np.arange(N) if keep is None else keep
    mean = y.mean(0)[mask]
    scale = 0.3 + y.std(0)[mask]
    design = (data.jac.mean(0)[mask] @ W) / scale[:, None]
    obs = mean / scale
    H = design.T @ design + weight * (W.T @ W) + 1.0e-9 * np.eye(W.shape[1])
    h = design.T @ obs
    if prior is not None:
        h += weight * W.T @ prior.ravel()
    z = (W @ np.linalg.solve(H, h)).reshape(3, K)
    if not np.isfinite(z).all():
        raise ValueError("Fit failed")
    z[0] /= max(1.0, np.max(abs(z[0])) / 1.6)
    z[1:] = z[1:].clip(-1.4, 1.4)
    return z


def calibrate(data, mode, keep=None):
    shared = estimate(data, mode, keep)
    if mode in ("two", "one"):
        return np.stack([shared] * len(FAMILIES))
    rows = []
    for j in range(len(FAMILIES)):
        part = data.subset(data.label == j)
        if len(part.line) < 18:
            raise ValueError("Not enough transitions")
        weight = 0.019 if mode == "family" else 0.085 * 120.0 / len(part.line)
        rows.append(estimate(part, mode, keep, None if mode == "family" else shared, weight))
    return np.stack(rows)


def effect(data, coef):
    return np.einsum("ijk,ik->ij", data.jac, coef[data.label].reshape(len(data.line), -1))


@lru_cache(maxsize=1)
def profile():
    d = read(BANK)
    if d["order"] != [list(a) for a in FAMILIES] or set(d["weights"]) != set(MODES):
        raise ValueError("Unexpected clock groups")
    p = {k: np.asarray(v, float) for k, v in d["weights"].items()}
    for a in p.values():
        if (
            a.shape != (3, 3, K)
            or np.max(abs(a)) > 1.600001
            or not np.isfinite(a).all()
            or np.max(abs(a[:, 0].sum(1))) > 1.0e-8
        ):
            raise ValueError("Invalid clock profile")
    return p
