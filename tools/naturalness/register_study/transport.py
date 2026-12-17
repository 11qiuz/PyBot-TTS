"""Fit an affine velocity on paired log-spectra and integrate by the midpoint rule.

The linear field is learned on pairs, not by matching two covariance matrices.
A centered basis makes the mapping insensitive to a uniform level offset.
The model stores one small matrix per state and no training trajectories.
"""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, distance_transform_edt

from ..c0_dynamics.control import DB, split, compose, validate, level
from ..c0_dynamics.excitation import HZ
from . import channels

D = 30
CONTEXT = 7
COORD = np.log1p(HZ / 570.0) / np.log1p(HZ[-1] / 570.0)
WIDTH = np.gradient(COORD)
WIDTH[[0, -1]] *= 0.5
BASIS = np.sqrt(2.0) * np.cos(np.pi * COORD[:, None] * np.arange(D + 1))
BASIS[:, 0] = 1.0
DUAL = np.linalg.solve(BASIS.T @ (WIDTH[:, None] * BASIS), BASIS.T * WIDTH)[1:]
BASIS = BASIS[:, 1:]
MODES = ("mean", "source", "midpoint", "context", "reverse", "opposite")


def encode(log_env):
    return (log_env / DB) @ DUAL.T


def decode(x):
    return (x @ BASIS.T) * DB


def active(c):
    db = level(c.log_env) / DB
    return db - np.percentile(db, 90.0)


def context(c):
    """Input conditions remain fixed during transport. No target-time data in these columns."""
    v = c.voiced
    pitch = np.where(v, 12 * np.log2(np.maximum(60.0, c.f0_hz) / 103.0), 0.0)
    e = active(c)
    f = channels.within(pitch, v, 2.0)
    index = np.arange(len(v))
    left = np.maximum.accumulate(np.where(np.r_[True, v[1:] != v[:-1]], index, 0))
    right = np.minimum.accumulate(np.where(np.r_[v[1:] != v[:-1], True], index, len(v) - 1)[::-1])[
        ::-1
    ]
    transient = gaussian_filter1d(e.clip(-35.0, 4.0), 2.0, mode="nearest")
    de = np.gradient(transient) if len(v) > 1 else np.zeros_like(e)
    slope = f[np.minimum(index + 3, right)] - f[np.maximum(index - 3, left)]
    edge = np.where(v, distance_transform_edt(v), distance_transform_edt(~v))
    return np.column_stack(
        [
            f / 3.0,
            (e + 7.0) / 7.0,
            slope / 1.8,
            de / 1.6,
            np.exp(-(index - left) / 4.0),
            np.exp(-(right - index) / 4.0),
            np.minimum(edge / 8.0, 1.0),
        ]
    ).clip(-2.0, 2.0)


@dataclass(frozen=True)
class Field:
    origin: np.ndarray
    condition: np.ndarray
    center: np.ndarray
    matrix: np.ndarray
    extra: np.ndarray
    fraction: float

    def __post_init__(self):
        for k, shape in (
            ("origin", (D,)),
            ("condition", (CONTEXT,)),
            ("center", (D,)),
            ("matrix", (D, D)),
            ("extra", (CONTEXT, D)),
        ):
            a = getattr(self, k)
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError("Invalid coefficient dimensions")
        if self.fraction not in (0.0, 0.5) or np.linalg.norm(self.matrix, ord=2) > 0.921:
            raise ValueError("Unstable transport")

    def step(self, x, f, direction=1):
        if direction not in (-1, 1):
            raise ValueError("Expected forward or backward step")
        h = self.center + (x - self.origin) @ self.matrix + (f - self.condition) @ self.extra
        # Solve delta = s v(x + theta delta,u) exactly for an affine v.
        a = np.eye(D) - (self.fraction * direction) * self.matrix
        return np.linalg.solve(a.T, (direction * h).T).T


def fit(x, y, f, w, fraction=0.5, conditional=False):
    """Ridge fit with a bounded operator norm. Same penalty under pair reversal."""
    if (
        x.shape != y.shape
        or x.shape != (len(w), D)
        or f.shape != (len(w), CONTEXT)
        or min(w) < 0
        or np.sum(w) <= 0
    ):
        raise ValueError("Inconsistent paired observations")
    w = w / np.sum(w)
    z = (1.0 - fraction) * x + fraction * y
    u = w @ z
    h = w @ f
    m = w @ (y - x)
    design = np.column_stack([z - u, (f - h) * float(conditional)])
    gram = (design.T * w) @ design
    reg = np.r_[np.full(D, 0.32), np.full(CONTEXT, 0.28)]
    coef = np.linalg.solve(gram + np.diag(reg), (design.T * w) @ (y - x - m))
    a, d, b = np.linalg.svd(coef[:D], full_matrices=False)
    matrix = (a * np.minimum(d, 0.92)) @ b
    return Field(u, h, m, matrix, coef[D:], fraction)


def gain(c, bank, mode, amount=1.0):
    if mode not in MODES or not 0 <= amount <= 1.5:
        raise ValueError("Unknown color transport")
    group = mode if mode in ("source", "midpoint") else "context"
    x = encode(c.log_env)
    f = context(c)
    e = active(c)
    z = np.zeros_like(x)
    for flag in (True, False):
        use = c.voiced == flag
        if not use.any():
            continue
        m = bank[group, flag]
        z[use] = m.center if mode == "mean" else m.step(x[use], f[use])
        z = channels.within(z, use, 1.7)
        if mode in ("reverse", "opposite"):
            for a, b in np.flatnonzero(np.diff(np.r_[False, use, False])).reshape(-1, 2):
                if mode == "reverse":
                    z[a:b] = z[a:b][::-1].copy()
                else:
                    z[a:b] = 2 * m.center - z[a:b]
    # Suppress outliers and fades. The linear core, not this final limiter, is reversible.
    delta = decode(z) / DB
    delta = delta - np.mean(delta[:, 8:185], axis=1, keepdims=True)
    taper = channels.fade((e + 44.0) / 13.0)[:, None]
    return amount * (7.5 * DB) * np.tanh(delta / 7.5) * taper


def correct(c, bank, mode="context", amount=1.0):
    z = c.copy()
    lev, s = split(c.log_env)
    z.log_env = compose(lev, s + gain(c, bank, mode, amount))
    if np.max(abs(level(z.log_env) - lev)) > 1e-10:
        raise ValueError("Control gain changed")
    return validate(z)
