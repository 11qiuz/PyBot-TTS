"""W44. A real-valued, sparse correction field on a fixed text timeline.

This module has no access to corpus labels or reference recordings. The diagnostic
encoder lives separately so that text models need not import it at inference.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import solveh_banded
from ..c0_dynamics.control import DB, SR
from ..c0_dynamics.excitation import HZ
from ..register_study import channels, pressure
from . import mixture as m

N = 30
FREQUENCIES = np.geomspace(490.0, 9200.0, N) - 410.0
POS = np.interp(HZ, FREQUENCIES, np.arange(N))
BASIS = np.maximum(1.0 - abs(POS[:, None] - np.arange(N)), 0.0)
# Do not let out-of-band energy drive the first or last spectral control.
METER = BASIS * ((HZ >= 45.0) & (HZ <= 9450.0))[:, None]
BAND = METER / METER.sum(0)
SHADE = 1.0 - channels.fade((HZ - 8500.0) / 2700.0)


def representation(src):
    """Total sampled power plus relative spectral radius including the source tilt."""
    from pybot_singer.performance import source

    c = src.control
    v = c.voiced
    f = c.f0_hz[v]
    u = src.magnitude_h.copy()
    if v.any():
        tilt = source._shape(c.rd[v], source._MAX_HARM, wide=True)[0]
        pos = (HZ[None, :] / f[:, None] - 1.0).clip(0.0, tilt.shape[1] - 1.000001)
        j = pos.astype(int)
        i = np.arange(len(f))[:, None]
        u[v] *= np.exp(tilt[i, j] + (pos - j) * (tilt[i, j + 1] - tilt[i, j]))
    g = np.exp(-DB * channels.loss(src, np.clip(HZ, 1.0, SR / 2 - 0.1)))
    band = ((u * u + src.magnitude_n**2) * (g * g)) @ BAND
    shape = pressure.db(band)
    shape -= shape.max(1, keepdims=True)
    shape = shape.clip(-54.0, 0.0)
    shape -= shape.mean(1, keepdims=True)
    loud = pressure.db(m.power(src))
    loud -= np.percentile(loud, 90.0)
    return np.c_[loud.clip(-68.0, 12.0), shape]


@dataclass(frozen=True)
class Knots:
    t: np.ndarray
    syllable: np.ndarray
    sector: np.ndarray
    phase: np.ndarray
    weight: np.ndarray
    left: np.ndarray

    @property
    def count(self):
        return len(self.t)


def grid(spans, n, method="thirds"):
    values = []
    for i, (a, middle, b) in enumerate(spans):
        if not 0 <= a <= middle <= b <= n:
            raise ValueError("Boundary outside text")
        if method == "single":
            parts = ((a, b, 1, 1),)
        else:
            counts = {"cells": (1, 1), "thirds": (2, 3), "sixths": (3, 6)}[method]
            parts = ((a, middle, 0, counts[0]), (middle, b, 1, counts[1]))
        for lo, hi, k, amount in parts:
            if hi == lo:
                continue
            count = min(amount, max(1, (hi - lo) // 3))
            for j in range(count):
                fraction = (j + 0.5) / count
                values.append((lo + fraction * (hi - lo) - 0.5, i, k, fraction))
    if len(values) < 2:
        raise ValueError("Sparse prompt")
    t, syllable, sector, phase = np.asarray(values).T
    if np.any(np.diff(t) <= 0):
        raise ValueError("Overlapping cells")
    pos = np.interp(np.arange(n), t, np.arange(len(t)))
    left = np.minimum(pos.astype(int), len(t) - 2)
    return Knots(t, syllable.astype(int), sector.astype(int), phase, pos - left, left)


def expand(grid, data):
    if data.ndim != 2 or data.shape[0] != grid.count or not np.isfinite(data).all():
        raise ValueError("Invalid coordinates")
    j = grid.left
    return data[j] + grid.weight[:, None] * (data[j + 1] - data[j])


def fit(grid, field, weight, ridge=0.65):
    """Project onto adjacent linear hats. Solve the tridiagonal normal equations."""
    v = grid.weight
    j = grid.left
    n = grid.count
    if len(field) != len(v) or weight.shape != v.shape or min(weight) < 0 or ridge <= 0:
        raise ValueError("Invalid knot weights")

    def add(y, step=0):
        return np.bincount(j + step, weights=y, minlength=n)

    diag = ridge + add((1.0 - v) ** 2 * weight) + add(v**2 * weight, 1)
    off = add(v * (1.0 - v) * weight)
    rhs = np.zeros((n, field.shape[1]))
    np.add.at(rhs, j, (weight * (1.0 - v))[:, None] * field)
    np.add.at(rhs, j + 1, (weight * v)[:, None] * field)
    return solveh_banded(np.stack([diag, off]), rhs, lower=True)


def reverse(g, x):
    y = x.copy()
    k = 2 * g.syllable + g.sector
    edges = np.r_[0, np.flatnonzero(np.diff(k)) + 1, len(k)]
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        y[a:b] = x[a:b][::-1]
    return y


def support(src, t):
    db = pressure.db(m.power(src))
    db -= np.percentile(db, 90.0)
    mask = np.zeros(len(db))
    for a, _, b in t:
        mask[a:b] = 1.0
    mask = gaussian_filter1d(mask, 1.2, mode="constant")
    return channels.fade((db + 44.0) / 16.0) * mask


def apply(src, profile, protect, *, volume=1.0, color=1.0):
    if (
        profile.shape != (len(src.control.voiced), N + 1)
        or not np.isfinite(profile).all()
        or protect.shape != (len(profile),)
        or not np.all((protect >= 0.0) & (protect <= 1.0))
    ):
        raise ValueError("Invalid profile")
    if not (0.0 <= volume <= 2.0 and 0.0 <= color <= 2.0):
        raise ValueError("Invalid scale")
    if not np.any(profile):
        return src
    old = m.power(src)
    db = protect * 18.0 * np.tanh(volume * profile[:, 0] / 18.0)
    a = src
    if color and np.any(profile[:, 1:]):
        y = profile[:, 1:] - profile[:, 1:].mean(1, keepdims=True)
        z = (22.0 * np.tanh(color * y / 22.0)) @ BASIS.T
        gain = np.exp(DB * protect[:, None] * z * SHADE)
        a = replace(src, magnitude_h=src.magnitude_h * gain, magnitude_n=src.magnitude_n * gain)
        now = m.power(a)
        compensation = np.sqrt(np.divide(old, now, out=np.ones_like(old), where=now > 0))
        if not np.isfinite(compensation).all() or compensation.max() > np.exp(22.0001 * DB):
            raise ValueError("Unexpected spectral compensation")
        a = replace(
            a,
            magnitude_h=a.magnitude_h * compensation[:, None],
            magnitude_n=a.magnitude_n * compensation[:, None],
        )
    scale = np.exp(DB * db[:, None])
    out = replace(a, magnitude_h=a.magnitude_h * scale, magnitude_n=a.magnitude_n * scale)
    if not np.allclose(m.power(out), old * scale[:, 0] ** 2, rtol=2.0e-8, atol=1.0e-16):
        raise ValueError("Did not realize the requested pressure")
    return out
