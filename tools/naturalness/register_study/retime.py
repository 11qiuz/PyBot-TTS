"""Monotone, voiced-run-preserving warps for text controls."""

from __future__ import annotations
import numpy as np
from ..c0_dynamics.control import HOP, validate
from ..c0_dynamics.public import FIELDS
from . import cadence


def apply(c, scale):
    ratio = np.asarray(scale, float)
    if (
        ratio.shape != c.voiced.shape
        or not np.isfinite(ratio).all()
        or ratio.min() < 0.30
        or ratio.max() > 3.0
    ):
        raise ValueError("Unsafe time scale")
    p = cadence.grid(ratio, c.voiced)
    a = p.astype(int)
    b = np.minimum(a + 1, len(c.voiced) - 1)
    r = p - a
    if np.any((r > 0) & (c.voiced[a] != c.voiced[b])):
        raise ValueError("Voicing crossed")
    z = c.copy()
    for k in FIELDS:
        x = getattr(c, k)
        w = r if x.ndim == 1 else r[:, None]
        setattr(z, k, x[a].copy() if k == "voiced" else x[a] + w * (x[b] - x[a]))
    z.n_samples = c.n_samples + HOP * (len(p) - len(c.voiced))
    if not np.array_equal(
        z.voiced[np.r_[True, np.diff(z.voiced)]], c.voiced[np.r_[True, np.diff(c.voiced)]]
    ):
        raise ValueError("Run dropped")
    return validate(z)
