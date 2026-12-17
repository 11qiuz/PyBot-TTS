"""Monotone speech timing using the same interpolation coordinate for bins and totals."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from ..register_study import retime, cadence, legato
from . import performance as pf, mixture as m, recite, reading_style as rs


def rms(magnitude, pos):
    """Interpolate nonnegative bin powers. Use a convex sum even next to exact zeros."""
    q = np.asarray(magnitude)
    p = np.asarray(pos)
    if (
        q.ndim != 2
        or p.ndim != 1
        or not len(p)
        or not np.isfinite(p).all()
        or not np.isfinite(q).all()
        or q.min() < 0
        or p.min() < 0
        or p.max() > len(q) - 1
    ):
        raise ValueError("Invalid field or time")
    i = p.astype(int)
    u = (p - i)[:, None]
    return np.sqrt((1.0 - u) * q[i] ** 2 + u * q[np.minimum(i + 1, len(q) - 1)] ** 2)


def warp(item, scale):
    src = item.src
    if np.all(scale == 1.0):
        if scale.shape != src.control.voiced.shape:
            raise ValueError("Bad grid length")
        return item
    c = src.control
    ctrl = retime.apply(c, scale)
    pos = cadence.grid(scale, c.voiced)
    if len(pos) != round(np.sum(scale)) or (np.diff(pos) < 0).any():
        raise ValueError("Clock drift")
    new = replace(
        src,
        control=ctrl,
        magnitude_h=rms(src.magnitude_h, pos),
        magnitude_n=rms(src.magnitude_n, pos),
    )
    want = rms(np.sqrt(m.power(src))[:, None], pos).ravel() ** 2
    result = legato.power(new, want)
    if not np.allclose(m.power(result), want, atol=1e-16, rtol=1e-8):
        raise ValueError("Power mismatch")
    spans = np.searchsorted(pos, item.spans - 0.5)
    return pf.Reading(result, spans, pf.interp(item.pos, pos))


def read(a, which="diction"):
    if which not in ("constant", "rotate", "broad", "slow"):
        return rs.read(a, which)
    item = recite.release(rs.base(a, which), a.words, "soft")
    rate, style = (0.24, "broad") if which == "slow" else (rs.RATE, which)
    return warp(item, rs.clock(item, a.words, style, rate))
