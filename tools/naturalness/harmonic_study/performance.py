"""Pitch, time and excitation allocation changes on generated speech controls."""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import validate
from ..register_study import cadence, retime, legato
from . import mixture as m


@dataclass(frozen=True)
class Reading:
    src: object
    spans: np.ndarray
    pos: np.ndarray


def interp(x, p):
    if not np.isfinite(p).all() or np.min(p) < 0.0 or np.max(p) > len(x) - 1:
        raise ValueError("Time extrapolation")
    j = p.astype(int)
    u = p - j
    if x.ndim == 2:
        u = u[:, None]
    return x[j] + u * (x[np.minimum(j + 1, len(x) - 1)] - x[j])


def repitch(src, bend):
    c = src.control
    if bend.shape != c.voiced.shape or not np.isfinite(bend).all() or np.max(abs(bend)) > 12.0:
        raise ValueError("Unbounded pitch shift")
    out = c.copy()
    v = out.voiced
    out.f0_hz[v] = np.clip(c.f0_hz[v] * np.exp2(bend[v] / 12.0), 58.0, 248.0)
    want = m.power(src)
    changed = legato.power(replace(src, control=validate(out)), want)
    if not np.allclose(m.power(changed), want, rtol=1.0e-8, atol=1.0e-16):
        raise ValueError("Expected power changed with pitch")
    return changed


def time(src, t, ratio=None):
    c = src.control
    if ratio is None or np.all(ratio == 1.0):
        return Reading(src, t, np.arange(len(c.voiced), dtype=float))
    d = retime.apply(c, ratio)
    pos = cadence.grid(ratio, c.voiced)
    if np.min(np.diff(pos)) < 0:
        raise ValueError("Time reversal")
    new = replace(
        src,
        control=d,
        magnitude_h=interp(src.magnitude_h, pos),
        magnitude_n=interp(src.magnitude_n, pos),
    )
    # Preserve interpolated expected power after the nonlinear LF and harmonic stages.
    want = interp(m.power(src), pos)
    result = legato.power(new, want)
    if not np.allclose(want, m.power(result), atol=1.0e-15, rtol=1.0e-8):
        raise ValueError("Time-warp power changed")
    spans = np.searchsorted(pos, t - 0.5)
    return Reading(result, spans, pos)


def smooth_v(x, v, sigma=1.2):
    out = np.zeros_like(x)
    for lo, hi in cadence.runs(v):
        out[lo:hi] = gaussian_filter1d(x[lo:hi], sigma, mode="nearest", axis=0)
    return out


def interpolate_missing(x, good):
    idx = np.flatnonzero(good)
    if not len(idx):
        raise ValueError("No values for interpolation")
    return np.interp(np.arange(len(good)), idx, x[good])
