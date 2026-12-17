"""W42c. Relative harmonic shape at an unchanged power per set of harmonics.

All inputs to this operator are generated. A time-control reverses only the real
log-magnitude corrections within contiguous voiced runs, before normalization.
"""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from scipy.ndimage import gaussian_filter1d, distance_transform_edt
from ..c0_dynamics.control import DB, SR, level
from ..c0_dynamics.excitation import HZ
from ..register_study import ridges as rd, channels
from . import mixture as m


N = 32
# Zero-based half-open ranges. The fundamental and all orders above 32 stay intact.
BANDS = ((1, 5), (5, 10), (10, 18), (18, 25), (25, N))


def lattice(c):
    v = np.flatnonzero(c.voiced)
    f = c.f0_hz[v]
    if not len(v) or f.min() <= 2 * HZ[1] or f.max() * (N + 1) >= SR / 2:
        raise ValueError("Pitch outside supported range")
    return rd.Sites(v, f, f[:, None] * np.arange(1, rd.HI + 1), v[2:] - v[:-2] == 2)


def protection(c):
    """Smooth guard on boundaries, consonants and weak tails. Ranges from 0 to 1."""
    v = c.voiced
    held = distance_transform_edt(np.r_[False, v, False])[1:-1]
    db = level(c.log_env) / DB
    db -= np.percentile(db, 92.0)
    return channels.fade((held - 0.9) / 4.5) * channels.fade((db + 29.0) / 15.0)


def soft_air(a, key="0100", amount=1.0):
    if not 0.0 <= amount <= 1.7:
        raise ValueError("Unsupported mixture")
    goal = m.select(a, key)
    theta = m.ratio(a.plan)
    dose = protection(a.plan.control)[:, None] * amount
    # Only move the low and middle bands. Leave high-band consonants and weak tails alone.
    dose = dose * (1.0 - channels.fade((HZ - 2300.0) / 1200.0))
    target = np.clip(theta + dose * (m.ratio(goal) - theta), 0.0, np.pi / 2)
    return m.redistribute(a.plan, target, a.want)


def remove_means(d):
    y = np.zeros_like(d)
    for lo, hi in BANDS:
        z = d[:, lo:hi]
        y[:, lo:hi] = z - z.mean(1, keepdims=True)
    return y


def boost(plan):
    """Broadly remove tilt, then apply a bounded gain to the remaining local detail."""
    c = plan.control
    d = lattice(c)
    h, _ = rd.command(plan, d)
    db = rd.center(h, 68.0)
    residual = np.zeros_like(db)
    residual[:, 1:-1] = -rd.curvature(db)
    # A wider stencil makes this less sensitive to a single near-null harmonic.
    residual[:, 2:-2] = 0.55 * residual[:, 2:-2] + 0.45 * (
        db[:, 2:-2] - 0.5 * (db[:, :-4] + db[:, 4:])
    )
    z = 4.5 * np.tanh(0.78 * residual[:, :N] / 4.5)
    z *= 1.0 - channels.fade((d.hz[:, :N] - 2150.0) / 980.0)
    z *= channels.fade((db[:, :N] + 57.0) / 17.0)
    z[:, 0] = 0.0
    y = np.zeros((len(c.voiced), N))
    y[d.row] = z
    y = gaussian_filter1d(y, 0.77, axis=0, mode="nearest")
    return remove_means(y) * protection(c)[:, None]


def wrong_time(c, db):
    """An isometry on voiced runs. Preserve the multiset of complete correction vectors."""
    y = np.zeros_like(db)
    for i, j in np.flatnonzero(np.diff(np.r_[False, c.voiced, False])).reshape(-1, 2):
        y[i:j] = db[i:j][::-1]
    if not np.allclose(np.sum(db * db, axis=0), np.sum(y * y, axis=0), atol=1.0e-9, rtol=1.0e-9):
        raise ValueError("Unequal perturbation")
    return y


def plateaus(f, db):
    """Make the two FFT bins enclosing each line receive exactly the same gain."""
    if db.shape != (len(f), N) or np.any(db[:, 0] != 0):
        raise ValueError("First harmonic must be fixed")
    k = np.arange(len(HZ))[None, :]
    step = f[:, None] / HZ[1]
    order = np.clip((k / step).astype(int), 0, N + 1)
    line = np.arange(len(f))[:, None]
    knots = np.pad(db, ((0, 0), (1, 2)))
    left = np.floor(order * step) + 1.0
    right = np.floor((order + 1) * step)
    if np.min(right - left) < 1:
        raise ValueError("Crowded harmonic grid")
    w = channels.fade((k - left) / (right - left))
    return (1.0 - w) * knots[line, order] + w * knots[line, order + 1]


def compensate(h, db):
    gain = np.zeros_like(db)
    for lo, hi in BANDS:
        z = h[:, lo:hi] ** 2
        y = db[:, lo:hi] * DB
        new = (z * np.exp(2.0 * y)).sum(1)
        g = np.divide(z.sum(1), new, out=np.ones_like(new), where=new > 0.0)
        gain[:, lo:hi] = y + 0.5 * np.log(g[:, None])
    return gain


def apply(src, db, check=True):
    c = src.control
    if db.shape != (len(c.voiced), N) or not np.isfinite(db).all() or np.max(np.abs(db)) > 14.0:
        raise ValueError("Invalid harmonic changes")
    if not db.any():
        return src
    d = lattice(c)
    h, _ = rd.command(src, d)
    gain = compensate(h, db[d.row])
    updated = src.magnitude_h.copy()
    updated[d.row] *= np.exp(plateaus(d.f, gain))
    out = replace(src, magnitude_h=updated)
    if check:
        hh, _ = rd.command(out, d)
        for lo, hi in BANDS:
            if not np.allclose(
                (hh[:, lo:hi] ** 2).sum(1), (h[:, lo:hi] ** 2).sum(1), rtol=1.0e-9, atol=1.0e-18
            ):
                raise ValueError("Harmonic group power changed")
        if not np.array_equal(hh[:, 0], h[:, 0]) or not np.array_equal(hh[:, N:], h[:, N:]):
            raise ValueError("Unrelated harmonic changed")
        if not np.allclose(m.power(out), m.power(src), rtol=1.0e-9, atol=1.0e-18):
            raise ValueError("Total power changed")
        if not np.allclose(remove_means(gain / DB), remove_means(db[d.row]), atol=1.0e-10):
            raise ValueError("Incorrect normalized dB correction")
    return out
