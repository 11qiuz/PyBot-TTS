"""Orthonormal subspaces of expected source colour. No measured phase, waves or residuals."""

from __future__ import annotations
from dataclasses import dataclass, replace
from itertools import product
import numpy as np
from scipy.fft import dct, idct
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import DB, SR
from ..c0_dynamics.excitation import HZ
from ..register_study import channels, pressure, legato
from . import mixture as m, performance as pf

COUNT = 64
F = np.geomspace(505.0, 8620.0, COUNT) - 430.0
POS = np.interp(HZ, F, np.arange(COUNT))
PROJECT = np.maximum(1.0 - abs(POS[:, None] - np.arange(COUNT)), 0.0)
SUPPORT = channels.fade((HZ - 25.0) / 60.0) * (1.0 - channels.fade((HZ - 7900.0) / 1350.0))
SENSE = PROJECT * ((HZ >= 50.0) & (HZ < 8450.0))[:, None]
SENSE /= SENSE.sum(0)
BLOCKS = ("static", "tilt", "core", "fine")
ARMS = tuple("".join(k) for k in product("01", repeat=4))
RANGES = ((1, 4), (4, 13), (13, COUNT))


def shape(src):
    """The log of a smoothed relative radius after continuous LF and output HP."""
    from pybot_singer.performance import source

    c = src.control
    v = c.voiced
    h = src.magnitude_h.copy()
    if v.any():
        tilt = source._shape(c.rd[v], source._MAX_HARM, wide=True)[0]
        x = (HZ[None, :] / c.f0_hz[v, None] - 1.0).clip(0.0, tilt.shape[1] - 1.000001)
        j = x.astype(int)
        i = np.arange(len(x))[:, None]
        h[v] *= np.exp(tilt[i, j] + (x - j) * (tilt[i, j + 1] - tilt[i, j]))
    hp = np.exp(-DB * channels.loss(src, np.clip(HZ, 1.0, SR / 2 - 0.1)))
    p = ((h * h + src.magnitude_n**2) * hp**2) @ SENSE
    db = pressure.db(p)
    db = np.maximum(db, db.max(1, keepdims=True) - 58.0)
    return db - db.mean(1, keepdims=True)


def separate(x, weight):
    if (
        x.shape != (len(weight), COUNT)
        or not np.isfinite(x).all()
        or not np.all((weight >= 0) & (weight <= 1))
        or weight.sum() < 1.0
    ):
        raise ValueError("Invalid fields")
    x = x - x.mean(1, keepdims=True)
    coef = dct(x, type=2, norm="ortho", axis=1)
    avg = np.average(coef, axis=0, weights=weight)
    blocks = [np.broadcast_to(avg, coef.shape)]
    for lo, hi in RANGES:
        part = np.zeros_like(coef)
        part[:, lo:hi] = coef[:, lo:hi] - avg[lo:hi]
        blocks.append(part)
    fields = np.stack([idct(k, type=2, norm="ortho", axis=1) for k in blocks])
    power = np.sum(weight[:, None] * x * x)
    summed = np.sum(weight[None, :, None] * fields * fields)
    if not np.allclose(fields.sum(0), x, atol=1e-8) or not np.isclose(power, summed, atol=1e-8):
        raise ValueError("Nonorthogonal split")
    return fields


def apply(src, field, mask, want=None):
    if (
        field.shape != (len(mask), COUNT)
        or mask.shape != src.control.voiced.shape
        or not np.isfinite(field).all()
        or not np.all((mask >= 0) & (mask <= 1))
    ):
        raise ValueError("Invalid colour controls")
    if not np.any(field):
        return src
    g = (field @ PROJECT.T) * SUPPORT
    g = mask[:, None] * np.clip(g, -15.5, 15.5)
    scale = np.exp(DB * g)
    new = replace(src, magnitude_h=src.magnitude_h * scale, magnitude_n=src.magnitude_n * scale)
    if want is None:
        want = m.power(src)
    new = legato.power(new, want)
    if not np.allclose(want, m.power(new), rtol=1e-8, atol=1e-15):
        raise ValueError("Radiated power changed")
    if np.any(mask[~src.control.voiced]) or not np.array_equal(
        new.magnitude_n[~src.control.voiced], src.magnitude_n[~src.control.voiced]
    ):
        raise ValueError("Unvoiced colour changed")
    return new


@dataclass(frozen=True)
class Controls:
    base: object
    want: np.ndarray
    mask: np.ndarray
    blocks: np.ndarray
    support: np.ndarray

    def version(self, key):
        if key == "flip":
            # As in 1111 except for a reversal of the middle variation block.
            from .structure import wrong_time

            mid = np.where(self.base.control.voiced[:, None], self.blocks[2], 0.0)
            field = self.blocks[[0, 1, 3]].sum(0) + wrong_time(self.base.control, mid)
        elif key in ARMS:
            use = np.array(list(key)) == "1"
            field = self.blocks[use].sum(0)
        else:
            raise ValueError("Unrecognized block")
        return apply(self.base, field, self.mask, self.want)


def design(base, target, pos):
    """A same-text diagnostic, with the source voice mask held exactly fixed."""
    if pos.shape != base.control.voiced.shape or np.min(np.diff(pos)) < 0:
        raise ValueError("Invalid time map")
    u = pos.clip(0.0, len(target.control.voiced) - 1.0)
    want = m.power(base)

    def energy(x):
        db = pressure.db(x)
        return channels.fade((db - np.percentile(db, 90.0) + 34.0) / 18.0)

    joint = energy(want) * pf.interp(energy(m.power(target)) * target.control.voiced, u)
    joint = gaussian_filter1d(joint, 1.15, mode="nearest") * base.control.voiced
    diff = pf.interp(shape(target), u) - shape(base)
    value = gaussian_filter1d(diff, 0.68, axis=0, mode="nearest")
    return Controls(base, want, joint, separate(value, joint**2), joint**2)
