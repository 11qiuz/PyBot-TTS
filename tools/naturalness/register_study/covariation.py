"""Estimate slow variations at common voiced positions or from the wave alone."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d, distance_transform_edt
from ..c0_dynamics.control import HOP
from ..c0_prediction import pitch_readout
from . import coherent, meter, readout


WINDOWS = (0, 120, 280, 550)
COLS = ("f", "level", "low", "body", "air", "fund")
CLOCKS = ("ac", "cm", "fixed")
PAIR = (
    "f_level",
    "f_low",
    "f_body",
    "f_air",
    "f_fund",
    "level_low",
    "level_body",
    "level_air",
    "level_fund",
)
FLOORS = np.array([0.06, 0.12, 0.15, 0.20, 0.23, 0.15])


@dataclass(frozen=True)
class Series:
    values: np.ndarray
    valid: np.ndarray


def broad(y, t, wide=False):
    p = meter.spectrum(y, t) if wide else readout.power(y, t)

    def band(lo, hi):
        return meter.db(readout.band(p, lo, hi))

    base = band(55.0, 8000.0)
    mid = band(365.0, 1550.0)
    return np.column_stack(
        (
            base - np.percentile(base, 90),
            band(55.0, 345.0) - mid,
            band(1620.0, 3740.0) - mid,
            band(3900.0, 7400.0) - mid,
            band(55.0, 185.0) - mid,
        )
    )


def sites(anchor):
    v = anchor.voiced & (coherent.pressure_at(anchor) > -12.0)
    v = v & (anchor.f0_hz > 64.0) & (anchor.f0_hz < 166.0)
    return distance_transform_edt(np.r_[False, v, False])[1:-1] >= 2.0


def feature(y, anchor, c, real=False):
    pos = np.arange(0, len(c.voiced), 2)
    origin = 0 if real else HOP // 2
    t = pos * HOP + origin
    ok = t < len(y)
    t = t[ok]
    pos = pos[ok]
    vals = broad(y, t)
    wide = broad(y, t, True)
    est = pitch_readout.read(y, pos, origin)
    out = {}
    for k in CLOCKS:
        if k == "fixed":
            use = sites(anchor)[pos]
            pitch = c.f0_hz[pos]
            if not np.all(c.voiced[pos[use]]):
                raise ValueError("Mismatched reference clock")
        else:
            pitch = est[k].pitch
            a = wide if k == "cm" else vals
            use = (pitch > 64.0) & (pitch < 166.0) & (a[:, 0] > -12.0)
        x = np.column_stack((12.0 * np.log2(pitch.clip(55.0) / 102.0), wide if k == "cm" else vals))
        if use.sum() < 8 or not np.isfinite(x).all():
            raise ValueError("Too few valid frames")
        out[k] = Series(x, use)
    return out


def blur(x, weight, sigma):
    if sigma == 0:
        return x
    den = gaussian_filter1d(weight.astype(float), sigma, mode="constant")
    z = gaussian_filter1d(weight[:, None] * x, sigma, axis=0, mode="constant")
    return z / den.clip(1.0e-10)[:, None]


def moment(x, weight):
    y = x - weight @ x / weight.sum()
    return (y.T * weight) @ y / weight.sum()


def matrix(q, ms):
    m = q.valid
    y = blur(q.values, m, ms / 10.0)
    return moment(y, m.astype(float))


def coordinates(a):
    dev = np.sqrt(np.diag(a).clip(0.0))
    radius = np.hypot(dev, FLOORS)
    corr = a / np.outer(radius, radius)
    out = {"sd_" + k: float(z) for k, z in zip(COLS, dev)}
    for m in PAIR:
        i, j = (COLS.index(k) for k in m.split("_"))
        out[m] = float(corr[i, j])
        out["cov_" + m] = float(a[i, j])
    return out


def describe(features):
    out = {}
    for k, q in features.items():
        out[k + "_frames"] = int(np.sum(q.valid))
        for w in WINDOWS:
            desc = coordinates(matrix(q, w))
            out.update({k + "_" + str(w) + "_" + m: v for m, v in desc.items()})
    return out
