"""Pitch-conditioned harmonic balance and power-conserving excitation rotation.

Only a numerical R5.2 command, scalar speaker statistics and the synthesis seed
are used at inference. Neither timing nor excitation is taken from enrollment.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np
from scipy.special import expit
from scipy.ndimage import distance_transform_edt

from ..c0_dynamics.control import DB, clean
from ..c0_dynamics.excitation import HZ
from . import channels, source

PARAMS = ("h1", "h2", "h3", "dips", "contrast", "upper", "mid", "high")
# Magnitudes are dB. Last two are excitation angles, in radians.
LIMIT = np.array([3.8, 3.6, 2.6, 4.8, 2.4, 3.0, 0.23, 0.22])
MODES = ("base", "physical", "harmonic", "rotation", "static", "reverse", "joint")


@dataclass(frozen=True)
class Profile:
    hz: float
    values: tuple

    def __post_init__(self):
        v = np.asarray(self.values, float)
        if (
            not 75 <= self.hz <= 162
            or v.shape != LIMIT.shape
            or not np.isfinite(v).all()
            or (abs(v) > LIMIT + 1e-9).any()
        ):
            raise ValueError("Unsupported register calibration")

    def to_dict(self):
        return {
            "hz": float(self.hz),
            "parameters": dict(zip(PARAMS, map(float, self.values), strict=True)),
        }

    @classmethod
    def from_dict(cls, z):
        if set(z) != {"hz", "parameters"} or set(z["parameters"]) != set(PARAMS):
            raise ValueError("Unexpected profile keys")
        return cls(z["hz"], tuple(z["parameters"][k] for k in PARAMS))


def context(f, hz):
    st = 12 * np.log2(np.maximum(f, 55) / hz)
    return expit((-1.4 - st) / 0.65)


def rotate(h, n, angle):
    # Slow the rotation as we approach the noise axis. Constant squared radius at every bin.
    mag = np.hypot(h, n)
    axis = np.arctan2(n, h)
    d = np.where(angle >= 0, angle * np.cos(axis), angle * np.sin(axis))
    a = h * np.cos(d) - n * np.sin(d)
    b = n * np.cos(d) + h * np.sin(d)
    if (
        np.min(a) < -1e-12
        or np.min(b) < -1e-12
        or not np.allclose(np.hypot(a, b), mag, rtol=1e-10, atol=1e-14)
    ):
        raise ValueError("Invalid source rotation")
    return a.clip(0), b.clip(0)


def field(src, prof, mode):
    """Gains, shared spectral shading and N/H rotation at voiced sites."""
    c = src.control
    v = c.voiced & (c.f0_hz > 55)
    f = c.f0_hz[v].astype(float)
    h1, h2, h3, dips, contrast, upper, mid, high = prof.values
    if mode == "rotation":
        h1 = h2 = h3 = dips = contrast = upper = 0.0
    if mode == "harmonic":
        mid = high = 0.0
    w1, w2, w3 = channels.harmonics(f)
    # Difference around the utterance mean. 'reverse' reverses time within a voiced run.
    a = context(c.f0_hz, prof.hz)
    a = channels.within(a, v, 1.5)
    centered = a[v] - a[v].mean()
    if mode == "static":
        centered *= 0.0
    if mode == "reverse":
        for first, stop in np.flatnonzero(np.diff(np.r_[False, v, False])).reshape(-1, 2):
            a[first:stop] = a[first:stop][::-1].copy()
        centered = a[v] - a[v].mean()
    soft = 0.55 + 0.45 * np.minimum(1.0, distance_transform_edt(v)[v] / 4.0)
    comp = np.minimum(channels.loss(src, f), 4.5) if mode != "rotation" else np.zeros(len(f))
    h1_db = np.clip(comp + h1 + (dips + contrast) * centered, -4.0, 8.0)
    h2_db = np.clip(h2 + (dips - contrast) * centered, -4.0, 6.0)
    harm = w1 * h1_db[:, None] + w2 * h2_db[:, None] + w3 * h3
    shading = (
        upper
        * soft[:, None]
        * channels.fade((HZ - 620.0) / 900.0)
        * (1.0 - channels.fade((HZ - 5000.0) / 3400.0))
    )
    top = channels.fade((HZ - 1200.0) / 660.0)
    blend = mid * (1.0 - top) + high * top
    angle = (
        soft[:, None]
        * blend
        * channels.fade((HZ - 300.0) / 210.0)
        * (1.0 - channels.fade((HZ - 2700.0) / 1060.0))
    )
    return harm, shading, angle


def apply(src, prof, mode="joint"):
    if mode not in MODES:
        raise ValueError("Unknown voice source arm")
    c = src.control
    v = c.voiced & (c.f0_hz > 55)
    if mode == "base" or not v.any():
        return src
    if mode == "physical":
        return channels.compensate(src)
    harm, shading, angle = field(src, prof, mode)
    h, n = src.magnitude_h.copy(), src.magnitude_n.copy()
    # Retain modeled broadband energy, using smooth gains to avoid level jumps at boundaries.
    u = h[v]
    w = n[v]
    a, b = rotate(u, w, angle)
    a *= np.exp(DB * (harm + shading))
    b *= np.exp(DB * shading)

    def energy(x, y):
        return np.sum(x * x + y * y, axis=1).clip(1e-18)

    g = np.zeros(len(v))
    g[v] = np.clip(0.5 * np.log(energy(u, w) / energy(a, b)), -3.5 * DB, 3.5 * DB)
    s = np.exp(channels.within(g, v, 1.2)[v, None])
    h[v] = a * s
    n[v] = b * s
    clean()
    return replace(src, magnitude_h=h, magnitude_n=n)


def infer(c, seed, prof, mode="joint"):
    return source.render(apply(source.prepare(c, seed), prof, mode)).normalized
