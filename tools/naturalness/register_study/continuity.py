"""W13. Controlled re-readings of 01 and 16. Text controls and the synthesis seed only."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import validate, DB
from ..c0_dynamics.excitation import HZ
from . import channels, pressure, legato, prosody

QUESTION = ("old", "pitch", "shade", "combined")
READER = ("axis", "upper", "below", "both", "moving_power", "moving")


def rise(c, pivot):
    v = c.voiced.astype(float)
    st = prosody.st(c.f0_hz) - prosody.st(pivot)
    x = gaussian_filter1d(v * st, 12.0) / gaussian_filter1d(v, 12.0).clip(1.0e-6)
    return channels.fade((x + 1.5) / 5.0)


def shade(src, amount):
    coeff = amount * gaussian_filter1d(src.control.voiced.astype(float), 1.0)
    hz = [0, 90, 210, 330, 440, 850, 1300, 2100, 3000, 4400, 6500, 11000]
    db = [3.5, 4, 3.6, 2.7, 1.8, 0.2, -0.3, -1.6, -2.5, -1.5, -1.0, 0.0]
    g = np.exp(DB * np.interp(HZ, hz, db) * coeff[:, None])
    return replace(src, magnitude_h=src.magnitude_h * g, magnitude_n=src.magnitude_n * g)


def contour(src, change, sp):
    c = src.control.copy()
    v = c.voiced
    a = prosody.constraints(v, sp)
    d = prosody.project(change, a)
    # Bound all corrections with a single multiplier. This preserves A d = 0.
    x = prosody.st(c.f0_hz)
    avail = np.where(d > 0, prosody.st(208.0) - x, x - prosody.st(60.0))
    keep = v & (abs(d) > 1e-6)
    if keep.any():
        d *= np.clip(np.min(avail[keep] / abs(d[keep])), 0, 1)
    c.f0_hz[v] = c.f0_hz[v] * np.exp2(d[v] / 12.0)
    if len(a) and abs(a @ (prosody.st(c.f0_hz) - x)).max() > 1e-5:
        raise ValueError("Changed rime contrast")
    return replace(src, control=validate(c))


def power(src, want):
    u = legato.power(src, want)
    if not np.allclose(pressure.predict(u)["comb"], want, rtol=1e-8, atol=1e-14):
        raise ValueError("Power mismatch")
    return u


def question(src, sp, cut):
    # Use only the left part for the constrained projection, then leave the suffix intact.
    c = src.control
    v = c.voiced
    g = rise(c, 98.0) * (1.0 - channels.fade((np.arange(len(v)) - cut + 55) / 47.0))
    a = prosody.constraints(v[:cut], sp[sp[:, 2] <= cut])
    delta = np.zeros(len(v))
    delta[:cut] = prosody.project(-2.8 * g[:cut], a)
    g[cut:] = 0.0
    d = c.copy()
    d.f0_hz[v] *= np.exp2(delta[v] / 12.0)
    if abs(a @ (prosody.st(d.f0_hz) - prosody.st(c.f0_hz))[:cut]).max() > 1e-5:
        raise ValueError("Changed tone")
    tuned = replace(src, control=validate(d))
    want = pressure.predict(src)["comb"]
    arms = {
        "old": src,
        "pitch": power(tuned, want),
        "shade": power(shade(src, g), want),
        "combined": power(shade(tuned, g), want),
    }
    for k, u in arms.items():
        if not np.array_equal(c.f0_hz[cut:], u.control.f0_hz[cut:]):
            raise ValueError("Suffix changed")
        for name in ("magnitude_h", "magnitude_n"):
            if not np.array_equal(getattr(src, name)[cut:], getattr(u, name)[cut:]):
                raise ValueError("Suffix gain changed")
        if k in ("old", "shade") and not np.array_equal(c.f0_hz, u.control.f0_hz):
            raise ValueError("Moving pitch")
    return arms


def reader(axis, moving):
    if axis.seed != moving.seed or axis.highpass != moving.highpass or axis.cfg != moving.cfg:
        raise ValueError("Other synthesis factors differ")
    a, b = axis.control, moving.control
    for k in ("f0_hz", "voiced", "rd", "jitter_frac", "shimmer_frac", "glottal_tilt_db_per_oct"):
        if not np.array_equal(getattr(a, k), getattr(b, k)):
            raise ValueError("Changed " + k)
    w = 1.0 - channels.fade((HZ - 300.0) / 165.0)
    goal = pressure.predict(axis)["comb"]

    def combine(mask):
        def swap(name):
            x = getattr(axis, name)
            y = getattr(moving, name)
            return x + mask * (y - x)

        return power(
            replace(axis, magnitude_h=swap("magnitude_h"), magnitude_n=swap("magnitude_n")), goal
        )

    return dict(
        axis=axis,
        upper=combine(1.0 - w),
        below=combine(w),
        both=combine(1.0),
        moving_power=power(moving, goal),
        moving=moving,
    )
