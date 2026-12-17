"""Frequency motion at fixed speaker identity coordinates.

This layer takes two real-valued controls computed for the same new text.
It never sees recorded waveforms or scores from the measurement models.
"""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from ..c0_dynamics.excitation import HZ
from ..c0_dynamics.control import DB
from ..register_study import legato, cadence
from ..harmonic_study import performance as pf, mixture

FREQUENCY = np.interp(HZ, [0, 115, 255, 3100, 4750, 12000], [0, 0, 1, 1, 0, 0])
KINDS = ("free", "reverse", "negative", "late", "early", "follow", "retrace", "invert")


def project(dt, voiced, scale=None):
    """Map synthesis frame centers back to the text clock, before reflow."""
    t = np.cumsum(dt)
    r = np.interp(np.arange(len(voiced)) + 0.5, t - 0.5 * dt, np.arange(len(t)))
    if len(voiced) != round(t[-1]):
        raise ValueError("Mismatched reflow clock")
    if scale is not None:
        r = pf.interp(r, cadence.grid(scale, voiced))
    return r


def reference(c, hz):
    from pybot_cyber_larynx import _alignment as align

    a = align._axis(hz)
    w = align.smooth(c.voiced.astype(float), 1.1)[:, None]
    bent = w * align.warp(c.log_env, a) + (1.0 - w) * align.warp(
        c.log_env, 0.52 * a + 0.48 * align.FREQ
    )
    return c.log_env, bent


def blur(x):
    return smooth(smooth(x, 2.8, axis=1, mode="nearest"), 0.95, axis=0, mode="nearest")


def contrast(x):
    # Subtract a scalar at each frame. This term subsequently cancels in
    # the LF power normalization, but would bias a band-limited correction.
    return x - np.average(x, axis=1, weights=FREQUENCY)[:, None]


def center(x, w):
    return x - np.average(x, axis=0, weights=w)


def transfer(x, w, limit=6.0):
    """Smooth magnitude bound, with exactly zero column integral."""
    cap = limit * DB
    z = cap * np.tanh(center(x, w) / cap)
    z = center(z, w) * w[:, None]
    z /= np.maximum(1.0, np.max(abs(z), axis=0) / cap)
    return z


def coordinates(text, hz, clock, base):
    a, b = reference(text, hz)
    raw = pf.interp(a, clock)
    bent = pf.interp(b, clock)
    r = base.src
    playing = np.log(np.hypot(r.magnitude_h, r.magnitude_n).clip(1.0e-14))
    return contrast(blur(raw - bent)), contrast(blur(raw - playing))


def shape(base, ids, delta, kind="free", strength=1.0, limit=6.0):
    if (
        kind not in KINDS
        or not np.isfinite(strength)
        or not 0.0 <= strength <= 2.0
        or not 0.0 < limit <= 12.0
    ):
        raise ValueError("Invalid motion control")
    src = base.src
    v = src.control.voiced
    field = np.zeros_like(src.magnitude_h)
    raw = delta[int(kind in ("follow", "retrace", "invert"))]
    if raw.shape != field.shape or not np.isfinite(raw).all():
        raise ValueError("Missing envelope")
    used = []
    for k in ids:
        _, a, b = base.spans[k]
        ix = np.arange(a, b)
        if v[a:b].sum() < 6:
            continue
        phase = (ix + 0.5 - a) / (b - a)
        w = np.minimum(1.0, np.minimum(ix + 0.65 - a, b - ix - 0.35) / 2.5)
        w = 0.5 - 0.5 * np.cos(np.pi * w)
        w *= v[ix]
        if kind == "early":
            w *= np.clip((0.64 - phase) / 0.20, 0.0, 1.0)
        if kind == "late":
            w *= np.clip((phase - 0.36) / 0.20, 0.0, 1.0)
        if w.sum() < 1.0:
            continue
        x = raw[ix]
        if kind in ("negative", "invert"):
            x = -x
        if kind in ("reverse", "retrace"):
            x = x[::-1]
        q = transfer(x * strength, w, limit) * FREQUENCY
        if np.max(abs(q.sum(axis=0))) > 1.0e-9:
            raise ValueError("Changed average spectral color")
        field[ix] = q
        used.append(int(k))
    return field, used


def apply(base, field):
    """Modify only radii, conserving per-frame expected power and the air angle."""
    src = base.src
    if (
        field.shape != src.magnitude_h.shape
        or not np.isfinite(field).all()
        or np.max(abs(field)) > DB * 12.001
    ):
        raise ValueError("Invalid log gain")
    active = np.any(field != 0, axis=1)
    if np.any(active & ~src.control.voiced):
        raise ValueError("Changed consonant noise")
    if not active.any():
        return base
    g = np.exp(field)
    want = mixture.power(src)
    res = legato.power(
        replace(src, magnitude_h=src.magnitude_h * g, magnitude_n=src.magnitude_n * g), want
    )
    for k in ("magnitude_h", "magnitude_n"):
        getattr(res, k)[~active] = getattr(src, k)[~active]
    if not np.allclose(want, mixture.power(res), atol=1.0e-16, rtol=3.0e-8):
        raise ValueError("Power budget")
    if (
        res.control is not src.control
        or np.max(abs(mixture.ratio(src) - mixture.ratio(res))) > 1.0e-8
    ):
        raise ValueError("Changed carrier")
    return replace(base, src=res)
