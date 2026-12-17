"""Acoustic allocation for mixed breath and voiced gestures.

Separate flow-driven turbulence from vocal-fold vibration. Use moving,
broad turbulence resonances. During adduction let a vowel grow alongside
the air instead of beginning with a fully periodic, nasal tone.
"""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import DB
from ..c0_dynamics import excitation as exc
from ..register_study import cadence, channels
from . import breath, probe

SHARE = {
    "catch": 0.22,
    "sob": 0.57,
    "whimper": 0.68,
    "sigh": 0.26,
    "laugh": 0.80,
    "chuckle": 0.56,
}
MODES = ("old", "share", "path", "flow", "air")


def aperture(c, k):
    y = np.zeros(len(c.voiced))
    for i, j in cadence.runs(c.voiced):
        x = np.arange(j - i) + 0.5
        speed = 0.76 if k in ("catch", "sob", "whimper") else 0.48
        width = min(6.5, 0.27 * len(x))
        up = channels.fade(x / width)
        down = channels.fade((len(x) - x) / (width * 1.8))
        y[i:j] = up * down * (0.74 + 0.26 * np.exp(-0.5 * ((x / len(x) - speed) / 0.21) ** 2))
    return y


def air_path(v, k, drive, position, adduction):
    """Smooth movement of the air path, sharing the actor's vowel space."""
    z = exc.HZ
    smile = k in ("laugh", "chuckle")
    pinch = k in ("catch", "sob", "whimper")
    inward = k in ("catch", "sob", "whimper", "breath", "gasp", "refill")
    phase = 1.0 - position if inward else position
    opening = (0.52 * gaussian_filter1d(drive, 3.0) + 0.17 + 0.25 * adduction).clip(0.0, 1.0)
    center = 1850.0 + 760.0 * opening + 190.0 * phase
    width = 630.0 + 220.0 * opening
    if pinch:
        center += 440.0
        width += 220.0
    tract = (
        0.25 * v.relaxed
        + 0.36 * v.turbulence
        + 0.08 * v.friction
        + 0.31 * (v.smile if smile else v.open)
    )
    tract = gaussian_filter1d(tract, 7.0)
    curve = (v.smile if smile else v.open) - (0.30 * v.closed + 0.70 * v.relaxed)
    motion = gaussian_filter1d(curve, 5.0)[None] * 0.58 * (opening - 0.52)[:, None]
    # A resonant pressure jet coexists with a broader mouth radiation.
    rise = np.interp(
        z,
        [0.0, 110.0, 350.0, 760.0, 1350.0, 2350.0, 3750.0, 6050.0, 9800.0, 12000.0],
        [-26.0, -19.0, -12.0, -4.3, 0.4, 2.5, 2.8, 0.5, -5.0, -9.0],
    )
    band = np.exp(-0.5 * ((z - center[:, None]) / width[:, None]) ** 2)
    if k in ("chuckle", "laugh", "sigh"):
        rise += np.interp(
            z,
            [0, 350, 900, 1800, 2900, 4800, 7900, 12000],
            [0, 3.1, 3.8, 0.4, -1.7, -4.9, -7.1, -7.6],
        )
    out = tract + motion + DB * (rise + (3.7 if pinch else 2.4) * band)
    return np.exp(out) * np.minimum(z / 345.0, 1.0) ** 2


def shape(v, cue, seed, mode):
    from exp_20_pybot_larynx.expressive.acting.phonation import log_rms

    if mode not in MODES:
        raise ValueError("未知呼吸模型")
    k = cue.kind
    old = breath.control(v, cue, seed)
    if mode == "old":
        return exc.prepare(old, seed)
    c = old.copy()
    n = len(c.voiced)
    t = (np.arange(n) + 0.5) / n
    rel = log_rms(c.log_env)
    drive = np.exp(rel - rel.max())
    g = aperture(c, k)
    smooth = gaussian_filter1d(g, 2.45)
    if mode in ("path", "flow", "air"):
        f = c.f0_hz[c.voiced]
        if len(f):
            # A brief deceleration on release, with no constant register shift.
            d = np.zeros(n)
            for i, j in cadence.runs(c.voiced):
                u = (np.arange(j - i) + 0.5) / (j - i)
                d[i:j] = 0.54 * np.sin(np.pi * u) - 1.28 * u**1.8
            c.f0_hz[c.voiced] = f * np.exp2(d[c.voiced] / 12.0)
            c.rd[:] = np.clip(c.rd + 0.17 - 0.19 * g, 0.77, 1.95)
            c.jitter_frac[:] = np.hypot(c.jitter_frac, 0.010 * g)
            c.shimmer_frac[:] = np.hypot(c.shimmer_frac, 0.036 * g)
        if k in ("sob", "catch", "whimper", "sigh"):
            # Avoid a stationary m-like closure.
            blend = (0.13 + 0.39 * smooth + 0.08 * np.sin(t * 6.2))[:, None]
            target = 0.33 * v.relaxed + 0.49 * v.open + 0.18 * v.smile
            value = (1.0 - blend) * c.log_env + blend * target
            c.log_env[:] = value + (rel - log_rms(value))[:, None]
    src = exc.prepare(c, seed)
    h, n0, w = probe.shares(src)
    vmask = src.control.voiced
    noise = src.magnitude_n
    if mode in ("path", "flow", "air"):
        target = air_path(v, k, drive, t, smooth)
        original = np.maximum(noise, 1.0e-14)
        # Changes in air colour are gradual even where the pulse train stops.
        ratio = 0.87 if k in SHARE else 0.68
        noise = np.exp(
            ratio * np.log(np.maximum(target, 1.0e-14)) + (1.0 - ratio) * np.log(original)
        )
        if k in SHARE:
            cavity = gaussian_filter1d(drive, 2.45)
            # Delayed harmonic support for /h/ and flow between vocal pulses.
            gain = np.clip((0.62 * drive + 0.38 * cavity) / np.maximum(0.00001, drive), 0.71, 2.0)
            w = w * gain**2
    _, a, _ = probe.shares(replace(src, magnitude_n=noise))
    if mode == "path":
        fraction = np.divide(h, h + n0, out=np.zeros_like(h), where=h + n0 > 1.0e-20)
    else:
        fraction = np.where(vmask, SHARE.get(k, 0.0) * g, 0.0)
    if mode == "air":
        fraction *= 0.0
    ph = np.sqrt(np.divide(w * fraction, h, out=np.zeros_like(h), where=h > 1.0e-24))
    pn = np.sqrt(np.divide(w * (1.0 - fraction), a, out=np.zeros_like(a), where=a > 1.0e-24))
    return replace(
        src, magnitude_h=src.magnitude_h * ph[:, None], magnitude_n=noise * pn[:, None]
    )


def emit(voice, cue, seed, rms, *, mode="flow"):
    if cue.strength == 0.0:
        return np.zeros(cue.ms * 24)
    src = shape(voice, cue, seed, mode)
    return breath.scale(breath.sound(src), cue, rms)
