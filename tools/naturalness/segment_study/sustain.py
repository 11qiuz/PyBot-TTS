"""Hold the speech part of a release before letting the same voice fade.

All offsets come from the two release stages of the current text. The later
speaker corrections are retained. No reference audio or measured score is read.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from ..c0_dynamics.control import DB
from ..harmonic_study import mixture as mix
from ..register_study import channels, coherent


@dataclass(frozen=True)
class Cost:
    db: np.ndarray
    rotation: np.ndarray


def release(before, level, after):
    if not (before.control is level.control and after.control is level.control):
        raise ValueError("Different phonation clocks")
    attenuation = 10.0 * np.log10(mix.power(before).clip(1e-20) / mix.power(level).clip(1e-20))
    diff = mix.ratio(after) - mix.ratio(level)
    if np.min(diff) < -1e-9 or not np.allclose(
        mix.power(after), mix.power(level), rtol=1e-7, atol=1e-16
    ):
        raise ValueError("Unexpected periodic attenuation")
    return Cost(attenuation.clip(0.0, 8.0), np.maximum(0.0, diff))


def interval(t, indices, window):
    if window not in ("core", "late", "all"):
        raise ValueError("Unknown release interval")
    voiced = t.src.control.voiced
    w = np.zeros(len(voiced))
    seen = set()
    for k in indices:
        if k in seen or not 0 <= k < len(t.spans):
            raise ValueError("Unknown or duplicate event")
        seen.add(k)
        _, m, b = t.spans[k]
        i = np.flatnonzero(voiced[m:b]) + m
        if len(i) < 6:
            continue
        phase = (np.arange(len(i)) + 0.5) / len(i)
        first = channels.fade((np.arange(len(i)) + 0.6) / 2.35)
        core = first * channels.fade((0.94 - phase) / 0.27)
        if window == "late":
            core = core[::-1]
        w[i] = core if window != "all" else 1.0
    return w


def protect(t, cost, indices, *, window="core", level=0.75, air=0.84):
    if not 0.0 <= level <= 1.0 or not 0.0 <= air <= 1.0:
        raise ValueError("Bad release strength")
    r = t.src
    if cost.db.shape != r.control.voiced.shape or cost.rotation.shape != r.magnitude_h.shape:
        raise ValueError("Release clock")
    w = interval(t, indices, window)
    boost = level * w * cost.db
    shift = air * w[:, None] * cost.rotation
    active = (boost != 0.0) | np.any(shift != 0.0, axis=1)
    if not active.any():
        return t
    u = r
    if air:
        theta = np.clip(mix.ratio(r) - shift, 0.0, np.pi / 2)
        u = mix.redistribute(r, theta)
    u = coherent.change(u, boost)
    # Undo numerical roundoff outside the protected support, including all aperiodic frames.
    for key in ("magnitude_n", "magnitude_h"):
        getattr(u, key)[~active] = getattr(r, key)[~active]
    if u.control is not r.control or np.any(active & ~r.control.voiced):
        raise ValueError("Changed control or nonvocal frame")
    want = mix.power(r) * np.exp(2 * DB * boost)
    if not np.allclose(mix.power(u), want, rtol=3e-8, atol=2e-16):
        raise ValueError("Power drift")
    return replace(t, src=u)
