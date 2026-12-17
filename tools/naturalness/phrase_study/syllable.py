"""Local Mandarin pitch interventions on an already synthesized control plan."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..source_study import acting, ear

# Five landmarks, in semitones relative to the speaker's text register.
GESTURE = {
    "rise": (-0.65, -1.8, -1.55, 0.85, 2.95),
    "low": (0.25, -2.3, -4.28, -4.65, -3.0),
    "high": (2.25, 2.38, 2.49, 2.51, 2.56),
    "down": (4.6, 3.9, 2.0, -1.0, -3.4),
    "top": (1.5, 1.8, 2.0, 2.4, 2.5),
    "flat": (-0.05, 0.0, 0.18, 0.23, 0.08),
}


def active(item, index):
    if index < 0 or index >= len(item.spans):
        raise ValueError("Bad syllable")
    _, b, e = item.spans[index]
    ids = np.flatnonzero(item.src.control.voiced[b:e]) + b
    if len(ids) < 4:
        raise ValueError("Insufficient voiced frames")
    return ids


def impose(item, index, goals, weight):
    """Change only the sounding nucleus. Keep the V/UV and energy clocks."""
    c = item.src.control
    ids = active(item, index)
    if not 0.0 < weight <= 1.0 or np.shape(goals) != (5,) or not np.isfinite(goals).all():
        raise ValueError("Invalid tone command")
    shape = np.interp(np.linspace(0.0, 1.0, len(ids)), np.linspace(0.0, 1.0, 5), goals)
    target = np.zeros(len(c.voiced))
    target[ids] = np.clip(shape - ear.st(c.f0_hz[ids]), -10.0, 7.0)
    target[ids] = gaussian_filter1d(target, 1.13)[ids]
    return replace(item, src=acting.retune(item.src, target * weight))


def tone(item, index, center, kind, weight):
    if kind == "flat":
        center = np.median(ear.st(item.src.control.f0_hz[active(item, index)]))
    return impose(item, index, center + np.array(GESTURE[kind]), weight)


def curve(x, ids):
    """Five subregions of a fixed active rime. Missing readings retain zero."""
    return [float(np.median(x[idx])) if len(idx) else 0.0 for idx in np.array_split(ids, 5)]


def inspect(obs, item, index):
    ids = active(item, index)
    return {
        k: curve(getattr(obs, k), ids) for k in ("command", "pitch", "alt", "strength", "level")
    }


def slope(row, key="pitch"):
    f = row[key]
    if min(f[0], f[-1]) <= 0.0:
        return None
    return float(12.0 * np.log2(f[-1] / f[0]))
