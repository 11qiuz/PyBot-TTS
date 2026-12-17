"""Independent grids for the spectrum, tonality and time variation of turbulent sound."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.fft import rfft
from ..c0_dynamics.control import SR, HOP
from .coincidence import rms

N = 1536
F = np.fft.rfftfreq(N, 1 / SR)
# Rectangular frequency bands; none of the multiplicative gain masks are reused.
EDGES = np.geomspace(690.0, 9170.0, 23) - 610.0
BANK = np.stack([(F >= a) & (F < b) for a, b in zip(EDGES, EDGES[1:])], 1).astype(float)
HIGH = (F >= 2600.0) & (F < 8200.0)
WINDOW = np.blackman(504)


@dataclass(frozen=True)
class View:
    uv: np.ndarray
    bands: np.ndarray
    valid: np.ndarray
    texture: dict


def describe(y, c, real=False):
    t = np.arange(1, len(c.voiced) - 1, 2)
    a = t * HOP + (0 if real else HOP // 2)
    x = np.pad(np.asarray(y, float), len(WINDOW) // 2)
    z = x[a[:, None] + np.arange(len(WINDOW))]
    spec = abs(rfft(z * WINDOW, n=N)) ** 2
    power = spec @ BANK
    level = power.sum(1)
    peak = np.percentile(level, 93.0)
    if peak <= 0:
        raise ValueError("Empty reading")
    db = 10.0 * np.log10((power / peak).clip(1.0e-6))
    use = level > peak * 10.0 ** (-30.0 / 10)
    uv = ~c.voiced[t]
    mask = use & uv
    if mask.sum() < 3:
        raise ValueError("No measurable aspiration")
    # Geometric flatness and a peak statistic of the actual signal.
    h = spec[mask][:, HIGH]
    h = (h / h.mean(1, keepdims=True).clip(1.0e-21)).clip(1.0e-7)
    flat = np.mean(np.log(h), 1)
    crest = 10.0 * np.log10(h.max(1))
    changes = np.diff(db, axis=0)
    both = mask[1:] & mask[:-1]
    if not both.any():
        raise ValueError("No measurable movement")
    texture = dict(
        flat=float(flat.mean()),
        tone=float(np.mean(crest)),
        tail=float(np.percentile(crest, 90.0)),
        velocity=rms(changes[both]),
        rapid=float(np.quantile(np.abs(changes[both]), 0.95)),
    )
    return View(uv, db, use, texture)


def compare(ref, current):
    d = current.bands - ref.bands
    use = ref.valid
    wave = use[1:] & use[:-1]
    u = use & ref.uv
    v = use & ~ref.uv
    out = dict(
        other=rms(d[use]),
        other_v=rms(d[v]),
        other_u=rms(d[u]),
        other_motion=rms(np.diff(d, axis=0)[wave]),
    )
    out.update(current.texture)
    out.update({"err_" + k: abs(a - current.texture[k]) for k, a in ref.texture.items()})
    return out
