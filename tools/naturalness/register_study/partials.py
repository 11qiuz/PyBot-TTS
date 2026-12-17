"""Low harmonic odds against the rest of the delivered spectrum.

A small, invertible control surface under the same stationary-pulse
approximation as pressure.predict. The 513-bin filter is still rendered
by the original time-varying oscillator and stochastic air generator.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from ..c0_dynamics.control import SR, DB
from ..c0_dynamics.excitation import HZ
from . import channels, pressure, legato

COUNT = 3
STEP = SR / 1024.0


@dataclass(frozen=True)
class Partition:
    total: np.ndarray
    parts: np.ndarray
    rest: np.ndarray
    odds: np.ndarray


def partition(src):
    from pybot_singer.performance import source

    c = src.control
    v = c.voiced
    f = c.f0_hz[v]
    if not len(f) or np.min(f) <= 2 * STEP or np.max(f) >= SR / 2 / (COUNT + 1):
        raise ValueError("Insufficient separation")
    g = np.exp(-DB * channels.loss(src, np.clip(HZ, 1.0, SR / 2 - 0.1)))
    g[0] = 0.0
    h = src.magnitude_h[v] * g
    shape = source._shape(c.rd[v], source._MAX_HARM, wide=True)[0]
    noise = pressure.integral((src.magnitude_n * g) ** 2)
    total = noise.copy()
    total[v] += pressure.harmonic_sum(h, f, shape)
    x = f[:, None] * np.arange(1, COUNT + 1) / STEP
    row = np.arange(len(f))[:, None]
    j = x.astype(int)
    val = h[row, j] * (1.0 - (x - j)) + h[row, j + 1] * (x - j)
    parts = np.zeros((len(v), COUNT))
    parts[v] = (2.0 * f[:, None] / SR) * (val * np.exp(shape[:, :COUNT])) ** 2
    other = total - parts.sum(1)
    if np.min(other) < -1e-14:
        raise ValueError("Negative residual energy")
    other = other.clip(min=0.0)
    odds = pressure.db(parts) - pressure.db(other)[:, None]
    return Partition(total, parts, other, odds)


def curve(f, db):
    # Give both FFT knots straddling each harmonic the same requested gain.
    # Smoothly join adjacent plateaus. The fourth and all higher partials stay fixed.
    if db.shape != (len(f), COUNT) or f.min() <= 2.0 * STEP:
        raise ValueError("Bad harmonic controls")
    grid = np.arange(len(HZ))
    first = f / STEP
    out = np.zeros((len(f), len(grid)))
    for j in range(1, COUNT + 1):
        hi = np.floor(first * (j + 1))
        lo = np.floor(first * j) + 1
        x = channels.fade((grid[None, :] - lo[:, None]) / (hi - lo)[:, None])
        out += (db[:, j - 1] - (db[:, j] if j < COUNT else 0.0))[:, None] * (1.0 - x)
    return out


def move(src, db, total=None, verify=False):
    c = src.control
    v = c.voiced
    if db.shape != (len(v), COUNT) or not np.isfinite(db).all() or abs(db).max() > 15.0:
        raise ValueError("Unsupported partial movement")
    start = partition(src) if (verify or total is None) else None
    h = src.magnitude_h.copy()
    h[v] *= np.exp(DB * curve(c.f0_hz[v], db[v]))
    desired = start.total if total is None else total
    out = legato.power(replace(src, magnitude_h=h), desired)
    if verify:
        end = partition(out)
        use = v & (start.parts.min(1) > 1.0e-18) & (start.rest > 1.0e-18)
        if not use.any() or abs(end.odds[use] - start.odds[use] - db[use]).max() > 1.0e-5:
            raise ValueError("Requested odds not realized")
        if not np.allclose(end.total, desired, rtol=1.0e-8, atol=1.0e-14):
            raise ValueError("Energy not conserved")
    return out
