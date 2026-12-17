"""Within-cycle concentration and loss of coherence across cycles, as real invariants.

Project high-band power on a commanded local pitch clock. Phasors exist
only transiently inside the measurement and its transpose. No angle or
cycle timestamp is exported. The measured outputs survive time reversal.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.sparse import csr_matrix
from ..c0_dynamics.control import SR, HOP
from ..c0_dynamics.pulsation import FIR

EPS = 1.0e-14


@dataclass(frozen=True)
class Moments:
    concentration: np.ndarray
    variation: np.ndarray
    local: np.ndarray
    parallel: np.ndarray
    transverse: np.ndarray


def parts(e, c, s):
    """Weighted law of total variance where the projected variable has norm one."""
    inv = 1.0 / np.maximum(e, EPS)
    weight = e.sum(axis=1, keepdims=True).clip(EPS)
    a, b = c * inv, s * inv
    x, y = c.sum(1, keepdims=True) / weight, s.sum(1, keepdims=True) / weight
    m2 = x * x + y * y
    q = (c * a + s * b).sum(1, keepdims=True) / weight
    d2 = (q - m2).clip(0.0)
    parallel = ((a - x) * x + (b - y) * y) ** 2
    transverse = ((a - x) * y - (b - y) * x) ** 2

    def reduce(z):
        return np.sqrt(
            (np.sum(e * z, axis=1, keepdims=True) / weight / m2.clip(EPS))[:, 0].clip(0.0)
        )

    o = Moments(
        *(np.sqrt(u[:, 0].clip(0.0)) for u in (m2, d2, q)), reduce(parallel), reduce(transverse)
    )
    return o, (a, b, x, y, m2, q, weight)


def example(n=6, mean=0.35, fluctuation=0.25):
    """Two nonnegative cycle-energy densities with identical long-window modulation."""
    if n % 2 or np.hypot(mean, fluctuation) > 0.5:
        raise ValueError("Expected paired cycles and nonnegative energy")
    theta = 2 * np.pi * np.arange(256) / 256
    x, y = np.cos(theta), np.sin(theta)
    out = []
    for alternating in (False, True):
        v = fluctuation * ((-1.0) ** np.arange(n)) if alternating else np.zeros(n)
        power = 1.0 + 2 * mean * x + 2 * v[:, None] * y
        if np.min(power) < -1.0e-10:
            raise ValueError("Negative energy")
        m = parts(power.sum(1)[None, :], (power @ x)[None, :], (power @ y)[None, :])[0]
        out.append(
            dict(
                concentration=float(m.concentration[0]),
                variation=float(m.variation[0]),
                local=float(m.local[0]),
            )
        )
    return out


class Projection:
    """Overlapping triangular windows spaced one local period apart, sparse sample operator."""

    def __init__(self, c, index, origin, samples, *, warp=False, count=5, multiple=1):
        if count < 2 or multiple < 1 or len(index) == 0 or samples < 1:
            raise ValueError("Invalid cycle probe")
        ix = np.asarray(index, dtype=int)
        f = c.f0_hz[ix]
        if np.any(f < 60) or len(ix) != len(np.unique(ix)):
            raise ValueError("Expected unique voiced locations")
        self.samples = samples
        self.shape = (len(ix), count)
        center = ix * HOP + origin
        half = (count + 1) / 2
        # In warped mode integrate linearly interpolated command pitch. Never use a
        # waveform-derived event, phase, or a frequency search to align this probe.
        if warp:
            extent = int(np.ceil(half * SR / 60.0)) + 1
            at = np.flatnonzero(c.voiced)
            pitch = np.interp(np.arange(samples) - origin, at * HOP, c.f0_hz[at])
            cycles = np.r_[0.0, np.cumsum(0.5 * (pitch[1:] + pitch[:-1]))] / SR
        else:
            extent = int(np.ceil(half * SR / f.min())) + 1
            cycles = None
        k = np.arange(-extent, extent + 1)
        ids = center[:, None] + k
        ok = (ids >= 0) & (ids < samples)
        if warp:
            t = cycles[ids.clip(0, samples - 1)] - cycles[center, None]
        else:
            t = k * f[:, None] / SR
        i, j = np.nonzero(ok & (abs(t) < half))
        local = t[i, j]
        u = local + (count - 1) / 2
        left = np.floor(u).astype(np.int32)
        cell = np.stack([left, left + 1])
        w = 1.0 - abs(u - cell)
        src = np.broadcast_to(ids[i, j], w.shape)
        row = cell + count * i
        valid = (cell >= 0) & (cell < count) & (w > 1.0e-12)
        p = (2 * np.pi * multiple) * local

        def operator(x):
            return csr_matrix(
                ((w * x)[valid], (row[valid], src[valid])), shape=(len(ix) * count, samples)
            )

        self.energy = operator(1.0)
        self.cosine = operator(np.cos(p))
        self.sine = operator(np.sin(p))

    def analyze(self, power):
        if power.shape != (self.samples,):
            raise ValueError("Misaligned energy samples")
        return parts(
            *[(m @ power).reshape(self.shape) for m in (self.energy, self.cosine, self.sine)]
        )

    def encode(self, y, kernel=FIR):
        return self.analyze(np.convolve(y, kernel, mode="same") ** 2)[0]

    def evaluate(self, y, concentration, variation, wp, wd):
        """Exact gradient of squared error for both root quantities with a tiny soft floor."""
        h = np.convolve(y, FIR, mode="same")
        _, (a, b, x, z, p, q, weight) = self.analyze(h**2)
        m = np.sqrt(p + 1.0e-8)
        d = np.sqrt(np.maximum(q - p, 0.0) + 1.0e-8)
        err0 = m[:, 0] - concentration
        err1 = d[:, 0] - variation
        t = 0.5 * (wp * err0)[:, None] / (weight * m)
        r = 0.5 * (wd * err1)[:, None] / (weight * d)
        # m² and q are both homogeneous of degree zero in frame power.
        gc = 2 * ((t - r) * x + r * a)
        gs = 2 * ((t - r) * z + r * b)
        ge = -2 * (t - r) * p - r * (a * a + b * b + q)
        dp = self.energy.T @ ge.ravel() + self.cosine.T @ gc.ravel() + self.sine.T @ gs.ravel()
        loss = 0.5 * np.sum(wp * err0**2 + wd * err1**2)
        return float(loss), np.convolve(2 * h * dp, FIR, mode="same")
