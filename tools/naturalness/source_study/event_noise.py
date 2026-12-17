"""W61. Give each voiced island and each interval in a syllable its own noise.

The anchor is the *text control* just before an optional duration edit. Both
versions are generated afresh. No recordings, emission history, measured
phase tracks, or waveform inputs are required.
"""

from __future__ import annotations
from types import SimpleNamespace
from dataclasses import dataclass
import numpy as np
from ..c0_dynamics.control import HOP
from ..register_study import cadence, innovations as iv, event_test


def islands(c):
    return cadence.runs(c.voiced & (c.f0_hz > 55.0))


def section(c, i, j):
    return SimpleNamespace(
        **{k: getattr(c, k)[i:j] for k in ("voiced", "f0_hz", "jitter_frac", "shimmer_frac")}
    )


def extra(seed, k, role, n):
    # No shared RNG object, and extending one event can never consume
    # random numbers belonging to a later event or to another role.
    return np.random.default_rng(
        np.random.SeedSequence([int(seed), 61119, int(k), int(role)])
    ).standard_normal(n)


class Count:
    """Size of the *random draws*, without keeping any synthesized pulses."""

    def __init__(self, rng):
        self.rng = rng
        self.size = [0, 0]
        self.stage = 0

    def standard_normal(self, n):
        if self.size[self.stage]:
            raise ValueError("Unexpected glottal drive")
        self.size[self.stage] = n
        return self.rng.standard_normal(n)

    def uniform(self, lo, hi):
        if self.stage:
            raise ValueError("Unexpected pulse start")
        self.stage = 1
        return self.rng.uniform(lo, hi)


class Draw:
    def __init__(self, rng, sizes, seed, k):
        self.noise = [rng.standard_normal(sizes[0])]
        self.u = rng.uniform(0.26, 0.74)
        self.noise.append(rng.standard_normal(sizes[1]))
        self.k = k
        self.seed = seed
        self.stage = 0
        self.calls = []

    def standard_normal(self, n):
        q = self.noise[self.stage]
        out = q[:n] if len(q) >= n else np.r_[q, extra(self.seed, self.k, self.stage, n - len(q))]
        self.calls.append(out)
        return out

    def uniform(self, lo, hi):
        if (lo, hi) != (0.26, 0.74) or self.stage:
            raise ValueError("Unexpected pulse start")
        self.stage = 1
        self.calls.append(self.u)
        return self.u


def clock(c, seed):
    """Derive ordinal addresses from a symbolic reference clock and one seed."""
    import pybot_cyber_larynx._cycles as cyc

    rng = np.random.default_rng(seed + 89)
    sizes = []
    for i, j in islands(c):
        trace = Count(rng)
        # The procedural generator consumes a variable number of variates
        # depending on jitter and the number of cycles in the interval.
        list(cyc._closures(section(c, i, j), trace, np.ones((j - i) * HOP)))
        sizes.append(tuple(trace.size))
    return tuple(sizes)


def closures(c, seed, counts, aperture):
    import pybot_cyber_larynx._cycles as cyc

    rng = np.random.default_rng(seed + 89)
    events = []
    for k, ((i, j), sizes) in enumerate(zip(islands(c), counts, strict=True)):
        sub = section(c, i, j)
        draw = Draw(rng, sizes, seed, k)
        list(cyc._closures(sub, draw, np.ones((j - i) * HOP)))
        events.extend(draw.calls)

    class Series:
        def __init__(self):
            self.data = iter(events)

        def standard_normal(self, n):
            x = next(self.data)
            if np.shape(x) != (n,):
                raise ValueError("Missing noise channel")
            return x

        def uniform(self, lo, hi):
            x = next(self.data)
            if np.ndim(x) or not lo <= x <= hi:
                raise ValueError("Bad cycle seed")
            return x

    rng = Series()
    yield from cyc._closures(c, rng, aperture)
    if next(rng.data, None) is not None:
        raise ValueError("Unused noise channel")


@dataclass(frozen=True)
class Cells:
    old: np.ndarray
    new: np.ndarray

    @classmethod
    def make(cls, left, right):
        """Subdivide at each rime, consonant, gap and voicing transition."""

        def cuts(item):
            v = item.src.control.voiced
            return np.unique(np.r_[0, item.spans.ravel(), 1 + np.flatnonzero(np.diff(v)), len(v)])

        a, b = cuts(left), cuts(right)
        if (
            left.src.seed != right.src.seed
            or a.shape != b.shape
            or not np.array_equal(np.searchsorted(a, left.spans), np.searchsorted(b, right.spans))
            or not np.array_equal(
                left.src.control.voiced[a[:-1]], right.src.control.voiced[b[:-1]]
            )
        ):
            raise ValueError("Event topology changed")
        return cls(a * HOP, b * HOP)

    def white(self, seed, role, pad=0):
        """Fresh random drive. Preserve both shoulders if a cell changes length."""
        if pad < 0:
            raise ValueError("Negative padding")
        z = np.random.default_rng(seed).standard_normal(int(self.old[-1]) + 2 * pad)
        if np.array_equal(self.old, self.new):
            return z
        q = np.empty(int(self.new[-1]) + 2 * pad)
        if pad:
            q[:pad] = z[:pad]
            q[-pad:] = z[-pad:]
        for k, (i, j, u, v) in enumerate(
            zip(self.old[:-1], self.old[1:], self.new[:-1], self.new[1:], strict=True)
        ):
            n = int(min(j - i, v - u))
            a = n // 2
            b = n - a
            q[pad + u : pad + u + a] = z[pad + i : pad + i + a]
            q[pad + v - b : pad + v] = z[pad + j - b : pad + j]
            if v - u > n:
                q[pad + u + a : pad + v - b] = extra(seed, k, role, int(v - u - n))
        return q

    def conserve(self, power, gain, step):
        if np.array_equal(self.old, self.new):
            return iv.conserve(power, gain, step)
        x = np.interp(np.arange(len(power)) + 0.5, self.new, self.old) / step
        k = x.astype(int)
        w = np.sin((x - k) * (np.pi / 2.0)) ** 2

        def budget(p):
            return np.bincount(k, p * (1.0 - w), minlength=k[-1] + 2) + np.bincount(
                k + 1, p * w, minlength=k[-1] + 2
            )

        before, after = budget(power), budget(power * gain**2)
        d = np.divide(before, after, out=np.ones_like(before), where=after > 0)
        q = gain * np.sqrt(d[k] * (1.0 - w) + d[k + 1] * w)
        if not np.isclose((power * q**2).sum(), power.sum(), rtol=1.0e-11, atol=1.0e-12):
            raise ValueError("Noise conservation failed")
        return q


class Carrier:
    def __init__(self, fresh):
        self.z = fresh

    def normal(self, *, size):
        if size != len(self.z):
            raise ValueError("Invalid white noise address")
        return self.z


def aspiration(src, aperture, cells):
    from pybot_cyber_larynx._cycles import _aspiration

    opts = event_test.ARMS["air"]
    if opts.noise != "single" or opts.width <= 0.12 or opts.delay:
        raise ValueError("Invalid base air mode")
    mod = aperture * np.sqrt(1.0 + 0.5 * 0.43**2) - 1.0
    g = np.where(
        aperture == 1.0, 1.0, (1.0 + 0.66 * mod) / np.sqrt(1.0 + 0.5 * (0.43 * 0.66) ** 2)
    )
    x = cells.white(src.seed + 41, 2)
    n = int(np.ceil(4.0 * opts.width))
    u = np.exp(-0.5 * (np.arange(-n, n + 1) / opts.width) ** 2)
    u /= np.sqrt(u @ u)
    latent = np.convolve(cells.white(src.seed + 778925, 3, n), u, mode="valid")
    strength = iv.scope(src.control, opts.edge) * opts.strength
    field = np.exp(strength * (latent - strength))
    field = cells.conserve((x * g) ** 2, field, opts.balance)
    return _aspiration(src.magnitude_n, Carrier(x), g * field)
