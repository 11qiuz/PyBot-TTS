"""Controlled crossing of R5.2 and W51 at the same articulation events.

Clock, F0, estimated power, spectral shape, periodic mix and excitation engine.
Both renderers create all pulses/noise from real-valued text controls and a seed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
import itertools
from unittest.mock import patch
import numpy as np
from ..c0_dynamics import excitation as xc
from ..c0_dynamics.public import pcm_hash
from ..harmonic_study import flow, examples as ex, mixture, performance as pf
from ..register_study import recital, retime, legato

AXES = ("clock", "pitch", "power", "spectrum", "mix", "engine")
ALL = tuple("".join(s) for s in itertools.product("01", repeat=len(AXES)))
OLD = "000000"
NEW = "111111"
CLEAR = "000111"
FAST = "111000"
CROSS = (OLD, NEW, CLEAR, FAST)


def combine(x, y):
    if x.shape != y.shape or np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)):
        raise ValueError("Invalid carrier")
    return np.hypot(x, y)


@dataclass(frozen=True)
class Pair:
    clock: int
    span: np.ndarray
    old: object
    new: object

    def __post_init__(self):
        a, b = self.old, self.new
        if (
            self.clock not in (0, 1)
            or a.seed != b.seed
            or a.control.n_samples != b.control.n_samples
            or not np.array_equal(a.control.voiced, b.control.voiced)
            or a.magnitude_h.shape != b.magnitude_h.shape
            or np.any(np.diff(self.span.ravel()) < 0)
            or self.span[-1, 2] > len(a.control.voiced)
        ):
            raise ValueError("Misaligned pair")

    @cached_property
    def power(self):
        return tuple(mixture.power(x) for x in (self.old, self.new))

    def exchange(self, arm):
        if arm not in ALL or int(arm[0]) != self.clock:
            raise ValueError("Wrong intervention")
        _, pitch, power, color, angle, _ = map(int, arm)
        ends = (self.old, self.new)
        base = ends[color]
        if pitch == power == color == angle:
            return base
        c = base.control.copy()
        donor = ends[angle]
        c.f0_hz[:] = ends[pitch].control.f0_hz
        for k in ("rd", "bap", "jitter_frac", "shimmer_frac", "glottal_tilt_db_per_oct"):
            getattr(c, k)[:] = getattr(donor.control, k)
        if color == angle:
            h, n = base.magnitude_h, base.magnitude_n
        else:
            radius = combine(base.magnitude_h, base.magnitude_n)
            norm = combine(donor.magnitude_h, donor.magnitude_n)
            gain = np.divide(radius, norm, out=np.zeros_like(radius), where=norm > 0.0)
            h, n = donor.magnitude_h * gain, donor.magnitude_n * gain
            if not np.allclose(np.hypot(h, n), radius, rtol=1e-9, atol=1e-13):
                raise ValueError("Empty direction")
        src = replace(base, control=c, magnitude_h=h, magnitude_n=n)
        want = self.power[power]
        result = legato.power(src, want)
        if not np.allclose(mixture.power(result), want, rtol=1.0e-7, atol=1.0e-16):
            raise ValueError("Power budget")
        if not np.array_equal(c.f0_hz, ends[pitch].control.f0_hz):
            raise ValueError("Pitch donor")
        return result

    def item(self, arm):
        return pf.time(self.exchange(arm), self.span)


def pair(x, sp, clock):
    """Recompute each identity at its assigned clock without stretching a waveform."""
    if clock not in (0, 1):
        raise ValueError("Unknown time base")
    c = x.fields["r52"]
    d = x.data
    seed = int(d["seed"])
    span = d["r52grid"] if not clock else d["spans"]
    scale = d["scale"] if clock else np.ones_like(d["scale"])
    raw = c if not clock else retime.apply(c, scale)
    old = xc.prepare(raw, seed)
    if sp == "welt" and not clock:
        # Clock is the sole override. Restore the reader even if synthesis fails.
        with patch.object(recital, "clock", return_value=scale):
            plan = mixture.setup(c, seed, x.words, d["legacy"])
            new = flow.voice(plan, "moving")
    else:
        if sp != "welt" and (
            not np.all(d["scale"] == 1.0) or not np.array_equal(d["r52grid"], d["spans"])
        ):
            raise ValueError("Unexpected speaker clock")
        new = x.current.item.src
    return Pair(int(clock), span, old, new)


def render(src, engine):
    if engine not in (0, 1):
        raise ValueError("Unknown engine")
    return ex.render(src) if engine else xc.generate(src).normalized


def check(y, arm, ref):
    h = pcm_hash(y)
    if arm in (OLD, NEW) and ref["r52" if arm == OLD else "pcm"] != h:
        raise ValueError("Endpoint mismatch")
    if not np.isfinite(y).all() or np.max(abs(y)) >= 1.0:
        raise ValueError("Invalid speech")
    return h
