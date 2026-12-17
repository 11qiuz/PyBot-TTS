"""Text evaluation. Compute one common unsnapped correspondence for all versions."""

from __future__ import annotations
from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np
from ..c0_dynamics.control import HOP, analyse
from . import (
    corpus,
    open_controls,
    trace_meter,
    calibrate,
    readout,
    color_motion,
    field_test,
    oracle,
    shadows,
    realign,
    modulation,
)

GROUPS = ("v", "on", "off")


def sync(y, c, real):
    sites = modulation.sites(c)
    origin = 0 if real else HOP // 2
    u = modulation.evaluate(y, sites, origin, areas=GROUPS)
    v = {k + "_sync": u[k + "_corr"] for k in GROUPS}
    v["gap"] = v["on_sync"] - v["off_sync"]
    v["peak_gap"] = u["on_peaks"] - u["off_peaks"]
    return v


@dataclass(frozen=True)
class Measure:
    spec: tuple
    features: tuple
    trace: dict
    clocks: tuple
    fast: dict


def measure(y, c, real=False):
    desc = oracle.analysis(y, len(c.voiced), real)
    return Measure(
        desc,
        color_motion.surface(y, calibrate.load("welt").hz),
        trace_meter.dynamics(y),
        field_test.movement(desc, c.voiced),
        sync(y, c, real),
    )


def independent(a, b):
    out = color_motion.compare(a.features, b.features)
    out.update(trace_meter.compare(a.trace, b.trace))
    out.update(b.fast)
    out.update({"err_" + k: abs(a.fast[k] - v) for k, v in b.fast.items()})
    out.update(
        spread=b.clocks[0],
        err_range=abs(b.clocks[0] - a.clocks[0]),
        ratio=b.clocks[0] / a.clocks[0],
        drift=readout.rms(b.clocks[1] - a.clocks[1]),
    )
    return out


def correspondence(t, u, method):
    i, j = shadows.path(shadows.costs(t, u, method))
    pos = np.bincount(i, weights=j) / np.bincount(i)
    if min(np.diff(pos)) < 0:
        raise ValueError("Unexpected reversal")
    same = t.voiced == u.voiced[np.rint(pos).astype(int)]
    return pos[::2] * 0.5, SimpleNamespace(expected=t, valid=same)


def align(a, b, maps):
    out = {}
    for key, (pos, p) in maps.items():
        at = pos.clip(0, len(b.spec[0]) - 1)
        mapped = tuple(realign.sample(x, at) for x in b.spec)
        z = oracle.metric(a.spec, mapped, p)
        out.update({key + "_" + k: v for k, v in z.items()})
    return out


def observation(r):
    y = corpus.reference(r)
    t = open_controls.load(r) if r["part"] in ("enroll", "probe") else analyse(y)
    return t, measure(y, t, True)


def panel(r, u, waves):
    t, a = observation(r)
    maps = {k: correspondence(t, u, k) for k in oracle.METHODS}
    out = {}
    for name, y in waves.items():
        b = measure(y, u)
        out[name] = {**independent(a, b), **align(a, b, maps)}
    own = {
        k: (np.arange(len(a.spec[0])), SimpleNamespace(expected=t, valid=t.voiced)) for k in maps
    }
    out["ref"] = {**independent(a, a), **align(a, a, own)}
    return out
