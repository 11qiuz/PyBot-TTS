"""Swap timing and distribution of a scalar command by monotone rearrangement."""

from __future__ import annotations
import numpy as np

from ..c0_dynamics.intervention import runs
from . import support
from .support import aggregate, nearest, replace_r

CODES = ("a", "p", "o")
GRID = tuple(a + b for a in CODES for b in CODES)
PUBLIC = ("aa", "ap", "pa", "pp")


def transport(timing, values, mask):
    """Use all voiced frames in one sentence. Ties keep their original temporal order."""
    if (
        timing.ndim != 1
        or timing.shape != values.shape
        or timing.shape != mask.shape
        or mask.dtype != bool
        or not np.isfinite(timing).all()
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected two finite equally long tracks and a voiced mask")
    y = np.zeros_like(values)
    idx = np.flatnonzero(mask)
    order = idx[np.argsort(timing[idx], kind="stable")]
    y[order] = np.sort(values[idx])
    if not np.array_equal(np.sort(y[idx]), np.sort(values[idx])):
        raise ValueError("Changed scalar histogram")
    return y


def swap_runs(timing, values, mask):
    """Additional local control. Preserve each run's histogram separately."""
    y = np.zeros_like(values)
    for a, b in runs(mask):
        y[a:b] = transport(timing[a:b], values[a:b], mask[a:b])
    return y


def make(engine):
    active = engine.q.core.analysis.voiced
    direct, w = support.estimate(engine.command, engine.voice)
    original = aggregate(engine.own.first, w)
    tracks = {"a": original, "p": direct}
    return tracks, w, active


def constrain(engine, w, x):
    t = engine.estimate
    z = replace_r(t, nearest(t.first, w, x))
    if np.max(abs(aggregate(z.first, w) - x)) > 1.0e-9:
        raise ValueError("Unmatched Q trajectory")
    return z


def public(engine, w, active, tracks):
    for key in PUBLIC:
        order, values = key
        yield key, constrain(engine, w, transport(tracks[order], tracks[values], active))
    yield "run_pa", constrain(engine, w, swap_runs(tracks["p"], tracks["a"], active))
    yield "run_ap", constrain(engine, w, swap_runs(tracks["a"], tracks["p"], active))


def measured(engine, w, active, tracks, observed):
    u = dict(tracks, o=aggregate(observed.first, w))
    for key in GRID:
        if key not in PUBLIC:
            order, values = key
            yield key, constrain(engine, w, transport(u[order], u[values], active))
