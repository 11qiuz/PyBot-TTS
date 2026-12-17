"""Fit-free second pass. Manipulate only a predicted magnitude field, in decibels."""

from dataclasses import replace
import numpy as np
from ..c0_dynamics.excitation import HZ
from . import (
    loops as lp,
    interband as ib,
    clock_field as cf,
    advance,
    budget_test,
    inflection,
    channels,
)

CENTERS = np.sqrt(lp.EDGES[:-1] * lp.EDGES[1:])
TAPER = channels.fade((10500.0 - HZ) / 1800.0)
GRID = (
    np.stack([np.interp(np.log1p(HZ / 210.0), np.log1p(CENTERS / 210.0), v) for v in np.eye(cf.K)])
    * TAPER
)
ARMS = (
    "base",
    "early",
    "clock",
    "back",
    "one",
    "taper",
    "shrink",
    "magnitude",
    "wrong",
    "reverse",
    "total",
    "no_time",
    "mono",
    "color",
    "piece",
)


def change(x, coef, mode):
    if mode == "no_time":
        coef = coef.copy()
        coef[0] = 0
    db = 10 * cf.tangent(x, coef)
    if mode in ("mono", "color"):
        mono = db.mean(axis=1, keepdims=True)
        db = np.broadcast_to(mono, db.shape) if mode == "mono" else db - mono
    if mode in ("back", "reverse"):
        db = -db
    return db.clip(-9.0, 9.0)


def adjustment(observation, w, t, mode):
    if mode not in ARMS or mode in ("early", "base"):
        raise ValueError("Unknown band correction")
    key = {
        "back": "clock",
        "wrong": "magnitude",
        "reverse": "magnitude",
        "no_time": "total",
        "mono": "magnitude",
        "color": "magnitude",
        "piece": "magnitude",
    }.get(mode, mode)
    weights = cf.profile()[key]
    _, knots = lp.runs(w, t, len(observation))
    changes = np.zeros((len(observation), cf.K))
    for j in ib.syllables(w):
        lo, hi = knots[j - 1], knots[j] + 1
        if hi - lo < 5:
            continue
        g = cf.group(w[j]["onset"])
        if mode == "wrong":
            g = (g + 1) % len(weights)
        if g < 0:
            raise ValueError("Unspecified family")
        changes[lo:hi] = change(observation[lo:hi, : cf.K], weights[g], mode)
    if not np.isfinite(changes).all() or np.any(changes[knots]):
        raise ValueError("Changed endpoints")
    return changes


def lift(src, delta, piece=False):
    db = delta @ GRID
    if delta.shape != (len(src.control.voiced), cf.K) or np.max(np.abs(db)) > 9.0000001:
        raise ValueError("Unbounded change")
    g = 10.0 ** (0.05 * db)
    if piece:
        # Asymmetrical intervention on the turbulent component only.
        return replace(src, magnitude_n=src.magnitude_n * g)
    return replace(src, magnitude_n=src.magnitude_n * g, magnitude_h=src.magnitude_h * g)


def apply(src, w, t, obs, mode):
    if mode == "base":
        return src
    if mode == "early":
        return advance.apply(src, w, t)
    return lift(src, adjustment(obs, w, t, mode), mode == "piece")


def prepare(c, s, w, b):
    a = inflection.initialize(c, s, w, b)
    src = inflection.adjusted(a, w, inflection.TRIALS["base"])
    y = budget_test.render(src, "bands")
    obs = lp.observe(y, len(a.anchor.voiced))
    return a, src, y, obs


def infer(c, s, w, b, mode="magnitude"):
    a, src, y, obs = prepare(c, s, w, b)
    q = apply(src, w, a.t, obs, mode)
    return y if q is src else budget_test.render(q, "bands")
