"""Render rank-displaced syllable gestures at the original text clock."""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import validate
from . import (
    prosodic_rank as pr,
    articulation as ar,
    recital,
    partials,
    legato,
    coherent,
    budget_test,
    hum,
    channels,
)


@dataclass(frozen=True)
class Reading:
    method: str = "lag"
    pitch: float = 1.0
    loud: float = 0.96
    change: float = 0.91
    balance: float = 0.76
    center: float = 0.0
    timbre: str = "plan"
    arrangement: str = "keep"


BASIC = Reading()
TRIALS = {**{k: replace(BASIC, method=k) for k in ("base", *pr.CODES)}}
TRIALS.update(
    shift=replace(BASIC, arrangement="shift"),
    alone=replace(BASIC, arrangement="alone"),
    clock=replace(BASIC, loud=0.0, change=0.0),
    swing=replace(BASIC, loud=0.0),
    level=replace(BASIC, pitch=0.0, change=0.0),
    no_support=replace(BASIC, balance=0.0),
    ground=replace(BASIC, center=-0.95),
    large=replace(BASIC, pitch=1.32, change=1.17, loud=1.30, center=-0.70, timbre="free"),
)


@dataclass(frozen=True)
class Stage:
    anchor: object
    t: np.ndarray
    src: object
    scale: np.ndarray
    obs: object
    data: pr.Events


def initialize(c, s, w, b):
    u, t, src, scale = recital.prepare(c, s, w, b)
    _, q = ar.first(src, t, w)
    return Stage(u, t, src, scale, q, pr.extract(w, q))


def gesture(stage, w, p, d=None):
    active = stage.data.ok.copy()
    if d is None:
        d = pr.command(stage.data, p.method)
    d = d.copy()
    if d.shape != (len(w), 3) or not np.isfinite(d).all():
        raise ValueError("Invalid rank updates")
    ids = np.flatnonzero(active)
    if p.arrangement == "shift":
        d[ids] = np.roll(d[ids], len(ids) // 2, axis=0)
    elif p.arrangement == "alone":
        d[ids, 1] = np.roll(d[ids, 1], len(ids) // 2)
    elif p.arrangement != "keep":
        raise ValueError(p.arrangement)
    d = d * np.array([p.pitch, p.loud, p.change])
    d[active, 0] += p.center
    d[list(hum.targets(w)), :] = 0.0
    d[~active] = 0.0
    return d


def frames(w, t, c, d):
    """Use voiced rime knots. Taper bends near onsets, interpolate voiced bridges."""
    n = len(c.voiced)
    v = c.voiced
    lift = np.zeros(n)
    curve = np.zeros(n)
    adjust = np.zeros(n)
    anchors = []
    for j, (a, m, b) in enumerate(t):
        ids = np.arange(m, b)
        ids = ids[v[ids]]
        if not len(ids):
            continue
        change, level, bend = d[j]
        anchors.append((ids[0], ids[-1], change))
        z = (np.arange(len(ids)) + 0.5) / len(ids)
        p = np.clip(1.5 * (z - 0.5), -0.65, 0.65)
        curve[ids] = p * bend
        lift[m:b] = level
        lift[a:m] = level * np.where(v[a:m], 0.78, 0.28)
    if anchors:
        centers = np.array([[a, b] for a, b, x in anchors]).ravel()
        adjust = np.interp(np.arange(n), centers, np.repeat([x for a, b, x in anchors], 2))
    pitch = gaussian_filter1d(adjust + curve, 1.64, mode="nearest")
    level = gaussian_filter1d(lift, 2.1, mode="nearest")
    strength = channels.fade((coherent.pressure_at(c) + 37.0) / 18.0)
    return pitch * np.maximum(0.62, strength), level * strength


def apply(src, w, t, d, balance=0.76):
    if not np.any(d):
        return src
    c = src.control
    pitch, level = frames(w, t, c, d)
    x = src
    if np.any(pitch):
        v = c.voiced
        u = c.copy()
        u.f0_hz[v] = np.clip(c.f0_hz[v] * np.exp2(pitch[v] / 12.0), 60.0, 230.0)
        old = partials.partition(src)
        new = replace(src, control=validate(u))
        if balance:
            z = partials.partition(new)
            db = np.clip(old.odds - z.odds, -6.0, 6.0) * np.array([1.0, 0.65, 0.25]) * balance
            x = partials.move(new, db, old.total)
        else:
            x = legato.power(new, old.total)
    if np.any(level):
        x = coherent.change(x, level)
    return x


def adjusted(a, w, p=BASIC, commands=None):
    d = gesture(a, w, p, commands)
    src = ar.apply(a.src, w, a.t, ar.amount(w, a.obs, p.timbre))
    return apply(src, w, a.t, d, p.balance)


def infer(c, s, w, b, p=BASIC):
    a = initialize(c, s, w, b)
    return budget_test.render(adjusted(a, w, p), "bands")
