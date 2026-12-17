"""W27. Set a lower bound on crowded groups without stretching long tails."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from . import (
    performance as pf,
    rhythm,
    coherent,
    lingual,
    retime,
    channels,
    body,
    acoustic_path as ap,
    spoken,
    expression,
    budget_test,
)

BASE = replace(
    pf.EVEN,
    drag=0.0,
    finish=0.0,
    focus=0.68,
    planning=0.94,
    settle=0.31,
    pitch=0.69,
    reset=0.95,
    air=0.86,
    tone=0.91,
    drop=0.04,
    load=0.12,
    bridge=1.0,
)
CLOCKS = ("raw", "local", "uniform", "swap", "tail", "short")


def before(c, w, b):
    return pf.tempo(c, w, b, BASE)


def demand(c, w, b, prior):
    u = retime.apply(c, prior)
    t = lingual.project(b, c, prior)
    centers = rhythm.centers(coherent.pressure_at(u), t)
    word = np.arange(len(w))
    size = t[:, 2] - t[:, 0]
    rime = t[:, 2] - t[:, 1]
    post = coherent.numbering(w)[1]
    weak = np.array([q["tone"] == 5 or q["light"] for q in w])
    crowd = np.zeros(len(w))
    for step in (1, 2):
        if len(w) <= step:
            continue
        for a in range(len(w) - step):
            j = a + step
            if post[a] < step:
                continue
            ids = word[a : j + 1]
            end = post[j] <= 2
            floor = (30.5 + 4.7 * end) - 3.7 * np.mean(weak[ids])
            interval = (centers[j] - centers[a]) / step
            limit = (floor - interval).clip(0.0, 8.0) / floor
            crowd[ids] = np.maximum(crowd[ids], limit)
    room = (31.0 + 5.0 * (post <= 2) - 4.0 * weak - size).clip(0.0, 10.0) / 31.0
    short = (15.0 - 3.0 * weak - rime).clip(0.0, 9.0) / 15.0
    return crowd, room, short, post


def clock(c, w, b, mode="local"):
    if mode not in CLOCKS:
        raise ValueError(mode)
    prior = before(c, w, b)
    if mode == "raw":
        return prior
    crowd, room, short, post = demand(c, w, b, prior)
    active = channels.fade((coherent.pressure_at(c) + 43.0) / 17.0)
    pos = np.arange(len(prior)) + 0.5
    i = np.searchsorted((b[:-1, 2] + b[1:, 0]) * 0.5, pos)
    band = (pos >= b[i, 0]) & (pos < b[i, 2])
    # Short groups just before a punctuation mark get first claim on extra time.
    mix = channels.fade((4.45 - post) / 3.35)
    need = (0.35 + 0.57 * mix) * (0.55 * crowd + 0.53 * room) + 0.23 * short
    if mode == "tail":
        need *= mix
    if mode == "short":
        need = 0.31 * short
    v = (band * active) * (0.42 + 0.58 * (pos >= b[i, 1]))
    delta = gaussian_filter1d((need[i].clip(0.0, 0.26) * v), 1.4, mode="nearest")
    local = (prior * (1.0 + delta)).clip(0.31, 2.98)
    if mode in ("uniform", "swap"):
        x = prior.copy()
        if mode == "swap":
            x = (x * (1.0 + gaussian_filter1d(np.roll(need, len(need) // 2)[i] * v, 1.4))).clip(
                0.31, 2.98
            )
        return rhythm.rescale(x, local.sum())
    return local


def prepare(c, s, w, b, mode="local", p=BASE):
    scale = clock(c, w, b, mode)
    u = retime.apply(c, scale)
    t = lingual.project(b, c, scale)
    q = ap.source(u, w, t)
    e = expression.predict(u, w, t)
    x = ap.realize(u, spoken.step(q, p.move), ap.Gains(1.0, 0.0, 0.0, 0.42))
    x = expression.pitch(x, e, p.pitch)
    x, e = pf.phonation(w, t, x, e, p)
    a = pf.settle(body.excitation(x, s, "welt"), w, t, p)
    src = expression.apply(a, e, p.release, p.exhale)
    return u, t, src, scale


def infer(c, s, w, b, mode="local"):
    return budget_test.render(prepare(c, s, w, b, mode)[2], "bands")
