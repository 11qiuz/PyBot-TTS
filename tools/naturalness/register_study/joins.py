"""Separate an internal rime change from the ordinary dynamics at the same location."""

from __future__ import annotations
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from ..c0_dynamics.control import DB, level
from . import (
    matching,
    extended,
    lingual,
    body,
    corpus,
    acoustic_path as ap,
    loops,
    inflection,
    path_fit,
    budget_test,
)

MIN = 5
STAGES = ("reader", "calibrated", "plan", "mic")
CODES = (
    "speed",
    "corner",
    "loud",
    "hole",
    "vuv",
    "air",
    "f0",
    "slope",
    "wave",
    "peak",
    "drop",
    "repeat",
    "pulse",
)


def words():
    out = []
    for i, r in enumerate(matching.train_rows()):
        w, b = extended.plan(r)
        for j, t in enumerate(w):
            length = t["b"] - t["m"]
            k = t["seam"] - t["m"]
            if (t["seam"] >= 0) != (t["head"] != t["tail"]):
                raise ValueError("Ambiguous cut")
            if length < 2 * MIN + 1 or (k >= 0 and min(k, length - 1 - k) < MIN):
                continue
            out.append(dict(t, i=i, j=j, length=length, q=k / (length - 1) if k >= 0 else -1.0))
    return out


def cost(a, b):
    if (
        a["rime"] != b["rime"]
        or abs(a["length"] - b["length"]) > 6
        or ((a["pause"] >= 30) != (b["pause"] >= 30))
    ):
        return 1e5
    return (
        0.28 * abs(a["length"] - b["length"])
        + 0.9 * (a["tone"] != b["tone"])
        + 0.45 * (a["light"] != b["light"])
        + 0.5 * (a["word_end"] != b["word_end"])
        + 0.65 * (a["onset"] != b["onset"])
        + 0.43 * abs(a["strength"] - b["strength"])
    )


def pairs(data):
    actual = [x for x in data if x["q"] >= 0]
    whole = [x for x in data if x["q"] < 0]
    d = np.array([[cost(a, b) for b in whole] for a in actual])
    left, r = linear_sum_assignment(d)
    return [(actual[i], whole[j]) for i, j in zip(left, r, strict=True) if d[i, j] < 1e4]


def instruments(c, y, real=False):
    shape = c.log_env @ ap.ENCODE / DB
    db = level(c.log_env) / DB
    n = len(c.voiced)
    h = np.flatnonzero(c.voiced)
    f = np.interp(np.arange(n), h, 12 * np.log2(c.f0_hz[h] / 100))
    if y is None:
        z = np.zeros((n, 10))
    else:
        z = loops.observe(y, n, real=real) * 10
    return shape, db, c.voiced, c.bap, f, z


def distances(measure, at):
    shape, db, v, bap, f, z = measure
    center = round(at)
    if center < 3 or center + 3 >= len(v):
        raise ValueError("Invalid cut margin")

    def cross(m, offset=1):
        x = np.arange(center - 1, center + 2)
        return m[x - offset], m[x], m[x + offset]

    def mean(m):
        return np.mean(np.abs(m)) if m.ndim == 1 else np.mean(np.linalg.norm(m, axis=-1))

    a, x, b = cross(shape)
    speed = mean(b - a)
    corner = mean(b + a - 2 * x)
    a, x, b = cross(db, 2)
    loud = mean(b - a)
    hole = np.mean(0.5 * (b + a) - x)
    a, x, b = cross(v, 2)
    anychange = float(np.any((b != x) | (a != x)))
    a, x, b = cross(bap)
    air = mean(b - a)
    a, x, b = cross(f)
    f0 = mean(b - a)
    slope = mean(b + a - 2 * x)
    a, x, b = cross(z, 2)
    d = b[:, :8] - a[:, :8]
    d -= d.mean(1, keepdims=True)
    wave = mean(d) / np.sqrt(8.0)
    peak = np.max(np.sqrt(np.mean(d**2, axis=1)))
    drop = np.mean(0.5 * (a[:, 8] + b[:, 8]) - x[:, 8])
    repeat = mean(b[:, 9] - a[:, 9]) / 33
    pulse = np.mean(x[:, 9]) / 33
    return np.array(
        [speed, corner, loud, hole, anychange, air, f0, slope, wave, peak, drop, repeat, pulse]
    )


def extract(i, sites):
    r = matching.train_rows()[i]
    w, b = extended.plan(r)
    c = corpus.load(r, True)
    ref = extended.labels(r)
    u = lingual.frozen().plan(r["text"])
    if lingual.summary(u) != w or not np.array_equal(lingual.spans(c, u), b):
        raise ValueError("Planner changed")
    a = inflection.initialize(c, r["seed"], w, b)
    t, src = a.t, inflection.adjusted(a, w, inflection.TRIALS["base"])
    from ..c0_dynamics.render import speech

    by = [
        instruments(u.control, None),
        instruments(c, speech(c, r["seed"])),
        instruments(src.control, budget_test.render(src, "bands")),
        instruments(ref, corpus.reference(r), True),
    ]
    at = path_fit.load(r).ref_at
    size = len(body.control(c, "welt").voiced)
    if size != len(at):
        raise ValueError("Different timing")
    spans = [np.array(u.spans), b, t, lingual.project(b, c)]
    data = {}
    for code, j, q in sites:
        centers = []
        for m in spans:
            left, h = m[j, 1:]
            centers.append(float(left + q * max(0, h - left - 1)))
        centers[-1] = float(np.interp(centers[-1], np.arange(size), at))
        x = []
        for center, table in zip(centers, by, strict=True):
            z = distances(table, center)
            f = 0.5 * (distances(table, center - 3) + distances(table, center + 3))
            x.append(np.concatenate((z, z - f)))
        data[code] = dict(centers=centers, x=np.stack(x).tolist())
    return data


def batch(linked):
    buckets = defaultdict(list)
    for index, (a, b) in enumerate(linked):
        for pos, row in enumerate((a, b)):
            buckets[row["i"]].append((str(2 * index + pos), row["j"], a["q"]))
    return dict(buckets)
