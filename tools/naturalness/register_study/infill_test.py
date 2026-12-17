"""W35b. Insert only new glottal closures in small interruptions."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.corpus import read
from . import (
    corpus,
    drop_test,
    loops as lp,
    gestures,
    interruptions as ig,
    pulse_text,
    infill as fi,
    spoken_test,
    performance_test,
    stats,
)
from .freeze import lock

NAME = "infill_test"
ROOT = corpus.CACHE / NAME
GLOBAL = (
    "bands_joint",
    "events_joint",
    "err_shape",
    "err_f50",
    "low_harmonic",
    "periodicity",
    "err_gap",
    "reader_motion",
    "reader_spread",
)
PRIMARY = tuple((k, "base", m) for k in ("both", "soft", "stop", "air") for m in GLOBAL)
EXTRA = tuple(
    (k, "base", m)
    for k in fi.TRIALS
    if k != "base"
    for m in GLOBAL
    if (k, "base", m) not in PRIMARY
)
LOCAL = (
    "err_width",
    "err_cycle",
    "err_valley",
    "err_edge_low",
    "err_edge",
    "err_fast",
    "err_low",
    "err_energy",
    "err_notch",
)
FOCUS = tuple(
    ("both", b, m)
    for b in (
        "base",
        "air",
        "constant",
        "extra",
        "shuffle",
        "straight",
        "ambient",
        "source",
        "gentle",
    )
    for m in LOCAL
)
MORE = tuple(
    (k, "base", m)
    for k in fi.TRIALS
    if k != "base"
    for m in LOCAL
    + (
        "width",
        "cycle",
        "valley",
        "edge_low",
        "edge",
        "fast",
        "low",
        "energy",
        "notch",
        "err_bass",
        "err_drop",
        "err_voice",
        "err_total",
    )
    if (k, "base", m) not in FOCUS
)


def verify(record=False):
    return lock(
        NAME,
        {"a": drop_test.verify()},
        ("infill", "infill_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(drop_test.FILE,),
    )


def joints(w, t, n, sites):
    _, m = lp.runs(w, t, n)
    return {
        d.index: (m[d.index - 1], m[d.index]) for d in sites if m[d.index] - m[d.index - 1] >= 3
    }


def calculate(x, mark):
    return {j: ig.features(x, *v) for j, v in mark.items()}


def refs(r, c, w, b, items):
    y = corpus.reference(r)
    result = []
    for key in ("bands", "events"):
        n, t = gestures.aligned(r, c, w, b, key)
        result.append(calculate(lp.observe(y, n, True, key == "events"), joints(w, t, n, items)))
    return result


def compare(ref, values):
    rows = []
    for j, a in ref.items():
        b = values[j]
        row = {}
        for k, t in a.items():
            row[k] = b[k]
            row["goal_" + k] = t
            row["err_" + k] = abs(b[k] - t)
        rows.append(row)
    return {k: float(np.mean([d[k] for d in rows])) for k in rows[0]}


def readings(c, s, w, b):
    a, q = pulse_text.build(c, s, w, b)
    h = fi.prepare(q, w, a.t)
    for key, p in fi.TRIALS.items():
        g = fi.apply(h, p)
        m = np.searchsorted(g.t, q.t)
        for k in fi.Piece.__annotations__:
            if not np.array_equal(getattr(g, k)[m], getattr(q, k)):
                raise ValueError("An existing glottal event changed")
        y = fi.pf.render(g)
        yield key, y, a.anchor, a.t, a.scale, h.items


def measured(r, tag, make):
    extra = {}
    counts = {}

    def capture(c, s, w, b, anchor, t):
        targets = None
        for k, y, u, m, a, items in make(c, s, w, b):
            if targets is None:
                targets = refs(r, c, w, b, items)
            marks = joints(w, m, len(u.voiced), items)
            for i, ref in enumerate(targets):
                x = lp.observe(y, len(u.voiced), False, bool(i))
                values = calculate(x, marks)
                for family in ("all", "soft", "stop"):
                    key = family + ("_wide" if i else "")
                    group = [
                        d.index
                        for d in items
                        if family == "all" or (family == "stop") == (d.family == "stop")
                    ]
                    base = {j: v for j, v in ref.items() if j in group}
                    if not base:
                        continue
                    if counts.setdefault(key, len(base)) != len(base):
                        raise ValueError("Changed focus")
                    extra.setdefault(key, {})[k] = compare(base, values)
            yield k, y, u, m, a, [[d.index, d.first, d.end] for d in items]

    out = performance_test.study_line(r, tag, capture)
    out.update(joints=extra, counts=counts)
    return out


def measure(r, tag):
    return measured(r, tag, readings)


def analyze(tag, part, name, main=FOCUS, other=MORE):
    groups = {}
    counts = {}
    for r in spoken_test.rows(part):
        z = read(corpus.CACHE / name / (r["uid"] + ".json"))
        for k, v in z["joints"].items():
            groups.setdefault(k, []).append(
                dict(uid=r["uid"], sp=r["sp"], part=r["part"], scores=v)
            )
            counts.setdefault(k, {})[r["uid"]] = z["counts"][k]
    for key, rows in groups.items():
        d = stats.describe(rows, main, other)
        stats.export(name + "_" + key, rows, dict(version=tag, contacts=counts[key], **d))
        print(name, key, len(rows), sum(counts[key].values()))


def run(tag, workers, report, part="probe", name=NAME):
    if (part == "probe") != (name == NAME):
        raise ValueError("Separate registration required")
    spoken_test.study(tag, workers, report, part, name, measure, PRIMARY, EXTRA)
    analyze(tag, part, name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
