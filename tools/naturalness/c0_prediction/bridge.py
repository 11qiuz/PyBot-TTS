"""Test whether a weighted first period moment carries the apparent pitch cost."""

from __future__ import annotations
import argparse
import numpy as np

from ..c0_dynamics.aperture import Target
from ..c0_dynamics.coherence import interior
from ..c0_dynamics.control import clean, load, select
from ..c0_dynamics.corpus import read, save, reference
from ..c0_dynamics.paired import collect
from ..c0_dynamics.pulse_study import CONFIG
from ..c0_dynamics.readout import rms
from . import depth, labels, moments, pitch_readout, support
from .corpus import CACHE, DOCS, rows
from .evaluation import compare, measure, transform
from .registry import lock
from .support import aggregate, nearest, match_size, replace_r
from .synth import Renderer

ROOT = CACHE / "bridge-study"
MAIN = (
    ("joint", "anchor", "cm_lost"),
    ("joint", "anchor", "cm_extra"),
    ("joint", "anchor", "cm_gross"),
    ("joint", "anchor", "cm_mismatch"),
    ("joint", "anchor", "ac_mismatch"),
    ("preserve", "blend", "cm_lost"),
    ("preserve", "blend", "cm_mismatch"),
    ("preserve", "blend", "ac_mismatch"),
    ("preserve", "blend", "repeat1"),
    ("scalar", "position", "cm_lost"),
    ("oracle", "joint", "cm_mismatch"),
    ("oracle", "reverse", "cm_mismatch"),
    ("oracle", "real_r", "cm_mismatch"),
    ("oracle", "joint", "ac_mismatch"),
    ("direct", "joint", "goal"),
    ("direct", "joint", "cm_mismatch"),
    ("direct", "joint", "repeat1"),
    ("direct", "anchor", "cm_lost"),
)
EXTRA = (
    ("preserve", "joint"),
    ("preserve", "anchor"),
    ("preserve", "flat"),
    ("flat", "blend"),
    ("position", "anchor"),
    ("real_r", "joint"),
    ("blend", "joint"),
    ("scalar", "joint"),
    ("direct", "preserve"),
    ("real_r", "both"),
    ("direct", "oracle"),
    ("joint", "base"),
    ("anchor", "base"),
)


def verify(record=False):
    return lock(
        "bridge",
        (
            "labels",
            "features",
            "depth",
            "evaluation",
            "moments",
            "synth",
            "pitch_readout",
            "support",
            "bridge",
        ),
        record=record,
        observed=ROOT.exists() or any(labels.path(r).exists() for r in rows("bridge")),
        extra=(DOCS / "controls-lock.json",),
        models=depth.files() + moments.files() + support.files(),
    )


def tests(engine, direct, w):
    base = engine.own
    target = engine.estimate
    r = target.first
    x = base.first
    keep = nearest(r, w, aggregate(x, w))
    unit = np.full_like(w, 1.0 / w.shape[1])
    yield "anchor", Target(target.db, x, base.second)
    yield "joint", target
    yield "position", replace_r(target, x)
    yield "preserve", replace_r(target, keep)
    yield "blend", replace_r(target, match_size(x, r, keep))
    yield "scalar", replace_r(target, nearest(x, w, aggregate(r, w)))
    yield "flat", replace_r(target, nearest(r, unit, aggregate(x, unit)))
    yield "direct", replace_r(target, nearest(r, w, direct))


def oracle(engine, t, w):
    target = engine.estimate
    z = aggregate(t.first, w)
    flipped = transform(z, engine.q.core.analysis.voiced, "reverse")
    yield "oracle", replace_r(target, nearest(target.first, w, z))
    yield "reverse", replace_r(target, nearest(target.first, w, flipped))
    yield "real_r", replace_r(target, t.first)
    yield "both", Target(target.db, t.first, t.second)


def path(r):
    return ROOT / (r["uid"] + ".json")


def one(job):
    r, tag = job
    pilot = r["fold"] == "pilot"
    if not pilot and r["fold"] != "bridge":
        raise ValueError("Unknown pitch block")
    dest = path(r)
    if not pilot and dest.exists():
        item = read(dest)
        if (item["version"], item["source"], item["sp"], item["uid"]) != (
            tag,
            r["source"],
            r["sp"],
            r["uid"],
        ):
            raise ValueError("Stale pitch results")
        return item
    c = load(r)
    engine = Renderer(c, r["seed"], r["sp"])
    q = engine.q
    direct, w = support.estimate(c, r["sp"])
    targets = dict(base=engine.own)
    waves = dict(base=q.core.output.normalized)

    def synthesize(items):
        for k, v in items:
            targets[k] = v
            waves[k] = q.solve(v, engine.m, CONFIG)[0]

    synthesize(tests(engine, direct, w))
    if not pilot:
        labels.analyze(r)
    t, m = labels.fetch(r)
    synthesize(oracle(engine, t, w))
    if len(waves) != 13:
        raise ValueError("Incomplete projection trials")
    item = measure(r, c, q, waves, t, m)
    valid = interior(c)
    ix = np.flatnonzero(valid)
    active = valid[::2]
    truth = pitch_readout.read(reference(r), ix, 0)
    desired = aggregate(t.first, w)
    for k, y in waves.items():
        out = item["scores"][k]
        out.update(pitch_readout.compare(truth, pitch_readout.read(y, ix, engine.origin)))
        if abs(out["cm_far"] - out["pitch_far"]) > 1.0e-10:
            raise ValueError("Gross/missing partition does not reproduce old score")
        goal = aggregate(targets[k].first, w)
        emitted = aggregate(q.core.analysis.encode(y).first, w)
        out["goal"] = rms((goal - desired)[active])
        out["achieved"] = rms((emitted - desired)[active])
        out["realization"] = rms((emitted - goal)[active])
        out["support_bias"] = float((emitted - desired)[active].mean())
        out["r_displacement"] = rms((targets[k].first - engine.own.first)[active])
    a, b = (item["scores"][k]["r_displacement"] for k in ("preserve", "blend"))
    if abs(a - b) > 1.0e-9:
        raise ValueError("Unequal intervention size")
    item.update(version=tag, human={k: pitch_readout.quality(v) for k, v in truth.items()})
    clean()
    if not pilot:
        save(dest, item)
    return item


def report(records, tag):
    human = {
        k: {
            name: float(np.mean([r["human"][k][name] for r in records]))
            for name in ("missing", "strength")
        }
        for k in ("cm", "ac")
    }
    compare("bridge", records, tag, MAIN, EXTRA, metadata=human)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("pilot", "record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.task == "pilot":
        rec = one((select(["pilot"])[0], "pilot"))
        for label, z in rec["scores"].items():
            print(
                label,
                np.round(
                    [
                        z[k]
                        for k in (
                            "goal",
                            "achieved",
                            "cm_lost",
                            "cm_extra",
                            "ac_mismatch",
                            "repeat1",
                        )
                    ],
                    4,
                ),
            )
    else:
        tag = verify(args.task == "record")
        print(tag, flush=True)
        if args.task in ("run", "report"):
            items = rows("bridge")
            if args.task == "report" and not all(path(r).exists() for r in items):
                raise ValueError("Missing trials")
            report(collect([(r, tag) for r in items], args.workers, one), tag)
