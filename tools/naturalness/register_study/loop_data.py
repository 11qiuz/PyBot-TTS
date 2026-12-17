"""W31a. Observe complete transitions on the development training set only."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import stream, pack, clean
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.render import speech
from . import (
    pulse_audio,
    pulse_text,
    corpus,
    matching,
    extended,
    inflection,
    gestures,
    loops,
    gesture_data,
)
from .freeze import lock

NAME = "loop_data"
ROOT = corpus.CACHE / NAME
INDEX = corpus.DOCS / "loop-counts.json"
LABELS = ("mic", "c0", "r52", "plan")


def verify(record=False):
    return lock(
        NAME,
        {"a": pulse_text.verify()},
        ("loops", "loop_data", "pulse_audio"),
        record=record,
        observed=ROOT.exists(),
        extras=(pulse_audio.INDEX,),
    )


def path(r):
    if r not in matching.train_rows():
        raise ValueError("Enrollment only")
    return ROOT / (r["uid"] + ".npz")


def generate(r):
    if r not in matching.train_rows():
        raise ValueError("No other speakers or partitions")
    c = corpus.load(r, True)
    w, b = extended.plan(r)
    s = r["seed"]
    n, t = gestures.aligned(r, c, w, b, "soft")
    alias = gestures.aligned(r, c, w, b, "bands")[1]
    out = dict(other_span=alias)

    def add(k, y, m, z):
        out[k + "_span"] = z
        out[k + "_curve"] = loops.observe(y, m, k == "mic")
        out[k + "_check"] = loops.observe(y, m, k == "mic", True)
        if k != "mic":
            out[k + "_hash"] = pcm_hash(y)

    add("mic", corpus.reference(r), n, t)
    add("c0", speech(extended.labels(r), s), n, t)
    add("r52", speech(c, s), len(c.voiced), b)
    a, q = pulse_text.build(c, s, w, b)
    y = pulse_text.pf.render(q)
    if not np.array_equal(y, inflection.budget_test.render(q.src, "bands")):
        raise ValueError("Unexpected plan")
    add("plan", y, len(a.anchor.voiced), a.t)
    return out


def load(r, tag, other=False, bands=False):
    label = "check" if other else "curve"
    with np.load(path(r), allow_pickle=False) as f:
        if (str(f["version"]), str(f["source"]), str(f["uid"])) != (tag, r["source"], r["uid"]):
            raise ValueError("Unknown loop data")
        d = {}
        for k in LABELS:
            t = f["other_span"] if bands and k in ("mic", "c0") else f[k + "_span"]
            d[k] = loops.Reading(f[k + "_" + label], t)
        hashes = {k: str(f[k + "_hash"]) for k in LABELS[1:]}
    return d, hashes


def one(job):
    r, tag, report = job
    p = path(r)
    if not report and not p.exists():
        pack(p, version=tag, source=r["source"], uid=r["uid"], **generate(r))
    w, _ = extended.plan(r)
    closed = {q["uid"]: q["pcm"]["r52"] for q in read(gesture_data.INDEX)}
    counts = {}
    for other in (False, True):
        obs, hashes = load(r, tag, other)
        for k, z in obs.items():
            n = len(z.curve)
            if z.curve.shape != (n, loops.WIDTH) or not np.isfinite(z.curve).all():
                raise ValueError("Invalid feature grid")
            ix, at = loops.runs(w, z.span, n)
            counts[k] = int(np.count_nonzero(at[ix + 1] - at[ix] >= 6))
    if hashes["r52"] != closed[r["uid"]]:
        raise ValueError("Old synthesis changed")
    clean()
    return dict(version=tag, uid=r["uid"], pcm=hashes, counts=counts, runs=len(ix))


def run(tag, workers, report):
    records = []
    for z in stream(one, [(r, tag, report) for r in matching.train_rows()], workers):
        print(z["uid"], z["runs"], flush=True)
        records.append(z)
    x = dict(version=tag, items=records, example=loops.example())
    if not report and not INDEX.exists():
        save(INDEX, x)
    if read(INDEX) != x:
        raise ValueError("Changed loop data")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
