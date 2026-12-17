"""W41d. Check the information limit with a nonlinear, non-neural estimator."""

from __future__ import annotations
import argparse
from functools import lru_cache
import numpy as np
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.corpus import read, save
from ..c0_prediction import trees
from . import (
    corpus,
    matching,
    work_probe as wp,
    work_fit as wf0,
    workform as wf,
    open_controls,
    acoustic_level as al,
    stats,
)
from .freeze import lock

NAME = "level_fit"
ROOT = corpus.CACHE / NAME
INDEX = corpus.DOCS / (NAME + ".json")
MODEL = corpus.DOCS / "pressure-trees.json"
MAIN = tuple(
    (a, b, k)
    for a, b in (
        ("context", "static"),
        ("context", "states"),
        ("context", "central"),
        ("context", "floor"),
        ("integral", "context"),
        ("integral", "smooth"),
        ("integral", "work"),
        ("clipped", "integral"),
        ("colored", "integral"),
    )
    for k in ("level", "delta", "edge", "weak")
)


def verify(record=False):
    return lock(
        NAME,
        {"a": wp.verify()},
        ("acoustic_level", "level_fit"),
        extras=(
            wp.CASES,
            corpus.DOCS / "work_probe_bands.json",
            corpus.DOCS / "work_probe_events.json",
            corpus.HERE.parent / "c0_prediction" / "trees.py",
        ),
        record=record,
        observed=ROOT.exists() or MODEL.exists(),
    )


def path(key):
    if key not in al.METHODS:
        raise ValueError("Unknown tree")
    return ROOT / (key + ".npz")


@lru_cache(maxsize=1)
def training():
    return [wf0.sample(r)[:2] for r in matching.train_rows()]


def make(job):
    tag, key, mode = job
    p = path(key)
    if mode == "retrain" or (mode == "run" and not p.exists()):
        inputs = [al.frames(x, y, key) for x, y in training()]
        columns = np.vstack([f[0] for f in inputs])
        goals = np.concatenate([f[1] for f in inputs])
        del inputs
        model = trees.fit(columns, goals, np.ones(len(goals)), steps=170, leaves=23)
        if not p.exists():
            model.write(p, tag)
        copy = trees.read(p, tag)
        for k in trees.KEYS:
            if not np.array_equal(getattr(copy, k), getattr(model, k)):
                raise ValueError("Training changed")
    m = trees.read(p, tag)
    clean()
    return key, dict(columns=m.columns, digest=trees.checksum(p))


@lru_cache(maxsize=1)
def load():
    record = read(MODEL)
    bank = {}
    for k, d in record["trees"].items():
        p = path(k)
        if d["digest"] != trees.checksum(p):
            raise ValueError("Different tree")
        bank[k] = trees.read(p, record["version"])
    if list(bank) != list(al.METHODS):
        raise ValueError("Unknown bank")
    return bank


def test(job):
    r, tag, mode = job
    uid = r["uid"]
    if r["part"] != "probe":
        raise ValueError("Invalid study")
    p = ROOT / (uid + ".json")
    if mode in ("check", "retrain") or (mode == "run" and not p.exists()):
        c = open_controls.load(r)
        x = wf.input_shape(c.log_env, c.voiced)
        goals = wf.target(c)
        arms = al.readings(x, load())
        arms["work"] = wf.estimate(x, wf0.load())["work"]
        scores = {k: wf0.errors(a, goals, c.voiced) for k, a in arms.items()}
        item = dict(
            uid=uid, sp=r["sp"], part=r["part"], source=r["source"], version=tag, scores=scores
        )
        if not p.exists():
            save(p, item)
        if read(p) != item:
            raise ValueError("Changed scores")
    out = read(p)
    if (out["version"], out["uid"], out["source"]) != (tag, uid, r["source"]):
        raise ValueError("Score cache")
    clean()
    return out


def run(tag, workers, mode):
    commands = [(tag, k, mode) for k in al.METHODS]
    bank = {}
    for key, details in stream(make, commands, workers):
        print(key, details["columns"], flush=True)
        bank[key] = details
    spec = dict(version=tag, trees=bank, ids=[t["uid"] for t in matching.train_rows()])
    if mode in ("run", "retrain") and not MODEL.exists():
        save(MODEL, spec)
    if read(MODEL) != spec:
        raise ValueError("Training identity")
    speakers = corpus.VOICES[:3]
    cases = [(r, tag, mode) for sp in speakers for r in corpus.rows("probe", sp)]
    rows = list(stream(test, cases, workers))
    groups = {sp: stats.describe([u for u in rows if u["sp"] == sp], MAIN) for sp in speakers}
    stats.export(NAME, rows, dict(version=tag, speakers=groups))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report", "check", "retrain"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task not in ("record", "verify"):
        run(tag, a.workers, a.task)
