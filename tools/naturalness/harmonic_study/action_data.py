"""W47a. Fit targets from open enrollment syllables. No validation or probe here."""

from __future__ import annotations
import argparse
from dataclasses import fields
import numpy as np
from ..c0_dynamics.control import stream, pack, clean
from ..c0_dynamics.corpus import read, fingerprint
from ..c0_dynamics.excitation import prepare
from ..register_study import extended
from . import study as st, gesture as gs, mixture as m, paired

NAME = "action_data"
INDEX = st.DOCS / (NAME + ".json")


def tag(record=False):
    return st.lock(
        NAME,
        ("performance", "landmarks", "checks", "gesture", "action_data", "mixture", "paired"),
        record,
        (st.DOCS / "skeleton.json",),
    )


def pool():
    return [r for r in st.panel() if r["part"] in ("enroll", "more")]


def path(r):
    if r not in pool():
        raise ValueError("Training set only")
    return st.CACHE / NAME / (r["uid"] + ".npz")


def generate(r):
    info = st.utterance(r)
    a = m.setup(*info)
    x = gs.inputs(a)
    z = paired.pair(r, a, info[0], secondary=False)
    raw = extended.labels(r)
    ref = (
        np.rint(np.interp(a.stage.t - 0.5, np.arange(len(a.want)), z.primary) + 0.5)
        .astype(int)
        .clip(0, z.count)
    )
    y, weight = gs.describe(prepare(raw, r["seed"]), ref)
    # Coarse alignment lacks timing information if the text plan has no separate consonant.
    weight[a.stage.t[:, 0] == a.stage.t[:, 1], 0] = 0.0
    return x, y, weight


def load(r, token):
    with np.load(path(r), allow_pickle=False) as z:
        if str(z["version"]) != token or str(z["uid"]) != r["uid"]:
            raise ValueError("Incorrect enrollment")
        q = gs.Actions(**{f.name: z[f.name] for f in fields(gs.Actions)})
        y, w = z["y"], z["confidence"]
        if (
            y.shape != q.native.shape
            or not np.isfinite(y).all()
            or not np.all((w >= 0) & (w <= 1.000001))
        ):
            raise ValueError("Bad labels")
    return q, y, w


def training():
    index = read(INDEX)
    if tag() != index["version"] or len(pool()) != 36:
        raise ValueError("Changed source")
    out = []
    for r in pool():
        if fingerprint(path(r)) != index["files"][r["uid"]]["sha256"]:
            raise ValueError("Changed data")
        out.append(load(r, index["version"]))
    return out


def one(job):
    r, t, check = job
    p = path(r)
    if not p.exists() and not check:
        d, y, w = generate(r)
        pack(p, **vars(d), y=y, confidence=w, version=t, uid=r["uid"])
    d, y, w = load(r, t)
    clean()
    return r["uid"], dict(
        length=len(y),
        starts=int(d.start.sum()),
        sha256=fingerprint(p),
        features=d.features().shape[1],
    )


def run(t, workers, check):
    table = {}
    for key, val in stream(one, [(r, t, check) for r in pool()], workers):
        table[key] = val
        print(key, val["length"], flush=True)
    count = sum(q["length"] for q in table.values())
    if count != 1043:
        raise ValueError("Unexpected number of syllables")
    clauses = sum(q["starts"] for q in table.values())
    print(count, clauses, flush=True)
    st.preserve(INDEX, dict(version=t, syllables=count, clauses=clauses, files=table))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    t = tag(args.task == "record")
    print(t, flush=True)
    if args.task in ("run", "report"):
        run(t, args.workers, args.task == "report")
