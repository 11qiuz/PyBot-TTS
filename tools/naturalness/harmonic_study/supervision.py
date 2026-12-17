"""W45a. Estimate W44 training coordinates from the original 36 enrollment scripts only."""

from __future__ import annotations
from dataclasses import fields
import argparse
import numpy as np
from ..c0_dynamics.control import pack, stream, clean
from ..c0_dynamics.corpus import fingerprint
from . import study as st, mixture as m, landmarks as lm, features as ft, paired

NAME = "supervision"
HEADER = st.DOCS / (NAME + ".json")


def train():
    return [r for r in st.panel() if r["part"] in ("enroll", "more")]


def tag(record=False):
    return st.lock(
        NAME,
        ("landmarks", "mixture", "checks", "paired", "features", "supervision"),
        record,
        (st.DOCS / "hint.json", st.DOCS / "hint-lock.json"),
    )


def path(r):
    if r not in train():
        raise ValueError("Only training scripts")
    return st.CACHE / NAME / (r["uid"] + ".npz")


def data(r, token):
    with np.load(path(r), allow_pickle=False) as z:
        if str(z["version"]) != token or str(z["uid"]) != r["uid"]:
            raise ValueError("Stale teaching data")
        design = ft.Design(**{f.name: z[f.name] for f in fields(ft.Design)})
        y = z["y"]
        if y.shape != (len(design.const), ft.NUM) or not np.isfinite(y).all():
            raise ValueError("Malformed labels")
        return design, y


def one(job):
    r, token, report = job
    p = path(r)
    if not p.exists() and not report:
        info = st.utterance(r)
        a = m.setup(*info)
        g = lm.grid(a.stage.t, len(a.want))
        d = ft.design(a, g)
        # Labels enter only after all explanatory variables have been computed.
        supervision = paired.pair(r, a, info[0], secondary=False)
        y = lm.fit(g, supervision.delta, supervision.weight)
        pack(p, version=token, uid=r["uid"], y=y, **vars(d))
    design, y = data(r, token)
    clean()
    return r["uid"], dict(
        knots=len(y), sha256=fingerprint(p), shape=design.matrix("context").shape[1]
    )


def run(token, workers, report):
    if len(train()) != 36:
        raise ValueError("Incorrect corpus")
    out = {}
    for k, z in stream(one, [(r, token, report) for r in train()], workers):
        print(k, z["knots"], flush=True)
        out[k] = z
    count = sum(v["knots"] for v in out.values())
    print(count, flush=True)
    st.preserve(HEADER, dict(version=token, files=out, knots=count))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        run(t, a.workers, a.task == "report")
