"""W28a. Training-only pairs of rime and onset measurements. No recorded audio retained."""

from __future__ import annotations
import argparse
from dataclasses import fields
import numpy as np
from ..c0_dynamics.control import stream, pack, clean
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.render import speech
from . import (
    gestures as gs,
    recital,
    performance as pf,
    recital_test,
    corpus,
    delivery,
    matching,
    extended,
    body,
    lingual,
)
from .freeze import lock

NAME = "gesture_data"
ROOT = corpus.CACHE / NAME
INDEX = corpus.DOCS / "gesture-counts.json"
LABELS = ("mic", "bands", "events", "r52", "linked", "stage", "local")
FIELDS = tuple(x.name for x in fields(gs.Chart))


def verify(record=False):
    return lock(
        NAME,
        {"a": recital_test.verify()},
        ("gestures", "gesture_data"),
        record=record,
        observed=ROOT.exists(),
    )


def generate(r):
    if r not in matching.train_rows():
        raise ValueError("Training only")
    c = corpus.load(r, True)
    w, b = extended.plan(r)
    s = r["seed"]
    out = {}
    for label, method in (("mic", "soft"), ("bands", "bands"), ("events", "events")):
        out[label] = gs.reference(r, c, w, b, method=method)
    hashes = {}

    def add(k, y, n, t):
        out[k] = gs.chart(y, n, w, t)
        hashes[k] = pcm_hash(y)

    add("r52", speech(c, s), len(c.voiced), b)
    add(
        "linked",
        delivery.infer(c, s, w, b),
        len(body.control(c, "welt").voiced),
        lingual.project(b, c),
    )
    for label, (u, t, src, _) in [
        ("stage", pf.prepare(c, s, w, b, pf.STAGE)),
        ("local", recital.prepare(c, s, w, b)),
    ]:
        add(label, pf.budget_test.render(src, "bands"), len(u.voiced), t)
    return out, hashes


def path(r):
    if r not in matching.train_rows():
        raise ValueError("Unsupported utterance")
    return ROOT / (r["uid"] + ".npz")


def load(r, tag):
    with np.load(path(r), allow_pickle=False) as f:
        if (str(f["version"]), str(f["source"]), str(f["uid"])) != (tag, r["source"], r["uid"]):
            raise ValueError("Changed pair")
        charts = {k: gs.Chart(**{name: f[k + "_" + name] for name in FIELDS}) for k in LABELS}
        digests = {k: str(f[k + "_hash"]) for k in LABELS[3:]}
    return charts, digests


def one(job):
    r, tag, report = job
    p = path(r)
    if not report and not p.exists():
        charts, hashes = generate(r)
        pack(
            p,
            version=tag,
            source=r["source"],
            uid=r["uid"],
            **{k + "_" + name: getattr(q, name) for k, q in charts.items() for name in FIELDS},
            **{k + "_hash": v for k, v in hashes.items()},
        )
    charts, hashes = load(r, tag)
    w, _ = extended.plan(r)
    keys = {}
    for k, q in charts.items():
        if (
            len(q.note) != len(w)
            or not np.isfinite(q.bands).all()
            or q.bands.shape != (2 * len(w), 1 + gs.SIZE)
        ):
            raise ValueError("Invalid correspondence")
        keys[k] = dict(
            rime=int(q.valid[1::2].sum()), onset=int(q.valid[::2].sum()), pitch=int(q.trusted.sum())
        )
    clean()
    return dict(version=tag, uid=r["uid"], pcm=hashes, counts=keys, syllables=len(w))


def run(tag, workers, report):
    q = []
    for r in stream(one, [(r, tag, report) for r in matching.train_rows()], workers):
        print(r["uid"], r["syllables"], flush=True)
        q.append(r)
    if not report and not INDEX.exists():
        save(INDEX, q)
    if read(INDEX) != q:
        raise ValueError("Changed training set")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
