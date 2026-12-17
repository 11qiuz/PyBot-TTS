"""Fit speaker sensors on 221 C0 resyntheses. No speech model uses the learned discriminants."""

from __future__ import annotations
import argparse
from functools import lru_cache
import numpy as np
from ..c0_dynamics.control import clean, pack, stream
from ..c0_dynamics.corpus import read, save, fingerprint
from ..c0_dynamics.render import speech
from ..c0_dynamics.public import pcm_hash
from . import corpus, listener as lsn

FILE = corpus.DOCS / "listener-model.npz"
INDEX = corpus.DOCS / "listener-model.json"


def learn(r):
    c = lsn.inputs(r)
    y = speech(c, r["seed"])
    d = lsn.read(y)
    m = lsn.select(d)
    v = lsn.vector(d, m)
    clean()
    return (r["sp"], v), dict(
        uid=r["uid"], source=r["source"], sp=r["sp"], c0=pcm_hash(y), n=int(m.sum())
    )


def create(workers):
    cases = lsn.rows("train")
    if len(cases) != 221 or len({r["source"] for r in cases}) != len(cases):
        raise ValueError("Training changed")
    data, manifest = zip(*stream(learn, cases, workers))
    models = lsn.train(data)
    out = {
        k + "_" + q: getattr(a, q)
        for k, a in models.items()
        for q in lsn.Judge.__dataclass_fields__
    }
    if not FILE.exists():
        pack(FILE, **out)
    with np.load(FILE, allow_pickle=False) as f:
        if set(f.files) != set(out) or any(
            not np.allclose(f[k], v, rtol=1.0e-9, atol=1.0e-11) for k, v in out.items()
        ):
            raise ValueError("Different speaker model")
    z = dict(sha256=fingerprint(FILE), labels=list(lsn.SPEAKERS), samples=list(manifest))
    if not INDEX.exists():
        save(INDEX, z)
    if read(INDEX) != z:
        raise ValueError("Altered metadata")
    print(len(data), z["sha256"])


@lru_cache(maxsize=1)
def load():
    z = read(INDEX)
    if (
        z["sha256"] != fingerprint(FILE)
        or z["labels"] != list(lsn.SPEAKERS)
        or [r["source"] for r in z["samples"]] != [r["source"] for r in lsn.rows("train")]
    ):
        raise ValueError("Sensor inputs changed")
    with np.load(FILE, allow_pickle=False) as f:
        return {
            k: lsn.Judge(**{q: f[k + "_" + q] for q in lsn.Judge.__dataclass_fields__})
            for k in lsn.UNITS
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    create(p.parse_args().workers)
