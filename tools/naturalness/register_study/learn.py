"""Paired spectral transport calibration, using 12 registration transcripts exclusively."""

from __future__ import annotations
from functools import lru_cache
from dataclasses import fields
import numpy as np
from ..c0_dynamics.control import pack, stream
from ..c0_dynamics.corpus import save, read, digest
from . import corpus, body, shadows, transport, open_controls

MODEL = corpus.DOCS / "field-welt.npz"
META = corpus.DOCS / "field-welt.json"
GROUPS = (("source", 0.0, False), ("midpoint", 0.5, False), ("context", 0.5, True))
KEYS = tuple(f.name for f in fields(transport.Field))


def collect(r):
    if r["sp"] != "welt" or r["part"] != "enroll":
        raise ValueError("Only enrollment pairs allowed")
    t = body.control(corpus.load(r), "welt")
    a = open_controls.load(r)
    p = shadows.align(a, t)
    obs = transport.encode(t.log_env)[p.index]
    goal = transport.encode(a.log_env)
    cond = transport.context(t)[p.index]
    uv = (transport.active(t)[p.index] > -33) & (transport.active(a) > -33)
    keep = p.valid & uv
    # Attenuate repeated source centers and imperfect alignments.
    repeats = np.bincount(p.index, minlength=len(t.voiced))[p.index]
    dist = np.linalg.norm(goal - obs, axis=1)
    weights = (1.0 / repeats) / (1.0 + (dist / 10.0) ** 2)
    return (
        obs[keep],
        goal[keep],
        cond[keep],
        weights[keep],
        a.voiced[keep],
        dict(uid=r["uid"], retained=int(keep.sum()), voiced=int(np.sum(keep & a.voiced)), **p.info),
    )


def train(data):
    x, y, f, w, v = [np.concatenate([item[i] for item in data]) for i in range(5)]
    out = {}
    for name, theta, conditional in GROUPS:
        for flag in (True, False):
            k = v == flag
            out[name, flag] = transport.fit(x[k], y[k], f[k], w[k], theta, conditional)
    return out


def flatten(models):
    return {
        f"{k}_{int(flag)}_{s}": np.asarray(getattr(m, s), dtype="<f8")
        for (k, flag), m in models.items()
        for s in KEYS
    }


@lru_cache(maxsize=1)
def load():
    meta = read(META)
    if meta["enrollment"] != [r["source"] for r in corpus.rows("enroll", "welt")]:
        raise ValueError("Unknown calibration data")
    out = {}
    with np.load(MODEL, allow_pickle=False) as f:
        for k, _, _ in GROUPS:
            for b in (True, False):
                h = {name: f[f"{k}_{int(b)}_{name}"] for name in KEYS}
                h["fraction"] = float(h["fraction"])
                out[k, b] = transport.Field(**h)
        if (
            set(flatten(out)) != set(f.files)
            or digest("".join(k + f[k].tobytes().hex() for k in sorted(f.files))) != meta["digest"]
        ):
            raise ValueError("Unregistered model fields")
    return out


def run():
    rows = corpus.rows("enroll", "welt")
    data = list(stream(collect, rows, 3))
    model = train(data)
    payload = flatten(model)
    tag = digest("".join(k + payload[k].tobytes().hex() for k in sorted(payload)))
    details = dict(enrollment=[r["source"] for r in rows], frames=[r[-1] for r in data], digest=tag)
    if not MODEL.exists():
        pack(MODEL, **payload)
    if not META.exists():
        save(META, details)
    if read(META) != details:
        raise ValueError("Paired calibration changed")
    check = flatten(load())
    if any(not np.array_equal(check[k], v) for k, v in payload.items()):
        raise ValueError("Changed coefficients")
    print(tag, sum(len(x[0]) for x in data), sum(x[-1]["voiced"] for x in data))


if __name__ == "__main__":
    run()
