"""W51a. Per-utterance normal equations. Keep no speech trajectories in this estimator."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import pack, stream, clean
from ..c0_dynamics.excitation import prepare
from ..c0_dynamics.corpus import fingerprint
from ..register_study import extended
from . import study as st, mixture as m, supervision, paired, facets as fc, flow

NAME = "flow_data"
INDEX = st.DOCS / (NAME + ".json")


def tag(record=False):
    return st.lock(
        NAME,
        (
            "flow",
            "flow_data",
            "facets",
            "gesture",
            "performance",
            "paired",
            "supervision",
            "landmarks",
            "checks",
            "mixture",
        ),
        record,
        (st.DOCS / "carve.json",),
    )


def path(r):
    if r not in supervision.train():
        raise ValueError("Training only")
    return st.CACHE / NAME / (r["uid"] + ".npz")


def read_case(r, token):
    with np.load(path(r), allow_pickle=False) as f:
        if str(f["uid"]) != r["uid"] or str(f["version"]) != token:
            raise ValueError("Stale model input")
        result = {
            k: f[k] for k in ("mean", "cuts", "gram", "cross", "target", "frames", "sum_weight")
        }
    g = result["gram"]
    if (
        g.shape != (int(result["cuts"][-1]),) * 2
        or not np.isfinite(g).all()
        or not np.allclose(g, g.T)
    ):
        raise ValueError("Invalid sufficient statistics")
    return result


def collect(a, other, position, x, cuts):
    ctl = fc.design(a.plan, other, position)
    w = ctl.support
    if w.sum() < 4.0:
        raise ValueError("Unusable line")
    y = flow.analysis(ctl.blocks[1] + ctl.blocks[2])
    # Give each text exactly the same mass. All variables are centred within a sentence.
    x = x - flow.average(x, w)
    y = y - flow.average(y, w)
    weight = w[:, None] / w.sum()
    return dict(
        gram=x.T @ (weight * x),
        cross=x.T @ (weight * y),
        target=np.sum(weight * y * y, axis=0),
        mean=ctl.blocks[0, 0],
        cuts=cuts,
        frames=len(w),
        sum_weight=float(w.sum()),
    )


def one(job):
    r, token, report = job
    p = path(r)
    if not p.exists() and not report:
        info = st.utterance(r)
        a = m.setup(*info)
        x, cuts = flow.design(a)
        pos = paired.pair(r, a, info[0], secondary=False).primary
        other = prepare(extended.labels(r), r["seed"])
        z = collect(a, other, pos, x, cuts)
        pack(p, uid=r["uid"], version=token, **z)
    data = read_case(r, token)
    clean()
    return r["uid"], dict(
        sha256=fingerprint(p),
        frames=int(data["frames"]),
        mass=float(data["sum_weight"]),
        cuts=data["cuts"].tolist(),
    )


def run(token, workers, report):
    rows = supervision.train()
    if len(rows) != 36 or any(r["part"] not in ("more", "enroll") for r in rows):
        raise ValueError("Wrong training panel")
    out = {}
    for k, z in stream(one, [(r, token, report) for r in rows], workers):
        out[k] = z
        print(k, z["frames"], flush=True)
    st.preserve(
        INDEX,
        dict(
            version=token,
            rows=out,
            frames=sum(t["frames"] for t in out.values()),
            mass=sum(t["mass"] for t in out.values()),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        run(t, a.workers, a.task == "report")
