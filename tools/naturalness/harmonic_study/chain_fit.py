"""W47b. Six folds of inference from W28 alone for the new trajectory model."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import pack, clean
from ..c0_dynamics.corpus import fingerprint
from ..register_study import stats
from . import study as st, action_data as ad, gesture as gs, chain

NAME = "chain_fit"
PAIRS = (
    ("regress", "plan"),
    ("expect", "regress"),
    ("mode", "regress"),
    ("mode", "independent"),
    ("mode", "rotated"),
    ("draw", "decoupled"),
    ("draw", "regress"),
)
KEYS = ("error", "step", "mix", "moves", "spread", "radius")
PRIMARY = tuple((a, b, k) for a, b in PAIRS for k in KEYS)


def tag(record=False):
    return st.lock(
        NAME,
        (
            "chain_fit",
            "chain",
            "action_data",
            "performance",
            "landmarks",
            "gesture",
            "mixture",
            "paired",
            "checks",
        ),
        record,
        (ad.INDEX,),
    )


def distance(x, y):
    """Fixed random linear probes of the same weighted point cloud, not independent samples."""
    a = np.random.default_rng(42388).standard_normal((x.shape[1], 128))
    a /= np.linalg.norm(a, axis=0)
    return float(np.sqrt(np.mean((np.sort(x @ a, axis=0) - np.sort(y @ a, axis=0)) ** 2)))


def describe(q, x, y, w):
    edge = ~q.start[1:]
    if not np.any(edge):
        edge[:] = True

    def err(a, b, mask):
        return float(np.sqrt(((a - b) ** 2 * mask).sum() / max(mask.sum(), 1.0e-9)))

    a = np.sqrt(w) * x
    b = np.sqrt(w) * y
    dx = np.diff(x, axis=0)[edge]
    dy = np.diff(y, axis=0)[edge]
    mask = np.minimum(w[1:], w[:-1])[edge]
    z = dict(
        error=err(x, y, w),
        step=err(dx, dy, mask),
        mix=distance(a, b),
        moves=distance(dx * np.sqrt(mask), dy * np.sqrt(mask)),
        spread=float(np.mean(abs(a.std(0) - b.std(0)))),
        radius=float(np.linalg.norm(a.std(0))),
        goal=float(np.linalg.norm(b.std(0))),
    )
    for k, idx in zip(gs.LABELS, gs.GROUPS, strict=True):
        z[k] = err(x[:, idx], y[:, idx], w[:, idx])
    return z


def cv(rows, data):
    records = []
    for j in range(6):
        model, _ = chain.fit([item for i, item in enumerate(data) if i % 6 != j])
        for i in range(j, len(data), 6):
            q, y, w = data[i]
            r = rows[i]
            scores = {"plan": describe(q, q.native, y, w)}
            for key in chain.MODES:
                seeds = range(5) if key in ("draw", "decoupled") else [0]
                vals = [
                    describe(q, q.native + chain.infer(q, key, model, r["seed"] + 5107 * s), y, w)
                    for s in seeds
                ]
                scores[key] = {k: float(np.mean([a[k] for a in vals])) for k in vals[0]}
            records.append(dict(uid=r["uid"], sp=r["sp"], part=r["part"], scores=scores))
        print("fold", j, flush=True)
    return records


def run(t, check):
    data = ad.training()
    rows = ad.pool()
    records = cv(rows, data)
    model, meta = chain.fit(data)
    if not check and not chain.WEIGHTS.exists():
        pack(chain.WEIGHTS, **model)
    for k, value in chain.load().items():
        if not np.array_equal(value, model[k]):
            raise ValueError("Model mismatch")
    out = stats.describe(records, PRIMARY, tuple((a, b, k) for a, b in PAIRS for k in gs.LABELS))
    st.write(st.DOCS / (NAME + ".csv"), stats.raw(records))
    st.preserve(
        st.DOCS / (NAME + ".json"),
        dict(
            version=t,
            weights=fingerprint(chain.WEIGHTS),
            training=[r["uid"] for r in rows],
            meta=meta,
            result=out,
        ),
    )
    print(*KEYS)
    for k, val in out["means"].items():
        print(k, *[round(val[key], 4) for key in KEYS])
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "fit", "check"))
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("fit", "check"):
        run(t, a.task == "check")
