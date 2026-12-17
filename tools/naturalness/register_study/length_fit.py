"""W37a. Does distance travelled predict how much time a transition needs?"""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics.control import clean
from . import (
    corpus,
    loop_data as ld,
    matching,
    extended,
    exchange,
    syllabic as sy,
    path_length as pl,
    stats,
)
from .freeze import lock

NAME = "length_fit"
NOTE = corpus.DOCS / "length-prices.json"
PRIMARY = tuple(
    (a, b, m)
    for a, b in [
        ("joint", k)
        for k in (
            "plan",
            "time",
            "phone",
            "control",
            "free",
            "straight",
            "order",
            "elsewhere",
            "slow",
            "rapid",
            "target",
        )
    ]
    + [
        ("arc", "phone"),
        ("oracle", "phone"),
        ("target", "control"),
        ("target", "target_order"),
        ("control", "time"),
    ]
    for m in ("all", "ordinary", "log", "lag", "short", "long", "disperse")
)


def verify(record=False):
    return lock(
        NAME,
        {"a": exchange.verify()},
        ("path_length", "length_fit"),
        record=record,
        observed=pl.FILE.exists() or NOTE.exists(),
    )


def sample(rows, other=False):
    version = read(ld.INDEX)["version"]
    parts = {k: [] for k in pl.MODES}
    idx, sites, base, goal = [], [], [], []
    for j, r in enumerate(rows):
        w, _ = extended.plan(r)
        z = ld.load(r, version, other, other)[0]
        q, p = z["mic"], z["plan"]
        ids = sy.eligible(w, [q, p])
        src = sy.anchors(w, p)[1]
        dst = sy.anchors(w, q)[1]
        cx = pl.positions(w, ids)
        y = np.diff(src)[ids]
        base.extend(y)
        goal.extend(np.diff(dst)[ids])
        idx.extend([j] * len(ids))
        sites.extend(ids)
        for k in parts:
            d = (
                pl.segments(q.curve, dst, ids)
                if k in ("oracle", "target", "target_order")
                else pl.segments(p.curve, src, ids, 2 * pl.STEPS if k == "rapid" else pl.STEPS)
            )
            parts[k].append((pl.features(cx, y, k), pl.pressure_path(d, k)))
    return (
        np.asarray(idx),
        np.asarray(sites),
        np.asarray(base),
        np.asarray(goal),
        {k: tuple(np.concatenate(s) for s in zip(*v, strict=True)) for k, v in parts.items()},
    )


def scores(y, base, h, pos):
    e = (h - y) * 5.0
    good = (y <= 52) & (base <= 52)
    adj = np.diff(pos) == 1
    if not good.any():
        raise ValueError("Missing contacts")
    lag = np.abs(np.diff(e)[adj])
    return dict(
        all=float(abs(e).mean()),
        ordinary=float(abs(e[good]).mean()),
        log=float(np.abs(np.log(y / h)).mean()),
        lag=float(lag.mean()) if len(lag) else 0.0,
        short=float(np.maximum(-e - 25.0, 0.0).mean()),
        long=float(np.maximum(e - 25.0, 0.0).mean()),
        disperse=float(5 * abs(h[good].std() - y[good].std())),
        sd=float(5 * h[good].std()),
        goal_sd=float(5 * y[good].std()),
        length=float(5 * h[good].mean()),
        goal=float(5 * y[good].mean()),
        adj=len(lag),
    )


def one(rows, name, tag, other):
    line, pos, base, y, data = sample(rows, other)
    pred = {"plan": base}
    coefs = {}
    models = {}
    for k, (x, d) in data.items():
        fit = pl.fit(x, d, y, k == "free")
        pred[k] = np.zeros_like(y, dtype=float)
        folds = []
        for f in range(6):
            take = line % 6 == f
            m = pl.fit(x[~take], d[~take], y[~take], k == "free")
            folds.append(m.price.tolist())
            pred[k][take] = m.predict(x[take], d[take])[0]
        coefs[k] = dict(full=fit.price.tolist(), folds=folds)
        if k in ("time", "phone", "control", "joint", "arc", "slow", "free"):
            models[k] = fit.as_dict()
    table = []
    for i, r in enumerate(rows):
        g = line == i
        panel = {k: scores(y[g], base[g], v[g], pos[g]) for k, v in pred.items()}
        table.append(dict(uid=r["uid"], sp=r["sp"], part=r["part"], scores=panel))
    z = stats.describe(table, PRIMARY)
    stats.export(name, table, dict(version=tag, transitions=len(line), **z))
    for k, v in z["means"].items():
        print(k, *[round(d, 4) for d in list(v.values())[:4]], flush=True)
    return dict(n=len(y), prices=coefs), dict(version=tag, order=list(pl.SPEEDS), models=models)


def run(tag, check):
    rows = matching.train_rows()
    a, fit = one(rows, NAME, tag, False)
    b, _ = one(rows, NAME + "_wide", tag, True)
    for file, z in [(pl.FILE, fit), (NOTE, dict(version=tag, main=a, other=b))]:
        if not check and not file.exists():
            save(file, z)
        if read(file) != z:
            raise ValueError("Different geometry")
    pl.load()
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.task == "report")
