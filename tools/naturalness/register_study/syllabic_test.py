"""W36a. Syllabic intensity modulation with and without phone timing."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.control import clean
from . import corpus, loop_data as ld, syllabic as sy, infill_test, matching, extended, stats
from .freeze import lock

NAME = "syllabic_test"
FILE = corpus.DOCS / "syllabic-counts.json"
PRIMARY = tuple(
    (a, b, k + "_" + m)
    for a, b in [
        ("plan", "mic"),
        ("plan", "c0"),
        ("r52", "mic"),
        ("c0", "mic"),
        ("plan", "ref_plan"),
        ("plan_ref", "mic"),
        ("ref_plan", "mic"),
        ("plan", "plan_ref"),
        ("clock", "zero"),
        ("shape", "zero"),
        ("shape", "clock"),
    ]
    for k in ("whole", "low")
    for m in ("rate", "relative", "share", "broad")
)
EXTRA = tuple(
    (a, b, k + "_" + m)
    for a, b in [
        ("plan", "mic"),
        ("plan", "c0"),
        ("r52", "mic"),
        ("c0", "mic"),
        ("shape", "zero"),
        ("clock", "zero"),
    ]
    for k in sy.BANDS
    for m in (*sy.TERMS, "relative", "broad", "share")
    if (a, b, k + "_" + m) not in PRIMARY
)
ANGULAR = tuple(
    (a, b, k + "_" + m)
    for a, b in [
        ("plan", "mic"),
        ("plan", "c0"),
        ("r52", "mic"),
        ("c0", "mic"),
        ("ten", "mic"),
        ("twenty", "mic"),
        ("thirty", "mic"),
    ]
    for k in ("whole", "low")
    for m in ("cos", "coherent", "lock", "amp", "var")
)


def verify(record=False):
    return lock(
        NAME,
        {"a": infill_test.verify()},
        ("syllabic", "syllabic_test"),
        record=record,
        observed=FILE.exists(),
        extras=(ld.INDEX,),
    )


def exchange(w, obs, levels):
    a, b = sy.align(w, obs["plan"], obs["mic"])
    src, tgt = levels["plan"], levels["mic"]

    def swap(y, left, right):
        if not np.array_equal(y, sy.remap(y, left, left)):
            raise ValueError("Identity warp moved the envelope")
        return sy.remap(y, left, right)

    out = {k: sy.levels(v) for k, v in levels.items()}
    out["plan_ref"] = sy.levels(swap(src, a, b))
    out["ref_plan"] = sy.levels(swap(tgt, b, a))
    clock, shape = {}, {}
    for k in out["plan"]:
        v, u = out["plan"][k], out["mic"][k]
        c, d = out["plan_ref"][k], out["ref_plan"][k]
        clock[k] = 0.5 * ((v - c) + (d - u))
        shape[k] = 0.5 * ((v - d) + (c - u))
        if abs(clock[k] + shape[k] - (v - u)) > 1.0e-8:
            raise ValueError("Non-telescoping")
    return dict(**out, clock=clock, shape=shape, zero={k: 0.0 for k in shape}), len(a) - 2


def time(w, obs, levels, s):
    ids = sy.eligible(w, list(obs.values()))
    if not len(ids):
        return None, 0
    z = {k: sy.timing(sy.components(levels[k], sy.anchors(w, p)[1], ids)) for k, p in obs.items()}
    y = levels["plan"]
    m = sy.anchors(w, obs["plan"])[1]
    for key, size in [("ten", 10.0), ("twenty", 20.0), ("thirty", 30.0)]:
        rng = np.random.default_rng(s + 4159)
        u = [sy.timing(sy.components(y, sy.scatter(m, len(y), size, rng), ids)) for _ in range(64)]
        z[key] = {j: float(np.mean([v[j] for v in u])) for j in u[0]}
    return z, len(ids)


def run(tag, check):
    index = read(ld.INDEX)
    counts = {}
    for other in (False, True):
        phase, rate = [], []
        name = NAME + ("_wide" if other else "")
        cs = {}
        for r in matching.train_rows():
            w, _ = extended.plan(r)
            d = ld.load(r, index["version"], other, other)[0]
            y = {k: sy.curves(v.curve, 0.28 if other else 0.38) for k, v in d.items()}
            z, n = exchange(w, d, y)
            h, m = time(w, d, y, r["seed"])
            base = dict(uid=r["uid"], part=r["part"], sp=r["sp"])
            rate.append(dict(**base, scores=z))
            if h is not None:
                phase.append(dict(**base, scores=h))
            cs[r["uid"]] = dict(anchors=n, transitions=m)
        counts[name] = cs
        for out, rows, p, e in [
            (name, rate, PRIMARY, EXTRA),
            (name + "_timing", phase, ANGULAR, ()),
        ]:
            z = stats.describe(rows, p, e)
            stats.export(out, rows, dict(version=tag, **z))
            print(out, len(rows), flush=True)
            for k, v in z["means"].items():
                print(k, *[round(t, 4) for t in list(v.values())[:6]])
    if not check and not FILE.exists():
        save(FILE, counts)
    if read(FILE) != counts:
        raise ValueError("Changed clock lengths")
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.task == "report")
