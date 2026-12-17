"""W36b. Clock exchange with separate corrections for phrase time and position."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import clean
from ..c0_dynamics.corpus import read, save
from . import corpus, matching, extended, syllabic as sy, syllabic_test, stats, loop_data as ld
from .freeze import lock

NAME = "exchange"
FILE = corpus.DOCS / "exchange-counts.json"
ARM = (
    "all",
    "ends",
    "outer",
    "inner",
    "rate",
    "spread",
    "usual",
    "unusual",
    "body",
    "short_rate",
    "short_spread",
    "permuted",
    "ratio",
    "rank",
    "vary",
    "fixed",
    "stretch",
    "even",
    "reverse",
)
CORE = ("whole_rate", "whole_relative", "whole_share", "whole_broad", "low_rate", "low_relative")
PRIMARY = tuple(
    (a, b, k)
    for a, b in [
        *((k, "plan") for k in ARM),
        ("inner", "permuted"),
        ("inner", "rate"),
        ("inner", "spread"),
        ("inner", "rank"),
        ("usual", "short_rate"),
        ("usual", "short_spread"),
    ]
    for k in CORE
)
EXTRA = tuple(
    (a, b, k)
    for a, b in [(a, "mic") for a in (*ARM, "plan")]
    for k in (*CORE, "whole_group", "whole_fast", "whole_flow", "mid_rate", "high_rate")
)


def verify(record=False):
    return lock(
        NAME, {"a": syllabic_test.verify()}, ("exchange",), record=record, observed=FILE.exists()
    )


def movements(w, p, q):
    ix, u = sy.anchors(w, p)
    v = sy.anchors(w, q)[1]
    a = np.r_[0, u, len(p.curve) - 1]
    b = np.r_[0, v, len(q.curve) - 1]
    x, y = np.diff(a), np.diff(b)
    if np.any(x <= 0) or np.any(y <= 0):
        raise ValueError("Coincident markers")
    select = np.zeros_like(x, bool)
    select[ix + 1] = True
    inner = select & (x >= 6) & (y >= 6)
    usual = inner & (x <= 52) & (y <= 52)
    ends = np.zeros_like(inner)
    ends[[0, -1]] = True
    return a, x, y, inner, usual, ends


def variants(w, p, q, s):
    a, x, y, m, normal, ends = movements(w, p, q)
    special = m & ~normal
    z = sy.curves(p.curve)
    keys = ("all", "ends", "outer", "inner", "usual", "unusual", "body")
    masks = (np.ones_like(m), ends, ~(m | ends), m, normal, special, ~normal)
    counts = {}

    def cast(d):
        k = np.rint(np.r_[0.0, np.cumsum(d)]).astype(int)
        return sy.levels(sy.remap(z, a, k))

    vals = {key: cast(np.where(mask, y, x)) for key, mask in zip(keys, masks, strict=True)}
    for key, sel in (("full", m), ("short", normal)):
        left, right = x[sel], y[sel]
        factor = float(right.sum() / left.sum())
        counts[key] = dict(
            n=len(left),
            ratio=factor,
            mean=5 * float(np.mean(left)),
            goal=5 * float(np.mean(right)),
            sd=5 * float(left.std()),
            target_sd=5 * float(right.std()),
        )
        vals["rate" if key == "full" else "short_rate"] = cast(np.where(sel, x * factor, x))
        vals["spread" if key == "full" else "short_spread"] = cast(np.where(sel, y / factor, x))
    left, right = x[m], y[m]

    def back(t, align=True):
        d = x.astype(float)
        d[m] = t * ((right.sum() if align else left.sum()) / t.sum())
        return cast(d)

    vals["rank"] = back(np.sort(right)[np.argsort(np.argsort(left, kind="stable"), kind="stable")])
    vals["stretch"] = back(left**1.4, False)
    vals["even"] = back(np.ones_like(left), False)
    vals["reverse"] = back(right[::-1])
    rng = np.random.default_rng(s + 4917)
    shuffled = {k: [] for k in ("permuted", "ratio", "vary", "fixed")}
    for _ in range(32):
        order = rng.permutation(len(left))
        shuffled["permuted"].append(back(right[order]))
        shuffled["ratio"].append(back(left * (right / left)[order].clip(0.50, 1.95)))
        noise = np.exp(rng.normal(0.0, 0.2, len(left)).clip(-0.59, 0.59))
        shuffled["vary"].append(back(left * noise, False))
        shuffled["fixed"].append(back(left * noise))
    vals.update(
        {k: {m: float(np.mean([t[m] for t in v])) for m in v[0]} for k, v in shuffled.items()}
    )
    if set(vals) != set(ARM):
        raise ValueError("Invalid experiment")
    vals.update(plan=sy.levels(z), mic=sy.levels(sy.curves(q.curve)))
    return vals, counts


def run(tag, check):
    totals = {}
    labels = read(ld.INDEX)["version"]
    for flag in (False, True):
        name = NAME + ("_bands" if flag else "")
        table = []
        counts = {}
        for r in matching.train_rows():
            z = ld.load(r, labels, False, flag)[0]
            w, _ = extended.plan(r)
            scores, d = variants(w, z["plan"], z["mic"], r["seed"])
            table.append(dict(uid=r["uid"], part=r["part"], sp=r["sp"], scores=scores))
            counts[r["uid"]] = d
        v = stats.describe(table, PRIMARY, EXTRA)
        stats.export(name, table, dict(version=tag, **v))
        totals[name] = counts
        for k, u in v["means"].items():
            print(k, *[round(u[m], 4) for m in CORE])
    if not check and not FILE.exists():
        save(FILE, totals)
    if read(FILE) != totals:
        raise ValueError("Changed summary")
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.task == "report")
