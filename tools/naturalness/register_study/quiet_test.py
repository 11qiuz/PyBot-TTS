"""W34a. Distinguish truncated file edges, releases into internal pauses and ramps in words."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.control import clean
from . import quiet as q, clock_test, loop_data as ld, matching, extended, stats, corpus
from .freeze import lock

NAME = "quiet_test"
FILE = corpus.DOCS / "quiet-counts.json"
PAIR = tuple(
    (a, b)
    for a, b in (("plan", "mic"), ("c0", "mic"), ("plan", "c0"), ("plan", "r52"), ("r52", "mic"))
)
CORE = (
    "weak",
    "slope",
    "pre",
    "post",
    "internal",
    "short",
    "dry_slope",
    "internal_slope",
    "short_slope",
    "fall",
    "rise",
    "middle",
)
EFFECTS = (
    "release_late",
    "attack_late",
    "difference_late",
    "release_mid",
    "attack_mid",
    "difference_mid",
    "release_p90",
    "attack_p90",
)
METHODS = ("mean", "carry", "shrink", "perband", "far", "future", "early", "next")
TIMES = (6, 12, 18, 24)


def verify(record=False):
    return lock(
        NAME,
        {"a": clock_test.verify()},
        ("quiet", "quiet_test"),
        record=record,
        observed=FILE.exists(),
        extras=(ld.INDEX,),
    )


def study(rows, other):
    tag = read(ld.INDEX)["version"]
    cfg = q.WIDE if other else q.BASE
    totals = {k: dict(n=0, frames=0, weak=0, complete=0) for k in ld.LABELS}
    main = []
    both = []
    memory = []
    for index, r in enumerate(rows):
        w, _ = extended.plan(r)
        z = ld.load(r, tag, other, other)[0]
        base = dict(uid=r["uid"], sp=r["sp"], part=r["part"])
        counts = {}
        sides = {}
        for k, p in z.items():
            x = p.curve
            v = 10 * x[:, 8]
            a = q.measure(x, len(w), cfg)
            counts[k] = a
            cuts = q.cuts(x, cfg)
            d = totals[k]
            d["frames"] += len(v)
            d["weak"] += int(np.sum((v < cfg.top) & (v >= cfg.bottom)))
            d["n"] += len(w)
            d["complete"] += len(cuts)
            if cuts:
                sides[k] = q.moment(x, cuts)
            if k == "mic":
                u = q.shape(x)
                for lft, rgt in cuts:

                    def at(j):
                        return u[j - 2 : j + 3].mean(0)

                    memory.append(
                        (
                            index,
                            at(lft - 3),
                            at(lft - 8),
                            at(rgt + 3),
                            at(lft + 2),
                            at(lft + 4),
                            np.stack([at(lft + j) for j in TIMES]),
                        )
                    )
        main.append(dict(**base, scores=counts))
        if len(sides) == len(ld.LABELS):
            both.append(dict(**base, scores=sides))
    return totals, main, both, persistence(rows, memory)


def persistence(rows, memory):
    idx, pre, far, future, early, nxt, target = [np.stack(col) for col in zip(*memory, strict=True)]
    estimates = {k: np.zeros_like(target) for k in METHODS}
    for j in range(6):
        train = idx % 6 != j
        test = ~train
        mu = target[train].mean(0)
        y = target[train] - mu
        for key, input_ in zip(METHODS, (pre, pre, pre, pre, far, future, early, nxt), strict=True):
            z = input_ - input_[train].mean(0)
            fit = z[train, None, :]
            b = np.sum(y * fit, axis=0)
            d = np.sum(fit**2, axis=0)
            if key == "mean":
                scale = 0.0
            elif key == "carry":
                scale = 1.0
            elif key == "perband":
                scale = (b / (d + 50.0)).clip(-1.0, 1.5)
            else:
                scale = (np.sum(b, axis=-1, keepdims=True) / (np.sum(d) + 200.0)).clip(0.0, 1.3)
            estimates[key][test] = mu + z[test, None, :] * scale
    out = []
    for j, r in enumerate(rows):
        take = idx == j
        if not take.any():
            continue
        panel = {}
        for k, a in estimates.items():
            e = np.sqrt(np.mean((target[take] - a[take]) ** 2, axis=(0, 2)))
            panel[k] = {"p" + str(t * 5): float(d) for t, d in zip(TIMES, e, strict=True)}
        out.append(dict(uid=r["uid"], sp=r["sp"], part=r["part"], scores=panel))
    return out


def export(tag, name, rows, main):
    s = stats.describe(rows, main)
    stats.export(name, rows, dict(version=tag, **s))
    print(name, len(rows))
    for k, a in s["means"].items():
        print(k, *[round(d, 3) for d in list(a.values())[:5]])


def run(tag, check):
    counts = {}
    for other in (False, True):
        name = NAME + ("_wide" if other else "")
        totals, main, both, mem = study(matching.train_rows(), other)
        counts[name] = totals
        export(tag, name, main, tuple((a, b, k) for a, b in PAIR for k in CORE))
        export(tag, name + "_edges", both, tuple((a, b, k) for a, b in PAIR for k in EFFECTS))
        export(
            tag,
            name + "_memory",
            mem,
            tuple(("shrink", k, "p" + str(j * 5)) for k in METHODS if k != "shrink" for j in TIMES),
        )
    if not check and not FILE.exists():
        save(FILE, counts)
    if read(FILE) != counts:
        raise ValueError("Changed counts")
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.task == "report")
