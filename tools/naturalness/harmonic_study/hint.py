"""W44. How many local changes are missing if text time, pitch and voicing remain fixed?"""

from __future__ import annotations
import argparse
from ..register_study import ridges as rd, stats
from ..c0_dynamics.public import pcm_hash
from . import study as st, mixture as m, landmarks as lm, paired, factorial as fa
import numpy as np

NAME = "hint"
CELLS = ("single", "cells", "thirds", "sixths")
ARMS = ("plan", "mean", *CELLS, "shape", "volume", "flip", "dense")
PAIRS = (
    ("thirds", "plan"),
    ("thirds", "mean"),
    ("thirds", "shape"),
    ("thirds", "volume"),
    ("thirds", "flip"),
    ("thirds", "cells"),
    ("sixths", "thirds"),
    ("dense", "thirds"),
)
KEYS = ("joint", "alt_joint", "vowel", "speed", "vowel_step")
PRIMARY = tuple((a, b, k) for a, b in PAIRS for k in KEYS)


def tag(record=False):
    return st.lock(
        NAME, ("mixture", "factorial", "landmarks", "paired", "hint", "checks"), record
    )


def profile(a, z, kind):
    knots = lm.grid(a.stage.t, len(a.want), kind)
    coeff = lm.fit(knots, z.delta, z.weight)
    return knots, coeff


def controls(a, z):
    n = len(a.want)
    mask = lm.support(a.plan, a.stage.t)
    yield "plan", a.plan, 0
    mean = np.zeros_like(z.delta)
    v = a.plan.control.voiced
    for keep in (v, ~v):
        if keep.any():
            mean[keep] = np.average(
                z.delta[keep], axis=0, weights=(mask * z.weight + 0.0001)[keep]
            )
    yield "mean", lm.apply(a.plan, mean, mask), 2
    for name in CELLS:
        grid, coeff = profile(a, z, name)
        current = lm.expand(grid, coeff)
        yield name, lm.apply(a.plan, current, mask), grid.count
        if name == "thirds":
            stock = (grid, coeff, current)
    grid, coeff, current = stock
    yield "shape", lm.apply(a.plan, current, mask, volume=0.0), grid.count
    yield "volume", lm.apply(a.plan, current, mask, color=0.0), grid.count
    backward = lm.expand(grid, lm.reverse(grid, coeff))
    yield "flip", lm.apply(a.plan, backward, mask), grid.count
    yield "dense", lm.apply(a.plan, paired.dense(z), mask), n


def compare(r):
    info = st.utterance(r)
    a = m.setup(*info)
    z = paired.pair(r, a, info[0])
    ys = {}
    counts = {}
    pcm = {}
    for key, src, n in controls(a, z):
        if src.control is not a.plan.control or src.seed != a.plan.seed:
            raise ValueError("Changed control")
        y = rd.pf.render(rd.pf.build(src, "bands"))
        pcm[key] = [pcm_hash(y)]
        ys[key] = y
        counts[key] = n
    if pcm["plan"][0] != fa.anchors()[r["uid"]]["plan"][0] or tuple(ys) != ARMS:
        raise ValueError("Different text baseline")
    ref = paired.observed(r, info, a, z)
    scores = {}
    for k, y in ys.items():
        scores[k] = {
            **paired.evaluate(y, a, ref),
            "knots": counts[k],
            "syllables": len(a.words),
            "per_word": counts[k] / len(a.words),
        }
    return dict(pcm=pcm, scores=scores, method=z.method)


def summary(rows):
    other = tuple(
        (a, b, k)
        for a, b in (
            *PAIRS,
            ("cells", "single"),
            ("shape", "volume"),
            ("dense", "plan"),
            ("single", "mean"),
        )
        for k in rows[0]["scores"]["plan"]
        if (a, b, k) not in PRIMARY and k not in ("syllables", "count", "knots", "per_word")
    )
    return stats.describe(rows, PRIMARY, other)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        result = st.run(NAME, t, compare, summary, a.workers, a.task == "report")
        for g, v in result.items():
            print(g, *KEYS, "per_word")
            for arm, data in v["means"].items():
                print(arm, *[round(data[k], 4) for k in (*KEYS, "per_word")])


if __name__ == "__main__":
    main()
