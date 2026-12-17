"""W48. At fixed generated pitch, separate breath, time and level/colour effects."""

from __future__ import annotations
from dataclasses import replace
import argparse
from itertools import product
from math import comb
import numpy as np
from ..c0_dynamics.control import HOP
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..c0_prediction import pitch_readout as measure
from ..register_study import corpus, stats, pressure
from . import (
    study as st,
    mixture as m,
    gesture as gs,
    chain,
    actuation as ac,
    paired,
    readings as rr,
    examples as ex,
)

NAME = "evidence"
FACTORS = ("pace", "level_color", "air")
ARMS = tuple("".join(k) for k in product("01", repeat=3))
MAIN = ("ac_lost", "cm_lost", "lost", "corr", "pitch", "ac_drop", "cm_drop")
EXTRA = ("ac_wrong", "cm_wrong", "radius", "q15", "spacing", "vowel", "tail", "span")


def tag(record=False):
    return st.lock(
        NAME,
        (
            "mixture",
            "checks",
            "paired",
            "landmarks",
            "readings",
            "performance",
            "gesture",
            "chain",
            "actuation",
            "examples",
            "evidence",
        ),
        record,
        (st.DOCS / "recite.json", chain.WEIGHTS),
    )


def evaluate(y, item, index):
    c = item.src.control
    use = np.rint(np.interp(index, item.pos, np.arange(len(item.pos)))).astype(int)
    v = c.voiced[use]
    if not np.all(v):
        raise ValueError("Stable frames no longer voiced")
    theta = gs.radius(item.src)[use]
    scores = dict(
        radius=float(np.mean(np.sin(theta) ** 2)),
        q15=float(np.mean(theta > 1.15)),
        sites=len(index),
    )
    key = measure.read(y, use, HOP // 2)
    for mtr, hz in key.items():
        f = hz.pitch
        ok = (f >= 58.0) & (f <= 220.0)
        diff = abs(12.0 * np.log2(f.clip(30.0) / c.f0_hz[use]))
        scores[mtr + "_lost"] = float(np.mean(~ok))
        scores[mtr + "_drop"] = float(1.0 - np.mean(hz.strength))
        scores[mtr + "_wrong"] = float(np.mean(ok & (diff > 2.0)))
        scores[mtr + "_median"] = float(np.median(diff[ok])) if ok.any() else 12.0
    return scores


def version(a, d, key):
    pace, colour, air = map(int, key)
    g = ac.NORMAL
    return ac.execute(
        a,
        d,
        replace(
            g,
            duration=g.duration * pace,
            level=g.level * colour,
            air=g.air * air,
            body=g.body * colour,
        ),
    )


def reference(r, a, c):
    z = paired.pair(r, a, c, secondary=False)
    t = (
        np.rint(np.interp(a.stage.t - 0.5, np.arange(len(a.want)), z.primary) + 0.5)
        .astype(int)
        .clip(0, z.count)
    )
    return rr.observe(corpus.reference(r), a.words, t, z.count, True)


def compare(r):
    info = st.utterance(r)
    a = m.setup(*info)
    d = chain.infer(gs.inputs(a), "mode")
    index = np.flatnonzero(pressure.active(a.plan.control))[::2]
    scores = {}
    pcm = {}
    obs = {}
    for key in ARMS:
        item = version(a, d, key)
        y = ex.render(item.src)
        pcm[key] = [pcm_hash(y)]
        scores[key] = evaluate(y, item, index)
        obs[key] = rr.observe(y, a.words, item.spans, len(item.pos))
    if r["part"] == "probe":
        prior = read(st.DOCS / "recite.json")["pcm"][r["uid"]]
        if pcm["000"] != prior["pitch"] or pcm["111"] != prior["mode"]:
            raise ValueError("Anchor differs")
    ref = reference(r, a, info[0])
    for k in ARMS:
        scores[k].update(rr.compare(ref, obs[k]))
    return dict(scores=scores, pcm=pcm)


def summary(rows):
    out = stats.describe(rows, ())
    impacts = {}
    for key in MAIN + EXTRA:
        x = {a: np.array([r["scores"][a][key] for r in rows]) for a in ARMS}
        effects = {}
        total = x["111"] - x["000"]
        for i, factor in enumerate(FACTORS):
            effects[factor] = sum(
                (x[a[:i] + "1" + a[i + 1 :]] - x[a]) / (3 * comb(2, a.count("1")))
                for a in ARMS
                if a[i] == "0"
            )
        if not np.allclose(sum(effects.values()), total):
            raise ValueError("Lost contribution")
        impacts[key] = {
            k: st.paired(rows, v, 3 * len(MAIN) if key in MAIN else 1) for k, v in effects.items()
        }
    return {**out, "impacts": impacts}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        out = st.run(NAME, t, compare, summary, a.workers, a.task == "report")
        print(*MAIN)
        for subset, z in out.items():
            for arm, values in z["means"].items():
                print(subset, arm, *[round(values[k], 4) for k in MAIN])
