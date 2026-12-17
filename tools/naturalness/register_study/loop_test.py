"""W31b. Recheck polarity and timing with a fixed independent temporal aperture."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.render import speech
from . import (
    loop_data as ld,
    interband as ib,
    loops as lp,
    matching,
    extended,
    corpus,
    stats,
    inflection,
)
from .freeze import lock

NAME = "loop_test"
ROOT = corpus.CACHE / NAME
SHIFTS = {
    "early": (1, 5, 8),
    "late": (-1, 5, 8),
    "bass": (-1, 0, 2),
    "common": (1, 0, 8),
    "shallow": (0, 0, 8),
}
PRIMARY = tuple(
    (a, b, m)
    for a, b in (("plan", "mic"), ("plan", "c0"), ("r52", "mic"), ("c0", "mic"))
    for m in (
        "sweep",
        "low",
        "cross",
        "rel",
        "air",
        "timing",
        "rate",
        "other_sweep",
        "other_low",
        "other_timing",
    )
)
EXTRA = tuple(
    (a, b, k)
    for a, b in [("plan", "r52"), ("plan", "c0"), ("r52", "c0"), *((k, "plan") for k in SHIFTS)]
    for k in (
        "err_multi",
        "bias_multi",
        "err_sweep",
        "sweep",
        "timing",
        "err_timing",
        "cross",
        "rel",
        "low",
        "peak",
        "dip",
        "path",
        "err_wide",
        "sd_sweep",
        "sd_timing",
    )
    if (a, b, k) not in PRIMARY
)


def verify(record=False):
    return lock(
        NAME,
        {"a": ld.verify()},
        ("interband", "loop_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(ld.INDEX,),
    )


def disturb(reading, code):
    step, left, right = SHIFTS[code]
    y = reading.curve.copy()
    if step:
        j = (np.arange(len(y)) + step).clip(0, len(y) - 1)
        y[:, left:right] = y[j, left:right]
    else:
        y[:, :8] = 0.9 * (y[:, :8] + 2.1) - 2.1
    y[:, 8] = np.log10(np.maximum(0.0, 10.0 ** y[:, :8] - 10**-4.8).sum(1) + 10**-4.8)
    return lp.Reading(y, reading.span)


def precise(r, obs, hashes):
    c = corpus.load(r, True)
    s = r["seed"]
    w, b = extended.plan(r)
    out = {}
    for k, y in (
        ("mic", corpus.reference(r)),
        ("c0", speech(extended.labels(r), s)),
        ("r52", speech(c, s)),
        ("plan", inflection.infer(c, s, w, b, inflection.TRIALS["base"])),
    ):
        if k != "mic" and pcm_hash(y) != hashes[k]:
            raise ValueError("Unmatched PCM")
        out[k] = ib.precise(y, obs[k].span, w, k == "mic")
    return out


def calculate(r, tag, parent):
    w, _ = extended.plan(r)
    scores = {k: {} for k in (*ld.LABELS, *SHIFTS)}
    traces = {}
    for other, pre in ((False, ""), (True, "other_")):
        z, hashes = ld.load(r, parent, other, other)
        if not other:
            rate = precise(r, z, hashes)
        d = {**z, **{k: disturb(z["plan"], k) for k in SHIFTS}}
        obs = {k: ib.observations(w, q) for k, q in d.items()}
        if not other:
            for k, e in obs.items():
                # A feature-only manipulation has no emitted 1 ms measurement.
                if k in ld.LABELS:
                    e.values["rate"] = rate[k]
        for k, e in obs.items():
            goal = obs["mic"]
            if not other and k in SHIFTS:
                goal = ib.Events(
                    {n: q for n, q in goal.values.items() if n != "rate"}, goal.length, goal.period
                )
            a = ib.scores(goal, e)
            scores[k].update({pre + j: v for j, v in a.items()})
        if not other:
            traces = {
                k: {m: e.values[m].tolist() for m in ("sweep", "timing", "cross", "rate")}
                for k, e in obs.items()
                if k in ld.LABELS
            }
            phones = [w[j]["onset"] for j in obs["mic"].period]
    clean()
    return dict(
        uid=r["uid"],
        part=r["part"],
        sp="welt",
        source=r["source"],
        version=tag,
        hashes=hashes,
        phones=phones,
        traces=traces,
        scores=scores,
    )


def one(job):
    r, tag, parent, report = job
    p = ROOT / (r["uid"] + ".json")
    if not report and not p.exists():
        save(p, calculate(r, tag, parent))
    z = read(p)
    if (z["uid"], z["source"], z["part"], z["version"]) != (r["uid"], r["source"], r["part"], tag):
        raise ValueError("Wrong observation")
    return z


def subset(rows, labels, prune=None):
    out = []
    for r in rows:
        item = {
            **r,
            "scores": {
                k: {m: q for m, q in r["scores"][k].items() if not prune or not m.endswith(prune)}
                for k in labels
            },
        }
        out.append(item)
    return out


def by_phone(rows):
    x = np.concatenate([r["phones"] for r in rows])
    out = {}
    for p in [*sorted(set(x)), "all"]:
        take = (x == p) if p != "all" else np.ones(len(x), bool)
        d = dict(n=int(take.sum()))
        for k in ld.LABELS:
            d[k] = {
                name: float(np.concatenate([r["traces"][k][name] for r in rows])[take].mean())
                for name in rows[0]["traces"][k]
            }
        out[p] = d
    return out


def run(tag, workers, report):
    parent = ld.verify()
    rows = []
    for r in stream(one, [(r, tag, parent, report) for r in matching.train_rows()], workers):
        print(r["uid"], flush=True)
        rows.append(r)
    a = subset(rows, ld.LABELS)
    z = stats.describe(a, PRIMARY)
    z.update(version=tag, phones=by_phone(rows), pcm={r["uid"]: r["hashes"] for r in rows})
    stats.export(NAME, a, z)
    b = subset(rows, (*ld.LABELS, *SHIFTS), "rate")
    q = stats.describe(b, (), [(a, b, k) for a, b, k in EXTRA if not k.endswith("rate")])
    stats.export(NAME + "_feature", b, dict(version=tag, **q))
    for k, m in z["means"].items():
        print(
            k,
            *[
                round(m[col], 3)
                for col in ("sweep", "rel", "low", "timing", "rate", "other_sweep", "other_timing")
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
