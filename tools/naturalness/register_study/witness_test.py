"""W39a. Same periodicity analysis on every waveform at the W38a sites."""

from __future__ import annotations
import argparse
from functools import lru_cache
import numpy as np
from ..c0_dynamics.control import clean, stream
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.render import speech
from . import (
    corpus,
    extended,
    loop_data,
    stats,
    aperture_test,
    join_test,
    joins as j,
    witness as wi,
    inflection as inf,
    budget_test,
)
from .freeze import lock

NAME = "witness_test"
ROOT = corpus.CACHE / NAME
MAIN = tuple(
    (a, "mic", k)
    for a in ("r52", "plan", "c0")
    for k in ("tracked", "declined", "edge", "low", "upper", "common", "meanstep")
)
SUBS = (
    "active",
    "commanded",
    "uncommanded",
    "off",
    "on",
    "weak",
    "strong_off",
    "strong_on",
    "strict",
    "loose",
)


def verify(record=False):
    return lock(
        NAME,
        {"a": aperture_test.verify()},
        ("witness", "witness_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(loop_data.INDEX, *(join_test.ROOT / f"{i}.json" for i in range(36))),
    )


@lru_cache(maxsize=1)
def signatures():
    return {z["uid"]: z["pcm"] for z in read(loop_data.INDEX)["items"]}


def melodies(r):
    m = extended.labels(r)
    yield "mic", corpus.reference(r), m.voiced
    s = r["seed"]
    yield "c0", speech(m, s), m.voiced
    c = corpus.load(r, True)
    yield "r52", speech(c, s), c.voiced
    w, b = extended.plan(r)
    a = inf.initialize(c, s, w, b)
    src = inf.adjusted(a, w, inf.TRIALS["base"])
    yield "plan", budget_test.render(src, "bands"), src.control.voiced


def evidence(d, idx):
    # Count repeated centers only once for these conditional frame statistics.
    use = np.zeros(len(d["peak"]), bool)
    use[np.rint(idx).astype(int)[:, None] + np.arange(-3, 4)] = True
    live = d["db"] >= -18
    t = d["tracked"]
    groups = (
        live,
        d["command"],
        ~d["command"],
        ~t,
        t,
        ~live,
        live & ~t,
        live & t,
        live & ~d["firm"],
        live & ~d["loose"],
    )
    out = {}
    for name, z in zip(SUBS, groups, strict=True):
        h = z & use
        out[name] = {"count": int(h.sum()), "all": int(use.sum())}
        for k in (
            "gate",
            "peak",
            "low",
            "upper",
            "shuffled",
            "repeat",
            "sham",
            "slow",
            "db",
            "command",
        ):
            out[name][k] = float(d[k][h].sum())
    return out


def measure(i, r):
    row = read(join_test.ROOT / f"{i}.json")
    values = list(row["values"].values())
    centers = np.array([z["centers"] for z in values])
    if len(centers) == 0:
        raise ValueError("Missing sites")
    scores = {}
    extra = {}
    for k, y, v in melodies(r):
        if k != "mic" and pcm_hash(y) != signatures()[r["uid"]][k]:
            raise ValueError("Changed waveform")
        m = {"mic": 3, "c0": 3, "r52": 1, "plan": 2}[k]
        d = wi.observe(y, len(v), real=k == "mic")
        if k == "mic" and not np.array_equal(d["tracked"], v):
            raise ValueError("Unverified detector")
        d["command"] = v
        at = centers[:, m]
        z = wi.flags(d, at)
        if not np.array_equal(z["command"], np.array([x["x"][m][4] for x in values])):
            raise ValueError("Unexpected switch")
        scores[k] = {name: float(value.mean()) for name, value in z.items()}
        scores[k]["difference"] = scores[k]["tracked"] - scores[k]["command"]
        scores[k]["advantage"] = scores[k]["common"] - scores[k]["random"]
        extra[k] = evidence(d, at)
    return dict(uid=r["uid"], sp="welt", part=r["part"], n=len(centers), scores=scores, extra=extra)


def one(args):
    i, r, tag, report = args
    p = ROOT / (r["uid"] + ".json")
    if not report and not p.exists():
        save(p, dict(tag=tag, **measure(i, r)))
    row = read(p)
    if row["tag"] != tag or row["uid"] != r["uid"]:
        raise ValueError("Stale measurement")
    clean()
    return row


def summary(rows):
    out = {}
    for k in loop_data.LABELS:
        sub = {}
        for name in SUBS:
            data = [z["extra"][k][name] for z in rows]
            values = {key: sum(x[key] for x in data) for key in data[0]}
            n = values["count"]
            sub[name] = dict(
                count=n,
                total=values["all"],
                **{
                    x: (v / n if n else None)
                    for x, v in values.items()
                    if x not in ("all", "count")
                },
            )
        out[k] = sub
    return out


def run(tag, report, workers):
    jobs = [(i, r, tag, report) for i, r in enumerate(j.matching.train_rows())]
    rows = []
    for row in stream(one, jobs, workers):
        print(row["uid"], row["n"], flush=True)
        rows.append(row)
    m = rows[0]["scores"]["mic"]
    extra = tuple(
        (a, b, k)
        for a, b in (
            ("r52", "mic"),
            ("c0", "mic"),
            ("plan", "mic"),
            ("plan", "c0"),
            ("plan", "r52"),
        )
        for k in m
        if (a, b, k) not in MAIN
    )
    d = stats.describe(rows, MAIN, extra)
    n = sum(z["n"] for z in rows)
    micro = {
        key: {k: sum(z["scores"][key][k] * z["n"] for z in rows) / n for k in m}
        for key in loop_data.LABELS
    }
    d.update(
        conditional=summary(rows), version=tag, locations=n, pooled=micro, fixture=wi.fixture()
    )
    stats.export(NAME, rows, d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.task == "report", a.workers)
