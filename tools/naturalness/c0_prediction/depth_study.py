"""Is the timing of within-cycle modulation recoverable from older commands alone?"""

from __future__ import annotations
import argparse

from ..c0_dynamics.coherence import interior
from ..c0_dynamics.control import load, select
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.gating import Synth
from ..c0_dynamics.paired import collect
from ..c0_dynamics.pulse_study import CONFIG
from . import depth, labels
from .corpus import CACHE, rows
from .evaluation import compare, direct, measure, transform
from .registry import lock

DIRECT = (
    ("motion", "pitch_only", "target"),
    ("motion", "static", "target"),
    ("motion", "reverse", "target"),
    ("motion", "run", "target"),
    ("motion", "truth_mean", "target"),
)
MAIN = (
    ("motion", "partial", "pulse"),
    ("motion", "run", "pulse"),
    ("motion", "reverse", "pulse"),
    ("motion", "static", "pulse"),
    ("motion", "truth_mean", "pulse"),
    ("self", "base", "pulse"),
    ("self", "base", "kurtosis"),
    ("self", "self_reverse", "pulse"),
    ("self", "self_run", "pulse"),
    ("self", "base", "sync"),
)
EXTRA = (
    ("motion", "truth"),
    ("motion", "mean"),
    ("motion", "base"),
    ("truth", "partial"),
    ("truth", "base"),
    ("self", "motion"),
    ("self", "truth"),
    ("self", "self_mean"),
    ("partial", "base"),
    ("self_reverse", "base"),
)
ROOT = CACHE / "depth-study"


def verify(record=False):
    return lock(
        "depth",
        ("labels", "features", "depth", "evaluation", "depth_study"),
        record=record,
        observed=ROOT.exists() or any(labels.path(r).exists() for r in rows("depth")),
        models=depth.files(),
    )


def old(c, voice):
    values = depth.estimate(c, voice, depth.KINDS)
    x = values["motion"]
    v = c.voiced[::2]
    values.update(
        reverse=transform(x, v, "reverse"),
        run=transform(x, v, "run_mean"),
        mean=transform(x, v, "mean"),
    )
    return values


def old_audio(q, values):
    """No target or source measurements in this call."""
    t0 = q.core.analysis.encode(q.core.output.total)
    yield "base", q.core.output.normalized
    for name in ("motion", "mean", "run", "reverse"):
        yield "self" if name == "motion" else "self_" + name, q.solve(t0, values[name], CONFIG)[0]


def oracle_audio(q, values, t):
    yield "partial", q.core.solve(t, CONFIG.fit).signal
    for name in ("motion", "static", "mean", "run", "reverse", "truth_mean", "truth"):
        yield name, q.solve(t, values[name], CONFIG)[0]


def path(r):
    return ROOT / (r["uid"] + ".json")


def one(job):
    r, tag = job
    pilot = r["fold"] == "pilot"
    if not pilot and r["fold"] != "depth":
        raise ValueError("Unexpected experiment block")
    dest = path(r)
    if not pilot and dest.exists():
        row = read(dest)
        if (row["source"], row["version"], row["uid"], row["sp"]) != (
            r["source"],
            tag,
            r["uid"],
            r["sp"],
        ):
            raise ValueError("Stale depth scores")
        return row
    c = load(r)
    q = Synth(c, r["seed"])
    values = old(c, r["sp"])
    waves = dict(old_audio(q, values))
    if not pilot:
        labels.analyze(r)
    t, m = labels.fetch(r)
    values.update(truth=m, truth_mean=transform(m, q.core.analysis.voiced, "mean"))
    waves.update(oracle_audio(q, values, t))
    if len(waves) != 13:
        raise ValueError("Incomplete arms")
    row = measure(r, c, q, waves, t, m)
    ix = interior(c)[::2]
    row.update(
        version=tag,
        targets={k: direct(v[ix], m[ix]) for k, v in values.items()},
        target_sites=int(ix.sum()),
    )
    if not pilot:
        save(dest, row)
    return row


def report(records, tag):
    forecasts = [dict(r, scores=r["targets"], sites=r["target_sites"]) for r in records]
    compare(
        "prediction",
        forecasts,
        tag,
        DIRECT,
        (("motion", "mean"), ("static", "pitch_only")),
        family=DIRECT + MAIN,
    )
    compare("depth", records, tag, MAIN, EXTRA, family=DIRECT + MAIN)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("pilot", "record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.task == "pilot":
        for r in select(["pilot"])[::9]:
            result = one((r, "pilot"))
            print(
                r["sp"], {k: round(x["pulse"], 4) for k, x in result["scores"].items()}, flush=True
            )
    else:
        tag = verify(args.task == "record")
        print(tag, flush=True)
        if args.task in ("run", "report"):
            items = rows("depth")
            if args.task == "report" and not all(path(r).exists() for r in items):
                raise ValueError("Missing scores")
            report(collect([(r, tag) for r in items], args.workers, one), tag)
