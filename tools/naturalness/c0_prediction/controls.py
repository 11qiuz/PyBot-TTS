"""A four-factor intervention separating acoustic prediction loss from rendering loss."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import load, select
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.feedback import Rule
from ..c0_dynamics.gating import Synth
from ..c0_dynamics.paired import collect
from ..c0_dynamics.pulse_study import CONFIG
from ..c0_dynamics.readout import rms
from ..c0_dynamics.source_study import mask_for
from . import factorial, moments, labels, depth
from .corpus import CACHE, DOCS, rows
from .evaluation import compare, measure
from .registry import lock

ROOT = CACHE / "controls-study"
POWER = Rule(mode="ratio", first=0.0, second=0.0)
FIRST = Rule(mode="partial", second=0.0)
DIRECT = (
    ("full", "drop_all", "lag2"),
    ("full", "drop_within", "lag2"),
    ("full", "drop_between", "lag2"),
)
MAIN = (
    ("pppp", "drop_all", "second"),
    ("pppp", "drop_all", "repeat3"),
    ("pppp", "base", "pulse"),
    ("pppp", "base", "kurtosis"),
    ("pppp", "base", "repeat1"),
    ("pppp", "base", "fine"),
    ("pppp", "dry", "pulse"),
    ("pppp", "self", "repeat3"),
    ("pppp", "power", "pitch_far"),
    ("pppp", "self", "pulse"),
)
CREDIT = (
    ("e", "zero", "fine"),
    ("r", "zero", "repeat1"),
    ("v", "zero", "repeat3"),
    ("m", "zero", "pulse"),
    ("rv", "zero", "repeat3"),
    ("rm", "zero", "sync"),
    ("em", "zero", "kurtosis"),
)
EXTRA = (
    ("dry", "base"),
    ("power", "base"),
    ("self", "base"),
    ("first", "base"),
    ("first", "power"),
    ("dry", "first"),
    ("pppp", "power"),
    ("pppp", "first"),
    ("oooo", "base"),
    ("oooo", "pppp"),
    ("oooo", "ooop"),
    ("pppo", "pppp"),
    ("oppp", "pppp"),
    ("popp", "pppp"),
    ("ppop", "pppp"),
    ("pppp", "self"),
    ("self", "power"),
    ("pppp", "anchor"),
)


def verify(record=False):
    return lock(
        "controls",
        ("labels", "features", "depth", "evaluation", "moments", "factorial", "controls"),
        record=record,
        observed=ROOT.exists() or any(labels.path(r).exists() for r in rows("controls")),
        models=depth.files() + moments.files(),
        extra=(DOCS / "depth-lock.json",),
    )


def direct(d, truth, mask):
    a = d.first - truth.first
    b = d.second - truth.second
    return dict(
        power=rms((d.db - truth.db)[mask]),
        lag1=rms(a[mask]),
        lag2=rms(b[mask]),
        bias1=float(a[mask].mean()),
        bias2=float(b[mask].mean()),
        joint=rms(np.hypot(a, b)[mask]),
    )


def free(q, g, mp):
    """All inputs are derived from the old acoustic control or this seed."""
    yield "base", q.core.output.normalized
    dry = q.core.analysis.encode(q.core.output.total)
    yield "self", q.solve(dry, mp, CONFIG)[0]
    yield "anchor", q.solve(type(dry)(g.mean.db, dry.first, dry.second), mp, CONFIG)[0]
    yield "power", q.core.solve(g.mean, POWER).signal
    yield "first", q.core.solve(g.mean, FIRST).signal
    yield "dry", q.core.solve(g.mean, CONFIG.fit).signal
    yield "drop_all", q.solve(g.remove("both"), mp, CONFIG)[0]
    yield "pppp", q.solve(g.mean, mp, CONFIG)[0]


def path(r):
    return ROOT / (r["uid"] + ".json")


def one(job):
    r, tag = job
    pilot = r["fold"] == "pilot"
    if not pilot and r["fold"] != "controls":
        raise ValueError("Unknown block")
    dest = path(r)
    if not pilot and dest.is_file():
        row = read(dest)
        if (row["source"], row["version"], row["uid"], row["sp"]) != (
            r["source"],
            tag,
            r["uid"],
            r["sp"],
        ):
            raise ValueError("Stale scores")
        return row
    c = load(r)
    q = Synth(c, r["seed"])
    g = moments.estimate(c, r["sp"])
    mp = depth.estimate(c, r["sp"])["motion"]
    waves = dict(free(q, g, mp))
    if not pilot:
        labels.analyze(r)
    t, mt = labels.fetch(r)
    for name in factorial.CELLS:
        if name != "pppp":
            target, m = factorial.mix(g.mean, t, mp, mt, name)
            waves[name] = q.solve(target, m, CONFIG)[0]
    if len(waves) != 23:
        raise ValueError("Missing arms")
    row = measure(r, c, q, waves, t, mt)
    ix = mask_for(c, t)
    candidates = dict(
        full=g.mean,
        drop_all=g.remove("both"),
        drop_between=g.remove("between"),
        drop_within=g.remove("within"),
    )
    row.update(
        version=tag,
        target_sites=int(ix.sum()),
        targets={n: direct(d, t, ix) for n, d in candidates.items()},
        attribution=factorial.decompose(row["scores"]),
        within=float(g.within[ix].mean()),
        between=float(g.between[ix].mean()),
    )
    if not pilot:
        save(dest, row)
    return row


def report(records, tag):
    family = DIRECT + MAIN + CREDIT
    forecasts = [dict(r, scores=r["targets"], sites=r["target_sites"]) for r in records]
    terms = [dict(r, scores=r["attribution"]) for r in records]
    meta = {k: float(np.mean([r[k] for r in records])) for k in ("within", "between")}
    compare("covariance", forecasts, tag, DIRECT, family=family, metadata=meta)
    compare("controls", records, tag, MAIN, EXTRA, family=family)
    extra = [(name, "zero") for name in terms[0]["scores"] if name != "zero"]
    compare("allocation", terms, tag, CREDIT, extra, family=family)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("pilot", "record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.task == "pilot":
        result = one((select(["pilot"])[6], "pilot"))
        for name in ("base", "self", "power", "drop_all", "pppp", "oooo"):
            print(
                name,
                [
                    round(result["scores"][name][k], 4)
                    for k in ("repeat1", "repeat3", "pulse", "fine", "pitch_far")
                ],
            )
    else:
        tag = verify(args.task == "record")
        print(tag, flush=True)
        if args.task in ("run", "report"):
            items = rows("controls")
            if args.task == "report" and not all(path(r).exists() for r in items):
                raise ValueError("Missing scores")
            report(collect([(r, tag) for r in items], args.workers, one), tag)
