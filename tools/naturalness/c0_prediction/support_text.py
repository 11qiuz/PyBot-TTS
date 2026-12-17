"""Time-domain effects of the aggregate projection on the fixed R5.2 control panel."""

from __future__ import annotations
import argparse
import numpy as np

from ..c0_dynamics import domain, domain_study, paired, public
from ..c0_dynamics.aperture import Target
from ..c0_dynamics.control import clean
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.pulse_study import CONFIG
from ..c0_dynamics.period_check import distance
from ..c0_dynamics.readout import rms
from . import bridge, depth, moments, pitch_readout, support
from .corpus import CACHE, DOCS
from .evaluation import compare
from .registry import lock
from .synth import Renderer

ROOT = CACHE / "support-text"
MAIN = (
    ("preserve", "blend", "minimum_missing"),
    ("preserve", "blend", "minimum_octave"),
    ("preserve", "blend", "ac_missing"),
    ("preserve", "blend", "neighbors"),
    ("scalar", "position", "minimum_missing"),
    ("preserve", "anchor", "minimum_far"),
    ("preserve", "anchor", "neighbors"),
    ("preserve", "flat", "minimum_missing"),
    ("direct", "joint", "minimum_missing"),
    ("direct", "anchor", "minimum_far"),
    ("raw_keep", "raw_blend", "minimum_missing"),
    ("raw_joint", "joint", "minimum_missing"),
)
EXTRA = (
    ("joint", "anchor"),
    ("preserve", "joint"),
    ("blend", "joint"),
    ("position", "anchor"),
    ("raw_keep", "preserve"),
    ("raw_keep", "raw_joint"),
    ("direct", "preserve"),
    ("preserve", "base"),
    ("anchor", "base"),
)


def verify(record=False):
    domain_study.verify()
    return lock(
        "support_text",
        (
            "labels",
            "features",
            "depth",
            "evaluation",
            "moments",
            "synth",
            "bridge",
            "support",
            "pitch_readout",
            "support_text",
        ),
        record=record,
        observed=ROOT.exists(),
        extra=(DOCS / "bridge-lock.json", DOCS / "transfer-lock.json", DOCS / "transfer.csv"),
        models=depth.files() + moments.files() + support.files(),
    )


def targets(engine):
    w = support.importance(moments.design(engine.ctrl)[1])
    direct, recoded = support.estimate(engine.command, engine.voice)
    np.testing.assert_allclose(w, recoded, atol=1.0e-12, rtol=1.0e-12)
    result = dict(bridge.tests(engine, direct, w))
    raw = moments.estimate(engine.ctrl, engine.voice).mean
    r0 = engine.own.first
    target = Target(engine.estimate.db, raw.first, raw.second)
    keep = support.nearest(raw.first, w, support.aggregate(r0, w))
    result["raw_joint"] = target
    result["raw_keep"] = support.replace_r(target, keep)
    result["raw_blend"] = support.replace_r(target, support.match_size(r0, raw.first, keep))
    return result, w


def path(r):
    return ROOT / (r.sp + "_" + r.uid + ".json")


def one(job):
    r, tag, dtag = job
    dest = path(r)
    if dest.exists():
        out = read(dest)
        if (out["version"], out["source"], out["sp"], out["uid"]) != (tag, r.digest, r.sp, r.uid):
            raise ValueError("Obsolete trial")
        return out
    c = public.load_public(r)
    key = "BZ" if r.sp == "studio" else "transfer"
    engine = Renderer(c, r.seed, key, text=True)
    q = engine.q
    tests, w = targets(engine)
    waves = dict(base=engine.render("base").signal)
    if public.pcm_hash(waves["base"]) != r.digest:
        raise ValueError("Invalid R5.2 baseline")
    for name, target in tests.items():
        waves[name] = q.solve(target, engine.m, CONFIG)[0]
    tests["base"] = engine.own
    if len(waves) != 12:
        raise ValueError("Incomplete intervention")
    ix, _, expected = domain.neighborhood(c, dtag)
    ix2, _, expected2 = domain.neighborhood(engine.command, dtag)
    if not np.array_equal(ix, ix2):
        raise ValueError("Changed grid")
    pitch = {k: pitch_readout.read(y, ix, engine.origin) for k, y in waves.items()}
    original = engine.own.first
    active = q.core.analysis.voiced
    out = {}
    for k, y in waves.items():
        z, cycles, _ = domain.observe(c, y, engine.origin, dtag, ix, expected)
        z["neighbors_root"] = rms(cycles - expected2)
        h = pitch[k]["ac"]
        z["ac_missing"] = float(np.mean(h.pitch == 0))
        z["ac_far"] = float(np.mean(distance(h.pitch, c.f0_hz[ix]) > 7.0))
        new = pitch[k]["cm"].pitch == 0
        old = pitch["anchor"]["cm"].pitch == 0
        z["lost_from_anchor"] = float(np.mean(new & ~old))
        z["gained_from_anchor"] = float(np.mean(old & ~new))
        z["r_displacement"] = rms((tests[k].first - original)[active])
        goal = support.aggregate(tests[k].first, w)
        actual = support.aggregate(q.core.analysis.encode(y).first, w)
        z["q_target"] = float(goal[active].mean())
        z["q_measured"] = float(actual[active].mean())
        z["q_realization"] = rms((actual - goal)[active])
        out[k] = z
    for a, b in (("preserve", "blend"), ("raw_keep", "raw_blend")):
        if abs(out[a]["r_displacement"] - out[b]["r_displacement"]) > 1.0e-9:
            raise ValueError("Unequal target sizes")
    for scores in out.values():
        diff = scores["minimum_missing"] - out["anchor"]["minimum_missing"]
        if abs(diff - scores["lost_from_anchor"] + scores["gained_from_anchor"]) > 1.0e-10:
            raise ValueError("Incorrect missing partition")
    data = dict(
        version=tag, sp=r.sp, uid=r.uid, corpus=r.corpus, source=r.digest, sites=len(ix), scores=out
    )
    clean()
    save(dest, data)
    return data


def report(records, tag):
    import csv

    index = {(r["sp"], r["uid"]): r for r in records}
    matched = 0
    with (DOCS / "transfer.csv").open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            if row["arm"] in ("base", "anchor", "joint"):
                obs = index[row["speaker"], row["uid"]]["scores"][row["arm"]]
                for k in ("minimum_missing", "minimum_octave", "command", "neighbors"):
                    if abs(obs[k] - float(row[k])) > 1.0e-10:
                        raise ValueError("Mismatch against P3")
                matched += 1
    if matched != 330:
        raise ValueError("Missing frozen R5.2 checks")
    compare("support_text", records, tag, MAIN, EXTRA, text=True, metadata=dict(matched=matched))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    tag = verify(args.task == "record")
    print(tag, flush=True)
    if args.task in ("run", "report"):
        items = public.examples()
        if args.task == "report" and any(not path(r).exists() for r in items):
            raise ValueError("Missing text interventions")
        dtag = domain_study.verify()
        report(paired.collect([(r, tag, dtag) for r in items], args.workers, one), tag)
