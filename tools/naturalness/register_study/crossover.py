"""W13. Cross over synthesized energy below and above the low harmonics, matched in power."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.public import pcm_hash
from . import continuity, continuity_response, timing_test, corpus, source, comparison, stats
from .freeze import lock

NAME = "crossover"
ROOT = corpus.CACHE / NAME
KEYS = ("entire", "whole_low", "fixed_first", "high", "f50")
PAIRS = (
    ("below", "upper"),
    ("below", "axis"),
    ("upper", "axis"),
    ("both", "axis"),
    ("moving_power", "both"),
    ("moving", "moving_power"),
    ("moving", "axis"),
)
TESTS = tuple((a, b, k) for a, b in PAIRS[:2] for k in KEYS)


def verify(record=False):
    return lock(
        NAME,
        {"a": timing_test.verify()},
        (
            "continuity",
            "continuity_response",
            "crossover",
            "pair_clock",
            "breath_time",
            "breath_response",
            "motion_response",
        ),
        record=record,
        observed=ROOT.exists(),
        extras=(
            continuity_response.INDEX,
            corpus.DOCS / "breath-response.json",
            corpus.DOCS / "motion-response.json",
        ),
    )


def effects(s):
    ans = {}
    for k in KEYS:
        a, b, c, d, e, f = [
            s[u][k] for u in ("axis", "below", "upper", "both", "moving_power", "moving")
        ]
        parts = dict(
            low=0.5 * ((b - a) + (d - c)),
            higher=0.5 * ((c - a) + (d - b)),
            dispersion=e - d,
            power=f - e,
        )
        if not np.isclose(sum(parts.values()), f - a):
            raise ValueError("Unexplained contribution")
        ans[k] = parts
    return {part: {k: d[part] for k, d in ans.items()} for part in parts}


def measure(r, tag):
    arms = continuity_response.alternatives(r)
    if tuple(arms) != continuity.READER:
        raise ValueError("Unexpected crossover panel")
    waves = {k: source.render(s).normalized for k, s in arms.items()}
    scores = continuity_response.response(waves)
    hashes = {k: pcm_hash(y) for k, y in waves.items()}
    clean()
    return dict(
        uid=r["uid"],
        part=r["part"],
        sp=r["sp"],
        source=r["source"],
        scores=scores,
        hashes=hashes,
        version=tag,
    )


def one(job):
    r, tag, report, root = job
    if r["sp"] != "welt" or r["part"] not in ("probe", "eval"):
        raise ValueError("Wrong set")
    p = root / (r["uid"] + ".json")
    if not report and not p.exists():
        save(p, measure(r, tag))
    z = read(p)
    if (r["uid"], r["part"], tag, r["source"]) != tuple(
        z[k] for k in ("uid", "part", "version", "source")
    ):
        raise ValueError("Stale result")
    return z


def run(tag, workers, report, part="probe", name=NAME):
    if part not in ("probe", "eval") or (part == "eval") == (name == NAME):
        raise ValueError("Unexpected branch")
    records = []
    for z in stream(
        one, [(r, tag, report, corpus.CACHE / name) for r in corpus.rows(part, "welt")], workers
    ):
        records.append(z)
        print(name, z["uid"], flush=True)
    out = comparison.describe(records, TESTS, PAIRS)
    stats.export(name, records, out)
    rows = [dict(z, scores=effects(z["scores"])) for z in records]
    parts = stats.describe(rows, (), [("low", "higher", k) for k in KEYS])
    parts.update(version=tag)
    stats.export(name + "_effects", rows, parts)
    for a, b, k in TESTS:
        z = out["contrasts"][a + "-" + b][k]
        print(a, b, k, *[round(z[j], 3) for j in ("mean", "lo", "hi", "negative")])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
