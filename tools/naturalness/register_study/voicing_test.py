"""W17. Separate voicing repair artifacts from shape substitutions at a fixed C0 energy."""

from __future__ import annotations
import argparse
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.render import speech
from . import corpus, voicing, oracle, realign, comparison, stats, path_test
from .freeze import lock

NAME = "voicing_test"
ROOT = corpus.CACHE / NAME
PAIRS = (
    ("raw", "snap"),
    ("free", "snap"),
    ("free_uv", "snap"),
    ("free_v", "snap"),
    ("free", "raw"),
    ("snap_uv", "snap_v"),
    ("uv", "v"),
    ("bright", "dim"),
    ("mismatch", "match"),
    ("1111", "free"),
    ("free", "1111"),
    ("snap", "1111"),
)
TESTS = tuple(
    (a, b, k)
    for a, b, keys in (
        ("raw", "snap", ("color", "sse_mismatch")),
        ("free", "snap", ("color", "change", "sse_uv_miss", "sse_vu")),
        ("snap_uv", "snap_v", ("color",)),
        ("uv", "v", ("color", "sse_weighted_all", "sse_all", "motion")),
        ("bright", "dim", ("color",)),
        ("mismatch", "match", ("color",)),
    )
    for k in keys
)


def verify(record=False):
    return lock(
        NAME,
        {"a": path_test.verify()},
        ("voicing", "voicing_test"),
        record=record,
        observed=ROOT.exists(),
    )


def measure(r, m, tag):
    z = realign.make(r, m)
    c = z.pair.expected
    n = len(c.voiced)
    ref = oracle.analysis(corpus.reference(r), n, True)
    part = voicing.summary(z, 10.0 ** (ref[0] / 10.0), ref)
    muted = read(corpus.DOCS / ("oracle_" + m + ".json"))["pcm"][r["uid"]]
    scores = {}
    hashes = {}
    for name, u in voicing.commands(z):
        y = speech(u, r["seed"])
        hashes[name] = pcm_hash(y)
        key = {"snap": "1101", "1111": "1111"}.get(name)
        if key and muted[key] != hashes[name]:
            raise ValueError("Prior endpoint changed")
        obs = oracle.analysis(y, n)
        o = oracle.metric(ref, obs, z.pair)
        o.update({"sse_" + k: v for k, v in voicing.partition(z, ref, obs).items()})
        if abs(o["sse_all"] - o["color"] ** 2) > 1.0e-7:
            raise ValueError("Mismatched cost")
        scores[name] = o
    if tuple(scores) != voicing.LABELS:
        raise ValueError("Missing arm")
    clean()
    return dict(
        uid=r["uid"],
        sp=r["sp"],
        part=r["part"],
        method=m,
        version=tag,
        source=r["source"],
        hashes=hashes,
        quality=part,
        scores=scores,
    )


def one(job):
    r, m, tag, report = job
    if r not in oracle.selected() or m not in oracle.METHODS:
        raise ValueError("Open cases only")
    p = ROOT / m / (r["uid"] + ".json")
    if not report and not p.exists():
        save(p, measure(r, m, tag))
    z = read(p)
    if (r["uid"], r["part"], tag, r["source"], m) != tuple(
        z[k] for k in ("uid", "part", "version", "source", "method")
    ):
        raise ValueError("Stale result")
    return z


def run(tag, workers, report):
    jobs = [(r, m, tag, report) for m in oracle.METHODS for r in oracle.selected()]
    results = {m: [] for m in oracle.METHODS}
    for z in stream(one, jobs, workers):
        print(z["method"], z["uid"], flush=True)
        results[z["method"]].append(z)
    for m, rows in results.items():
        if len(rows) != 19:
            raise ValueError("Incomplete panel")
        out = comparison.describe(rows, TESTS if m == "bands" else (), PAIRS)
        out["quality"] = {z["uid"]: z["quality"] for z in rows}
        stats.export(NAME + "_" + m, rows, out)
        data = [dict(z, scores=voicing.explain(z["scores"])) for z in rows]
        parts = comparison.describe(
            data, (), (("uv", "v"), ("mismatch", "match"), ("snap_uv", "snap_v"))
        )
        stats.export(NAME + "_parts_" + m, data, parts)
        print(m, {k: round(x["sse_all"], 3) for k, x in parts["means"].items()})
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
