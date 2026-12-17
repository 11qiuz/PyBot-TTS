"""W39b. Equal composite power in a pulse need not imply equal temporal dynamics."""

from __future__ import annotations
from dataclasses import replace
import argparse
from ..c0_dynamics.control import stream, analyse, clean
from ..c0_dynamics.corpus import read
from ..c0_dynamics.excitation import prepare
from ..c0_dynamics.public import pcm_hash
from . import (
    arrow,
    arrow_test,
    stats,
    corpus,
    witness_test,
    pulse_pair as pp,
    mod_test,
    open_controls,
)
from .freeze import lock

NAME = "pulse_pair_test"
ROOT = corpus.CACHE / NAME
CENTERS = (
    "mean_detail_center",
    "mean_detail_best",
    "mean_detail_force",
    "mean_detail_cycle",
    "mean_mid_best",
)
LOSSES = ("inner_curve", "inner_center", "inner_best", "inner_cycle", "spectral", "power")
PRIMARY = tuple(
    (a, b, k)
    for a, b, keys in [
        ("base", "ref", CENTERS),
        ("angle", "gain", CENTERS + LOSSES),
        ("angle", "base", LOSSES),
        ("gain", "base", LOSSES),
        ("angle", "fixed", LOSSES[:4]),
        ("angle", "recur", LOSSES[:4]),
        ("angle", "cross", LOSSES[:4]),
    ]
    for k in keys
)


def verify(record=False):
    return lock(
        NAME,
        {"a": witness_test.verify()},
        ("pulse_pair", "pulse_pair_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(corpus.DOCS / "witness_test.json",),
    )


def measure(r, tag):
    y = corpus.reference(r)
    c = analyse(y) if r["part"] == "eval" else open_controls.load(r)
    sites = arrow.choose(c)
    ref = pp.observe(y, sites, True)
    a = prepare(c, r["seed"])
    panel = {k: [] for k in pp.ARMS}
    hashes = {}
    for seed in mod_test.SEEDS:
        eng = pp.pf.build(replace(a, seed=a.seed + seed))
        h = {}
        for k in pp.ARMS:
            w = pp.render(eng, k)
            z = pp.observe(w, sites)
            panel[k].append(pp.compare(ref, z))
            h[k] = pcm_hash(w)
        hashes[str(seed)] = h
    scores = {"ref": pp.compare(ref, ref)}
    scores.update({k: arrow_test.summary(x) for k, x in panel.items()})
    clean()
    return dict(
        version=tag,
        uid=r["uid"],
        sp=r["sp"],
        part=r["part"],
        source=r["source"],
        hashes=hashes,
        sites=len(sites.ix),
        scores=scores,
    )


def report_group(rows, tag, name, prior):
    old = read(corpus.DOCS / (prior + ".json"))
    out = {}
    for z in rows:
        for seed, arms in z["hashes"].items():
            if old["pcm"][z["uid"]][seed]["base"] != arms["base"]:
                raise ValueError("Base waveform changed")
    for sp in mod_test.VOICES:
        group = [z for z in rows if z["sp"] == sp]
        extra = tuple(
            (a, b, k)
            for a, b in [(t, "base") for t in pp.ARMS if t != "base"]
            + [("angle", "gain"), ("base", "ref")]
            for k in (
                *LOSSES,
                *CENTERS,
                "inner_force",
                "mean_detail_lost",
                "mean_body_best",
                "mean_core_center",
                "mean_edge_best",
                "mean_mid_cycle",
                "mean_body_cycle",
                "mean_core_cycle",
                "mean_edge_cycle",
                "spread_detail_curve",
                "mid_curve",
                "core_curve",
                "edge_curve",
            )
            if (a, b, k) not in PRIMARY
        )
        out[sp] = stats.describe(group, PRIMARY, extra)
    stats.export(
        name,
        rows,
        dict(
            version=tag,
            speakers=out,
            sites={x["uid"]: x["sites"] for x in rows},
            example=pp.witness_moments(),
            pcm={x["uid"]: x["hashes"] for x in rows},
        ),
    )


def run(tag, workers, report, part="open", name=NAME, prior="arrow_test"):
    if (part == "eval") == (name == NAME):
        raise ValueError("Separate registration required")
    jobs = [(r, tag, report, corpus.CACHE / name, measure) for r in mod_test.selection(part)]
    rows = []
    for row in stream(arrow_test.one, jobs, workers):
        rows.append(row)
        print(row["uid"], row["sites"], flush=True)
    if part == "open":
        for k in ("enroll", "probe"):
            report_group([r for r in rows if r["part"] == k], tag, name + "_" + k, prior + "_" + k)
    else:
        report_group(rows, tag, name, prior)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
