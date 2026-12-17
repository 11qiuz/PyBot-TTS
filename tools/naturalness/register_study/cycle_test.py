"""W30b. Test moment calibration on fully generated speech. No phase or residual targets."""

from __future__ import annotations
import argparse
from dataclasses import replace
import numpy as np
from ..c0_dynamics.control import analyse, clean, stream
from ..c0_dynamics.corpus import read
from ..c0_dynamics.excitation import prepare
from ..c0_dynamics.public import pcm_hash
from . import (
    arrow,
    arrow_test,
    cycle_fit,
    cyclic as cy,
    pulse_form as pf,
    stats,
    corpus,
    mod_test,
    open_controls,
)
from .freeze import lock

NAME = "cycle_test"
ROOT = corpus.CACHE / NAME
ANCHORS = ("base", "no_lf", "minimum", "even")
TRIALS = (*ANCHORS, *cy.MODES, "mismatch", "shuffle", "invert", "mean")
KEYS = (
    "objective",
    "orientation",
    "bias_orientation",
    "fixed_orientation",
    "energy",
    "cubic",
    "sharpness",
    "asymmetry",
)
PRIMARY = tuple(
    ("context", k, m)
    for k, metrics in [
        ("base", KEYS + ("repeat", "power", "spectral", "deep", "upper", "fixed_energy")),
        ("no_lf", KEYS + ("repeat", "spectral")),
        ("minimum", KEYS),
        ("even", ("objective", "orientation", "sharpness", "asymmetry")),
        ("constant", ("objective", "orientation", "fixed_orientation", "deep", "upper", "cubic")),
        ("pitch", ("objective", "orientation", "deep")),
        ("mismatch", ("objective", "orientation", "cubic", "fixed_orientation")),
        ("shuffle", ("objective", "orientation", "deep")),
        ("direction", ("objective", "orientation", "sharpness")),
        ("third", ("objective", "orientation", "cubic")),
    ]
    for m in metrics
)
EXTRA = tuple(
    (a, b, k)
    for a, b in [
        *((m, "base") for m in TRIALS if m != "base"),
        ("context", "invert"),
        ("context", "mean"),
    ]
    for k in (
        *KEYS,
        "power",
        "spectral",
        "repeat",
        "deep",
        "upper",
        "fixed_energy",
        "fixed_cubic",
        "mean_asymmetry",
        "mean_sharpness",
        "mean_repeat",
    )
    if (a, b, k) not in PRIMARY
)


def verify(record=False):
    return lock(
        NAME,
        {"a": arrow_test.verify()},
        ("cyclic", "cycle_fit", "cycle_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(cy.PROFILE,),
    )


def microphones(r):
    y = corpus.reference(r)
    c = analyse(y) if r["part"] == "eval" else open_controls.load(r)
    sites = arrow.choose(c)
    return c, sites, arrow_test.meter(y, sites, True)


def vector(d):
    return np.column_stack((d["orientation"], d["cubic"], d["sharpness"], d["asymmetry"] ** 2))


def actual(a, b, period):
    out = arrow.compare(a, b)
    w = np.full(len(period), 1.0 / len(period))
    out["objective"] = cycle_fit.penalty(vector(b), vector(a), w, "context")[0]
    index = np.argsort(-period, kind="stable")
    n = max(1, len(index) * 3 // 10)
    for key, ids in (("deep", index[:n]), ("upper", index[n:])):
        out[key] = float(np.sqrt(np.mean((a["orientation"][ids] - b["orientation"][ids]) ** 2)))
    return out


def output(q, sp, k):
    if k in ANCHORS:
        return pf.render(q, pf.FORMS[k])
    if k == "mismatch":
        other = "welt" if sp != "welt" else "ssb0073"
        return cy.render(q, *cy.material(other, "context"))
    mode = k if k in cy.MODES else "context"
    how = "keep" if k in cy.MODES else k
    return cy.render(q, *cy.material(sp, mode), arrangement=how)


def measure(r, tag):
    c, sites, ref = microphones(r)
    src = prepare(c, r["seed"])
    panel = {k: [] for k in TRIALS}
    hashes = {}
    for s in mod_test.SEEDS:
        eng = pf.build(replace(src, seed=src.seed + s))
        h = {}
        for k in TRIALS:
            y = output(eng, r["sp"], k)
            panel[k].append(arrow_test.meter(y, sites, False))
            h[k] = pcm_hash(y)
        hashes[str(s)] = h
    scores = {"ref": actual(ref, ref, sites.period)}
    scores.update(
        {
            k: arrow_test.summary([actual(ref, v, sites.period) for v in seq])
            for k, seq in panel.items()
        }
    )
    means = {"ref": arrow_test.curves([ref]), **{k: arrow_test.curves(v) for k, v in panel.items()}}
    clean()
    return dict(
        sp=r["sp"],
        uid=r["uid"],
        source=r["source"],
        part=r["part"],
        scores=scores,
        version=tag,
        hashes=hashes,
        means=means,
        sites=len(sites.ix),
    )


def describe(rows, name, tag, baseline):
    obj = {}
    old = read(corpus.DOCS / (baseline + ".json"))
    for r in rows:
        for s, h in r["hashes"].items():
            if any(h[k] != old["pcm"][r["uid"]][s][k] for k in ANCHORS):
                raise ValueError("Prior C0 differs")
    for sp in mod_test.VOICES:
        records = [r for r in rows if r["sp"] == sp]
        d = stats.describe(
            records, PRIMARY if sp == "welt" else (), EXTRA if sp == "welt" else PRIMARY + EXTRA
        )
        d["curves"] = {
            k: {m: np.mean([r["means"][k][m] for r in records], 0).tolist() for m in readings}
            for k, readings in records[0]["means"].items()
        }
        obj[sp] = d
        for k in ("base", "no_lf", "constant", "context"):
            print(
                name,
                sp,
                k,
                *[
                    round(d["means"][k][m], 4)
                    for m in ("objective", "orientation", "sharpness", "spectral")
                ],
            )
    stats.export(
        name, rows, dict(speakers=obj, version=tag, pcm={r["uid"]: r["hashes"] for r in rows})
    )


def run(tag, workers, report, part="open", name=NAME, baseline="arrow_test"):
    if (part == "eval") == (name == NAME) or (part == "eval") == (baseline == "arrow_test"):
        raise ValueError("Separate registration required")
    pool = mod_test.selection(part)
    rows = []
    for z in stream(
        arrow_test.one, [(r, tag, report, corpus.CACHE / name, measure) for r in pool], workers
    ):
        print(name, z["uid"], flush=True)
        rows.append(z)
    if part == "open":
        for k in ("enroll", "probe"):
            describe([r for r in rows if r["part"] == k], name + "_" + k, tag, baseline + "_" + k)
    else:
        describe(rows, name, tag, baseline)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
