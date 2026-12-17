"""W18a. Does C0 lose short-time coordination on one side of a voicing boundary only?"""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import HOP, clean, analyse, stream
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.render import speech
from ..c0_dynamics.corpus import read, save
from . import corpus, stats, modulation as mod, open_controls, weight_test
from .freeze import lock

NAME = "mod_test"
ROOT = corpus.CACHE / NAME
VOICES = corpus.VOICES[:3]
SEEDS = (0, 733, 5021)
PRIMARY = tuple(
    ("mean", "ref", name + "_" + k)
    for name in ("v", "on", "off", "dim")
    for k in ("corr", "delay", "peaks")
)


def selection(part):
    if part not in ("open", "eval"):
        raise ValueError("Unknown branch")
    return [
        r for r in corpus.rows() if r["sp"] in VOICES and (r["part"] == "eval") == (part == "eval")
    ]


def verify(record=False):
    return lock(
        NAME,
        {"a": weight_test.verify()},
        ("modulation", "mod_test"),
        record=record,
        observed=ROOT.exists(),
        extras=tuple(open_controls.path(r) for r in selection("open")),
    )


def measure(r, tag):
    real = corpus.reference(r)
    c = open_controls.load(r) if r["part"] != "eval" else analyse(real)
    sites = mod.sites(c)
    counts = {k: int(u.sum()) for k, u in sites.groups.items()}
    eligible = tuple(k for k, v in counts.items() if v >= 4)
    hashes = {}
    out = {}
    for trial, d in enumerate(SEEDS):
        y = speech(c, r["seed"] + d)
        hashes[str(d)] = pcm_hash(y)
        for label in ("short", "wide"):
            if trial == 0:
                out[label] = {"ref": mod.evaluate(real, sites, 0, label, eligible)}
            out[label][str(d)] = mod.evaluate(y, sites, HOP // 2, label, eligible)
    clean()
    return dict(
        uid=r["uid"],
        sp=r["sp"],
        part=r["part"],
        version=tag,
        source=r["source"],
        hashes=hashes,
        counts=counts,
        measures=out,
    )


def one(job):
    r, tag, report, root = job
    p = root / (r["uid"] + ".json")
    if not report and not p.exists():
        save(p, measure(r, tag))
    z = read(p)
    if (r["uid"], r["part"], tag, r["source"]) != tuple(
        z[k] for k in ("uid", "part", "version", "source")
    ):
        raise ValueError("Stale result")
    return z


def columns(row, variant, group):
    keys = tuple(k for k in row["measures"][variant]["ref"] if k.split("_")[0] in group)
    d = row["measures"][variant]
    out = {k: {a: v[a] for a in keys} for k, v in d.items()}
    out["mean"] = {k: float(np.mean([out[str(s)][k] for s in SEEDS])) for k in keys}
    return dict(row, scores=out)


def report_group(name, rows, tag, primary):
    speakers = {}
    for speaker in VOICES:
        z = [r for r in rows if r["sp"] == speaker]
        p = primary if speaker == "welt" else ()
        extra = [
            (str(k), "ref", m)
            for k in (*SEEDS, "mean")
            for m in z[0]["scores"]["ref"]
            if (str(k), "ref", m) not in p
        ]
        speakers[speaker] = stats.describe(z, p, extra)
    obj = dict(
        version=tag,
        speakers=speakers,
        sites={z["uid"]: z["counts"] for z in rows},
        pcm={z["uid"]: z["hashes"] for z in rows},
    )
    stats.export(name, rows, obj)
    for a, b, k in primary:
        d = speakers["welt"]["contrasts"][a + "-" + b][k]
        print(name, k, *[round(d[j], 4) for j in ("mean", "lo", "hi", "negative")])


def run(tag, workers, report, part="open", name=NAME):
    if (part == "eval") == (name == NAME):
        raise ValueError("Separate registration required")
    rows = []
    for r in stream(one, [(r, tag, report, corpus.CACHE / name) for r in selection(part)], workers):
        rows.append(r)
        print(name, r["uid"], flush=True)
    for k in ("short", "wide"):
        # Report dark and bright on their own eligible sets; do not silently drop a short case elsewhere.
        for group, labels in (
            ("core", ("v", "on", "off", "uv")),
            ("dim", ("dim",)),
            ("bright", ("bright",)),
        ):
            usable = [
                columns(r, k, labels) for r in rows if min(r["counts"][f] for f in labels) >= 4
            ]
            tests = (
                tuple(x for x in PRIMARY if x[2].split("_")[0] in labels) if k == "short" else ()
            )
            report_group(name + "_" + k + "_" + group, usable, tag, tests)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
