"""W35a. Natural phonation can dip too. Compare the same eligible contacts."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import clean, stream
from ..c0_dynamics.corpus import save, read
from . import (
    corpus,
    stats,
    falloff_results,
    extended,
    recital,
    retime,
    loop_data as ld,
    loops,
    interruptions as ig,
    matching,
)
from .freeze import lock

NAME = "drop_test"
FILE = corpus.DOCS / "drop-counts.json"
ROOT = corpus.CACHE / NAME
TARGETS = ("mic", "plan", "r52", "c0")
PRIMARY = tuple(
    (a, b, k)
    for a, b in (("plan", "mic"), ("plan", "c0"))
    for k in (
        "long",
        "gap",
        "low",
        "cycle",
        "valley",
        "width",
        "edge",
        "edge_low",
        "fast",
        "energy",
        "notch",
    )
)


def verify(record=False):
    return lock(
        NAME,
        {"a": falloff_results.verify()},
        ("interruptions", "drop_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(ld.INDEX,),
    )


def study(w, casts, marks, voices, sites):
    fam = loops.family(w)
    j, _ = loops.runs(w, casts["plan"].span, len(casts["plan"].curve))
    out = []
    for i in j + 1:
        name = str(fam[i])
        if name not in ig.TYPES:
            continue
        scores = {}
        for k in TARGETS:
            a, b = marks[k][i - 1 : i + 1]
            if b - a < 3:
                break
            scores[k] = ig.describe(casts[k].curve, voices[k], a, b)
        if len(scores) == len(TARGETS):
            out.append(dict(j=int(i), family=name, eligible=i in sites, scores=scores))
    return out


def one(job):
    r, tag, report = job
    path = ROOT / (r["uid"] + ".json")
    if not path.exists() and not report:
        c = corpus.load(r, True)
        v = extended.labels(r).voiced
        w, b = extended.plan(r)
        m = retime.apply(c, recital.clock(c, w, b)).voiced
        voices = {"r52": c.voiced, "mic": v, "c0": v, "plan": m}
        panels = []
        for alt in (False, True):
            casts = ld.load(r, read(ld.INDEX)["version"], alt, alt)[0]
            if any(len(z.curve) != len(voices[k]) for k, z in casts.items()):
                raise ValueError("Mismatched clock")
            marks = {k: loops.runs(w, z.span, len(z.curve))[1] for k, z in casts.items()}
            sites = {d.index for d in ig.classify(w, casts["plan"].span, m)}
            panels.append(study(w, casts, marks, voices, sites))
        save(path, dict(version=tag, uid=r["uid"], sp=r["sp"], part=r["part"], panels=panels))
    z = read(path)
    if (z["version"], z["uid"], z["sp"], z["part"]) != (tag, r["uid"], r["sp"], r["part"]):
        raise ValueError("Stale results")
    clean()
    return z


def panel(data, n, mode):
    result = []
    pile = []
    for row in data:
        z = row["panels"][n]
        if mode in ("go", "stop"):
            z = [v for v in z if v["eligible"]]
        group = "stop" if mode in ("stop", "closure") else "sonorant"
        if mode == "zero":
            z = [v for v in z if v["family"] == "vowel"]
        else:
            z = [v for v in z if (v["family"] == "stop") == (group == "stop")]
        if not z:
            continue
        pile.extend(z)
        scores = {
            k: {m: float(np.mean([d["scores"][k][m] for d in z])) for m in z[0]["scores"][k]}
            for k in TARGETS
        }
        result.append(dict(uid=row["uid"], sp=row["sp"], part=row["part"], scores=scores))
    counts = dict(
        contacts=len(pile),
        lines=len(result),
        long={k: sum(d["scores"][k]["long"] for d in pile) for k in TARGETS},
        by_family={k: sum(d["family"] == k for d in pile) for k in ig.TYPES},
    )
    return result, counts


def run(tag, workers, report):
    rows = list(stream(one, [(r, tag, report) for r in matching.train_rows()], workers))
    summary = {}
    for n, suffix in enumerate(("", "_wide")):
        for mode in ("zero", "soft", "closure", "go", "stop"):
            out, counts = panel(rows, n, mode)
            name = NAME + "_" + mode + suffix
            z = stats.describe(out, PRIMARY)
            stats.export(name, out, dict(version=tag, counts=counts, **z))
            summary[name] = counts
            print(name, counts, flush=True)
    if not report and not FILE.exists():
        save(FILE, summary)
    if read(FILE) != summary:
        raise ValueError("Changed counts")
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
