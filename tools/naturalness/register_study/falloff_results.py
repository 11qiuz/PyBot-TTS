"""W34c export fix. Resolve the reference indices before scoring any treatment.

The original per-line run collected valid full-line data, including hashes for
all the outputs. Edge measurements were incomplete for arms listed before
'base'. Replay the *text synthesis* and match all hashes and all existing
edge measurements. Neither the fit nor any contrast is changed.
"""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics.control import HOP, clean, stream
from ..c0_dynamics.public import pcm_hash
from . import corpus, spoken_test, stats, extended, falloff_test as ft, quiet, falloff_audio
from .freeze import lock

NAME = "falloff_results"
ROOT = corpus.CACHE / (ft.NAME + "_inside")


def verify(record=False):
    return lock(
        NAME,
        {"a": ft.verify()},
        ("falloff_results", "falloff_audio"),
        record=record,
        observed=ROOT.exists(),
        extras=(falloff_audio.INDEX,),
    )


def complete(r, old):
    ref = corpus.reference(r)
    x = ft.traces(ref, (len(ref) + HOP - 1) // HOP, True)[0]
    roots = quiet.cuts(x)
    c = corpus.load(r, True)
    w, b = extended.plan(r)
    z = {}
    for k, y, u, *_ in ft.takes(c, r["seed"], w, b):
        if pcm_hash(y) != old["hashes"][k]:
            raise ValueError("Changed emission")
        z[k] = ft.traces(y, len(u.voiced))[0]
    fixed = quiet.cuts(z["base"])
    if z.keys() != old["hashes"].keys() or [len(roots), len(fixed)] != old["counts"]:
        raise ValueError("Changed count")
    scores = {}
    if roots and fixed:
        ref = ft.features(x, roots)
        scores = {k: ft.compare(ref, ft.features(v, fixed)) for k, v in z.items()}
    clean()
    return dict(
        uid=r["uid"],
        sp=r["sp"],
        part=r["part"],
        scores=scores,
        version=old["version"],
        hashes=old["hashes"],
    )


def one(job):
    r, tag, name, report = job
    old = read(corpus.CACHE / name / (r["uid"] + ".json"))
    p = corpus.CACHE / (name + "_inside") / (r["uid"] + ".json")
    if not report and not p.exists():
        save(p, complete(r, old))
    z = read(p)
    if (z["version"], z["uid"], z["hashes"]) != (tag, r["uid"], old["hashes"]):
        raise ValueError("Stale edge measurements")
    if any(z["scores"][k] != v for k, v in old["edges"].items()):
        raise ValueError("Existing comparisons changed")
    return z, old["counts"]


def run(tag, workers, report, part="probe", name=ft.NAME):
    if (part == "probe") != (name == ft.NAME):
        raise ValueError("Separate registration required")
    spoken_test.study(tag, workers, report, part, name, ft.measure, ft.PRIMARY, ft.EXTRA)
    rows = []
    n = {}
    for z, counts in stream(one, [(r, tag, name, report) for r in spoken_test.rows(part)], workers):
        n[z["uid"]] = counts
        if z["scores"]:
            rows.append(z)
    if rows:
        out = stats.describe(rows, ft.EDGE, ft.MASS)
        stats.export(name + "_inside", rows, dict(version=tag, n=n, **out))
    print("complete", len(rows), n)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(ft.verify(), a.workers, a.task == "report")
