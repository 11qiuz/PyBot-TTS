"""Harmonic masking under an unknown moving envelope. See sampling-protocol.md."""

from __future__ import annotations
import argparse
import numpy as np
from . import additional, paired
from .control import clean
from .corpus import CACHE, DOCS, save, read
from .identity import probes, pole_interpolate
from .moment_study import version
from .readout import rms
from .secant import apply, geometry
from .study_lock import lock
from .sweep import parameters, HORIZONS, open_case, select_hidden, models

FITS = DOCS / "sampling-fits.json"
ROOT = CACHE / "sampling"
MAIN = (
    ("sweep", "linear"),
    ("sweep", "inverted"),
    ("signed", "near"),
    ("signed", "static"),
    ("signed", "anti"),
)
PRIMARY = tuple(("train", a, b, "rmse") for a, b in MAIN)
PAIRS = MAIN + (
    ("pole", "linear"),
    ("cubic", "linear"),
    ("static", "linear"),
    ("near", "static"),
    ("signed", "linear"),
    ("near_signed", "near_near"),
    ("near_signed", "signed"),
    ("near_sweep", "linear"),
    ("near_signed", "near_anti"),
)


def verify(record=False):
    version()
    params = parameters()
    if record and not ROOT.exists() and not FITS.exists():
        save(FITS, params)
    if read(FITS) != params:
        raise ValueError("Changed spectral coefficients")
    return lock(
        "sampling",
        ("secant", "sweep", "sweep_study", "identity", "additional", "paired", "domain_study"),
        extra=(FITS, additional.PATH, DOCS / "joint-lock.json"),
        record=record,
        started=ROOT.exists(),
    )


def predict(case, speaker, h):
    out = apply(case.data(), models(speaker, h))
    out["pole"], bad = pole_interpolate(case.odd, case.pitch[:, 1], case.db[:, 1])
    return out, float(bad.mean())


def score(a, y, x):
    e = y - a
    return dict(
        rmse=rms(e),
        mae=float(np.mean(abs(e))),
        bias=float(np.mean(e)),
        tail=float(np.mean(abs(e) > 6.0)),
        delta=rms(y - x),
    )


def slices(case, estimates, a):
    # Breakdowns use only exposed features, before looking at the error.
    _, motion, _ = geometry(case.odd, case.pitch, case.db)
    motion = np.max(abs(motion), axis=1)
    change = case.db[:, [0, 2]] - case.db[:, [1]]
    variation = np.std(change, axis=2).mean(1)
    labels = {
        "low": case.pitch[:, 1] * case.odd < 2000,
        "high": case.pitch[:, 1] * case.odd >= 2000,
        "still": motion < 0.35,
        "medium": (motion >= 0.35) & (motion <= 1.25),
        "wide": motion > 1.25,
        "steady": variation < 3.0,
        "changing": variation >= 3.0,
        "middle_steady": (motion >= 0.35) & (motion <= 1.25) & (variation < 3.0),
    }
    return {
        k: dict(
            n=int(mask.sum()),
            sse={arm: float(np.sum((y[mask] - a[mask]) ** 2)) for arm, y in estimates.items()},
        )
        for k, mask in labels.items()
    }


def path(r):
    return ROOT / (r["uid"] + ".json")


def one(job):
    r, tag = job
    if r["fold"] != "sampling":
        raise ValueError("Only the sampling block is eligible")
    dest = path(r)
    if dest.exists():
        rec = read(dest)
        if (rec["version"], rec["source"]) != (tag, r["source"]):
            raise ValueError("Changed measurement")
        return rec
    f, even, odd = open_case(r)
    far, near = [select_hidden(f, even, h) for h in HORIZONS]
    for attr in ("time", "odd", "floor"):
        if not np.array_equal(getattr(far, attr), getattr(near, attr)):
            raise ValueError("Mismatched sites")
    p, m = predict(far, r["sp"], HORIZONS[0])
    q, _ = predict(near, r["sp"], HORIZONS[1])
    for key in ("linear", "cubic", "static", "pole"):
        if not np.array_equal(p[key], q[key]):
            raise ValueError("Single-frame control changed")
    p.update({"near_" + k: q[k] for k in ("near", "signed", "anti", "sweep")})
    target = far.held(odd)
    scores = {k: score(target, y, p["linear"]) for k, y in p.items()}
    rec = dict(
        version=tag,
        source=r["source"],
        sp=r["sp"],
        uid=r["uid"],
        corpus=r["fold"],
        sites=len(target),
        centers=len(np.unique(far.time)),
        invalid=m,
        scores=scores,
        groups=slices(far, p, target),
    )
    clean()
    save(dest, rec)
    return rec


def report(rows, tag):
    if len(rows) != 72:
        raise ValueError("Unbalanced sample")
    result = paired.describe(rows, PAIRS, primary=PRIMARY)
    groups = {}
    for key in rows[0]["groups"]:
        cells = [r["groups"][key] for r in rows]
        n = sum(c["n"] for c in cells)
        if not n:
            continue
        groups[key] = dict(
            count=n,
            rmse={a: float(np.sqrt(sum(x["sse"][a] for x in cells) / n)) for a in cells[0]["sse"]},
        )
    result.update(
        version=tag,
        primary=PRIMARY,
        synthetic=probes(),
        centers=sum(r["centers"] for r in rows),
        invalid=float(np.mean([r["invalid"] for r in rows])),
        pooled=groups,
    )
    paired.export("sampling", rows, result)
    print(result["sites"], result["centers"])
    for k in result["scores"]:
        print(k, round(result["scores"][k]["rmse"]["mean"], 4))
    for a, b in MAIN:
        m = result["contrasts"][a + "-" + b]["rmse"]
        print(a, b, np.round([m[x] for x in ("mean", "lo", "hi")], 5), m["negative"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    tag = verify(args.task == "record")
    print(tag, flush=True)
    if args.task in ("run", "report"):
        items = additional.rows("sampling")
        if args.task == "report" and any(not path(r).exists() for r in items):
            raise ValueError("Incomplete")
        report(paired.collect([(r, tag) for r in items], args.workers, one), tag)
