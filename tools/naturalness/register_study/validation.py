"""W1-W3 matched-text validation. Never optimize on this branch."""

from __future__ import annotations

import argparse
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics.control import stream, clean
from ..c0_prediction import depth, moments, order_study
from . import corpus, panel, calibrate, body, cadence, contrast, pacing, stats
from .freeze import lock

ROOT = corpus.CACHE / "validation"
TONE = (
    ("joint", "base", "fixed_low_harmonic"),
    ("joint", "base", "fixed_periodicity"),
    ("joint", "base", "err_entire"),
    ("joint", "base", "spectrum"),
    ("joint", "matched", "fixed_low_harmonic"),
    ("joint", "matched", "fixed_periodicity"),
    ("joint", "static", "fixed_low_harmonic"),
    ("joint", "reverse", "fixed_low_harmonic"),
    ("joint", "static", "err_fixed_difference"),
    ("joint", "swap", "fixed_harmonic"),
)
TIME = (
    ("both", "original", "allocation"),
    ("both", "original", "err_open_time"),
    ("both", "original", "err_pause_time"),
    ("both", "uniform", "allocation"),
    ("both", "tempo", "allocation"),
    ("both", "pauses", "allocation"),
)
FULL = tuple(
    ("split", "base", k)
    for k in (
        "low_harmonic",
        "periodicity",
        "spectrum",
        "time_allocation",
        "high_bands",
        "low_bands",
    )
) + (
    ("plain", "w2", "exposure"),
    ("plain", "w2", "voicing"),
    ("split", "stationary", "high_bands"),
    ("split", "stationary", "low_bands"),
    ("split", "opposite", "high_bands"),
    ("split", "plain", "high_bands"),
)
FAMILIES = {"tone": TONE, "time": TIME, "full": FULL}
MODULES = (
    "meter",
    "source",
    "inspection",
    "stats",
    "register",
    "channels",
    "calibrate",
    "readout",
    "panel",
    "cadence",
    "pacing",
    "states",
    "exposure",
    "allocation",
    "body",
    "hybrid",
    "contrast",
    "validation",
)
OUTPUTS = tuple("validation_" + k for k in FAMILIES)


def verify(record=False):
    extra = [corpus.DOCS / "inspection.csv", *depth.files(), *moments.files()]
    extra.extend(cadence.path(s) for s in cadence.VOICES)
    for s in calibrate.SPEAKERS:
        extra.extend(
            [
                calibrate.path(s),
                body.path(s),
                corpus.DOCS / ("exposure_" + s + ".csv"),
                corpus.DOCS / ("exposure_" + s + ".json"),
            ]
        )
    extra.extend(corpus.path(r) for r in corpus.rows("eval"))
    observed = ROOT.exists() or any((corpus.DOCS / (p + ".csv")).exists() for p in OUTPUTS)
    return lock(
        "validation",
        {"index": corpus.verify(), "pred": order_study.verify()},
        MODULES,
        record=record,
        observed=observed,
        extras=tuple(extra),
    )


def items(name):
    if name not in FAMILIES:
        raise ValueError("Unexpected experiment")
    keys = cadence.VOICES if name == "time" else calibrate.SPEAKERS
    return [r for s in keys for r in corpus.rows("eval", s)]


def path(name, r):
    return ROOT / name / (r["uid"] + ".json")


def one(job):
    name, r, tag, report = job
    if r["part"] != "eval" or r not in items(name):
        raise ValueError("Invalid held recording")
    dest = path(name, r)
    if not report and not dest.exists():
        fn = {"tone": panel.measure, "time": pacing.one, "full": contrast.measure}[name]
        save(dest, fn(r, tag))
    z = read(dest)
    if (z["uid"], z["sp"], z["part"], z["version"], z["source"]) != (
        r["uid"],
        r["sp"],
        "eval",
        tag,
        r["source"],
    ):
        raise ValueError("Stale validation record")
    clean()
    return z


def tone(data, main):
    pairs = [("joint", b) for b in panel.LABELS if b not in ("joint", "ref")] + [
        ("base", "ref"),
        ("pitch", "base"),
        ("shelf", "base"),
    ]
    extras = [
        (a, b, k) for a, b in pairs for k in data[0]["scores"]["ref"] if (a, b, k) not in main
    ]
    return stats.describe(data, main, extras)


def report(name, data, tag):
    keys = cadence.VOICES if name == "time" else calibrate.SPEAKERS
    out = {}
    hashes = {}
    for s in keys:
        rows = [z for z in data if z["sp"] == s]
        if [r["uid"] for r in rows] != [r["uid"] for r in corpus.rows("eval", s)]:
            raise ValueError("Incomplete validation")
        primary = FAMILIES[name] if s == "welt" else ()
        out[s] = {"tone": tone, "time": pacing.describe, "full": contrast.describe}[name](
            rows, primary
        )
        if name != "time":
            hashes.update({z["uid"]: z["hashes"] for z in rows})
    stats.export("validation_" + name, data, dict(version=tag, speakers=out, pcm=hashes))
    return out


def run(tag, workers, only_report=False):
    jobs = [(name, r, tag, only_report) for name in FAMILIES for r in items(name)]
    data = {k: [] for k in FAMILIES}
    for job, z in zip(jobs, stream(one, jobs, workers), strict=True):
        name = job[0]
        data[name].append(z)
        print(name, z["uid"], flush=True)
    for a, b in zip(data["tone"], data["full"], strict=True):
        if a["uid"] != b["uid"] or a["hashes"]["base"] != b["hashes"]["base"]:
            raise ValueError("Text baseline disagreement")
    for name, records in data.items():
        z = report(name, records, tag)["welt"]
        for a, b, k in z["primary"]:
            print(name, a, b, k, z["contrasts"][a + "-" + b][k]["mean"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "run", "verify", "report"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    tag = verify(args.task == "record")
    print(tag, flush=True)
    if args.task in ("run", "report"):
        run(tag, args.workers, args.task == "report")
