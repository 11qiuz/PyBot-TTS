"""W19d. Determine which control-level effects survive ordinary text synthesis."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics.public import pcm_hash
from . import corpus, extended, spoken, stats, movement_fit, line_meter, coupling_fit
from .freeze import lock

NAME = "spoken_test"
ROOT = corpus.CACHE / NAME
PRIMARY = tuple(
    (a, b, k)
    for a, b, features in (
        ("twin", "w3", ("err_gap", "err_shape", "bands_joint")),
        ("bands", "normal", ("err_off_sync",)),
        ("flex", "w3", ("bands_color", "events_color", "drift", "err_range")),
        ("flex", "small", ("bands_color", "drift", "spectrum")),
        ("balanced", "compact", ("bands_color",)),
        ("flex", "common", ("bands_color", "drift")),
        ("flex", "inverse", ("bands_color", "drift")),
        ("flex", "least", ("bands_color", "drift")),
        ("level", "flex", ("bands_joint", "err_level")),
        (
            "full",
            "w3",
            (
                "bands_joint",
                "events_joint",
                "err_shape",
                "err_level",
                "spectrum",
                "low_harmonic",
                "periodicity",
                "err_gap",
            ),
        ),
        ("full", "joint", ("err_gap", "bands_joint")),
        ("full", "center", ("drift", "bands_joint")),
    )
    for k in features
)
EXTRA = tuple(
    (a, b, k)
    for a, b in [
        *((k, "w3") for k in spoken.TRIALS if k != "w3"),
        ("full", "joint"),
        ("full", "center"),
        ("joint", "level"),
        ("air", "level"),
        ("pitch", "level"),
        ("flex", "balanced"),
    ]
    for k in (
        "bands_joint",
        "bands_color",
        "bands_motion",
        "bands_trusted",
        "events_color",
        "events_joint",
        "drift",
        "err_range",
        "err_gap",
        "err_shape",
        "err_level",
        "err_entire",
        "spectrum",
        "err_f50",
        "by_register",
        "low_harmonic",
        "periodicity",
        "motion",
        "ac_end_level",
        "err_ac_end_level",
    )
    if (a, b, k) not in PRIMARY
)


def verify(record=False):
    return lock(
        NAME,
        {"a": movement_fit.verify()},
        ("spoken", "line_meter", "spoken_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(
            movement_fit.FILE,
            movement_fit.NOTE,
            coupling_fit.model_path("extended"),
            coupling_fit.model_path("short"),
        ),
    )


def rows(part):
    if part not in ("probe", "eval", "longcheck"):
        raise ValueError("No other partitions")
    return extended.rows(part) if part == "longcheck" else corpus.rows(part, "welt")


def measure(r, tag):
    c = corpus.load(r, True)
    u, waves = spoken.panel(c, r["seed"], *extended.plan(r))
    return record(r, tag, u, waves)


def record(r, tag, u, waves):
    if any(
        not np.isfinite(y).all() or y.shape != (u.n_samples,) or max(abs(y)) >= 1
        for y in waves.values()
    ):
        raise ValueError("Mismatched signal")
    hashes = {k: pcm_hash(y) for k, y in waves.items()}
    scores = line_meter.panel(r, u, waves)
    clean()
    return dict(
        uid=r["uid"],
        part=r["part"],
        sp=r["sp"],
        version=tag,
        source=r["source"],
        scores=scores,
        hashes=hashes,
    )


def one(job):
    r, tag, report, root, func = job
    p = root / (r["uid"] + ".json")
    if not report and not p.exists():
        save(p, func(r, tag))
    z = read(p)
    if (r["uid"], r["part"], r["sp"], r["source"], tag) != tuple(
        z[k] for k in ("uid", "part", "sp", "source", "version")
    ):
        raise ValueError("Stale observation")
    return z


def study(tag, workers, report, part, name, func, primary, extra):
    records = []
    for z in stream(
        one, [(r, tag, report, corpus.CACHE / name, func) for r in rows(part)], workers
    ):
        records.append(z)
        print(name, z["uid"], flush=True)
    summary = stats.describe(records, primary, extra)
    summary.update(version=tag, pcm={r["uid"]: r["hashes"] for r in records})
    stats.export(name, records, summary)
    for a, b, k in primary:
        d = summary["contrasts"][a + "-" + b][k]
        print(name, a, b, k, *[round(d[j], 5) for j in ("mean", "lo", "hi", "negative")])


def run(tag, workers, report, part="probe", name=NAME):
    if (part == "probe") != (name == NAME):
        raise ValueError("Separate registration required")
    study(tag, workers, report, part, name, measure, PRIMARY, EXTRA)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
