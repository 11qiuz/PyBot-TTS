"""W27. Allocate extra time only to short intervals. Check against same-length controls."""

from __future__ import annotations
import argparse
from ..c0_dynamics.public import pcm_hash
from . import (
    recital,
    order_test,
    performance as pf,
    performance_test,
    delivery,
    corpus,
    lingual,
    spoken_test,
    budget_test,
)
from .freeze import lock

NAME = "recital_test"
ROOT = corpus.CACHE / NAME
TIMING = (
    "time_bands_beat",
    "time_events_beat",
    "time_bands_tail",
    "time_bands_rushed",
    "time_bands_late",
    "time_allocation",
)
PRIMARY = tuple(
    ("local", k, m)
    for k in ("raw", "uniform", "swap", "linked", "stage")
    for m in (
        TIMING + ("bands_joint", "err_f50", "periodicity", "end_abs_repeat")
        if k in ("linked", "stage")
        else TIMING
    )
)
EXTRA = tuple(
    (a, b, k)
    for a, b in [(k, "linked") for k in ("stage", *recital.CLOCKS)]
    + [("local", k) for k in ("stage", "raw", "tail", "short", "uniform", "swap")]
    for k in (
        *TIMING,
        "time_bands_mouth",
        "time_events_tail",
        "time_duration",
        "time_bands_pattern",
        "bands_joint",
        "events_joint",
        "err_shape",
        "err_f50",
        "low_harmonic",
        "periodicity",
        "end_abs_repeat",
        "spectrum",
    )
    if (a, b, k) not in PRIMARY
)


def verify(record=False):
    return lock(
        NAME,
        {"a": order_test.verify()},
        ("recital", "recital_test"),
        record=record,
        observed=ROOT.exists(),
    )


def readings(c, s, w, b, anchor, t):
    yield "linked", delivery.infer(c, s, w, b), anchor, t, lingual.base_clock(c), []
    u, m, src, _ = pf.prepare(c, s, w, b, pf.STAGE)
    yield "stage", budget_test.render(src, "bands"), u, m, pf.tempo(c, w, b, pf.STAGE), []
    total = None
    for mode in recital.CLOCKS:
        u, m, src, scale = recital.prepare(c, s, w, b, mode)
        y = budget_test.render(src, "bands")
        if mode == "raw" and pcm_hash(y) != pcm_hash(pf.infer(c, s, w, b, recital.BASE)):
            raise ValueError("Reference changed")
        if mode == "local":
            total = len(y)
        if mode in ("uniform", "swap") and len(y) != total:
            raise ValueError("Mismatched controls")
        yield mode, y, u, m, scale, []


def measure(r, tag):
    return performance_test.study_line(r, tag, readings)


def run(tag, workers, report, part="probe", name=NAME):
    if (part == "probe") != (name == NAME):
        raise ValueError("Separate registration required")
    spoken_test.study(tag, workers, report, part, name, measure, PRIMARY, EXTRA)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
