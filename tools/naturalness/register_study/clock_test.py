"""W33b. Re-synthesize after relative clock or magnitude perturbations."""

from __future__ import annotations
import argparse
import numpy as np
from . import (
    advance_test as at,
    clock_field as cf,
    clock_fit,
    clocks,
    spoken_test,
    budget_test,
    corpus,
    interband as ib,
    loops as lp,
    performance_test,
)
from .freeze import lock

NAME = "clock_test"
ROOT = corpus.CACHE / NAME
FIT = (
    "bands28",
    "offset28",
    "arc_err_rate",
    "arc_err_timing",
    "arc_err_sweep",
    "arc_err_wide",
    "arc_err_multi",
    "arc_err_path",
)
CHECK = (
    "bands_joint",
    "events_joint",
    "low_harmonic",
    "periodicity",
    "spectrum",
    "err_shape",
    "err_gap",
    "reader_motion",
    "reader_spread",
)
MAIN = ("bands28", "offset28", "arc_err_rate", "arc_err_multi")
PRIMARY = tuple(
    (k, control, m)
    for k, control, v in [
        ("clock", "base", FIT + CHECK),
        ("magnitude", "base", FIT + CHECK),
        ("magnitude", "clock", MAIN),
        ("magnitude", "wrong", MAIN),
        ("magnitude", "reverse", MAIN),
        ("magnitude", "taper", MAIN),
        ("magnitude", "shrink", MAIN),
        ("clock", "back", MAIN),
        ("clock", "early", MAIN),
        ("total", "no_time", MAIN),
        ("total", "magnitude", MAIN),
        ("magnitude", "mono", MAIN),
        ("magnitude", "color", MAIN),
    ]
    for m in v
)
EXTRA = tuple(
    (a, "base", m)
    for a in clocks.ARMS
    if a != "base"
    for m in FIT
    + CHECK
    + tuple(
        "arc_" + k
        for k in (
            "rate",
            "sweep",
            "cross",
            "low",
            "rel",
            "timing",
            "err_rel",
            "err_low",
            "err_peak",
            "bias_multi",
            "bias_timing",
            "bias_rate",
            "other_err_multi",
            "other_err_sweep",
            "other_err_timing",
            "err_dip",
        )
    )
    if (a, "base", m) not in PRIMARY
)


def verify(record=False):
    return lock(
        NAME,
        {"a": clock_fit.verify()},
        ("clocks", "clock_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(
            cf.BANK,
            clock_fit.REPORT,
        ),
    )


def readings(c, s, w, b, anchor, t):
    a, src, y, obs = clocks.prepare(c, s, w, b)
    for k in clocks.ARMS:
        q = clocks.apply(src, w, a.t, obs, k)
        if q.control is not src.control or q.seed != src.seed:
            raise ValueError("The pulse clock changed")
        z = y if q is src else budget_test.render(q, "bands")
        yield k, z, a.anchor, a.t, a.scale, []


def measured(r, tag, assemble):
    extras = {}

    def capture(c, s, w, b, anchor, t):
        ref = at.reference(r, w, anchor, t)
        for k, y, u, m, a, notes in assemble(c, s, w, b, anchor, t):
            d = {}
            for i, p in enumerate(ref):
                cur = ib.line(w, y, len(u.voiced), m, False, bool(i))
                prefix = "arc_other_" if i else "arc_"
                d.update({prefix + key: v for key, v in ib.scores(p, cur).items()})
                if not i:
                    err = (cur.values["multi"] - p.values["multi"])[:, lp.RIGHT < 8]
                    if err.shape[1] != cf.N:
                        raise ValueError("Incomplete projections")
                    d.update(
                        bands28=float(np.mean(abs(err))), offset28=float(np.mean(abs(err.mean(0))))
                    )
            extras[k] = d
            yield k, y, u, m, a, notes

    out = performance_test.study_line(r, tag, capture)
    for k, v in extras.items():
        if out["scores"][k].keys() & v.keys():
            raise ValueError("Duplicate fields")
        out["scores"][k].update(v)
    return out


def measure(r, tag):
    return measured(r, tag, readings)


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
