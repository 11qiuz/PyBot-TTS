"""W22b. Sound-level check of the pitch-to-radiation filter."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import analyse, clean
from . import (
    cross_rate as cr,
    covariation as cv,
    covariation_test,
    corpus,
    budget_test,
    open_controls,
    spoken_test,
    delivery_test,
    extended,
)
from .freeze import lock

NAME = "cross_test"
ROOT = corpus.CACHE / NAME
METRICS = ("lag_effort", "lag_color", "fixed_effort", "fixed_color")
PRIMARY = tuple(
    (a, b, k)
    for a, b, keys in (
        (
            "aware",
            "linked",
            (
                *METRICS,
                "bands_joint",
                "events_joint",
                "end_abs_level",
                "low_harmonic",
                "err_entire",
                "spectrum",
                "periodicity",
            ),
        ),
        ("aware", "opposite", METRICS),
        ("aware", "shift", METRICS),
        ("aware", "instant", METRICS),
        ("aware", "global_rate", METRICS),
        ("level", "linked", ("lag_effort", "fixed_effort", "all_abs_level")),
        ("low", "linked", ("lag_low", "fixed_low", "low_harmonic")),
        ("color", "linked", ("lag_color", "fixed_color", "periodicity")),
        ("aware", "level", ("lag_color", "lag_effort", "all_abs_level", "bands_color")),
        ("aware", "color", ("lag_color", "lag_effort", "all_abs_level", "bands_color")),
    )
    for k in keys
)
EXTRA = tuple(
    (a, "linked", k)
    for a in cr.MODES[1:]
    for k in (
        *METRICS,
        "lag_low",
        "fixed_low",
        "spectrum",
        "bands_color",
        "bands_joint",
        "all_abs_level",
        "all_abs_repeat",
        "periodicity",
        "low_harmonic",
        "err_entire",
        "err_f50",
        "err_gap",
        "err_range",
        "ac_550_f_level",
        "ac_550_f_low",
        "ac_120_f_level",
        "ac_120_f_low",
    )
    if (a, "linked", k) not in PRIMARY
)


def verify(record=False):
    return lock(
        NAME,
        {"a": covariation_test.verify()},
        ("cross_rate", "cross_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(cr.PREV, cr.FILE),
    )


def compare(ref, obs):
    vals = dict(obs)
    for name, kinds in (("lag", cr.CLOCKS), ("fixed", ("fixed",))):
        for key, axes in (
            ("effort", ("level",)),
            ("low", ("low",)),
            ("color", ("low", "body", "air")),
        ):
            items = [
                kind + "_" + str(w) + "_f_" + axis
                for kind in kinds
                for axis in axes
                for w in cv.WINDOWS
            ]
            vals[name + "_" + key] = float(np.mean([abs(obs[t] - ref[t]) for t in items]))
    return vals


def reference(r):
    y = corpus.reference(r)
    c = analyse(y) if r["part"] in ("eval", "longcheck") else open_controls.load(r)
    return cv.describe(cv.feature(y, c, c, True))


def measure(r, tag):
    w, b = extended.plan(r)
    u, t, src = cr.prepare(corpus.load(r, True), r["seed"], w, b)
    waves = {}
    obs = {}
    for k in cr.MODES:
        a = cr.apply(src, cr.command(u, src.control, k))
        if a.control is not src.control:
            raise ValueError("Pitch or time changed")
        y = budget_test.render(a, "bands")
        waves[k] = y
        obs[k] = cv.describe(cv.feature(y, u, src.control))
    result = spoken_test.record(r, tag, u, waves)
    local = delivery_test.local(r, u, w, t, waves)
    ref = reference(r)
    for k, s in result["scores"].items():
        z = compare(ref, ref if k == "ref" else obs[k])
        if not (s.keys() | local[k].keys()).isdisjoint(z):
            raise ValueError("Measure overwritten")
        s.update(local[k])
        s.update(z)
    clean()
    return result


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
