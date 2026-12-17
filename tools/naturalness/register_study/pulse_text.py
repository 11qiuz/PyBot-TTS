"""W30c. Held text clock with generated pulse laws, independent distribution readouts."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import analyse
from . import (
    corpus,
    inflection as inf,
    cycle_test as ct,
    pulse_form as pf,
    arrow,
    arrow_test,
    budget_test,
    performance_test,
    spoken_test,
    open_controls,
)
from .freeze import lock

NAME = "pulse_text"
ROOT = corpus.CACHE / NAME
ARMS = (
    "base",
    "no_lf",
    "minimum",
    "constant",
    "context",
    "direction",
    "mismatch",
    "shuffle",
    "even",
)
KEYS = tuple(
    "pulse_" + m
    for m in (
        "orientation",
        "fixed_orientation",
        "cubic",
        "energy",
        "sharpness",
        "asymmetry",
        "repeat",
        "bias_orientation",
        "spread_orientation",
        "fixed_energy",
        "spectral",
        "deep",
        "upper",
    )
)
PRIMARY = tuple(
    (a, b, k)
    for a, b, keys in [
        (
            "constant",
            "base",
            KEYS
            + ("bands_joint", "err_shape", "err_f50", "low_harmonic", "periodicity", "spectrum"),
        ),
        ("constant", "no_lf", KEYS[:8]),
        ("constant", "minimum", KEYS[:7]),
        ("constant", "mismatch", KEYS[:7]),
        ("context", "constant", KEYS[:7] + ("pulse_deep", "pulse_upper")),
        ("context", "shuffle", ("pulse_orientation", "pulse_energy", "pulse_deep")),
        ("direction", "constant", ("pulse_orientation", "pulse_sharpness", "pulse_asymmetry")),
    ]
    for k in keys
)
EXTRA = tuple(
    (a, "base", k)
    for a in ARMS[1:]
    for k in (
        *KEYS,
        "err_f50",
        "spectrum",
        "periodicity",
        "reader_motion",
        "events_joint",
        "bands_joint",
        "reader_detail",
        "end_abs_repeat",
        "err_shape",
        "low_harmonic",
        "err_entire",
        "err_gap",
    )
    if (a, "base", k) not in PRIMARY
)


def verify(record=False):
    return lock(NAME, {"a": ct.verify()}, ("pulse_text",), record=record, observed=ROOT.exists())


def features(y, c, real):
    sites = arrow.choose(c)
    d = arrow_test.meter(y, sites, real)
    order = np.argsort(-sites.period, kind="stable")
    n = max(1, len(order) * 3 // 10)
    d["deep"] = d["orientation"][order[:n]]
    d["upper"] = d["orientation"][order[n:]]
    return d


def compare(a, b):
    def rms(x):
        return float(np.sqrt(np.mean(x * x)))

    def quantiles(x):
        return np.quantile(x, (np.arange(21) + 0.5) / 21.0, axis=0)

    out = {}
    for k, v in a.items():
        w = b[k]
        out[k] = rms(quantiles(w) - quantiles(v))
        out["bias_" + k] = rms(w.mean(0) - v.mean(0))
        out["spread_" + k] = rms(w.std(0) - v.std(0))
        if v.shape[1] == 1:
            out["mean_" + k] = float(np.mean(w))
            out["ref_" + k] = float(np.mean(v))
    return {"pulse_" + k: val for k, val in out.items()}


def build(c, s, w, b, trial="base"):
    a = inf.initialize(c, s, w, b)
    src = inf.adjusted(a, w, inf.TRIALS[trial])
    return a, pf.build(src, "bands")


def measure(r, tag):
    y = corpus.reference(r)
    t = open_controls.load(r) if r["part"] == "probe" else analyse(y)
    goal = features(y, t, True)
    extra = {}

    def capture(c, s, w, b, anchor, t):
        a, q = build(c, s, w, b)
        for k in ARMS:
            v = ct.output(q, "welt", k)
            if k == "base" and not np.array_equal(v, budget_test.render(q.src, "bands")):
                raise ValueError("Text baseline changed")
            extra[k] = compare(goal, features(v, q.src.control, False))
            yield k, v, a.anchor, a.t, a.scale, []

    out = performance_test.study_line(r, tag, capture)
    for k, e in extra.items():
        if set(e) & out["scores"][k].keys():
            raise ValueError("Duplicate readings")
        out["scores"][k].update(e)
    return out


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
