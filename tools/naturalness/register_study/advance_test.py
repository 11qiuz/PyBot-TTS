"""W31c. Directed, energy-preserving perturbations of the predicted acoustic field."""

from __future__ import annotations
import argparse
import numpy as np
from . import (
    loop_test,
    interband as ib,
    advance as adv,
    corpus,
    line_meter,
    accents,
    performance_test,
    spoken_test,
    inflection,
    budget_test,
)
from .freeze import lock

NAME = "advance_test"
ROOT = corpus.CACHE / NAME
KEYS = (
    "bias_sweep",
    "err_sweep",
    "bias_timing",
    "err_timing",
    "bias_rate",
    "err_rate",
    "bias_cross",
    "err_multi",
    "err_wide",
)
PRIMARY = tuple(
    ("early", b, "arc_" + k)
    for b, keys in [
        (
            "base",
            KEYS
            + (
                "rate",
                "timing",
                "sweep",
                "rel",
                "err_low",
                "err_rel",
                "err_peak",
                "err_path",
                "bias_multi",
                "other_err_multi",
                "other_err_timing",
                "other_err_sweep",
                "other_bias_sweep",
                "other_bias_timing",
            ),
        ),
        ("late", KEYS[:6] + ("err_multi",)),
        ("symmetric", KEYS[:6] + ("err_multi",)),
        ("equal", KEYS[:6] + ("err_multi",)),
        ("low", ("err_sweep", "err_timing", "err_rate", "err_multi")),
        ("common", ("err_sweep", "err_timing", "err_rate", "err_multi")),
        ("high", ("err_sweep", "err_timing", "err_rate", "err_multi")),
        ("flatter", ("err_sweep", "err_timing", "err_rate", "err_multi")),
    ]
    for k in keys
) + tuple(
    ("early", "base", k)
    for k in (
        "spectrum",
        "periodicity",
        "low_harmonic",
        "bands_joint",
        "events_joint",
        "err_shape",
        "err_gap",
    )
)
EXTRA = tuple(
    (a, "base", k)
    for a in adv.TRIALS
    if a != "base"
    for k in (
        *[
            "arc_" + key
            for key in (
                *KEYS,
                "rate",
                "timing",
                "sweep",
                "rel",
                "cross",
                "low",
                "path",
                "err_path",
                "err_rel",
                "err_dip",
                "err_peak",
                "err_low",
                "other_bias_timing",
                "other_err_timing",
                "other_err_sweep",
                "other_err_multi",
                "other_sweep",
                "other_timing",
            )
        ],
        "bands_joint",
        "events_joint",
        "spectrum",
        "periodicity",
        "low_harmonic",
        "err_shape",
        "err_f50",
        "err_gap",
        "reader_spread",
        "reader_motion",
    )
    if (a, "base", k) not in PRIMARY
)


def verify(record=False):
    return lock(
        NAME,
        {"a": loop_test.verify()},
        ("advance", "advance_test"),
        record=record,
        observed=ROOT.exists(),
    )


def readings(c, s, w, b, anchor, t):
    a = inflection.initialize(c, s, w, b)
    src = inflection.adjusted(a, w, inflection.TRIALS["base"])
    old = src.magnitude_h**2 + src.magnitude_n**2
    for k, config in adv.TRIALS.items():
        q = adv.apply(src, w, a.t, config)
        power = q.magnitude_h**2 + q.magnitude_n**2
        if (
            q.control is not src.control
            or q.seed != src.seed
            or not np.allclose(power.sum(0), old.sum(0), rtol=2e-12, atol=1.0e-14)
        ):
            raise ValueError("Changed declared invariants")
        y = budget_test.render(q, "bands")
        yield k, y, a.anchor, a.t, a.scale, []


def reference(r, w, anchor, t):
    y = corpus.reference(r)
    u, _ = line_meter.observation(r)
    obs = []
    for key in ("bands", "events"):
        m, _ = accents.align(u, anchor, t, key)
        obs.append(ib.line(w, y, len(u.voiced), m, True, key == "events"))
    return obs


def compare(ref, w, y, n, m):
    extra = {}
    for i, p in enumerate(ref):
        cur = ib.line(w, y, n, m, False, bool(i))
        prefix = "arc_other_" if i else "arc_"
        extra.update({prefix + k: v for k, v in ib.scores(p, cur).items()})
    return extra


def measured(r, tag, assemble):
    extras = {}

    def capture(c, s, w, b, anchor, t):
        ref = reference(r, w, anchor, t)
        for k, y, u, m, a, notes in assemble(c, s, w, b, anchor, t):
            extras[k] = compare(ref, w, y, len(u.voiced), m)
            yield k, y, u, m, a, notes

    out = performance_test.study_line(r, tag, capture)
    for k, e in extras.items():
        if set(e) & out["scores"][k].keys():
            raise ValueError("Duplicate readings")
        out["scores"][k].update(e)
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
