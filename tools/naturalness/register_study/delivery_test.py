"""W20c. Test recognition of phrase ends without same-text acoustic evidence."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import clean, analyse
from . import (
    coherent as co,
    coherent_test,
    corpus,
    extended,
    delivery,
    realign,
    expression,
    spoken_test,
    open_controls,
    shadows,
)
from .freeze import lock

NAME = "delivery_test"
ROOT = corpus.CACHE / NAME
PRIMARY = tuple(
    (a, b, k)
    for a, b, ks in (
        ("db", "w3", ("end_abs_level", "all_abs_level", "end_abs_repeat")),
        ("dbair", "db", ("end_abs_repeat", "inside_abs_repeat", "all_abs_repeat")),
        ("drive", "glide", ("end_abs_repeat", "all_abs_repeat", "periodicity")),
        ("drive", "dbair", ("err_f50", "err_span", "bands_joint")),
        ("drive", "constant", ("end_abs_repeat", "all_abs_repeat")),
        ("drive", "shift", ("end_abs_repeat", "all_abs_repeat")),
        ("drive", "acoustic", ("end_abs_level", "end_abs_repeat", "all_abs_repeat")),
        ("drive", "context", ("end_abs_repeat", "end_abs_level")),
        ("drive", "short", ("all_abs_repeat", "all_abs_level")),
        ("drive", "w8", ("end_abs_repeat", "all_abs_repeat", "end_abs_level", "all_abs_level")),
        ("copula", "drive", ("err_range", "all_abs_repeat")),
        (
            "linked",
            "w19",
            (
                "end_abs_repeat",
                "all_abs_repeat",
                "end_abs_level",
                "all_abs_level",
                "bands_joint",
                "periodicity",
            ),
        ),
        (
            "linked",
            "w3",
            (
                "bands_joint",
                "events_joint",
                "periodicity",
                "low_harmonic",
                "end_abs_repeat",
                "all_abs_repeat",
                "all_abs_level",
            ),
        ),
    )
    for k in ks
)
EXTRA = tuple(
    (a, b, k)
    for a, b in [
        *((q, "w3") for q in delivery.LABELS if q != "w3"),
        ("twin", "linked"),
        ("fixed", "linked"),
        ("compact", "twin"),
        ("linked", "w8"),
        ("linked", "w19"),
    ]
    for k in (
        "drift",
        "err_f50",
        "err_span",
        "err_entire",
        "periodicity",
        "low_harmonic",
        "bands_joint",
        "bands_color",
        "bands_level",
        "events_joint",
        "err_gap",
        "err_shape",
        "err_level",
        "end_repeat",
        "end_abs_repeat",
        "end_abs_level",
        "near_abs_level",
        "inside_abs_level",
        "near_abs_repeat",
        "inside_abs_repeat",
        "all_abs_repeat",
        "all_abs_level",
        "end_abs_stable",
        "end_abs_bass",
        "all_abs_bass",
    )
    if (a, b, k) not in PRIMARY
)


def verify(record=False):
    return lock(
        NAME,
        {"a": coherent_test.verify()},
        ("expression", "delivery", "delivery_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(expression.FILE, expression.METADATA),
    )


def aligned(r, u, method="bands"):
    y = corpus.reference(r)
    t = open_controls.load(r) if r["part"] in ("enroll", "probe") else analyse(y)
    i, j = shadows.path(shadows.costs(t, u, method))
    p = np.bincount(j, weights=i) / np.bincount(j)
    if not np.isfinite(p).all() or min(np.diff(p)) < 0 or len(p) != len(u.voiced):
        raise ValueError("Invalid alignment")
    return realign.sample(co.measurements(y, t, True), p)


def local(r, u, w, t, waves):
    mask = co.membership(w, t, len(u.voiced))
    target = aligned(r, u)
    out = {"ref": coherent_test.score(target, target, mask)}
    for k, y in waves.items():
        out[k] = coherent_test.score(target, co.measurements(y, u), mask)
    return out


def measure(r, tag):
    c = corpus.load(r, True)
    w, b = extended.plan(r)
    u, t, waves = delivery.panel(c, r["seed"], w, b)
    result = spoken_test.record(r, tag, u, waves)
    for k, a in local(r, u, w, t, waves).items():
        if not result["scores"][k].keys().isdisjoint(a):
            raise ValueError("Duplicate descriptor")
        result["scores"][k].update(a)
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
