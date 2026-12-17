"""W24. Test independent control of spatial variation and time-lagged variation."""

from __future__ import annotations
import argparse
from ..c0_dynamics.control import clean
from . import (
    kinetics as kin,
    signature,
    corpus,
    spoken_test,
    cross_rate,
    extended,
    budget_test,
    delivery,
    listener,
    listener_fit,
)
from .freeze import lock

NAME = "kinetic_test"
ROOT = corpus.CACHE / NAME
MODES = ("w3", "w19", "compact", *kin.TRIALS)
MAIN = ("space", "travel", "spread", "rate")
PRIMARY = tuple(
    (a, b, k)
    for a, b, tests in [
        (
            "full",
            "unchanged",
            (
                *(q + "_" + s for q in ("ind", "base") for s in MAIN),
                "bands_joint",
                "events_joint",
                "spectrum",
                "low_harmonic",
                "periodicity",
                "err_shape",
            ),
        ),
        ("full", "same", ("ind_travel", "ind_space", "ind_rate", "ind_total")),
        ("full", "diagonal", ("ind_total", "ind_space", "ind_travel")),
        ("full", "opposite", ("ind_total", "ind_space", "ind_travel")),
        ("full", "swap", ("ind_total", "ind_space", "ind_travel")),
        ("spread", "unchanged", ("ind_space", "base_space", "ind_travel")),
        ("velocity", "unchanged", ("ind_travel", "base_travel", "ind_space")),
        ("velocity", "spread", ("ind_space", "ind_travel")),
        (
            "full",
            "w3",
            ("ind_space", "ind_travel", "bands_joint", "events_joint", "periodicity", "err_shape"),
        ),
    ]
    for k in tests
)

EXTRA = tuple(
    (a, "unchanged", k)
    for a in MODES
    if a != "unchanged"
    for k in (
        "ind_total",
        "ind_space",
        "ind_travel",
        "ind_rate",
        "ind_spread",
        "base_total",
        "base_rate",
        "base_spread",
        "bands_color",
        "bands_joint",
        "drift",
        "err_shape",
        "err_level",
        "low_harmonic",
        "periodicity",
        "spectrum",
        "reader_color",
        "reader_detail",
        "reader_motion",
        "reader_spread",
        "reader_detail_between",
        "reader_motion_between",
    )
    if (a, "unchanged", k) not in PRIMARY
)


def verify(record=False):
    return lock(
        NAME,
        {"a": signature.verify()},
        ("kinetics", "kinetic_fit", "kinetic_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(kin.PROFILE, kin.INDEX, signature.CASES),
    )


def signals(r):
    c = corpus.load(r, True)
    w, b = extended.plan(r)
    s = r["seed"]
    u, _, src = cross_rate.prepare(c, s, w, b)
    a = kin.basis(src)
    waves = {k: delivery.infer(c, s, w, b, k) for k in ("w3", "w19", "compact")}
    for mode in kin.TRIALS:
        command = kin.command(src, mode, features=a)
        out = kin.actuate(src, command)
        if src.control is not out.control:
            raise ValueError("Time changed")
        waves[mode] = budget_test.render(out, "bands")
    return u, waves


def measure(r, tag):
    u, waves = signals(r)
    report = spoken_test.record(r, tag, u, waves)
    sounds = {**waves, "ref": corpus.reference(r)}
    for suffix, ind in (("ind", True), ("base", False)):
        target = kin.surface(sounds["ref"], ind)
        for k, y in sounds.items():
            result = kin.compare(target, kin.surface(y, ind) if k != "ref" else target)
            report["scores"][k].update({suffix + "_" + a: v for a, v in result.items()})
    for k, y in sounds.items():
        profile = listener.full(y, listener_fit.load())
        report["scores"][k].update({"reader_" + name: value for name, value in profile.items()})
    clean()
    return report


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
