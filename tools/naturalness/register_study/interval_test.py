"""W37c. Compare rendered timing, unconditional modulation and local clock errors."""

from __future__ import annotations
import argparse
from ..c0_dynamics.control import HOP
from . import (
    corpus,
    loops,
    performance_test,
    spoken_test,
    syllabic as sy,
    intervals as it,
    path_length as pl,
    length_null,
)
from .freeze import lock

NAME = "interval_test"
ROOT = corpus.CACHE / NAME
TIME = tuple(
    "time_" + key
    for key in (
        "bands_beat",
        "events_beat",
        "bands_tail",
        "bands_late",
        "bands_rushed",
        "bands_pattern",
        "allocation",
    )
)
MOD = ("cad_err_whole_rate", "cad_err_whole_relative", "cad_err_low_rate", "cad_err_whole_broad")
BASE = ("bands_joint", "events_joint", "periodicity", "low_harmonic", "err_shape", "err_f50")
PRIMARY = tuple(
    (a, b, k)
    for a, b in [
        ("control", "base"),
        ("control", "time"),
        ("control", "equal"),
        ("control", "swapped"),
        ("control", "random"),
        ("joint", "control"),
        ("local", "joint"),
        ("local", "back"),
        ("ease", "base"),
        ("held", "base"),
        ("ease", "control"),
    ]
    for k in TIME + MOD
)
EXTRA = tuple(
    (a, "base", k)
    for a in it.TESTS
    if a != "base"
    for k in (
        *TIME,
        *BASE,
        *MOD,
        "time_duration",
        "time_bands_mean",
        "time_bands_bias",
        "cad_whole_rate",
        "cad_whole_relative",
        "cad_low_rate",
        "cad_whole_broad",
        "othercad_err_whole_rate",
        "othercad_err_whole_relative",
        "othercad_err_low_rate",
        "reader_motion",
        "reader_spread",
    )
    if (a, "base", k) not in PRIMARY
)


def verify(record=False):
    return lock(
        NAME,
        {"a": length_null.verify()},
        ("intervals", "interval_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(pl.FILE,),
    )


def readings(c, s, w, b, anchor, t):
    state = it.basis(c, s, w, b)
    size = {}
    for k in it.TESTS:
        x, _, y = it.generate(c, s, w, b, state, k)
        size[k] = len(y)
        yield k, y, x.anchor, x.t, x.scale, x.t.tolist()
    for label, keys in [
        ("control", ("equal", "swapped", "random")),
        ("base", ("keep", "held", "bold")),
    ]:
        if any(size[k] != size[label] for k in keys):
            raise ValueError("Unequal clocks")


def power(y, n, real=False):
    return [
        sy.levels(sy.curves(loops.observe(y, n, real, other), 0.28 if other else 0.38))
        for other in (False, True)
    ]


def measured(r, tag, make):
    y = corpus.reference(r)
    goal = power(y, (len(y) + HOP - 1) // HOP, True)
    extra = {}

    def capture(*args):
        for k, z, u, m, a, notes in make(*args):
            v = {}
            for i, d in enumerate(power(z, len(u.voiced))):
                prefix = "cad_" if not i else "othercad_"
                for key, num in d.items():
                    v[prefix + key] = num
                    v[prefix + "goal_" + key] = goal[i][key]
                    v[prefix + "err_" + key] = abs(num - goal[i][key])
            extra[k] = v
            yield k, z, u, m, a, notes

    out = performance_test.study_line(r, tag, capture)
    for k, v in extra.items():
        if out["scores"][k].keys() & v.keys():
            raise ValueError("Duplicate values")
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
