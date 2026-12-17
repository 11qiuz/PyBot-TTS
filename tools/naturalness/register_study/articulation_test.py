"""W28b. Event spectra and energy, with independent measurement and negative controls."""

from __future__ import annotations
import argparse
import numpy as np
from . import (
    articulation as ar,
    gesture_data as gd,
    gestures as gs,
    corpus,
    performance_test,
    recital,
    budget_test,
    spoken_test,
)
from .freeze import lock

NAME = "articulation_test"
ROOT = corpus.CACHE / NAME
KEYS = ("v_shape", "v_step", "v_body", "v_power", "s_shape", "s_top", "s_pressure", "s_to_v")
BOTH = tuple(a + "_" + b for a in ("bands", "events") for b in KEYS)
PRIMARY = tuple(
    (a, b, k)
    for a, b, ks in [
        ("plan", "local", BOTH + ("bands_joint", "err_shape")),
        ("plan", "constant", ("bands_v_shape", "bands_v_step", "bands_s_shape", "events_v_shape")),
        ("plan", "shift", ("bands_v_shape", "bands_v_step", "events_v_shape", "events_v_step")),
        (
            "paired",
            "plan",
            (
                "bands_v_shape",
                "bands_v_body",
                "bands_v_extent",
                "bands_v_step",
                "events_v_shape",
                "events_s_shape",
            ),
        ),
        ("paired", "ear", ("bands_v_shape", "bands_v_step", "events_v_shape")),
        (
            "free",
            "plan",
            ("bands_s_top", "events_s_top", "bands_s_to_v", "events_s_to_v", "bands_s_pressure"),
        ),
        ("free", "level_only", ("bands_s_shape", "bands_v_shape", "bands_v_step", "bands_v_body")),
        ("free", "free_shift", ("bands_s_top", "bands_s_shape", "bands_v_shape", "events_s_top")),
        ("free", "free_constant", ("bands_s_top", "bands_s_shape", "bands_v_shape")),
        (
            "free",
            "local",
            (
                "bands_v_shape",
                "bands_s_top",
                "events_s_top",
                "bands_s_to_v",
                "events_s_to_v",
                "bands_joint",
                "events_joint",
                "err_shape",
                "spectrum",
                "periodicity",
                "low_harmonic",
            ),
        ),
        (
            "free_ear",
            "free",
            ("bands_s_top", "events_s_top", "bands_s_pressure", "bands_v_shape", "bands_v_extent"),
        ),
    ]
    for k in ks
)
EXTRA = tuple(
    (a, b, k)
    for a, b in [(m, "local") for m in ar.TESTS[1:]]
    + [("free", k) for k in ("plan", "free_constant", "level_only", "both", "free_shift")]
    + [("paired", "plan")]
    for k in (
        *BOTH,
        "bands_v_extent",
        "events_v_extent",
        "bands_v_drift",
        "bands_s_bias",
        "bands_v_bias",
        "bands_joint",
        "events_joint",
        "spectrum",
        "periodicity",
        "low_harmonic",
        "err_shape",
        "err_level",
        "end_abs_repeat",
        "reader_detail",
        "reader_motion",
        "reader_spread",
    )
    if (a, b, k) not in PRIMARY
)


def verify(record=False):
    return lock(
        NAME,
        {"a": gd.verify()},
        ("articulation", "articulation_fit", "articulation_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(
            gd.INDEX,
            ar.PROFILE,
            ar.INDEX,
            corpus.DOCS / "events-training.csv",
            corpus.DOCS / "tones-training.csv",
        ),
    )


def target(r, c, w, b):
    return {method: gs.reference(r, c, w, b, method, True) for method in ("bands", "events")}


def compare(w, anchor, a, b):
    v = ar.valid(w, a, "vowel") & ar.valid(w, anchor, "vowel")
    q = ar.valid(w, a, "sib") & ar.valid(w, anchor, "sib")
    i = np.flatnonzero(v[:-1] & v[1:] & (gs.coherent.numbering(w)[1][:-1] > 0))
    if not q.any() or not len(i):
        raise ValueError("Insufficient speech events")
    av, bv = gs.contrasts(a.voice()), gs.contrasts(b.voice())
    ac, bc = gs.contrasts(a.consonant()), gs.contrasts(b.consonant())

    def shape(x, y, m):
        return float(np.mean(abs(x[m, 1:] - y[m, 1:])))

    def err(x, y, m):
        return float(np.mean(abs(x[m] - y[m])))

    trailing = q & v
    if not trailing.any():
        raise ValueError("No pair")
    d = b.voice()[:, 1:] - a.voice()[:, 1:]
    jump = np.mean(abs(d[i + 1] - d[i]))
    return dict(
        n_v=int(v.sum()),
        n_s=int(q.sum()),
        v_shape=shape(a.voice(), b.voice(), v),
        v_step=float(jump),
        v_body=err(av["body"], bv["body"], v),
        v_power=err(av["pressure"], bv["pressure"], v),
        v_extent=float(abs(np.std(av["body"][v]) - np.std(bv["body"][v]))),
        v_amount=float(np.std(bv["body"][v])),
        v_goal=float(np.std(av["body"][v])),
        v_bias=float(np.mean(bv["body"][v] - av["body"][v])),
        v_drift=float(np.mean(abs(d[v].mean(0)))),
        s_shape=shape(a.consonant(), b.consonant(), q),
        s_top=err(ac["top"], bc["top"], q),
        s_pressure=err(ac["pressure"], bc["pressure"], q),
        s_to_v=err(ac["top"] - av["core"], bc["top"] - bv["core"], trailing),
        s_bias=float(np.mean(bc["top"][q] - ac["top"][q])),
    )


def readings(c, s, w, b, anchor, t):
    u, m, src, slope = recital.prepare(c, s, w, b)
    wave, q = ar.first(src, m, w)
    for k in ar.TESTS:
        candidate = ar.apply(src, w, m, ar.amount(w, q, k))
        y = wave if k == "local" else budget_test.render(candidate, "bands")
        if candidate.control is not src.control:
            raise ValueError("Source clock changed")
        yield k, y, u, m, slope, []


def measured(r, tag, assemble):
    observed = {}

    def capture(c, s, w, b, anchor, t):
        refs = target(r, c, w, b)
        baseline = None
        for k, y, u, m, a, notes in assemble(c, s, w, b, anchor, t):
            q = gs.chart(y, len(u.voiced), w, m, False, True)
            if baseline is None:
                baseline = q
            observed[k] = {
                key + "_" + name: v
                for key, chart in refs.items()
                for name, v in compare(w, baseline, chart, q).items()
            }
            yield k, y, u, m, a, notes

    out = performance_test.study_line(r, tag, capture)
    for k, a in observed.items():
        if set(a) & out["scores"][k].keys():
            raise ValueError("Metric collision")
        out["scores"][k].update(a)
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
