"""W29b. Measure emitted pitch, intensity and intra-rime pitch changes together."""

from __future__ import annotations
import argparse
import numpy as np
from . import (
    prosodic_rank as pr,
    rank_fit,
    inflection as inf,
    gestures as gs,
    corpus,
    articulation_test,
    spoken_test,
    budget_test,
    performance_test,
    articulation,
)
from .freeze import lock

NAME = "rank_test"
ROOT = corpus.CACHE / NAME
KEYS = ("sliced", "transitions", "interval", "width", "mean", "association")
BOTH = tuple(a + "_" + b for a in ("bands", "events") for b in KEYS)
PRIMARY = tuple(
    ("lag", k, m)
    for k, metrics in [
        (
            "base",
            BOTH
            + (
                "spectrum",
                "err_f50",
                "err_span",
                "low_harmonic",
                "periodicity",
                "bands_joint",
                "events_joint",
                "end_abs_repeat",
                "err_shape",
            ),
        ),
        ("ordered", ("bands_sliced", "bands_transitions", "events_transitions")),
        ("linear", ("bands_sliced", "bands_width", "bands_transitions", "events_transitions")),
        ("center", ("bands_sliced", "bands_width", "bands_interval", "bands_transitions")),
        (
            "independent",
            ("bands_sliced", "bands_transitions", "events_transitions", "bands_association"),
        ),
        (
            "shift",
            (
                "bands_sliced",
                "bands_transitions",
                "events_transitions",
                "bands_association",
                "bands_joint",
            ),
        ),
        ("alone", ("bands_sliced", "bands_association", "bands_transitions")),
        ("clock", ("bands_sliced", "bands_interval", "bands_association")),
        ("swing", ("bands_sliced", "bands_association", "bands_width")),
        ("no_support", ("err_entire", "low_harmonic", "spectrum")),
        ("ground", ("err_f50", "bands_sliced", "err_entire")),
    ]
    for m in metrics
)
EXTRA = tuple(
    (k, "base", m)
    for k in inf.TRIALS
    if k != "base"
    for m in (
        *BOTH,
        "bands_err_width_pitch",
        "bands_err_width_strength",
        "bands_err_width_fall",
        "bands_err_interval_pitch",
        "bands_pairs",
        "bands_usable",
        "bands_width_pitch",
        "bands_interval_pitch",
        "bands_vocal_change",
        "bands_joint",
        "events_joint",
        "err_shape",
        "spectrum",
        "periodicity",
        "low_harmonic",
        "err_f50",
        "err_span",
        "err_entire",
        "end_abs_repeat",
        "reader_detail",
        "reader_motion",
        "reader_spread",
    )
    if (k, "base", m) not in PRIMARY
)


def verify(record=False):
    return lock(
        NAME,
        {"a": rank_fit.verify()},
        ("inflection", "rank_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(pr.PROFILE, pr.INDEX, corpus.DOCS / "rank_fit.json"),
    )


def targets(r, c, w, b):
    refs = articulation_test.target(r, c, w, b)
    return {k: pr.extract(w, q) for k, q in refs.items()}


def descriptors(refs, w, b, y, u):
    chart = gs.chart(y, len(u.voiced), w, b, False, True)
    x = pr.extract(w, chart)
    features = rank_fit.features(x)
    out = {}
    for k, v in refs.items():
        q = rank_fit.compare(rank_fit.features(v), features)
        q.update(
            pairs=int(x.prev.sum()),
            usable=int(x.ok.sum()),
            ref_pairs=int(v.prev.sum()),
            ref_usable=int(v.ok.sum()),
            vocal_change=float(np.mean(x.ok != v.ok)),
        )
        out.update({k + "_" + a: d for a, d in q.items()})
    return out


def readings(c, s, w, b, anchor, t):
    state = inf.initialize(c, s, w, b)
    estimates = {}
    for mode, p in inf.TRIALS.items():
        if p.method not in estimates:
            estimates[p.method] = pr.command(state.data, p.method)
        u = inf.adjusted(state, w, p, estimates[p.method])
        y = budget_test.render(u, "bands")
        if mode == "base":
            baseline = articulation.apply(
                state.src, w, state.t, articulation.amount(w, state.obs, "plan")
            )
            if not np.array_equal(y, budget_test.render(baseline, "bands")):
                raise ValueError("Plan changed")
        yield mode, y, state.anchor, state.t, state.scale, []


def measured(r, tag, assemble):
    observed = {}

    def capture(c, s, w, b, anchor, t):
        refs = targets(r, c, w, b)
        for k, y, u, m, a, notes in assemble(c, s, w, b, anchor, t):
            observed[k] = descriptors(refs, w, m, y, u)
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
