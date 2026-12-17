"""W25. Test explicit delivery options, preserving one alignment across all readings."""

from __future__ import annotations
import argparse
from dataclasses import replace
import numpy as np
from ..c0_dynamics.control import clean
from ..c0_dynamics.public import pcm_hash
from . import (
    performance as pf,
    performance_audio,
    kinetic_test,
    corpus,
    spoken_test,
    extended,
    cadence,
    body,
    lingual,
    line_meter,
    oracle,
    coherent,
    coherent_test,
    delivery_test,
    delivery,
    realign,
    rhythm_test,
    budget_test,
    listener,
    listener_fit,
)
from .freeze import lock

NAME = "performance_test"
ROOT = corpus.CACHE / NAME
STYLES = {
    **pf.READINGS,
    "time": replace(pf.STAGE, timing=False),
    "contour": replace(pf.STAGE, intonation=False),
    "support": replace(pf.STAGE, load=0.0, support=0.0),
    "balance": replace(pf.STAGE, air=0.0),
    "restart": replace(pf.STAGE, bridge=0.0, reset=0.0),
    "no_breath": replace(pf.DUSK, breath=0.0),
}
PRIMARY = tuple(
    (a, b, k)
    for a, b, keys in [
        (
            "stage",
            "linked",
            (
                "bands_joint",
                "events_joint",
                "err_shape",
                "err_f50",
                "low_harmonic",
                "periodicity",
                "end_abs_repeat",
                "time_allocation",
                "time_bands_beat",
                "time_bands_tail",
            ),
        ),
        (
            "stage",
            "w3",
            (
                "bands_joint",
                "events_joint",
                "err_shape",
                "low_harmonic",
                "periodicity",
                "end_abs_repeat",
                "time_allocation",
            ),
        ),
        (
            "stage",
            "time",
            (
                "time_bands_beat",
                "time_events_beat",
                "time_bands_tail",
                "time_bands_rushed",
                "time_bands_late",
                "time_allocation",
            ),
        ),
        ("stage", "contour", ("err_f50", "err_span", "bands_joint", "low_harmonic")),
        ("stage", "support", ("err_entire", "low_harmonic", "spectrum", "bands_color")),
        ("stage", "balance", ("periodicity", "err_gap", "err_shape", "spectrum")),
        ("dusk", "stage", ("bands_joint", "spectrum", "err_entire", "err_f50", "end_abs_repeat")),
    ]
    for k in keys
)
EXTRA = tuple(
    (a, b, k)
    for a, b in [
        *((k, "linked") for k in STYLES),
        ("stage", "w3"),
        ("dusk", "no_breath"),
        *(("stage", k) for k in STYLES if k != "stage"),
    ]
    for k in (
        "bands_joint",
        "events_joint",
        "bands_color",
        "low_harmonic",
        "periodicity",
        "spectrum",
        "err_f50",
        "err_gap",
        "err_entire",
        "err_span",
        "err_shape",
        "err_level",
        "end_abs_repeat",
        "all_abs_repeat",
        "inside_abs_repeat",
        "end_abs_level",
        "all_abs_level",
        "time_duration",
        "time_allocation",
        "time_bands_beat",
        "time_events_beat",
        "time_bands_pattern",
        "time_bands_tail",
        "time_events_tail",
        "time_bands_rushed",
        "time_bands_late",
        "reader_motion",
        "reader_spread",
        "reader_detail",
    )
    if (a, b, k) not in PRIMARY
)


def verify(record=False):
    return lock(
        NAME,
        {"a": kinetic_test.verify()},
        ("performance", "performance_audio", "performance_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(performance_audio.INDEX, corpus.REPO / "pybot_cyber_larynx/_breathing.py"),
    )


def transport(prior, after):
    """Same original 5 ms coordinate. A clamped end frame can occur more than once."""
    if np.array_equal(prior, after):
        return np.arange(len(prior), dtype=float)
    if min(np.diff(prior)) < 0 or min(np.diff(after)) < 0:
        raise ValueError("Reversed clock")
    x, i, n = np.unique(after, return_index=True, return_counts=True)
    return np.interp(prior, x, i + 0.5 * (n - 1))


def remap(maps, at):
    if np.array_equal(at, np.arange(len(at))):
        return maps
    return {
        key: (np.interp(2 * pos, np.arange(len(at)), at) / 2, p) for key, (pos, p) in maps.items()
    }


def readings(c, s, w, b, anchor, t):
    base = lingual.base_clock(c)
    for k in ("w3", "linked"):
        yield k, delivery.infer(c, s, w, b, k), anchor, t, base, []
    for k, p in STYLES.items():
        u, m, src, sites = pf.prepare(c, s, w, b, p)
        yield k, budget_test.render(src, p.emission), u, m, pf.tempo(c, w, b, p), sites


def study_line(r, tag, assemble):
    c = corpus.load(r, True)
    w, b = extended.plan(r)
    anchor = body.control(c, "welt")
    t = lingual.project(b, c)
    prior = cadence.grid(lingual.base_clock(c), c.voiced)
    ref, a = line_meter.observation(r)
    maps = {k: line_meter.correspondence(ref, anchor, k) for k in oracle.METHODS}
    masks = coherent.membership(w, t, len(anchor.voiced))
    target = delivery_test.aligned(r, anchor)
    mech, targets = rhythm_test.inspect(r, w, anchor, t)
    group = rhythm_test.steps(w)
    hashes, scores, notes = {}, {}, {}
    for k, y, u, m, slope, sites in assemble(c, r["seed"], w, b, anchor, t):
        if not np.isfinite(y).all() or y.shape != (u.n_samples,) or max(abs(y)) >= 1 or k in scores:
            raise ValueError("Unexpected output")
        after = cadence.grid(slope, c.voiced)
        if len(after) != len(u.voiced):
            raise ValueError("Clock length mismatch")
        at = transport(prior, after)
        hashes[k] = pcm_hash(y)
        notes[k] = sites
        d = line_meter.measure(y, u)
        result = {**line_meter.independent(a, d), **line_meter.align(a, d, remap(maps, at))}
        points = realign.sample(coherent.measurements(y, u), at)
        result.update(coherent_test.score(target, points, masks))
        tm, _ = rhythm_test.observe(mech, targets, y, u, m, group)
        result.update({"time_" + name: v for name, v in tm.items()})
        z = listener.full(y, listener_fit.load())
        result.update({"reader_" + name: v for name, v in z.items()})
        scores[k] = result
    clean()
    return dict(
        uid=r["uid"],
        part=r["part"],
        sp=r["sp"],
        source=r["source"],
        version=tag,
        hashes=hashes,
        scores=scores,
        notes=notes,
    )


def measure(r, tag):
    return study_line(r, tag, readings)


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
