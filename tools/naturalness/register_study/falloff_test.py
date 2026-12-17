"""W34c. Emission from text. Fixed release instants, independently timed controls."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import HOP, clean
from ..c0_dynamics.corpus import read
from . import (
    corpus,
    extended,
    clocks,
    quiet,
    exhalation as ex,
    exhale_fit,
    falloff as fo,
    spoken_test,
    loops,
    performance_test,
    stats,
)
from .freeze import lock

NAME = "falloff_test"
ROOT = corpus.CACHE / NAME
BASE = (
    "quiet_err_weak",
    "quiet_err_internal",
    "quiet_err_post",
    "quiet_err_slope",
    "quiet_err_fall",
    "quiet_err_middle",
    "quiet_err_rise",
    "quiet_err_short",
    "other_err_weak",
    "other_err_slope",
    "bands_joint",
    "events_joint",
    "spectrum",
    "periodicity",
    "err_gap",
    "low_harmonic",
)
PRIMARY = tuple((k, "base", m) for k in ("fit", "soft", "mean", "long") for m in BASE)
EXTRA = tuple(
    (k, "base", m)
    for k in fo.MODES
    if k != "base"
    for m in BASE
    + (
        "quiet_weak",
        "quiet_slope",
        "quiet_internal",
        "quiet_post",
        "other_weak",
        "other_slope",
        "reader_motion",
        "reader_spread",
        "err_shape",
    )
    if (k, "base", m) not in PRIMARY
)
TRACK = (
    "err_late",
    "err_level",
    "err_joint",
    "err_band",
    "err_coherence",
    "err_hiss",
    "err_diff",
    "err_begin",
    "err_rise",
)
EDGE = tuple(
    (a, b, key)
    for a, b in [
        ("fit", "base"),
        ("fit", "mean"),
        ("fit", "level"),
        ("fit", "shape"),
        ("fit", "carry"),
        ("fit", "late"),
        ("soft", "fit"),
        ("soft", "dim"),
        ("dark", "fit"),
        ("long", "base"),
        ("draw", "fit"),
        ("draw", "apart"),
    ]
    for key in TRACK
)
MASS = tuple(
    (k, "base", m)
    for k in fo.MODES
    if k != "base"
    for m in TRACK
    + ("hiss", "late", "begin", "rise", "diff", "coherence", "band", "level", "joint")
    if (k, "base", m) not in EDGE
)


def verify(record=False):
    return lock(
        NAME,
        {"a": exhale_fit.verify()},
        ("falloff", "falloff_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(ex.FILE, exhale_fit.REPORT),
    )


def traces(y, n, real=False):
    return (loops.observe(y, n, real), loops.observe(y, n, real, True))


def silence(z, words):
    out = {}
    for x, cfg, prefix in zip(z, (quiet.BASE, quiet.WIDE), ("quiet_", "other_"), strict=True):
        u = quiet.measure(x, words, cfg)
        out.update({prefix + k: v for k, v in u.items()})
    return out


def features(x, pairs):
    a, b = np.array(pairs).T
    idx = a[:, None] + np.arange(6, 25)
    rev = b[:, None] - np.arange(6, 25) - 1
    u = x[idx]
    energy = u[:, :, 8] * 10.0
    s = quiet.shape(x)[idx]
    hi = (10 ** u[:, :, 5:8] - 10**-4.8).clip(0.0).sum(2)
    f = 10 * np.log10(hi + 10**-5.6)
    mid = slice(6, 15)
    return dict(
        late=float(energy[:, mid].mean()),
        begin=float(energy[:, :4].mean()),
        rise=float(x[rev, 8][:, mid].mean() * 10.0),
        level=energy.mean(0),
        joint=10.0 * u[:, :, :8].mean(0),
        band=s.mean(0),
        coherence=float(u[:, mid, 9].mean() / 3.3),
        hiss=float(f[:, mid].mean()),
        diff=float((f[:, mid] - energy[:, mid]).mean()),
    )


def compare(target, cur):
    out = {}
    for key, x in cur.items():
        out[key] = float(np.mean(x))
        out["target_" + key] = float(np.mean(target[key]))
        out["err_" + key] = float(np.sqrt(np.mean((x - target[key]) ** 2)))
    return out


def takes(c, s, w, b):
    a, src, y, curve = clocks.prepare(c, s, w, b)
    obs = ex.observe(y, len(curve))
    if not np.allclose(obs.level, curve[:, 8] * 10.0, atol=1.0e-6):
        raise ValueError("Different first pass")
    mask = np.zeros(len(y), bool)
    for i, j in fo.windows(obs, fo.DEFAULT):
        mask[i * HOP : j * HOP] = True
    for k, p in fo.MODES.items():
        z = fo.apply(y, obs, s, p)
        if not np.array_equal(z[~mask], y[~mask]):
            raise ValueError("Changed original outside fixed windows")
        yield k, z, a.anchor, a.t, a.scale, []


def measure(r, tag):
    ref = corpus.reference(r)
    x = traces(ref, (len(ref) + HOP - 1) // HOP, True)
    words = len(extended.plan(r)[0])
    baseline = silence(x, words)
    roots = quiet.cuts(x[0])
    target = features(x[0], roots) if roots else None
    rows = {}
    extra = {}
    counts = []

    def assemble(c, s, w, b, anchor, t):
        fixed = None
        for k, y, u, m, a, notes in takes(c, s, w, b):
            z = traces(y, len(u.voiced))
            q = silence(z, words)
            d = {}
            for label, val in q.items():
                head, tail = label.split("_", 1)
                d[label] = val
                d[head + "_goal_" + tail] = baseline[label]
                d[head + "_err_" + tail] = abs(val - baseline[label])
            rows[k] = d
            if k == "base":
                fixed = quiet.cuts(z[0])
                counts.extend([len(roots), len(fixed)])
            if fixed and target is not None:
                extra[k] = compare(target, features(z[0], fixed))
            yield k, y, u, m, a, notes

    out = performance_test.study_line(r, tag, assemble)
    for k, v in rows.items():
        if out["scores"][k].keys() & v.keys():
            raise ValueError("Duplicate score")
        out["scores"][k].update(v)
    out.update(edges=extra, counts=counts)
    clean()
    return out


def run(tag, workers, report, part="probe", name=NAME):
    if (part == "probe") != (name == NAME):
        raise ValueError("Separate registration required")
    spoken_test.study(tag, workers, report, part, name, measure, PRIMARY, EXTRA)
    rows = []
    n = {}
    for r in spoken_test.rows(part):
        z = read(corpus.CACHE / name / (r["uid"] + ".json"))
        n[r["uid"]] = z["counts"]
        if z["edges"]:
            rows.append(dict(uid=r["uid"], part=part, sp=r["sp"], scores=z["edges"]))
    print("interior", len(rows), n)
    if rows:
        out = stats.describe(rows, EDGE, MASS)
        stats.export(name + "_inside", rows, dict(version=tag, n=n, **out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
