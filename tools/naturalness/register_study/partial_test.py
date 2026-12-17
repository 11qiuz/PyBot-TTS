"""W14. Pitch changes under constant harmonic odds, with a gain-order control."""

from __future__ import annotations
import argparse
from dataclasses import replace
import numpy as np
from scipy.ndimage import distance_transform_edt
from ..c0_dynamics.control import DB, HOP, stream, clean
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.public import pcm_hash
from . import (
    corpus,
    oracle,
    source,
    meter,
    body,
    partials,
    pressure,
    channels,
    legato,
    readout,
    stats,
    crossover,
    cadence,
    comparison,
)
from .freeze import lock

NAME = "partial_test"
ROOT = corpus.CACHE / NAME
INTERVALS = {"down": -2.4, "up": 2.4}
ARMS = ("raw", "power", "first", "fixed", "misplaced", "smooth", "locked")
PAIR = (
    ("locked", "power"),
    ("locked", "fixed"),
    ("locked", "misplaced"),
    ("locked", "smooth"),
    ("first", "power"),
    ("locked", "first"),
    ("power", "raw"),
)
TESTS = tuple(
    (a, b, k)
    for a, b, cols in (
        ("locked", "power", ("odds", "one", "level", "bands")),
        ("locked", "fixed", ("odds", "one")),
        ("locked", "misplaced", ("odds", "one")),
        ("locked", "smooth", ("odds",)),
        ("first", "power", ("one", "odds")),
        ("locked", "first", ("odds",)),
    )
    for k in cols
)


def verify(record=False):
    return lock(
        NAME,
        {"a": crossover.verify()},
        ("partials", "partial_test"),
        record=record,
        observed=ROOT.exists(),
    )


def corrections(src, target):
    ref = partials.partition(src)
    t = partials.partition(target)
    v = src.control.voiced
    g = np.where(v[:, None], np.clip(ref.odds - t.odds, -8.0, 8.0), 0.0)
    return ref, g


def interventions(src, shift):
    x = pressure.detune(src, shift)
    p, g = corrections(src, x)
    v = src.control.voiced
    yield "raw", x
    yield "power", legato.power(x, p.total)
    yield "first", partials.move(x, g * np.array([1.0, 0.0, 0.0]), p.total, True)
    fixed = np.broadcast_to(g[v].mean(0), g.shape)
    yield "fixed", partials.move(x, fixed, p.total, True)
    bad = g.copy()
    for a, b in cadence.runs(v):
        bad[a:b] = np.roll(g[a:b], (b - a) // 2, axis=0)
    if not np.allclose(np.sort(g, axis=0), np.sort(bad, axis=0)):
        raise ValueError("Gain budget changed")
    yield "misplaced", partials.move(x, bad, p.total, True)
    h = x.magnitude_h.copy()
    basis = channels.harmonics(x.control.f0_hz[v])
    h[v] *= np.exp(DB * sum(k * g[v, j, None] for j, k in enumerate(basis)))
    yield "smooth", legato.power(replace(x, magnitude_h=h), p.total)
    yield "locked", partials.move(x, g, p.total, True)


def view(y, idx, f):
    p = meter.spectrum(y, idx * HOP + HOP // 2)
    h = meter.harmonics(p, f)[:, :3]
    total = p.sum(1)
    rem = (total - np.sum(np.exp(2 * DB * h), 1)).clip(min=1e-18)
    u = h - meter.db(rem)[:, None]
    core = meter.db(meter.power(p, 350, 2700))
    low = meter.db(meter.power(p, 55, 190)) - core
    bands = meter.db(p @ readout.BANK)
    return {
        "odds": u,
        "one": u[:, 0],
        "two": u[:, 1],
        "three": u[:, 2],
        "h12": h[:, 0] - h[:, 1],
        "bass": low,
        "level": meter.db(total),
        "bands": bands,
        "higher": bands[:, readout.MIDS > 650.0],
    }


def measure(r, tag):
    c = body.control(corpus.load(r, True), "welt")
    a = body.excitation(c, r["seed"], "welt")
    v = a.control.voiced
    subset = pressure.active(a.control) & (
        distance_transform_edt(np.r_[False, v, False])[1:-1] >= 5
    )
    idx = np.flatnonzero(subset)[::2]
    if len(idx) < 8:
        raise ValueError("Not enough aperture centers")
    q = partials.partition(a)
    raw = source.render(a)
    ref = view(raw.total, idx, a.control.f0_hz[idx])
    hashes = {"w3": pcm_hash(raw.normalized)}
    out = {}
    for key, step in INTERVALS.items():
        scores = {}
        for name, x in interventions(a, step):
            wave = source.render(x)
            z = partials.partition(x)
            f = x.control.f0_hz[idx]
            y = view(wave.total, idx, f)
            delta = z.odds[idx] - q.odds[idx]
            row = {k: readout.rms(y[k] - ref[k]) for k in ref}
            row.update(
                prediction=readout.rms(delta),
                deviation=readout.rms(y["odds"] - ref["odds"] - delta),
                one_bias=float(np.mean(y["one"] - ref["one"])),
                bass_bias=float(np.mean(y["bass"] - ref["bass"])),
                one_swing=float(np.std(y["one"] - ref["one"])),
                command=float(np.median(12.0 * np.log2(f / a.control.f0_hz[idx]))),
                sites=len(idx),
            )
            hashes[key + "_" + name] = pcm_hash(wave.normalized)
            scores[name] = row
        if tuple(scores) != ARMS:
            raise ValueError("Missing intervention")
        out[key] = scores
    clean()
    return dict(
        uid=r["uid"],
        sp=r["sp"],
        part=r["part"],
        source=r["source"],
        version=tag,
        hashes=hashes,
        measures=out,
    )


def one(job):
    r, tag, report = job
    if r not in oracle.selected():
        raise ValueError("Open set only")
    p = ROOT / (r["uid"] + ".json")
    if not report and not p.exists():
        save(p, measure(r, tag))
    z = read(p)
    if (r["uid"], r["part"], tag, r["source"]) != tuple(
        z[k] for k in ("uid", "part", "version", "source")
    ):
        raise ValueError("Stale result")
    return z


def analyze(records, key):
    rows = []
    for r in records:
        d = r["measures"]
        if key == "both":
            scores = {
                k: {m: float(np.mean([a[k][m] for a in d.values()])) for m in d["down"][k]}
                for k in ARMS
            }
        else:
            scores = d[key]
        rows.append(dict(r, scores=scores))
    out = comparison.describe(rows, TESTS if key == "both" else (), PAIR)
    stats.export(NAME + "_" + key, rows, out)
    if key == "both":
        for a, b, k in TESTS:
            z = out["contrasts"][a + "-" + b][k]
            print(a, b, k, *[round(z[j], 3) for j in ("mean", "lo", "hi", "negative")])


def run(tag, workers, report):
    records = []
    for z in stream(one, [(r, tag, report) for r in oracle.selected()], workers):
        records.append(z)
        print(NAME, z["uid"], flush=True)
    for key in (*INTERVALS, "both"):
        analyze(records, key)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
