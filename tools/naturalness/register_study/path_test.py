"""W16. Counterfactual coordination of the two search paths in the ordinary text synthesis route."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.public import pcm_hash, FIELDS
from ..c0_dynamics.corpus import read, save
from . import (
    corpus,
    calibrate,
    color_motion,
    comparison,
    stats,
    body,
    posture_test,
    trace_cache,
    together,
    trace_meter,
)
from .freeze import lock

NAME = "path_test"
ROOT = corpus.CACHE / NAME
PAIRS = tuple(("shared", k) for k in together.MODES[:-1]) + tuple(
    (k, "independent") for k in together.MODES[1:-1]
)
TESTS = tuple(
    (a, b, k)
    for a, b, keys in (
        (
            "shared",
            "independent",
            (
                "pre_ap_diff",
                "pre_shape_diff",
                "wav_shape_diff",
                "wav_level_diff",
                "err_level",
                "err_shape",
                "motion",
                "spectrum",
                "periodicity",
            ),
        ),
        ("shared", "offset", ("motion", "periodicity", "err_level", "err_shape")),
        ("shared", "sync", ("wav_shape_diff", "periodicity")),
        ("air", "independent", ("pre_ap_full", "pre_ap_vowel", "periodicity", "err_level")),
        ("fields", "independent", ("motion",)),
    )
    for k in keys
)


def verify(record=False):
    return lock(
        NAME,
        {"a": posture_test.verify()},
        ("tracer", "trace_cache", "together", "trace_meter", "path_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(trace_cache.REFERENCE, *(trace_cache.path(r) for r in corpus.rows(sp="welt"))),
    )


def combine(target, description, y, hz):
    score = color_motion.compare(target, color_motion.surface(y, hz))
    score.update(trace_meter.compare(description, trace_meter.dynamics(y)))
    return score


def measure(r, tag):
    seed = r["seed"]
    trace = trace_cache.load(r)
    hits, quality = trace_meter.groups(trace)
    old = corpus.load(r, True)
    raw = trace_meter.motion(trace_meter.control(trace.aligned.control), hits)
    waves = {}
    notes = {}
    for name, pre, c in together.readings(trace):
        if c.n_samples != old.n_samples:
            raise ValueError("Changed pre-cadence duration")
        if name == "independent" and any(
            not np.array_equal(getattr(old, k), getattr(c, k)) for k in FIELDS
        ):
            raise ValueError("Changed upstream control")
        y = body.infer(c, seed, "welt")
        z = trace_meter.pre_post(trace, c, pre, y, hits)
        z["changed_voicing"] = float(np.mean(old.voiced != c.voiced))
        notes[name] = z
        waves[name] = y
    if tuple(waves) != together.MODES:
        raise ValueError("Wrong experiment")
    if pcm_hash(waves["independent"]) != pcm_hash(body.infer(old, seed, "welt")):
        raise ValueError("Unmatched W3")
    hashes = {k: pcm_hash(y) for k, y in waves.items()}
    ref = corpus.reference(r)
    hz = calibrate.load("welt").hz
    target = color_motion.surface(ref, hz)
    desc = trace_meter.dynamics(ref)
    scores = {k: {**notes[k], **combine(target, desc, y, hz)} for k, y in waves.items()}
    clean()
    return dict(
        uid=r["uid"],
        sp=r["sp"],
        part=r["part"],
        version=tag,
        source=r["source"],
        hashes=hashes,
        quality=quality,
        initial=raw,
        scores=scores,
    )


def one(job):
    r, tag, report, root = job
    if r["sp"] != "welt" or r["part"] not in ("probe", "eval"):
        raise ValueError("Wrong set")
    p = root / (r["uid"] + ".json")
    if not report and not p.exists():
        save(p, measure(r, tag))
    z = read(p)
    if (r["uid"], r["part"], tag, r["source"]) != tuple(
        z[k] for k in ("uid", "part", "version", "source")
    ):
        raise ValueError("Stale result")
    return z


def run(tag, workers, report, part="probe", name=NAME):
    if part not in ("probe", "eval") or (part == "eval") == (name == NAME):
        raise ValueError("Separate registration required")
    rows = []
    for z in stream(
        one, [(r, tag, report, corpus.CACHE / name) for r in corpus.rows(part, "welt")], workers
    ):
        rows.append(z)
        print(name, z["uid"], flush=True)
    out = comparison.describe(rows, TESTS, PAIRS)
    for field in ("quality", "initial"):
        out[field] = {z["uid"]: z[field] for z in rows}
    stats.export(name, rows, out)
    for a, b, k in TESTS:
        z = out["contrasts"][a + "-" + b][k]
        print(a, b, k, *[round(z[j], 3) for j in ("mean", "lo", "hi", "negative")])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
