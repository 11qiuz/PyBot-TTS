"""W15. Test joint register movements against matched baselines and mistimed corrections."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.render import speech
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics.public import pcm_hash
from . import (
    posture,
    posture_audio,
    corpus,
    source,
    body,
    lingual,
    calibrate,
    loss_budget,
    color_motion,
    release,
    comparison,
    stats,
)
from .freeze import lock

NAME = "posture_test"
ROOT = corpus.CACHE / NAME
PAIRS = (
    ("edge", "base"),
    ("edge", "w3"),
    ("edge", "w8"),
    ("edge", "tuned"),
    ("tuned", "hold"),
    ("tuned", "back"),
    ("tuned", "fixed"),
    ("hold", "bend"),
    ("hold", "w3"),
    ("bend", "start"),
    ("heavy", "w3"),
    ("heavy", "edge"),
    ("start", "w8"),
)
TESTS = tuple(
    (a, b, k)
    for a, b, keys in (
        (
            "edge",
            "w3",
            ("err_f50", "conditional", "by_register", "motion", "spectrum", "err_ac_end_level"),
        ),
        ("edge", "w8", ("by_register", "motion", "err_ac_end_level")),
        ("tuned", "fixed", ("conditional", "by_register")),
        ("tuned", "back", ("conditional",)),
        ("edge", "tuned", ("err_ac_v_hf",)),
        ("hold", "bend", ("by_register", "harmonic")),
        ("heavy", "edge", ("entire", "err_entire", "by_register", "periodicity")),
    )
    for k in keys
)


def verify(record=False):
    return lock(
        NAME,
        {"a": loss_budget.verify()},
        ("posture", "posture_test", "color_motion", "posture_audio"),
        record=record,
        observed=ROOT.exists(),
        extras=(posture.PROFILE, posture_audio.INDEX),
    )


def generate(c, s, w, b):
    x = posture.setup(c, s, w, b)
    out = dict(base=speech(c, s), w3=body.infer(c, s, "welt"), w8=release.infer(c, s, w, b))
    for k in posture.ARMS:
        q = posture.branch(x, k)
        out[k] = source.render(q).normalized
    if len(set(len(y) for k, y in out.items() if k != "base")) != 1:
        raise ValueError("Time budget changed")
    if any(np.max(abs(y)) >= 1.0 or not np.isfinite(y).all() for y in out.values()):
        raise ValueError("Audio bounds")
    return out


def measure(r, tag):
    c = corpus.load(r, True)
    w, b = lingual.load(r)
    waves = generate(c, r["seed"], w, b)
    hashes = {k: pcm_hash(y) for k, y in waves.items()}
    for row in read(posture_audio.INDEX):
        if row["uid"] == r["uid"] and any(
            hashes[t["label"]] != t["input_sha256"] for t in row["takes"]
        ):
            raise ValueError("Prior reading differs")
    hz = calibrate.load("welt").hz
    expect = color_motion.surface(corpus.reference(r), hz)
    scores = {
        k: color_motion.compare(expect, color_motion.surface(y, hz)) for k, y in waves.items()
    }
    scores["ref"] = color_motion.compare(expect, expect)
    clean()
    return dict(
        uid=r["uid"],
        sp=r["sp"],
        part=r["part"],
        version=tag,
        source=r["source"],
        hashes=hashes,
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
