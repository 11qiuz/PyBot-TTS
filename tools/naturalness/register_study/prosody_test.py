"""W10. Does matching several pitch lags help more than reducing the global range?"""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import analyse, stream, HOP, clean
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.public import pcm_hash
from ..c0_prediction.pitch_readout import read as detect
from . import (
    prosody,
    lingual,
    legato_test,
    open_controls,
    corpus,
    readout,
    calibrate,
    source,
    stats,
    comparison,
    cadence,
)
from .freeze import lock

NAME = "prosody_test"
ROOT = corpus.CACHE / NAME
TESTS = tuple(
    (a, b, k)
    for a, b, k in (
        ("guard", "w9", "target_lag"),
        ("guard", "w9", "ac_lag"),
        ("guard", "w9", "cm_lag"),
        ("guard", "uniform", "target_lag"),
        ("guard", "uniform", "ac_lag"),
        ("guard", "uniform", "cm_lag"),
        ("vary", "center", "target_lag"),
        ("vary", "center", "ac_lag"),
        ("vary", "center", "cm_lag"),
        ("guard", "vary", "rime"),
        ("guard", "w9", "low_harmonic"),
        ("guard", "w9", "err_f50"),
    )
)
PAIRS = tuple((a, b) for a in ("guard", "vary") for b in ("w9", "uniform", "center")) + (
    ("guard", "vary"),
)


def verify(record=False):
    return lock(
        NAME,
        {"a": legato_test.verify()},
        ("prosody", "prosody_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(prosody.FILE,),
    )


def motion(c, y):
    level = cadence.level_curve(y)
    ix = np.arange(len(level))
    z = detect(y, ix, HOP // 2)
    profiles = {"target": prosody.profile(prosody.st(c.f0_hz), prosody.valid(c))}
    valid = {}
    for k, est in z.items():
        f = est.pitch
        use = (level >= -22) & (f > 61) & (f < 178.0)
        profiles[k] = prosody.profile(prosody.st(f), use)
        valid[k] = float(use.mean())
    return profiles, valid


def deviation(expected, actual):
    a, v = expected
    b, u = actual
    result = {}
    for k in a:
        mask = np.isfinite(a[k]) & np.isfinite(b[k])
        if not mask.any():
            raise ValueError("No shared pitch lags")
        result[k + "_count"] = int(mask.sum())
        result[k + "_lag"] = readout.rms(a[k][mask] - b[k][mask])
        if k in v:
            result[k + "_accepted"] = u[k]
            result[k + "_err"] = abs(u[k] - v[k])
    return result


def measure(r, tag):
    s = r["seed"]
    c = corpus.load(r, True)
    w, b = lingual.load(r)
    _, spans, x = prosody.base(c, s, w, b)
    arms = {k: prosody.alter(x, w, spans, k) for k in prosody.MODES}
    waves = {k: source.render(src).normalized for k, src in arms.items()}
    hashes = {k: pcm_hash(y) for k, y in waves.items()}
    f0 = prosody.st(x.control.f0_hz)
    a = prosody.constraints(x.control.voiced, spans)
    if not len(a):
        raise ValueError("No tone constraints")
    ref = corpus.reference(r)
    t = open_controls.load(r) if r["part"] == "probe" else analyse(ref)
    target = motion(t, ref)
    hz = calibrate.load("welt").hz
    expect = readout.observe(ref, hz)
    scores = {}
    for k, y in waves.items():
        u = arms[k].control
        q = deviation(target, motion(u, y))
        diff = prosody.st(u.f0_hz) - f0
        q.update(readout.compare(expect, readout.observe(y, hz)))
        q.update(
            rime=readout.rms(a @ diff),
            max_rime=float(abs(a @ diff).max()),
            rimes=len(a) // 2,
            change=readout.rms(diff[u.voiced]),
            register_sd=float(np.std(prosody.st(u.f0_hz)[prosody.valid(u)])),
        )
        if k == "guard" and q["max_rime"] > 1.0e-5:
            raise ValueError("Rime constraints violated")
        scores[k] = q
    clean()
    return dict(
        uid=r["uid"],
        sp=r["sp"],
        part=r["part"],
        source=r["source"],
        version=tag,
        scores=scores,
        hashes=hashes,
    )


def one(job):
    r, tag, report, root = job
    if r["sp"] != "welt" or r["part"] not in ("eval", "probe"):
        raise ValueError("Wrong trial")
    p = root / (r["uid"] + ".json")
    if not p.exists() and not report:
        save(p, measure(r, tag))
    z = read(p)
    if (z["version"], z["uid"], z["source"], z["part"]) != (tag, r["uid"], r["source"], r["part"]):
        raise ValueError("Stale study")
    return z


def run(tag, workers, report, part="probe", name=NAME):
    if part == "eval" and name == NAME:
        raise ValueError("Separate registration required")
    rows = list(
        stream(
            one, [(r, tag, report, corpus.CACHE / name) for r in corpus.rows(part, "welt")], workers
        )
    )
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
