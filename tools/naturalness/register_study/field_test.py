"""Evaluate paired transport on unseen transcript controls and frozen analysis clocks."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import stream, clean, analyse
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics.public import pcm_hash
from . import (
    learn,
    transport,
    body,
    corpus,
    open_controls,
    oracle,
    shadows,
    calibrate,
    source,
    register,
    readout,
    states,
    stats,
)
from .freeze import lock

ROOT = corpus.CACHE / "field_test"
MODES = ("plain", "split", *transport.MODES, "combined")
TESTS = (
    ("midpoint", "source", "drift"),
    ("midpoint", "source", "err_range"),
    ("midpoint", "source", "bands_color"),
    ("context", "plain", "bands_color"),
    ("context", "plain", "events_color"),
    ("context", "plain", "spectrum"),
    ("context", "reverse", "bands_color"),
    ("context", "mean", "bands_color"),
    ("context", "midpoint", "bands_color"),
    ("context", "split", "bands_color"),
)


def verify(record=False):
    return lock(
        "field_test",
        {"a": oracle.verify()},
        ("transport", "learn", "field_test", "vectors"),
        record=record,
        observed=ROOT.exists(),
        extras=(learn.MODEL, learn.META, corpus.DOCS / "synthetic-check.json"),
    )


def render(u, s, k):
    if k not in MODES:
        raise ValueError("Bad field experiment")
    a = (
        transport.correct(u, learn.load(), "context" if k == "combined" else k)
        if k not in ("plain", "split")
        else u
    )
    src = register.apply(source.prepare(a, s), calibrate.load("welt"))
    if k in ("split", "combined"):
        src = body.adjust(src, body.load("welt"))
    return source.render(src).normalized


def generate(r):
    if r["sp"] != "welt" or r["part"] not in ("probe", "eval"):
        raise ValueError("Unexpected field evaluation case")
    c = corpus.load(r, True)
    u = body.control(c, "welt")
    waves = {k: render(u, r["seed"], k) for k in MODES}
    if any(len(y) != u.n_samples or np.max(abs(y)) >= 1.0 for y in waves.values()):
        raise ValueError("Invalid output")
    return u, waves


def movement(z, v):
    db, x = z
    use = (db > -29.0) & v[::2]
    if use.sum() < 3:
        raise ValueError("Missing stable positions")
    width = float(np.mean(np.var(x[use], axis=0)) ** 0.5)
    motions = []
    for lag in (1, 2, 4):
        valid = use[:-lag] & use[lag:]
        if not valid.any():
            raise ValueError("No motion pairs")
        dx = (x[lag:] - x[:-lag])[valid, :25]
        motions.append(float(np.mean(np.square(dx)) ** 0.5))
    return width, np.asarray(motions)


def evaluate(r, u, waves, target=None):
    # This entire section is measurement-only. The same paths and pitch mask are used for all arms.
    ref = corpus.reference(r)
    t = target if target is not None else analyse(ref)
    pairs = {k: shadows.align(t, u, k) for k in oracle.METHODS}
    ground = oracle.analysis(ref, len(t.voiced), True)
    hz = calibrate.load("welt").hz
    acoustic = readout.observe(ref, hz)
    region = states.summarize(ref)
    base = readout.track(waves["plain"], hz)
    spread, delta = movement(ground, t.voiced)
    out = {}
    for k, y in waves.items():
        z = oracle.analysis(y, len(u.voiced))
        w, vel = movement(z, u.voiced)
        d = dict(
            spread=w,
            target_range=spread,
            err_range=abs(w - spread),
            drift=readout.rms(delta - vel),
            ratio=w / spread,
        )
        for name, p in pairs.items():
            pos = p.index[::2] / 2
            a = np.minimum(pos.astype(int), len(z[0]) - 1)
            b = np.minimum(a + 1, len(z[0]) - 1)
            alpha = pos - a
            mapped = (
                z[0][a] + alpha * (z[0][b] - z[0][a]),
                z[1][a] + alpha[:, None] * (z[1][b] - z[1][a]),
            )
            q = oracle.metric(ground, mapped, p)
            d.update({name + "_" + key: value for key, value in q.items()})
        d.update(readout.compare(acoustic, readout.observe(y, hz, base)))
        d.update(states.compare(region, states.summarize(y)))
        out[k] = d
    return out


def measure(r, tag):
    u, waves = generate(r)
    h = {k: pcm_hash(y) for k, y in waves.items()}
    t = open_controls.load(r) if r["part"] == "probe" else None
    scores = evaluate(r, u, waves, t)
    clean()
    return dict(
        uid=r["uid"],
        sp=r["sp"],
        part=r["part"],
        version=tag,
        source=r["source"],
        scores=scores,
        hashes=h,
    )


def describe(data, primary=()):
    more = [
        (a, b, k)
        for a, b in (
            ("midpoint", "source"),
            ("context", "plain"),
            ("source", "plain"),
            ("context", "split"),
            ("context", "midpoint"),
            ("context", "reverse"),
            ("context", "mean"),
            ("combined", "split"),
        )
        for k in data[0]["scores"]["plain"]
        if (a, b, k) not in primary
    ]
    return stats.describe(data, primary, more)


def dev(job):
    r, tag, report = job
    if r["part"] != "probe":
        raise ValueError("Open probes only")
    p = ROOT / (r["uid"] + ".json")
    if not p.exists() and not report:
        save(p, measure(r, tag))
    z = read(p)
    if z["version"] != tag or z["uid"] != r["uid"] or z["source"] != r["source"]:
        raise ValueError("Stale field evaluation")
    return z


def run(tag, workers, report):
    items = [(r, tag, report) for r in corpus.rows("probe", "welt")]
    data = []
    for z in stream(dev, items, workers):
        print(z["uid"], flush=True)
        data.append(z)
    out = describe(data, TESTS)
    out.update(version=tag, pcm={r["uid"]: r["hashes"] for r in data})
    stats.export("field_test", data, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    tag = verify(args.task == "record")
    print(tag, flush=True)
    if args.task in ("run", "report"):
        run(tag, args.workers, args.task == "report")
