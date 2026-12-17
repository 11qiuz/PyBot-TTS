"""W41c. Reconstruct local pressure without changing channels of 20 apart from level."""

from __future__ import annotations
import argparse
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.render import speech
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.control import DB, level, split, validate, clean, stream
from . import (
    workform as wf,
    work_fit as fit,
    notches,
    corpus,
    realign,
    interruption as old,
    oracle,
    stats,
)
from .dental_cache import native
from .freeze import lock

NAME = "work_probe"
ROOT = corpus.CACHE / NAME
CASES = corpus.DOCS / "work-motion.json"
INDEX = corpus.DOCS / (NAME + ".json")
MAIN = tuple(
    (a, b, k)
    for a, b in (
        ("work", "near"),
        ("work", "smooth"),
        ("work", "static"),
        ("work", "gradient"),
        ("work", "mapped"),
        ("textmean", "near"),
        ("work16", "spline16"),
        ("work16", "gradient16"),
    )
    for k in ("level", "joint", "jump", "change")
)


def verify(record=False):
    return lock(
        NAME,
        {"a": fit.verify()},
        ("work_probe",),
        extras=(wf.BANK, fit.INDEX),
        record=record,
        observed=ROOT.exists() or CASES.exists(),
    )


def levels(m, x, t, truth):
    # All branches that use true pressure averages are isolated below.
    free = wf.estimate(x, m)
    yield from free.items()
    yield "mapped", wf.estimate(t, m)["work"]
    yield "shift", wf.estimate(np.roll(x, 13, axis=0), m)["work"]
    g = wf.cells(len(x), 16)
    # Receive only text means at 80 ms intervals. t contains normalized
    # shape. The separate text pressure argument stays in experiments().
    for k in (8, 16, 32):
        grid = g if k == 16 else wf.cells(len(x), k)
        f = wf.fill(x, m, grid, grid @ truth)
        for key, q in f.items():
            if k == 16 or key in ("spline", "work"):
                yield key + str(k), q
    offset = wf.cells(len(x), 16, 8)
    yield "offset", wf.fill(x, m, offset, offset @ truth)["work"]


def experiments(z):
    cs = dict(realign.controls(z))
    for k in ("0010", "near", "0110", "1111"):
        yield k, cs[k]
    m = fit.load()
    start = cs["0010"]
    v = start.voiced
    x = wf.input_shape(start.log_env, v)
    t = wf.input_shape(z.pair.mapped.log_env, v)
    q = wf.target(cs["near"])
    g = wf.cells(len(x), 16)
    variants = {"textmean": wf.fill(x, m, g, g @ q)["work"], "lowpass": gaussian_filter1d(q, 2.35)}
    variants.update(dict(levels(m, x, t, wf.target(cs["0110"]))))
    # Same global normalization convention as W11. No local target level in free arms.
    ref = np.percentile(level(start.log_env), 90.0)
    sh = split(start.log_env)[1]
    for k, val in variants.items():
        b = validate(realign.with_level(start, ref + DB * val.clip(-65.0, 12.0)))
        if (
            not np.array_equal(b.voiced, v)
            or not np.array_equal(b.bap, start.bap)
            or not np.array_equal(b.f0_hz, start.f0_hz)
            or not np.allclose(split(b.log_env)[1], sh, rtol=0, atol=1.0e-10)
        ):
            raise ValueError("Changed an additional channel")
        yield k, b


def gates(y, ref, c0):
    out = {}
    for i, s in enumerate((4.0, 7.5)):

        def trace(a, shift=0):
            e = notches.intensity(a, s)
            e = np.interp(np.arange(len(e)) + shift, np.arange(len(e)), e)
            return e.clip(-38.0, 4.0)

        a, b, f = trace(y, 2.5), trace(ref), trace(c0, 2.5)
        n = min(len(a), len(b), len(f))
        for size in (55, 115):
            prefix = f"g{i}_{size}_"
            j = np.arange(0, n - size, size // 3)
            ix = j[:, None] + np.arange(size)
            mask = np.max(b[ix], axis=1) > -25.0

            def travel(v):
                x = v[ix[mask]]
                return 0.5 * (abs(np.diff(x, axis=1)).sum(axis=1) - abs(x[:, -1] - x[:, 0]))

            xx, yy, zz = map(travel, (a, b, f))
            out.update(
                {
                    prefix + "error": np.mean(abs(xx - yy)),
                    prefix + "c0": np.mean(abs(xx - zz)),
                    prefix + "bias": np.mean(xx - yy),
                    prefix + "high": np.percentile(xx, 90.0),
                }
            )
    return out


def one(job):
    r, method, tag, report = job
    if r not in corpus.rows("probe", "welt") or method not in oracle.METHODS:
        raise ValueError("Open probes only")
    p = ROOT / method / (r["uid"] + ".json")
    if not report and not p.exists():
        z = realign.make(r, method)
        n = len(z.position)
        ref = corpus.reference(r)
        yr = speech(z.pair.expected, r["seed"])
        target = old.profile(ref, n, True)
        match = old.profile(yr, n)
        hits, other, info = old.pairs(z, target)
        ref10 = oracle.analysis(ref, n, True)
        same = read(corpus.DOCS / ("interruption_" + method + ".json"))["pcm"][r["uid"]]
        scores = {}
        hashes = {}
        local = {}
        for k, c in experiments(z):
            y = speech(c, r["seed"])
            hashes[k] = pcm_hash(y)
            if k in ("0010", "near", "0110", "1111") and hashes[k] != same[k]:
                raise ValueError("Changed PCM")
            d = old.signal(c, y, z, target, match, ref10, hits, other)
            d.update(gates(y, ref, yr))
            # Check pressure hallucinated in otherwise quiet parts too.
            lev = old.profile(y, n)[0]
            low = target[0] < -32.0
            v = lev.clip(-50, 10) - target[0].clip(-50, 10)
            d.update(
                soft=np.mean(np.maximum(v[low], 0.0)) if low.any() else 0.0,
                inactive_fraction=low.mean(),
            )
            scores[k] = d
            if r == corpus.rows("probe", "welt")[2]:
                local[k] = notches.scores(y)
        save(
            p,
            native(
                dict(
                    version=tag,
                    method=method,
                    sp=r["sp"],
                    uid=r["uid"],
                    source=r["source"],
                    part=r["part"],
                    quality=info,
                    pcm=hashes,
                    scores=scores,
                    local=local,
                )
            ),
        )
    d = read(p)
    if (r["uid"], tag, r["source"], method) != (d["uid"], d["version"], d["source"], d["method"]):
        raise ValueError("Validation failed")
    clean()
    return d


def run(tag, workers, report):
    cases = {}
    for method in oracle.METHODS:
        rows = []
        for u in stream(
            one, [(r, method, tag, report) for r in corpus.rows("probe", "welt")], workers
        ):
            rows.append(u)
            if u["local"]:
                cases[method] = u["local"]
            print(method, u["uid"], flush=True)
        main = MAIN if method == "bands" else ()
        metrics = list(rows[0]["scores"]["0010"])
        extras = tuple(
            (k, "near", m)
            for k in rows[0]["scores"]
            if k != "near"
            for m in metrics
            if (k, "near", m) not in main
        )
        out = stats.describe(rows, main, extras)
        out.update(
            version=tag,
            pcm={x["uid"]: x["pcm"] for x in rows},
            quality={x["uid"]: x["quality"] for x in rows},
        )
        stats.export(NAME + "_" + method, rows, out)
    if not report and not CASES.exists():
        save(CASES, cases)
    if read(CASES) != cases:
        raise ValueError("Changed motion data")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
