"""W41e. Estimate pressure directly or transfer only the local pressure changes."""

from __future__ import annotations
import argparse
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.render import speech
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.control import DB, level, split, validate, clean, stream
from . import (
    level_fit,
    workform as wf,
    acoustic_level as al,
    notches,
    corpus,
    realign,
    interruption as old,
    oracle,
    stats,
    work_probe as wp,
)
from .dental_cache import native
from .freeze import lock

NAME = "level_probe"
ROOT = corpus.CACHE / NAME
INDEX = corpus.DOCS / (NAME + "_bands.json")
CASES = corpus.DOCS / "level-motion.json"
MAIN = tuple(
    (a, b, k)
    for a, b in (
        ("context", "near"),
        ("integral", "context"),
        ("vote", "near"),
        ("vote", "lowpass"),
        ("vote", "mapped"),
        ("vote", "shift"),
        ("blend", "near"),
        ("blend", "vote"),
        ("short", "near"),
    )
    for k in ("level", "joint", "jump", "change", "g0_55_error", "soft")
)


def verify(record=False):
    return lock(
        NAME,
        {"a": level_fit.verify()},
        ("level_probe",),
        extras=(level_fit.MODEL, level_fit.INDEX),
        record=record,
        observed=ROOT.exists() or CASES.exists(),
    )


def vote(x, bank=None):
    if bank is None:
        bank = level_fit.load()

    def estimate(k):
        return bank[k](al.context(x, k))

    direct = estimate("context")
    short = estimate("central")
    floor = estimate("floor")
    d = al.changes(x, bank)
    h = (2 * direct + short + floor) / 4.0
    return direct, floor, short, wf.integrate(direct, d, 0.13), wf.integrate(h, d, 0.48)


def mix(x, y):
    smooth = gaussian_filter1d(y, 2.35, mode="nearest")
    # Limit hallucinations near silence. Blend in dB, preserve time order.
    low = np.clip((-smooth - 34.0) / 10.0, 0.0, 1.0)
    blend = (0.72 * x + 0.28 * smooth) * (1.0 - low) + smooth * low
    # Keep only the pressure variation faster than a 45 ms blur.
    fast = x - gaussian_filter1d(x, 9.0, mode="nearest")
    slow = gaussian_filter1d(y, 9.0, mode="nearest")
    return blend, slow + fast


def experiments(z):
    cs = dict(realign.controls(z))
    for k in ("0010", "near", "0110", "1111"):
        yield k, cs[k]
    start = cs["0010"]
    v = start.voiced
    a = wf.input_shape(start.log_env, v)
    t = wf.input_shape(z.pair.mapped.log_env, v)
    q = wf.target(cs["near"])
    direct, floor, mid, current, voted = vote(a)
    blend, short = mix(voted, q)
    mapped = vote(t)[-1]
    variants = dict(
        context=direct,
        floor=floor,
        central=mid,
        integral=current,
        vote=voted,
        blend=blend,
        short=short,
        shift=np.roll(voted, 13),
        mapped=mapped,
        lowpass=gaussian_filter1d(q, 2.35),
    )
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


def calculate(r, method, tag):
    z = realign.make(r, method)
    n = len(z.position)
    ref = corpus.reference(r)
    yr = speech(z.pair.expected, r["seed"])
    target = old.profile(ref, n, True)
    match = old.profile(yr, n)
    hits, other, info = old.pairs(z, target)
    ref10 = oracle.analysis(ref, n, True)
    same = read(corpus.DOCS / ("work_probe_" + method + ".json"))["pcm"][r["uid"]]
    scores = {}
    hashes = {}
    local = {}
    for k, c in experiments(z):
        y = speech(c, r["seed"])
        hashes[k] = pcm_hash(y)
        if k in ("0010", "near", "0110", "1111", "lowpass") and hashes[k] != same[k]:
            raise ValueError("Changed PCM")
        d = old.signal(c, y, z, target, match, ref10, hits, other)
        d.update(wp.gates(y, ref, yr))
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
    return native(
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
    )


def one(job):
    r, method, tag, report = job
    if r not in corpus.rows("probe", "welt") or method not in oracle.METHODS:
        raise ValueError("Open probes only")
    p = ROOT / method / (r["uid"] + ".json")
    if not report and not p.exists():
        save(p, calculate(r, method, tag))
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
        out = stats.describe(rows, main)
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
