"""Run paired control studies. All text arms must be synthesized before scoring a case."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import analyse, stream, clean
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.public import pcm_hash
from . import corpus, open_controls, field_test, cadence, pacing, stats


def measure(r, tag, groups, part="probe"):
    if part not in ("probe", "eval") or r["sp"] != "welt" or r["part"] != part:
        raise ValueError("Mismatched study")
    waves = {}
    for u, member in groups:
        if not member or set(waves) & set(member):
            raise ValueError("Repeated or missing arm")
        for k, y in member.items():
            if len(y) != u.n_samples or not np.isfinite(y).all() or np.max(abs(y)) >= 1.0:
                raise ValueError("Unsafe PCM")
            waves[k] = y
    hashes = {k: pcm_hash(y) for k, y in waves.items()}
    ref = corpus.reference(r)
    target = open_controls.load(r) if part == "probe" else analyse(ref)
    tempo = cadence.measures(ref)
    scores = {}
    for u, member in groups:
        first = next(iter(member))
        if "plain" in member and first != "plain":
            raise ValueError("Use the first arm as the reference clock")
        res = field_test.evaluate(
            r, u, {"plain" if k == first else k: y for k, y in member.items()}, target
        )
        for k, y in member.items():
            d = res["plain" if k == first else k]
            d.update(
                {"time_" + m: v for m, v in pacing.compare(tempo, cadence.measures(y)).items()}
            )
            scores[k] = d
    clean()
    return dict(
        sp=r["sp"],
        uid=r["uid"],
        part=part,
        version=tag,
        source=r["source"],
        scores=scores,
        hashes=hashes,
    )


def describe(records, primary, pairs):
    keys = next(iter(records[0]["scores"].values()))
    extras = [(a, b, k) for a, b in pairs for k in keys if (a, b, k) not in primary]
    out = stats.describe(records, primary, extras)
    out.update(version=records[0]["version"], pcm={z["uid"]: z["hashes"] for z in records})
    return out


def one(job):
    r, tag, report, fn, name, part = job
    dest = corpus.CACHE / name / (r["uid"] + ".json")
    if not report and not dest.exists():
        save(dest, measure(r, tag, fn(r), part))
    q = read(dest)
    if (r["source"], tag, r["uid"], part) != tuple(
        q[k] for k in ("source", "version", "uid", "part")
    ):
        raise ValueError("Stale result")
    return q


def study(fn, name, part, tag, primary, pairs, workers, report):
    data = []
    batch = [(r, tag, report, fn, name, part) for r in corpus.rows(part, "welt")]
    for z in stream(one, batch, workers):
        data.append(z)
        print(name, z["uid"], flush=True)
    out = describe(data, primary, pairs)
    stats.export(name, data, out)
    for a, b, key in primary:
        q = out["contrasts"][a + "-" + b][key]
        print(a, b, key, *(round(q[k], 3) for k in ("mean", "lo", "hi", "negative")))


def cli(name, verify, generate, primary, pairs):
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    tag = verify(args.task == "record")
    print(tag, flush=True)
    if args.task in ("run", "report"):
        study(generate, name, "probe", tag, primary, pairs, args.workers, args.task == "report")
