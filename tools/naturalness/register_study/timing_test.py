"""W12. Local tempo vs a duration-matched global change, on fixed estimated landmarks."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.control import analyse, stream, clean
from ..c0_dynamics.public import pcm_hash
from . import (
    accents,
    timing,
    release,
    body,
    source,
    lingual,
    interruption,
    corpus,
    cadence,
    pacing,
    open_controls,
    comparison,
    stats,
)
from .freeze import lock

NAME = "timing_test"
ROOT = corpus.CACHE / NAME
PAIRS = (("local", "old"), ("local", "uniform"), ("uniform", "old"))
TESTS = tuple(
    (a, b, k)
    for a, b in PAIRS[:2]
    for k in ("bands_mae", "events_mae", "original_mae", "bands_tail", "events_tail", "allocation")
)


def verify(record=False):
    return lock(
        NAME,
        {"a": interruption.verify()},
        ("timing", "timing_test", "timing_response"),
        record=record,
        observed=ROOT.exists(),
        extras=(corpus.DOCS / "timing-response.json",),
    )


def spans_ms(triples, b):
    where = np.array([row[0] for row in triples], int)
    return 5 * (b[where + 2, 2] - b[where, 0])


def compare(triples, b, refs):
    def avg(a):
        return float(np.mean(a))

    last = np.array([row[3] <= 1 for row in triples])
    if not last.any():
        raise ValueError("No end groups")
    y = spans_ms(triples, b)
    if y.min() <= 0:
        raise ValueError("Empty triplet")
    out = dict(
        n=len(triples),
        ends=int(last.sum()),
        average=avg(y),
        tail_ms=avg(y[last]),
        fastest_ms=int(y.min()),
        short=avg(y < 450),
    )
    for k, ref in refs.items():
        delta = y - ref
        out.update(
            {
                k + "_" + m: v
                for m, v in dict(
                    mae=avg(abs(delta)),
                    tail=avg(abs(delta[last])),
                    bias=avg(delta),
                    tail_bias=avg(delta[last]),
                    rushed=avg(np.maximum(-delta - 50, 0)),
                    over=avg(np.maximum(delta - 50, 0)),
                    tail_rush=avg(np.maximum(-delta[last] - 50, 0)),
                    stdev=float(np.std(delta)),
                ).items()
            }
        )
    return out


def measure(r, tag):
    c = corpus.load(r, True)
    w, b = lingual.load(r)
    s = r["seed"]
    p = release.load()
    loci = list(timing.windows(w, b))
    waves = {}
    stamps = {}
    for k in timing.MODES:
        u, bounds = timing.place(c, w, b, k)
        stamps[k] = bounds
        gate = release.envelope(w, bounds, len(u.voiced), p)
        src = release.adjust(body.excitation(u, s, "welt"), gate, p, "joint")
        waves[k] = source.render(src).normalized
        if k == "old":
            anchor = u
    if len(waves["local"]) != len(waves["uniform"]):
        raise ValueError("Different total durations")
    hashes = {k: pcm_hash(y) for k, y in waves.items()}
    if hashes["old"] != pcm_hash(release.infer(c, s, w, b)):
        raise ValueError("W8 changed")
    ref = corpus.reference(r)
    t = analyse(ref) if r["part"] == "eval" else open_controls.load(r)
    expect = cadence.measures(ref)
    target = {}
    quality = {}
    for name, u, spans, method in [
        ("bands", anchor, stamps["old"], "bands"),
        ("events", anchor, stamps["old"], "events"),
        ("original", c, b, "bands"),
    ]:
        z, h = accents.align(t, u, spans, method)
        target[name] = spans_ms(loci, z)
        quality[name] = float(np.mean(h))
    quality.update(
        agreement=float(np.mean(abs(target["bands"] - target["events"]))),
        anchor=float(np.mean(abs(target["bands"] - target["original"]))),
    )
    scores = {}
    for k, y in waves.items():
        out = compare(loci, stamps[k], target)
        out.update(pacing.compare(expect, cadence.measures(y)))
        scores[k] = out
    data = {**target, **{k: spans_ms(loci, v) for k, v in dict(r52=b, **stamps).items()}}
    clean()
    return dict(
        uid=r["uid"],
        sp=r["sp"],
        part=r["part"],
        source=r["source"],
        version=tag,
        quality=quality,
        indices=[row[0] for row in loci],
        estimates={k: v.tolist() for k, v in data.items()},
        scores=scores,
        hashes=hashes,
    )


def one(job):
    r, tag, report, root = job
    if r["sp"] != "welt" or r["part"] not in ("probe", "enroll", "eval"):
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


def run(tag, workers, report, part="open", name=NAME):
    if part not in ("open", "eval") or (part == "eval") == (name == NAME):
        raise ValueError("Unexpected branch")
    group = [r for r in corpus.rows(sp="welt") if (r["part"] == "eval") == (part == "eval")]
    records = []
    for z in stream(one, [(r, tag, report, corpus.CACHE / name) for r in group], workers):
        records.append(z)
        print(name, z["uid"], flush=True)
    out = comparison.describe(records, TESTS, PAIRS)
    out["quality"] = {z["uid"]: z["quality"] for z in records}
    out["windows"] = {z["uid"]: dict(index=z["indices"], **z["estimates"]) for z in records}
    stats.export(name, records, out)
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
