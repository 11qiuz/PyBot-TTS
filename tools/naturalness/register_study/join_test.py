"""W38a. Matched same-rime sham positions on enrollment lines."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import clean
from ..c0_dynamics.corpus import read, save
from . import corpus, stats, interval_audio, interval_test, joins as j
from .freeze import lock

NAME = "join_test"
ROOT = corpus.CACHE / NAME
MAIN = ("speed", "corner", "wave", "drop", "local_speed", "local_wave")
STAGES = (*j.STAGES, "reader_net", "calibrated_net", "plan_net")
METRICS = (*j.CODES, *("local_" + x for x in j.CODES))


def verify(record=False):
    return lock(
        NAME,
        {"a": interval_test.verify()},
        ("joins", "join_test", "interval_audio"),
        record=record,
        observed=ROOT.exists(),
        extras=(interval_audio.INDEX,),
    )


def measurements(pairs, tag, report):
    by = {}
    for i, bucket in sorted(j.batch(pairs).items()):
        p = ROOT / f"{i}.json"
        if not report and not p.exists():
            save(p, dict(tag=tag, sites=bucket, values=j.extract(i, bucket)))
        d = read(p)
        if d["tag"] != tag or d["sites"] != [list(q) for q in bucket]:
            raise ValueError("Stale selection")
        by.update(d["values"])
        print(i, len(bucket), flush=True)
    data = np.array([by[str(k)]["x"] for k in range(2 * len(pairs))]).reshape(
        len(pairs), 2, len(j.STAGES), len(METRICS)
    )
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite reading")
    return np.concatenate((data, data[:, :, :3] - data[:, :, 3:4]), 2)


def describe(data, starts):
    # Hold the assignment fixed. Count both sides of cross-line pairs wherever the reader appears.
    lines = sorted({i for k in starts for i in k})
    hit = np.array([np.array(starts) == i for i in lines], float)
    if not np.all(hit.sum(0) == 1):
        raise ValueError("Missing cluster")
    val = np.einsum("ivr,vrsk->irsk", hit, data)
    count = hit.sum(1)
    samples = stats.weights((len(lines),))
    weights = samples[:, :, None] / (samples @ count)[:, None, :]
    mean = data.mean(0)
    boot = np.einsum("bir,irsk->brsk", weights, val, optimize=True)
    out = {}
    for s, k in enumerate(STAGES):
        out[k] = {}
        for m, x in enumerate(METRICS):
            main = (
                k in ("reader", "plan", "plan_net")
                and x in MAIN
                and not (k == "reader" and x in ("wave", "drop", "local_wave"))
            )
            tail = 0.025 / (len(MAIN) * 2 + 3 if main else 1)
            low, high = np.quantile(boot[:, 0, s, m] - boot[:, 1, s, m], [tail, 1 - tail])
            a, b = mean[:, s, m]
            out[k][x] = dict(
                seam=float(a),
                whole=float(b),
                delta=float(a - b),
                lo=float(low),
                hi=float(high),
                main=main,
            )
    return out


def run(tag, report=False):
    pool = j.words()
    pairs = j.pairs(pool)
    data = measurements(pairs, tag, report)
    starts = [[a["i"], b["i"]] for a, b in pairs]
    notes = np.array(
        [
            [
                abs(x["length"] - y["length"]),
                x["tone"] == y["tone"],
                x["onset"] == y["onset"],
                x["pause"] >= 30,
                y["pause"] >= 30,
            ]
            for x, y in pairs
        ]
    )
    out = dict(
        version=tag,
        eligible=len(pool),
        pairs=len(pairs),
        match=notes.mean(0).tolist(),
        scores=describe(data, starts),
    )
    rows = []
    for i, (a, b) in enumerate(pairs):
        for h, x in enumerate((a, b)):
            r = j.matching.train_rows()[x["i"]]
            key = f"{i}_{r['uid']}_{x['j']}"
            score = {
                k: dict(zip(METRICS, data[i, h, num].tolist(), strict=True))
                for num, k in enumerate(STAGES)
            }
            rows.append(dict(uid=key, sp="welt", part=("whole" if h else "seam"), scores=score))
    stats.export(NAME, rows, out)
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    a = p.parse_args()
    t = verify(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        run(t, a.task == "report")
