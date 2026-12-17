"""W23a. Positive and negative controls for a male voice audit."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics import control as basecontrol, corpus as base
from ..c0_dynamics.public import pcm_hash, examples, load_public
from ..c0_dynamics.control import clean, stream
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics.render import speech
from . import corpus, stats, cross_test, listener as lsn, listener_fit, open_controls
from .freeze import lock

NAME = "listener_test"
ROOT = corpus.CACHE / NAME


def public():
    pairs = {}
    for e in examples():
        if e.sp in lsn.SPEAKERS[:2]:
            pairs.setdefault(e.uid, {})[e.sp] = e
    if len(pairs) != 22 or any(set(pair) != set(lsn.SPEAKERS[:2]) for pair in pairs.values()):
        raise ValueError("Incomplete matched texts")
    return pairs


def verify(record=False):
    a, b = lsn.rows("train"), lsn.rows("check")
    if len(b) != 75 or any(
        {r[k] for r in a} & {r[k] for r in b} for k in ("uid", "source", "content")
    ):
        raise ValueError("Overlapping splits")

    def path(r):
        if r["sp"] in lsn.SPEAKERS[:2]:
            return open_controls.path(r)
        return basecontrol.CACHE / "ctrl" / (r["uid"] + ".npz")

    return lock(
        NAME,
        {"a": cross_test.verify()},
        ("listener", "listener_fit", "listener_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(
            base.LIST,
            listener_fit.FILE,
            listener_fit.INDEX,
            *(path(r) for r in a + b),
            *(q.path for pair in public().values() for q in pair.values()),
        ),
    )


def outputs(r):
    c = lsn.inputs(r)
    s = r["seed"]
    d = c.copy()
    d.f0_hz[c.voiced] = 105.0
    c0 = speech(c, s)
    flat = speech(d, s)
    m = lsn.reference(r)
    return dict(mic=m, c0=c0, flat=flat, shelf=lsn.shelf(c0), flat_shelf=lsn.shelf(flat))


def runone(job):
    r, tag, report = job
    paired = "pair" in r
    p = ROOT / (r["uid"] + ".json")
    if not p.exists() and not report:
        if paired:
            waves = {k: speech(load_public(e), e.seed) for k, e in r["pair"].items()}
            if any(pcm_hash(waves[k]) != e.digest for k, e in r["pair"].items()):
                raise ValueError("Different public output")
        else:
            waves = outputs(r)
        models = listener_fit.load()
        scores = {k: lsn.full(y, models) for k, y in waves.items()}
        clean()
        save(
            p,
            dict(
                uid=r["uid"],
                source=r["source"],
                sp=r["sp"],
                part="matched" if paired else "check",
                version=tag,
                scores=scores,
            ),
        )
    z = read(p)
    if (r["source"], r["sp"], r["uid"], tag) != tuple(
        z[k] for k in ("source", "sp", "uid", "version")
    ):
        raise ValueError("Stale voice measurement")
    return z


def summary(rows):
    if len(rows) != 75:
        raise ValueError("Incomplete readers")
    groups = [[r for r in rows if r["sp"] == s] for s in lsn.SPEAKERS]
    sizes = tuple(len(g) for g in groups)

    def vector(arm, key):
        return [np.array([r["scores"][arm][key] for r in group]) for group in groups]

    out = {}
    means = {}
    for arm in rows[0]["scores"]:
        out[arm] = {}
        means[arm] = {k: [float(np.mean(q)) for q in vector(arm, k)] for k in lsn.UNITS}
        for feature in lsn.UNITS:
            classes = vector(arm, feature + "_nearest")
            v = vector(arm, feature)
            x = v[0]
            y = v[1:]
            auc = []
            by = []
            balanced = []
            for b in y:
                a = x[:, None] - b
                auc.append(np.mean((a > 0) + 0.5 * (a == 0)))
                by.append(float(np.mean(a)))
                balanced.append(float((np.mean(x > 0.50) + np.mean(b <= 0.50)) * 0.5))
            halves = []
            for k in ("_front", "_rear"):
                h = vector(arm, feature + k)
                halves.append(np.mean([np.mean(h[0][:, None] > v[None, :]) for v in h[1:]]))
            out[arm][feature] = dict(
                auc=float(np.mean(auc)),
                pair_auc=auc,
                first=float(halves[0]),
                last=float(halves[1]),
                balanced=float(np.mean(balanced)),
                margin=float(np.mean(by)),
                nearest=float(np.mean([np.mean(a == i) for i, a in enumerate(classes)])),
                within=float(np.mean(vector(arm, feature + "_between")[0])),
                eq_sensitivity=float(
                    np.mean([np.mean(abs(a - b)) for a, b in zip(v, vector("c0", feature))])
                ),
            )
    return dict(readouts=out, centers=means, counts=dict(zip(lsn.SPEAKERS, sizes)))


def run(tag, workers, report):
    a = lsn.rows("check")
    b = [dict(uid=uid, sp="mixed", source=e["welt"].digest, pair=e) for uid, e in public().items()]
    records = list(stream(runone, [(r, tag, report) for r in a + b], workers))
    z = summary(records[: len(a)])
    z["version"] = tag
    stats.export(NAME, records[: len(a)], z)
    m = stats.describe(records[len(a) :], tuple(("welt", "ssb0073", k) for k in lsn.UNITS))
    m["version"] = tag
    stats.export(NAME + "_pairs", records[len(a) :], m)
    for k in lsn.UNITS:
        print(
            k,
            *[
                round(z["readouts"][a][k]["auc"], 4)
                for a in ("mic", "c0", "flat", "shelf", "flat_shelf")
            ],
            round(m["contrasts"]["welt-ssb0073"][k]["mean"], 4),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
