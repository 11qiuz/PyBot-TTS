"""Correction W17. Recompute all waveform costs with the registered square-root power weighting."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.render import speech
from . import corpus, voicing, oracle, realign, comparison, stats, voicing_test
from .freeze import lock

NAME = "weight_test"
ROOT = corpus.CACHE / NAME
POWERS = {"flat": 0.0, "quarter": 0.25, "amplitude": 0.50, "three_quarters": 0.75, "power": 1.0}


def verify(record=False):
    return lock(
        NAME,
        {"a": voicing_test.verify()},
        ("weight_test",),
        record=record,
        observed=ROOT.exists(),
        extras=tuple(corpus.DOCS / ("voicing_test_" + k + ".json") for k in oracle.METHODS),
    )


def costs(truth, obs):
    lv = truth[0]
    active = lv > -32.0
    power = np.power(10.0, lv[active] / 10.0)
    shape = np.square(obs[1][active] - truth[1][active]).mean(1)
    return {
        "sse_" + name: float(np.average(shape, weights=power**exponent))
        for name, exponent in POWERS.items()
    }


def one(job):
    r, m, tag, report = job
    if r not in oracle.selected() or m not in oracle.METHODS:
        raise ValueError("Open set")
    f = r["uid"] + ".json"
    path = ROOT / m / f
    if not report and not path.exists():
        prior = read(voicing_test.ROOT / m / f)
        z = realign.make(r, m)
        n = len(z.position)
        truth = oracle.analysis(corpus.reference(r), n, True)
        scores = {}
        for k, c in voicing.commands(z):
            y = speech(c, r["seed"])
            if pcm_hash(y) != prior["hashes"][k]:
                raise ValueError("Changed speech")
            scores[k] = costs(truth, oracle.analysis(y, n))
            for name, key in [("sse_flat", "sse_all"), ("sse_power", "sse_weighted_all")]:
                if abs(scores[k][name] - prior["scores"][k][key]) > 1.0e-8:
                    raise ValueError("Unmatched prior result")
        clean()
        save(
            path,
            dict(
                uid=r["uid"],
                part=r["part"],
                sp=r["sp"],
                method=m,
                version=tag,
                source=r["source"],
                hashes=prior["hashes"],
                scores=scores,
            ),
        )
    q = read(path)
    if (r["uid"], r["part"], tag, r["source"], m) != tuple(
        q[k] for k in ("uid", "part", "version", "source", "method")
    ):
        raise ValueError("Stale result")
    return q


def run(tag, workers, report):
    rows = {m: [] for m in oracle.METHODS}
    for z in stream(
        one, [(r, m, tag, report) for m in oracle.METHODS for r in oracle.selected()], workers
    ):
        rows[z["method"]].append(z)
        print(z["method"], z["uid"], flush=True)
    for m, data in rows.items():
        a = comparison.describe(data, (), voicing_test.PAIRS)
        if m == "bands":
            val = [
                u["scores"]["uv"]["sse_amplitude"] - u["scores"]["v"]["sse_amplitude"] for u in data
            ]
            a["corrected"] = stats.summarize(val, (12, 7), len(voicing_test.TESTS))
        a["powers"] = POWERS
        stats.export(NAME + "_" + m, data, a)
        items = [dict(z, scores=voicing.explain(z["scores"])) for z in data]
        parts = comparison.describe(
            items, (), (("uv", "v"), ("snap_uv", "snap_v"), ("match", "mismatch"))
        )
        stats.export(NAME + "_parts_" + m, items, parts)
        for k in ("v", "uv", "match", "mismatch"):
            print(m, k, *[round(u, 3) for u in parts["means"][k].values()])
        if "corrected" in a:
            print(a["corrected"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
