"""W41b. Sentence-wise cross-fit of the pressure law on 36 enrollment lines."""

from __future__ import annotations
import argparse
from functools import lru_cache
import numpy as np
from ..c0_dynamics.corpus import read, save, fingerprint
from ..c0_dynamics.control import clean
from . import corpus, workform as wf, matching, extended, locations, stats
from .freeze import lock

NAME = "work_fit"
INDEX = corpus.DOCS / (NAME + ".json")
TESTS = tuple(
    ("work", k, m)
    for k in ("smooth", "static", "gradient", "reverse")
    for m in ("level", "delta", "change", "edge", "weak")
)
SIZES = (4, 8, 16, 32, 64)


def verify(record=False):
    return lock(
        NAME,
        {"a": locations.verify()},
        ("workform", "work_fit"),
        extras=(locations.INDEX,),
        record=record,
        observed=wf.BANK.exists() or INDEX.exists(),
    )


def errors(q, y, v):
    use = y > -32
    low = y <= -32
    change = use[4:] & use[:-4]
    diff = use[1:] | use[:-1]
    edge = (v[1:] != v[:-1]) & diff

    def rms(x):
        if not len(x):
            raise ValueError("Empty evaluation area")
        return float(np.sqrt(np.mean(x * x)))

    d = q - y
    return dict(
        level=rms(d[use]),
        delta=rms(np.diff(d)[diff]),
        change=rms((d[4:] - d[:-4])[change]),
        weak=rms(d[low]),
        edge=rms(np.diff(d)[edge]),
        all=rms(d),
        bias=float(np.mean(d[use])),
        movement=rms(np.diff(q)[diff]) - rms(np.diff(y)[diff]),
    )


def matrix(r, p):
    x, y, v = p
    out = {}
    for key, q in wf.estimate(x, r).items():
        out[key] = errors(q, y, v)
    for k in SIZES:
        if len(y) < k:
            raise ValueError("Line too short")
        grid = wf.cells(len(y), k)
        for key, q in wf.fill(x, r, grid, grid @ y).items():
            out[key + str(k)] = errors(q, y, v)
    return out


def sample(t):
    c = extended.labels(t)
    x = wf.input_shape(c.log_env, c.voiced)
    rng = np.random.default_rng(821)
    g = rng.normal(0.0, 4.0, size=(len(x), 1))
    if not np.allclose(wf.input_shape(c.log_env + g, c.voiced), x, atol=1.0e-10, rtol=0.0):
        raise ValueError("Input reveals gain")
    return x, wf.target(c), c.voiced


@lru_cache(maxsize=1)
def load():
    z = read(wf.BANK)
    if z["ids"] != [r["uid"] for r in matching.train_rows()]:
        raise ValueError("Wrong bank")
    return wf.Params(**{k: np.asarray(v, float) for k, v in z["map"].items()})


def run(tag, report):
    items = matching.train_rows()
    signals = [sample(r) for r in items]
    p = wf.train((x, y) for x, y, _ in signals)
    meta = dict(version=tag, ids=[r["uid"] for r in items], map=p.fields())
    if not report and not wf.BANK.exists():
        save(wf.BANK, meta)
    if read(wf.BANK) != meta:
        raise ValueError("Weights changed")
    results = []
    for i in range(6):
        r = wf.train((x, y) for j, (x, y, v) in enumerate(signals) if j % 6 != i)
        for j in range(i, len(items), 6):
            k = items[j]
            results.append(
                dict(uid=k["uid"], sp=k["sp"], part=k["part"], scores=matrix(r, signals[j]))
            )
        print(i, flush=True)
    out = stats.describe(
        results,
        TESTS,
        tuple(
            ("work" + str(k), b + str(k), m)
            for k in SIZES
            for b in ("spline", "gradient", "static", "reverse")
            for m in ("delta", "level", "edge", "change")
        ),
    )
    out.update(version=tag, bank=fingerprint(wf.BANK), folds=6, order=[r["uid"] for r in items])
    stats.export(NAME, results, out)
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.task == "report")
