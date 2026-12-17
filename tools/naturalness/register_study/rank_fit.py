"""W29a. Cross-check rank maps on held-out training gestures before rendering."""

from __future__ import annotations
import argparse
from dataclasses import replace
from functools import lru_cache
import numpy as np
from ..c0_dynamics.control import pack, clean, stream
from ..c0_dynamics.corpus import save, read, fingerprint
from . import (
    prosodic_rank as pr,
    gesture_data as gd,
    articulation_fit,
    articulation_test,
    stats,
    corpus,
)
from .freeze import lock

NAME = "rank_fit"
ROOT = corpus.CACHE / NAME
PRIMARY = tuple(
    ("ordered", b, k)
    for b in ("base", "marginal", "center", "linear", "independent", "reverse", "lag")
    for k in ("sliced", "transitions", "width", "interval", "mean", "association")
)


def verify(record=False):
    return lock(
        NAME,
        {"a": articulation_test.verify()},
        ("prosodic_rank", "rank_fit"),
        record=record,
        observed=ROOT.exists() or pr.INDEX.exists(),
    )


@lru_cache(maxsize=1)
def training():
    return [
        (uid, tuple(pr.extract(w, z[label]) for label in ("local", "mic")))
        for i, uid, w, z in articulation_fit.training(gd.verify())
    ]


def collect(rows):
    return tuple(pr.collect([data[k] for uid, data in rows]) for k in range(2))


@lru_cache(maxsize=2)
def directions(n):
    rng = np.random.default_rng(161229 + n)
    z = rng.standard_normal((64, n))
    return np.vstack((np.eye(n), z / np.linalg.norm(z, axis=1, keepdims=True)))


def features(d):
    x = d.values / pr.SCATTER
    a = x[d.ok]
    j = np.flatnonzero(d.prev)
    if len(a) < 2 or not len(j):
        raise ValueError("Too few gestures")
    b = x[j] - x[j - 1]
    a1 = a - a.mean(0)
    # Cross-dimension dependence, shrunk as the number of gestures decreases.
    h = a1.T @ a1 / len(a)
    z = np.sqrt(np.diag(h) + 0.04)
    r = h / (z[:, None] * z[None, :])
    q = np.linspace(0.10, 0.90, 13)

    def project(v):
        return np.quantile(v @ directions(v.shape[1]).T, q, axis=0)

    return dict(
        sliced=project(a),
        transitions=project(b),
        width=a.std(0),
        interval=np.mean(abs(b), axis=0),
        mean=a.mean(0),
        association=r[np.triu_indices(3, 1)],
        front=project(a[:, :2]),
    )


def compare(ref, z):
    d = {k: float(np.sqrt(np.mean((v - ref[k]) ** 2))) for k, v in z.items()}
    for key in ("width", "interval", "mean"):
        for j, label in enumerate(pr.MOMENTS):
            name = key + "_" + label
            d[name] = float(z[key][j] * pr.SCATTER[j])
            d["ref_" + name] = float(ref[key][j] * pr.SCATTER[j])
            d["err_" + name] = abs(d[name] - d["ref_" + name])
    return d


def fold(job):
    k, tag, report = job
    p = ROOT / (str(k) + ".json")
    if not report and not p.exists():
        rows = training()
        banks = collect([r for j, r in enumerate(rows) if j % 6 != k])
        out = []
        for i, (uid, (a, b)) in enumerate(rows):
            if i % 6 != k:
                continue
            if min(a.ok.sum(), b.ok.sum()) < 2 or not a.prev.any() or not b.prev.any():
                out.append(dict(uid=uid, status="insufficient"))
                continue
            ref = features(b)
            scores = {}
            for mode in ("base", *pr.CODES):
                d = pr.command(a, mode, banks)
                f = features(replace(a, values=a.values + d))
                scores[mode] = compare(ref, f)
            out.append(dict(uid=uid, part="training", sp="welt", scores=scores, status="measured"))
        save(p, dict(version=tag, fold=k, rows=out))
    z = read(p)
    if (tag, k) != (z["version"], z["fold"]):
        raise ValueError("Version mismatch")
    return z["rows"]


def profile(tag):
    rows = training()
    banks = collect(rows)
    entries = {
        k + "_" + j: getattr(d, j)
        for k, d in zip(("local", "mic"), banks, strict=True)
        for j in pr.Bank.__annotations__
    }
    if not pr.PROFILE.exists():
        pack(pr.PROFILE, **entries)
    with np.load(pr.PROFILE, allow_pickle=False) as f:
        if f.files != list(entries) or any(not np.array_equal(f[k], v) for k, v in entries.items()):
            raise ValueError("Population changed")
    demo = max((d for _, (d, q) in rows), key=lambda a: a.ok.sum())
    same = pr.transfer(demo, "ordered", (banks[0], banks[0]))
    x = demo.values
    left = pr.transfer(demo, "ordered", banks)
    back = pr.transfer(replace(demo, values=left), "ordered", banks[::-1])
    identity = float(np.max(abs(same - x)))
    cycle = float(np.max(abs(back - x)))
    if max(identity, cycle) > 1.0e-5:
        raise ValueError(("Rank transport cycle failed", identity, cycle))
    info = dict(
        version=tag,
        ids=[uid for uid, d in rows],
        samples=[len(b.values) for b in banks],
        pairs=[int(b.pairs.sum()) for b in banks],
        identity=identity,
        cycle=cycle,
        sha256=fingerprint(pr.PROFILE),
    )
    if not pr.INDEX.exists():
        save(pr.INDEX, info)
    if read(pr.INDEX) != info:
        raise ValueError("Rank profile changed")
    pr.load()
    clean()


def run(tag, workers, report):
    all_rows = []
    for items in stream(fold, [(k, tag, report) for k in range(6)], workers):
        all_rows += items
        print(items[0]["uid"], flush=True)
    if sorted(r["uid"] for r in all_rows) != sorted(q[0] for q in training()):
        raise ValueError("Missing rows")
    usable = [r for r in all_rows if r["status"] == "measured"]
    z = stats.describe(usable, PRIMARY)
    z.update(version=tag, omitted=[r["uid"] for r in all_rows if r not in usable])
    stats.export(NAME, usable, z)
    for k, d in z["means"].items():
        print(
            k,
            np.round(
                [d[key] for key in ("sliced", "transitions", "width", "interval", "association")], 3
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report", "profile"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("profile", "run", "report"):
        profile(tag)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
