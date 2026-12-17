"""W19c. Estimate transfer strengths from the second moments of several temporal differences."""

from __future__ import annotations
import argparse
from functools import lru_cache
import numpy as np
from ..c0_dynamics.control import clean, pack, stream
from ..c0_dynamics.corpus import read, save, fingerprint
from . import corpus, movement, coupling_fit as base, coupling, acoustic_path as ap, stats
from .freeze import lock

NAME = "movement_fit"
ROOT = corpus.CACHE / NAME
FILE = corpus.DOCS / "transfer-speeds.npz"
NOTE = corpus.DOCS / (NAME + "-model.json")
CONTROLS = ("least", "balanced", "limit", "unchanged")
PRIMARY = tuple(
    (a, b, k)
    for a, b, features in (
        ("flex", "least", ("color", "motion")),
        ("flex", "limit", ("color", "motion")),
        ("flex", "balanced", ("color", "motion", "spread")),
        ("flex", "common", ("color", "motion", "power")),
        ("flex", "inverse", ("color", "motion")),
        ("flex", "unchanged", ("color", "motion", "spread")),
        ("strict", "flex", ("color", "motion", "spread")),
    )
    for k in features
)


def verify(record=False):
    return lock(
        NAME,
        {"a": base.verify()},
        ("movement", "movement_fit"),
        record=record,
        observed=ROOT.exists() or NOTE.exists(),
        extras=(
            base.model_path("extended"),
            base.model_path("short"),
            corpus.DOCS / (base.NAME + "-models.json"),
            corpus.DOCS / (base.NAME + "_extended.csv"),
        ),
    )


def train(items, model):
    grams = movement.learn_grams(items, model)
    return movement.choices(grams)


def one(job):
    n, tag, report = job
    p = ROOT / (str(n) + ".json")
    if not report and not p.exists():
        lines = base.m.train_rows()
        obs = [base.example(r) for r in lines]
        items = [q for j, q in enumerate(obs) if j % base.N != n]
        model = coupling.learn(items)
        coeff = train(items, model)
        records = []
        for j in range(n, len(obs), base.N):
            q = obs[j]
            task = ap.Utterance(q.z, q.x, q.v)
            scores = {k: base.metrics(q, q.x + model.deviation(task, k)) for k in CONTROLS}
            for k, a in coeff.items():
                scores[k] = base.metrics(q, q.x + movement.deviation(task, model, a))
            records.append(
                dict(uid=lines[j]["uid"], sp="welt", part=lines[j]["part"], fold=n, scores=scores)
            )
        save(p, dict(version=tag, fold=n, examples=records))
    z = read(p)
    if z["version"] != tag or z["fold"] != n:
        raise ValueError("Stale fold")
    clean()
    return z["examples"]


@lru_cache(maxsize=2)
def load(size="extended"):
    if size not in base.SIZES:
        raise ValueError("Incorrect model size")
    note = read(NOTE)
    if fingerprint(FILE) != note["sha256"]:
        raise ValueError("Changed model")
    with np.load(FILE, allow_pickle=False) as f:
        if str(f["tag"]) != note["version"]:
            raise ValueError("Wrong version")
        return {k: f[size + "_" + k] for k in movement.KINDS}


def run(tag, workers, report):
    records = []
    for group in stream(one, [(n, tag, report) for n in range(base.N)], workers):
        records.extend(group)
        print(NAME, group[0]["fold"], flush=True)
    records.sort(key=lambda r: r["uid"])
    # The four overlap controls must reproduce all the old scores.
    import csv

    with (corpus.DOCS / (base.NAME + "_extended.csv")).open(encoding="utf8") as f:
        old = {(z["uid"], z["arm"]): z for z in csv.DictReader(f)}
    for r in records:
        for k in CONTROLS:
            if any(
                not np.isclose(float(old[(r["uid"], k)][m]), v, rtol=1.0e-10, atol=1.0e-11)
                for m, v in r["scores"][k].items()
            ):
                raise ValueError("Matched estimate changed")
    z = stats.describe(records, PRIMARY)
    z.update(version=tag, folds={r["uid"]: r["fold"] for r in records})
    stats.export(NAME, records, z)
    if not report:
        params = {}
        for size in base.SIZES:
            trained = train([base.example(r) for r in base.m.train_rows(size)], base.load(size))
            params.update({size + "_" + k: v for k, v in trained.items()})
        if not FILE.exists():
            pack(FILE, tag=tag, **params)
        with np.load(FILE, allow_pickle=False) as f:
            if str(f["tag"]) != tag or any(not np.array_equal(f[k], v) for k, v in params.items()):
                raise ValueError("Different solutions")
        summary = {
            k: v[:, :, [s.start for s in movement.SLICES]].tolist() for k, v in params.items()
        }
        if not NOTE.exists():
            save(NOTE, dict(version=tag, sha256=fingerprint(FILE), scales=summary))
    for size in base.SIZES:
        load(size)
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
