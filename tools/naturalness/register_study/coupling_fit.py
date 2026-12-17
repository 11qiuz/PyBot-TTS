"""W19b. Compare transfer of speech fluctuations against a conditional-mean predictor."""

from __future__ import annotations
from functools import lru_cache
import argparse
import numpy as np
from ..c0_dynamics.control import clean, pack, stream
from ..c0_dynamics.corpus import read, save, fingerprint
from . import (
    corpus,
    matching as m,
    path_fit,
    extended,
    lingual,
    coupling,
    acoustic_path as ap,
    stats,
)
from .freeze import lock

NAME = "coupling_fit"
ROOT = corpus.CACHE / NAME
SIZES = ("short", "extended")
N = 6
PRIMARY = tuple(
    (a, b, k)
    for a, b, features in (
        ("balanced", "unchanged", ("color", "motion", "spread", "power", "pitch")),
        ("balanced", "least", ("color", "spread", "motion")),
        ("balanced", "limit", ("color", "spread")),
        ("balanced", "typical", ("color", "motion")),
        ("least", "typical", ("color", "power")),
        ("paired", "separate", ("color", "power")),
        ("paired", "pooled", ("color", "motion")),
        ("paired", "unconditioned", ("color",)),
        ("paired", "radial", ("color",)),
        ("limit", "paired", ("color",)),
    )
    for k in features
)


def verify(record=False):
    training = m.train_rows()
    extra = [path_fit.INDEX, *(path_fit.path(r) for r in training)]
    return lock(
        NAME,
        {"a": path_fit.verify()},
        ("coupling", "coupling_fit", "acoustic_path", "pronunciation"),
        record=record,
        observed=ROOT.exists() or any(model_path(k).exists() for k in SIZES),
        extras=tuple(extra),
    )


def inputs(r):
    c = corpus.load(r)
    w, t = extended.plan(r)
    return m.body.control(c, "welt"), w, lingual.project(t, c)


def example(r):
    if r not in m.train_rows():
        raise ValueError("Not a training pair")
    return ap.pair(*inputs(r), extended.labels(r), path_fit.load(r))


def model_path(size):
    if size not in SIZES:
        raise ValueError("Unknown model size")
    return corpus.DOCS / ("transfer-" + size + ".npz")


def write(p, model, tag, keys):
    if not p.exists():
        pack(p, version=tag, utts=keys, coef=model.coef, maps=model.maps, mean=model.mean)
    with np.load(p, allow_pickle=False) as f:
        if (
            f["utts"].tolist() != keys
            or str(f["version"]) != tag
            or any(not np.array_equal(f[k], getattr(model, k)) for k in ("coef", "maps", "mean"))
        ):
            raise ValueError("Changed statistical model")
    return fingerprint(p)


@lru_cache(maxsize=2)
def load(size="extended"):
    p = model_path(size)
    doc = read(corpus.DOCS / (NAME + "-models.json"))
    if doc["models"][size]["sha256"] != fingerprint(p):
        raise ValueError("Changed artifact")
    with np.load(p, allow_pickle=False) as f:
        if str(f["version"]) != doc["version"] or f["utts"].tolist() != [
            r["uid"] for r in m.train_rows(size)
        ]:
            raise ValueError("Bad enrollment")
        return coupling.Model(f["coef"], f["maps"], f["mean"])


def metrics(q, estimate):
    """A common monotone clock. No timing or recording information enters the predictor."""
    w = q.weight / q.weight.sum()
    v = w * q.v
    v /= v.sum()

    def energy(x, z=w):
        return float(np.sqrt(z @ (x * x).sum(1)))

    def spread(x):
        y = x[:, ap.SHAPE]
        return np.sqrt(w @ (y - w @ y) ** 2)

    def motion(x, d):
        valid = q.v[d:] == q.v[:-d]
        weight = np.minimum(w[d:], w[:-d]) * valid
        z = x[:, ap.SHAPE]
        return np.sqrt((weight / weight.sum()) @ (z[d:] - z[:-d]) ** 2)

    err = estimate - q.y
    a = spread(estimate)
    b = spread(q.y)
    m1 = np.stack([motion(estimate, d) for d in (1, 4, 10)])
    m2 = np.stack([motion(q.y, d) for d in (1, 4, 10)])
    return dict(
        color=energy(err[:, ap.SHAPE]),
        voiced=energy(err[:, ap.SHAPE], v),
        power=energy(err[:, ap.LOUD, None]) / 0.66,
        pitch=energy(err[:, ap.PITCH, None], v) / 0.82,
        noise=energy(err[:, ap.NOISE], v) / (3.2 * np.sqrt(6.0)),
        spread=float(np.linalg.norm(a - b)),
        motion=float(np.linalg.norm(m1 - m2) / np.sqrt(3.0)),
        ratio=float(np.linalg.norm(a) / np.linalg.norm(b)),
        speed=float(np.linalg.norm(m1) / np.linalg.norm(m2)),
    )


def test_fold(lines, obs, size, fold):
    keys = [r["uid"] for r in m.train_rows(size)]
    train = [
        q
        for j, (r, q) in enumerate(zip(lines, obs, strict=True))
        if j % N != fold and r["uid"] in keys
    ]
    model = coupling.learn(train)
    records = []
    for i in range(fold, len(lines), N):
        r, q = lines[i], obs[i]
        source = ap.Utterance(q.z, q.x, q.v)
        scores = {k: metrics(q, q.x + model.deviation(source, k)) for k in coupling.MODES}
        records.append(dict(uid=r["uid"], part=r["part"], sp="welt", fold=fold, scores=scores))
    return records


def one(job):
    fold, tag, report = job
    p = ROOT / (str(fold) + ".json")
    if not report and not p.exists():
        lines = m.train_rows()
        obs = [example(r) for r in lines]
        results = {k: test_fold(lines, obs, k, fold) for k in SIZES}
        save(p, dict(version=tag, fold=fold, data=results))
    v = read(p)
    if v["version"] != tag or v["fold"] != fold:
        raise ValueError("Stale fold")
    clean()
    return v


def comparisons(rows, main):
    extra = [
        (k, "unchanged", metric)
        for k in coupling.MODES
        if k != "unchanged"
        for metric in rows[0]["scores"][k]
        if (k, "unchanged", metric) not in main
    ]
    return stats.describe(rows, main, extra)


def run(tag, workers, report):
    records = {k: [] for k in SIZES}
    for fold in stream(one, [(f, tag, report) for f in range(N)], workers):
        for k in SIZES:
            records[k].extend(fold["data"][k])
        print(NAME, fold["fold"], flush=True)
    for k, v in records.items():
        v.sort(key=lambda r: r["uid"])
        if {r["uid"] for r in v} != {r["uid"] for r in m.train_rows()}:
            raise ValueError("Unbalanced folds")
        z = comparisons(v, PRIMARY)
        z.update(version=tag, folds={r["uid"]: r["fold"] for r in v})
        stats.export(NAME + "_" + k, v, z)
    more = []
    for a, b in zip(*records.values(), strict=True):
        if a["uid"] != b["uid"] or a["fold"] != b["fold"]:
            raise ValueError("Broken pair")
        d = {
            size + "_" + arm: z
            for size, row in zip(SIZES, (a, b), strict=True)
            for arm, z in row["scores"].items()
        }
        more.append(dict(a, scores=d))
    main = tuple(
        ("extended_" + k, "short_" + k, m)
        for k in ("balanced", "least", "paired")
        for m in ("color", "power", "spread", "motion")
    )
    stats.export(NAME + "_size", more, dict(version=tag, **stats.describe(more, main)))
    dest = corpus.DOCS / (NAME + "-models.json")
    if not report:
        models = {}
        for size in SIZES:
            lines = m.train_rows(size)
            model = coupling.learn([example(r) for r in lines])
            keys = [r["uid"] for r in lines]
            h = write(model_path(size), model, tag, keys)
            models[size] = dict(sha256=h, utts=keys, mode=coupling.METHODS)
            print(size, h, flush=True)
        if not dest.exists():
            save(dest, dict(version=tag, models=models))
    for k in SIZES:
        load(k)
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
