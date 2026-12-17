"""W45b. Learn a field of landmark values and its forward increments."""

from __future__ import annotations
import argparse
import numpy as np
from scipy.linalg import solve
from ..c0_dynamics.control import pack, clean
from ..c0_dynamics.corpus import read, fingerprint
from ..register_study import stats
from . import study as st, supervision as sv, features as ft

NAME = "directions"
LAMBDAS = (2.0, 10.0, 50.0)
MODELS = (*ft.BLOCKS, "path", "smooth", "back")
ALL = ("zero", *MODELS)


def tag(record=False):
    return st.lock(
        NAME,
        ("features", "supervision", "landmarks", "mixture", "checks", "paired", "directions"),
        record,
        (sv.HEADER, st.DOCS / "supervision-lock.json"),
    )


def ridge(x, y, weight, lam):
    gram = x.T @ (x * weight[:, None])
    gram.flat[:: len(gram) + 1] += lam
    return solve(gram, x.T @ (y * weight[:, None]), assume_a="pos")


def fit(records, lam):
    out = {}
    for k in (*ft.BLOCKS, "step"):
        designs = []
        labels = []
        weights = []
        for d, y in records:
            w = (100.0 / len(y)) ** 0.5
            if k == "step":
                designs.append(d.shift)
                labels.append(np.diff(y, axis=0))
                weights.append(w * d.edges)
            else:
                designs.append(d.matrix(k))
                labels.append(y)
                weights.append(np.full(len(y), w))
        out[k] = ridge(np.vstack(designs), np.vstack(labels), np.concatenate(weights), lam)
    return out


def metrics(error, y):
    def rms(x):
        return float(np.sqrt(np.mean(x * x)))

    return dict(
        level=rms(error[:, 0]),
        color=rms(error[:, 1:]),
        level_step=rms(np.diff(error[:, 0])),
        color_step=rms(np.diff(error[:, 1:], axis=0)),
        joint=rms(error[:, :1] + error[:, 1:]),
        motion=rms(np.diff(error[:, :1] + error[:, 1:], axis=0)),
        size=rms(error + y),
    )


def score(row, item, model):
    d, y = item
    scores = {"zero": metrics(-y, y)}
    for mode in MODELS:
        pred = ft.estimate(d, mode, model)
        scores[mode] = metrics(pred - y, y)
    return dict(uid=row["uid"], part=row["part"], sp="welt", scores=scores)


def cv(rows, data, lam):
    points = []
    for fold in range(6):
        tr = [a for i, a in enumerate(data) if i % 6 != fold]
        if len(tr) != 30:
            raise ValueError("Unexpected fold")
        q = fit(tr, lam)
        for i in range(fold, len(rows), 6):
            points.append(score(rows[i], data[i], q))
    return points


def evaluate(records):
    pairs = (
        ("joint", "phone"),
        ("joint", "acoustic"),
        ("context", "joint"),
        ("path", "context"),
        ("path", "smooth"),
        ("path", "back"),
        ("path", "zero"),
    )
    return stats.describe(
        records, tuple((a, b, k) for a, b in pairs for k in ("joint", "motion", "level", "color"))
    )


def fit_all(version, check=False):
    meta = read(sv.HEADER)
    if meta["version"] != sv.tag():
        raise ValueError("Study source changed")
    rows = sv.train()
    data = []
    for r in rows:
        if fingerprint(sv.path(r)) != meta["files"][r["uid"]]["sha256"]:
            raise ValueError("Training material changed")
        data.append(sv.data(r, meta["version"]))
    trials = {}
    scores = []
    for i, lam in enumerate(LAMBDAS):
        group = cv(rows, data, lam)
        z = evaluate(group)
        mean = z["means"]["path"]
        scores.append(0.7 * mean["joint"] + 0.3 * mean["motion"])
        trials[str(i)] = dict(lam=lam, readout=z)
        print(lam, round(scores[-1], 5), flush=True)
        st.write(st.DOCS / (NAME + f"-folds-{i}.csv"), stats.raw(group))
    pick = int(np.argmin(scores))
    model = fit(data, LAMBDAS[pick])
    if not check and not ft.WEIGHTS.exists():
        pack(ft.WEIGHTS, **model)
    fresh = ft.load()
    for k in model:
        if not np.array_equal(model[k], fresh[k]):
            raise ValueError("Regression coefficients changed")
    result = dict(
        version=version,
        weights=fingerprint(ft.WEIGHTS),
        rows=[r["uid"] for r in rows],
        folds=trials,
        loss=scores,
        choice=pick,
        lam=LAMBDAS[pick],
        parameters={k: int(v.size) for k, v in model.items()},
    )
    st.preserve(st.DOCS / (NAME + ".json"), result)
    print("choice", LAMBDAS[pick], flush=True)
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "fit", "check"))
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("fit", "check"):
        fit_all(t, a.task == "check")
