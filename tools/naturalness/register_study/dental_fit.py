"""W40a. Hold an entire rime and the evaluated speaker out of the stop calibration."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import clean, stream
from ..c0_dynamics.corpus import read, save, reference
from . import stop_air as sa, dentals as dt, corpus, stats, pulse_pair_test
from .freeze import lock

NAME = "dental_fit"
ROOT = corpus.CACHE / NAME
TABLE = corpus.DOCS / (NAME + ".json")
MODEL = corpus.DOCS / "dental-model.json"
VIEWS = {"full": sa.LABELS, "timing": sa.BASIC, "level": sa.NONE, "single": ("air",)}


def verify(record=False):
    return lock(
        NAME,
        {"a": pulse_pair_test.verify()},
        ("dentals", "dental_fit", "stop_air"),
        record=record,
        observed=ROOT.exists(),
        extras=(
            dt.INDEX,
            *(corpus.DOCS / ("pulse_pair_test_" + k + ".json") for k in ("enroll", "probe")),
        ),
    )


def extract(row):
    y = reference(row)
    items = []
    for mode in ("standard", "check"):
        b = sa.bands(y, mode == "check")
        for q in row["items"]:
            z, h = sa.measure(b, q["spans"])
            items.append(dict(uid=row["uid"], sp=row["sp"], mode=mode, **q, stats=z, detail=h))
    return items


def pool(tag, workers, report):
    ledger = read(dt.INDEX)
    path = ROOT / "rows.json"
    if not path.exists() and not report:
        records = []
        for group in stream(extract, ledger["items"], workers):
            records.extend(group)
        save(path, dict(version=tag, items=records))
    d = read(path)
    if d["version"] != tag or len(d["items"]) != 2 * ledger["n"]:
        raise ValueError("Changed observations")
    return d["items"]


def split(rows):
    blocked = {r["uid"] for r in rows if r["rime"] == "ian"}
    test = [r for r in rows if r["rime"] == "ian"]
    train = [r for r in rows if r["uid"] not in blocked and r["tone"] in (1, 2, 3, 4)]
    return train, test


def summary(rows):
    y = np.array([r["onset"] == "t" for r in rows])
    q = {}
    for name in VIEWS:
        h = np.array([r["prediction"][name] for r in rows])
        a, b = h[y], h[~y]
        if not len(a) or not len(b):
            raise ValueError("Unbalanced holdout")
        both = (a[:, None] > b[None, :]).astype(float) + 0.5 * (a[:, None] == b[None, :])
        q[name] = dict(
            n_t=len(a),
            n_d=len(b),
            t=float(np.mean(a > 0)),
            d=float(np.mean(b <= 0)),
            balanced=float(0.5 * (np.mean(a > 0) + np.mean(b <= 0))),
            auc=float(both.mean()),
            positive=np.quantile(a, [0.1, 0.5, 0.9]).tolist(),
            negative=np.quantile(b, [0.1, 0.5, 0.9]).tolist(),
        )
    for name, mask in (("t", y), ("d", ~y)):
        data = sa.matrix(rows)[mask]
        q[name] = {
            k: np.quantile(x, [0.1, 0.5, 0.9]).tolist()
            for k, x in zip(sa.LABELS, data.T, strict=True)
        }
    return q


def one(rows):
    train, test = split(rows)
    selected = []
    groups = {}
    for sp in sorted({r["sp"] for r in test}):
        fit = [r for r in train if r["sp"] != sp]
        now = [r for r in test if r["sp"] == sp]
        pred = {a: sa.output(now, sa.fit(fit, k)) for a, k in VIEWS.items()}
        check = [
            dict(r, prediction={a: float(v[i]) for a, v in pred.items()}) for i, r in enumerate(now)
        ]
        selected += check
        groups[sp] = summary(check)
    return (
        {a: sa.fit(train, k) for a, k in VIEWS.items()},
        dict(overall=summary(selected), groups=groups),
        selected,
    )


def run(tag, workers, report):
    data = pool(tag, workers, report)
    outcomes = {}
    models = {}
    readings = {}
    for mode in ("standard", "check"):
        model, out, rows = one([r for r in data if r["mode"] == mode])
        outcomes[mode] = out
        models[mode] = model
        readings[mode] = {r["index"]: r for r in rows}
        print(mode, out["overall"]["full"], flush=True)
    pred = []
    for key, row in readings["standard"].items():
        obs = {}
        for mode in readings:
            a = readings[mode][key]
            obs[mode] = {**a["stats"], **a["prediction"]}
        pred.append(dict(uid=f"{row['uid']}_{key}", sp=row["sp"], part=row["onset"], scores=obs))
    result = dict(version=tag, models=models)
    if not report and not MODEL.exists():
        save(MODEL, result)
    if read(MODEL) != result:
        raise ValueError("Model changed")
    stats.export(NAME, pred, dict(version=tag, **outcomes))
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
