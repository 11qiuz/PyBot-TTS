"""W33a. Separate timing from gain, with withheld lines and withheld frequency pairs."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.control import clean
from . import (
    matching,
    extended,
    interband,
    corpus,
    loops,
    loop_data,
    clock_field as cf,
    stats,
    matched_test,
)
from .freeze import lock

NAME = "clock_fit"
INDEX = corpus.DOCS / (NAME + ".json")
REPORT = corpus.DOCS / "clock-fractions.json"
PRIMARY = tuple(
    ("clock", b, k)
    for b in ("none", "two", "one", "family", "taper", "shrink", "magnitude", "mixed", "total")
    for k in ("bias", "local", "held", "other_bias", "other_local")
)


def verify(record=False):
    return lock(
        NAME,
        {"a": matched_test.verify()},
        ("clock_field", "clock_fit"),
        record=record,
        observed=cf.BANK.exists() or REPORT.exists(),
        extras=(loop_data.INDEX,),
    )


def samples(other=False):
    index = read(loop_data.INDEX)
    line, label, design, base, goal = [], [], [], [], []
    cases = matching.train_rows()
    for j, r in enumerate(cases):
        w, _ = extended.plan(r)
        z, _ = loop_data.load(r, index["version"], other, other)

        def curves(k):
            a = z[k]
            _, t = loops.runs(w, a.span, len(a.curve))
            return [a.curve[t[i - 1] : t[i] + 1, :8] for i in ids]

        ids = interband.syllables(w)
        for i, x, y in zip(ids, curves("plan"), curves("mic"), strict=True):
            line.append(j)
            label.append(cf.group(w[i]["onset"]))
            design.append(cf.jacobian(x))
            base.append(cf.area(x))
            goal.append(cf.area(y))
    if min(label) < 0:
        raise ValueError("Missing sibilant family")
    return cf.Material(
        np.array(line), np.array(label), np.array(design), np.array(base), np.array(goal)
    )


def errors(data, pred):
    return data.source + pred - data.target


def quality(data, pred):
    diff = data.target - data.source
    scale = diff.std(0) + 0.3
    original = -diff / scale
    deviation = errors(data, pred) / scale

    def fraction(y, x):
        return float(1.0 - np.sum(y * y) / np.sum(x * x))

    def energy(x):
        return np.array(
            [
                np.sqrt(np.sum(data.label == i)) * x[data.label == i].mean(0)
                for i in range(len(cf.FAMILIES))
            ]
        )

    return dict(
        mean=fraction(deviation.mean(0), original.mean(0)),
        cells=fraction(energy(deviation), energy(original)),
        local=fraction(deviation, original),
        mae=float(np.mean(abs(errors(data, pred)))),
        max_bias=float(np.max(abs(errors(data, pred).mean(0)))),
    )


def folds(data, method, other):
    pred = np.zeros_like(data.source)
    alt = pred.copy()
    drop = pred.copy()
    if method == "none":
        return pred, alt, drop
    for k in range(6):
        keep = data.line % 6 != k
        outside = data.subset(keep)
        unseen = data.subset(~keep)
        z = cf.calibrate(outside, method)
        pred[~keep] = cf.effect(unseen, z)
        alt[~keep] = cf.effect(other.subset(~keep), z)
        # A direct effect observed at a frequency pair cannot predict itself here.
        for j in range(cf.N):
            fit = np.arange(cf.N) != j
            q = cf.calibrate(outside, method, fit)
            drop[~keep, j] = cf.effect(unseen, q)[:, j]
    return pred, alt, drop


def recovery(data):
    common = np.zeros((3, cf.K))
    common[0] = np.array([-0.62, -0.39, -0.23, -0.05, 0.12, 0.24, 0.38, 0.55])
    common[0] -= common[0].mean()
    vals = np.einsum("ijk,k->ij", data.jac, common.ravel())
    test = cf.Material(data.line, data.label, data.jac, data.source, data.source + vals)
    a = cf.estimate(test, "one", weight=0.0)
    untreated = cf.estimate(data, "one", weight=0.0)
    if not np.allclose(common, a, atol=2.0e-6):
        raise ValueError("Known relative clocks not recovered")
    r = cf.estimate(cf.Material(data.line, data.label, data.jac, data.source, data.source), "one")
    if np.any(r):
        raise ValueError("Nonzero clock on identity")
    return dict(
        truth=common[0].tolist(),
        found=a[0].tolist(),
        unregularized=untreated[0].tolist(),
        max_error=float(np.max(abs(common - a))),
    )


def run(tag, check):
    data = samples()
    alt = samples(True)
    if not np.array_equal(data.line, alt.line) or not np.array_equal(data.label, alt.label):
        raise ValueError("Different cases")
    coef = {}
    summary = {}
    rows = [
        dict(uid=r["uid"], sp=r["sp"], part=r["part"], scores={}) for r in matching.train_rows()
    ]
    for mode in ("none", *cf.MODES):
        if mode != "none":
            v = cf.calibrate(data, mode)
            coef[mode] = v.tolist()
            fitted = cf.effect(data, v)
        else:
            fitted = np.zeros_like(data.source)
        primary, other, held = folds(data, mode, alt)
        q = dict(
            training=quality(data, fitted),
            predicted=quality(data, primary),
            withheld=quality(data, held),
            alternate=quality(alt, other),
        )
        summary[mode] = q
        print(
            mode,
            *[round(q[k]["cells"], 4) for k in q],
            round(q["predicted"]["local"], 4),
            flush=True,
        )
        for j, r in enumerate(rows):
            mask = data.line == j
            e = errors(data, primary)[mask]
            h = errors(data, held)[mask]
            a = errors(alt, other)[mask]
            r["scores"][mode] = dict(
                bias=float(abs(e.mean(0)).mean()),
                local=float(abs(e).mean()),
                held=float(abs(h.mean(0)).mean()),
                other_bias=float(abs(a.mean(0)).mean()),
                other_local=float(abs(a).mean()),
            )
    models = dict(version=tag, order=[list(q) for q in cf.FAMILIES], weights=coef)
    sums = dict(
        version=tag,
        n=len(data.line),
        counts=np.bincount(data.label).tolist(),
        recovery=recovery(data),
        analysis=summary,
    )
    for p, obj in [(cf.BANK, models), (REPORT, sums)]:
        if not check and not p.exists():
            save(p, obj)
        if read(p) != obj:
            raise ValueError("Changed clock results")
    cf.profile()
    stats.export(NAME, rows, dict(version=tag, **stats.describe(rows, PRIMARY)))
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.task == "report")
