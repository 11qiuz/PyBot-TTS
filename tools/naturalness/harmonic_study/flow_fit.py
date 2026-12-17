"""W51b. Test which directional information transfers, with six whole-sentence folds."""

from __future__ import annotations
import argparse
import numpy as np
from scipy.linalg import solve
from ..c0_dynamics.control import pack
from ..c0_dynamics.corpus import read, fingerprint
from ..register_study import stats
from . import study as st, supervision, flow_data as fd, flow as fl

NAME = "flow_fit"
LAMBDAS = (0.00035, 0.002, 0.012, 0.072)
PRIMARY = ("wide", "core", "spectrum")
PAIRS = (
    ("phone", "zero"),
    ("even", "phone"),
    ("linear", "even"),
    ("oriented", "linear"),
    ("oriented", "mirror"),
    ("oriented", "zero"),
)


def tag(record=False):
    return st.lock(
        NAME,
        ("flow_fit", "flow", "flow_data", "facets", "performance", "gesture", "supervision"),
        record,
        (fd.INDEX, st.DOCS / "flow_data-lock.json"),
    )


def system(data):
    cuts = data[0]["cuts"]
    if not all(np.array_equal(row["cuts"], cuts) for row in data):
        raise ValueError("Inconsistent moments")
    return {
        **{key: np.mean([q[key] for q in data], axis=0) for key in ("gram", "cross", "mean")},
        "cuts": cuts,
    }


def fit(mom, lam):
    result = dict(cuts=mom["cuts"], mean=mom["mean"])
    for k, h in zip(fl.MODES, mom["cuts"], strict=True):
        g = mom["gram"][:h, :h] + lam * np.eye(h)
        result[k] = solve(g, mom["cross"][:h], assume_a="pos")
    return result


def loss(test, b):
    h = len(b)
    cross = test["cross"][:h]
    gap = test["target"] + np.sum(b * (test["gram"][:h, :h] @ b - 2.0 * cross), axis=0)
    if gap.min() < -1e-7:
        raise ValueError("Negative prediction variance")
    return {
        "wide": float(np.sqrt(gap[:3].sum())),
        "core": float(np.sqrt(gap[3:].sum())),
        "spectrum": float(np.sqrt(gap.sum())),
    }


def one(r, test, m):
    rev = m["oriented"].copy()
    rev[m["cuts"][1] :] *= -1.0
    values = {
        k: loss(test, b)
        for k, b in dict(
            zero=np.zeros_like(rev), **{k: m[k] for k in fl.MODES}, mirror=rev
        ).items()
    }
    return dict(uid=r["uid"], part=r["part"], sp="welt", scores=values)


def fit_all(t, check):
    index = read(fd.INDEX)
    if index["version"] != fd.tag():
        raise ValueError("Observation lock changed")
    rows = supervision.train()
    data = []
    for r in rows:
        if fingerprint(fd.path(r)) != index["rows"][r["uid"]]["sha256"]:
            raise ValueError("Training statistics changed")
        data.append(fd.read_case(r, index["version"]))
    if len(rows) != 36 or {q["part"] for q in rows} != {"enroll", "more"}:
        raise ValueError("Bad training partition")
    folds = [system([d for i, d in enumerate(data) if i % 6 != f]) for f in range(6)]
    results = []
    losses = []
    for j, lam in enumerate(LAMBDAS):
        cases = []
        for f, train in enumerate(folds):
            model = fit(train, lam)
            cases.extend(one(rows[i], data[i], model) for i in range(f, len(data), 6))
        z = stats.describe(cases, tuple((a, b, k) for a, b in PAIRS for k in PRIMARY))
        results.append(z)
        loss0 = z["means"]["oriented"]["spectrum"]
        losses.append(loss0)
        print(lam, *[round(p["spectrum"], 5) for p in z["means"].values()], flush=True)
        st.write(st.DOCS / (NAME + f"-folds-{j}.csv"), stats.raw(cases))
    pick = int(np.argmin(losses))
    model = fit(system(data), LAMBDAS[pick])
    if not check and not fl.WEIGHTS.exists():
        pack(fl.WEIGHTS, **model)
    fresh = fl.load()
    if set(fresh) != set(model) or any(not np.array_equal(fresh[k], model[k]) for k in fresh):
        raise ValueError("Different model file")
    record = dict(
        version=t,
        model=fingerprint(fl.WEIGHTS),
        rows=[q["uid"] for q in rows],
        cuts=model["cuts"].tolist(),
        folds=results,
        loss=losses,
        lambdas=LAMBDAS,
        choice=pick,
        lam=LAMBDAS[pick],
        mean=model["mean"].tolist(),
    )
    st.preserve(st.DOCS / (NAME + ".json"), record)
    print("choice", pick, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "fit", "check"))
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("fit", "check"):
        fit_all(t, a.task == "check")
