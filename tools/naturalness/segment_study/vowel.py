"""W76c. Read ie vs i without forcing either of them into ian."""

from __future__ import annotations
import argparse
from functools import lru_cache
import numpy as np
from ..articulation_study import meter, validation
from ..c0_dynamics.control import SR, HOP, stream, clean
from ..c0_dynamics.corpus import read, reference
from . import study as st, triples, duets

NAME = "vowel"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*duets.DEPS, NAME)
RAW = ("path", "motion", "pole", "late", "middle")
NAMES = ("ie", "i", "ian")


def tag(record=False):
    if duets.tag() != read(duets.INDEX)["version"]:
        raise ValueError("Changed pairs")
    return st.lock(NAME, DEPS, record, (triples.INDEX, duets.INDEX))


def observe(y, span):
    a, b = np.asarray(span, dtype=int)[1:] * HOP
    q = meter.observe(y, span)
    x = y[a:b].astype(float)
    energy = abs(np.fft.rfft(meter.windows(x, SR), n=1024, axis=1)) ** 2
    lo = energy[:, 9:19].mean(1)
    hi = energy[:, 20:36].mean(1)
    aperture = 10.0 * np.log10(hi.clip(1e-18) / lo.clip(1e-18))
    return np.asarray(q["bands"]), np.asarray(q["poles"]), aperture


def fetch(group):
    rows = [observe(reference(r), r["span"]) for r in group]
    clean()
    return rows


def features(g, workers):
    flat = [r for p in g for r in p]
    batches = [flat[i : i + 30] for i in range(0, len(flat), 30)]
    z = [r for rows in stream(fetch, batches, workers) for r in rows]
    return tuple(
        np.stack(x).reshape((len(g), len(g[0]), *np.shape(x[0]))).round(8)
        for x in zip(*z, strict=True)
    )


def fisher(x):
    v = x.reshape(*x.shape[:2], -1)
    c = v.mean(axis=0)
    within = (v - c).reshape(-1, v.shape[-1])
    cov = within.T @ within / len(within)
    metric = 0.65 * cov + 0.35 * np.diag(cov.diagonal().clip(0.05))
    origin = c.mean(axis=0)
    a = c - origin
    disc = np.linalg.solve(metric, a.T)
    return dict(
        center=origin.tolist(),
        axis=disc.tolist(),
        origin=(-0.5 * np.sum(a * disc.T, axis=-1)).tolist(),
    )


def logits(x, fit):
    v = x.reshape(*x.shape[:-2], -1)
    return (v - np.asarray(fit["center"])) @ np.asarray(fit["axis"]) + np.asarray(fit["origin"])


def fit(data):
    a, p, _ = data
    models = {
        k: meter.fit((p if k == "pole" else a)[:, :2], "center" if k == "middle" else k)
        for k in RAW
    }
    models["three"] = fisher(a)
    return models


def score(data, model):
    a, p, e = data
    out = {k: meter.apply(p if k == "pole" else a, model[k]) for k in RAW}
    out.update(
        open=e[..., 3:6].mean(-1) - e[..., :2].mean(-1),
        increase=e[..., 2:5].mean(-1) - e[..., :2].mean(-1),
    )
    return out


@lru_cache(maxsize=1)
def trained():
    return read(INDEX)["models"]


def measure(y, span):
    d = observe(y, span)
    model = trained()
    values = score(d, model)
    out = {"ie_" + k: float(v) for k, v in values.items()}
    return dict(**out, aperture=d[-1].tolist(), three=logits(d[0], model["three"]).tolist())


def confusion(x):
    guess = np.argmax(x, axis=-1)
    return [np.bincount(guess[:, i], minlength=3).tolist() for i in range(3)]


def evaluate(g, models, data):
    a, p, e = data
    z = score(data, models)
    z["back"] = meter.apply(a[..., ::-1, :], models["path"])
    parts = {}
    for key, choose in (
        ("equal", lambda x, y: x["dt"] == y["dt"]),
        ("same_next", lambda x, y: x["nxt"] == y["nxt"]),
        ("end", lambda x, y: x["released"]),
        ("mid", lambda x, y: not x["released"]),
        ("teeth", lambda x, y: x["onset"] in ("d", "t")),
    ):
        mask = [choose(row[0], row[1]) for row in g]
        if sum(mask) >= 8:
            parts[key] = {k: meter.accuracy(v[mask, :2]) for k, v in z.items()}
    for sp in {p[0]["sp"] for p in g}:
        mask = [p[0]["sp"] == sp for p in g]
        if sp != "BZ" and sum(mask) >= 8:
            parts[sp] = {k: meter.accuracy(v[mask, :2]) for k, v in z.items()}
    scores = {k: meter.accuracy(v[:, :2]) for k, v in z.items()}
    result = dict(metrics=scores, subgroups=parts, mean_db=e.mean(0).tolist())
    if a.shape[1] == 3:
        result.update(table=confusion(logits(a, models["three"])))
    return result


def research(workers):
    rows = read(triples.INDEX)["groups"]
    checks = read(duets.INDEX)["groups"]
    data = features(rows["fit"], workers)
    models = fit(data)
    groups = {}
    for key, g in (
        ("fit", rows["fit"]),
        ("other", rows["other"]),
        ("dental", rows["dental"]),
        ("td", checks["bz"]),
        ("male", checks["male"]),
    ):
        if not g:
            continue
        groups[key] = evaluate(g, models, data if key == "fit" else features(g, workers))
    passed = {
        k: all(validation.check(groups[part]["metrics"][k]) for part in ("td", "male"))
        for k in (*RAW, "open", "increase")
    }
    return dict(groups=groups, models=models, passed=passed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "report", "verify"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    print(h, flush=True)
    if a.task in ("run", "report"):
        if a.task == "report" and not INDEX.exists():
            raise FileNotFoundError(INDEX)
        data = research(a.workers)
        st.preserve(INDEX, dict(version=h, **data))
        print(data["passed"])
        for k, q in data["groups"].items():
            print(k, q.get("table"), {a: round(m["auc"], 3) for a, m in q["metrics"].items()})


if __name__ == "__main__":
    main()
