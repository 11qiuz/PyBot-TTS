"""W80c. Transfer one fixed analysis of final n across vowels with negative controls."""

from __future__ import annotations
import argparse
from functools import lru_cache
import numpy as np

from ..articulation_study import meter, rimes
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.corpus import read, reference
from . import study as st, families

NAME = "transfer"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*families.DEPS, NAME)
MODES = ("change", "middle", "late", "mean", "level", "curvature", "pole")
TRAIN = ("fit_an", "fit_en", "fit_in")
CRITICAL = ("test", "male", "old_bz", "old_dental", "old_male")


def tag(record=False):
    if families.tag() != read(families.INDEX)["version"]:
        raise ValueError("New pairs changed")
    return st.lock(NAME, DEPS, record, (families.INDEX, rimes.INDEX))


def features(obs):
    x = np.asarray(obs["bands"], float)
    p = np.asarray(obs["poles"], float)
    level = np.asarray(obs["level"], float)
    if x.shape != (7, 17) or p.shape != (7, 28) or len(level) != 7:
        raise ValueError("Observation grid")
    middle = x[2:4].mean(0)
    late = x[5:].mean(0)
    delta = late - middle
    # Second differences annihilate any time-varying affine tilt across the bands.
    return dict(
        change=delta,
        middle=middle,
        late=late,
        mean=x.mean(0),
        level=[np.mean(level[5:]) - np.mean(level[2:4])],
        curvature=np.diff(delta, 2),
        pole=p[5:].mean(0) - p[2:4].mean(0),
    )


def readings(batch):
    results = []
    for r in batch:
        obs = meter.observe(reference(r), r["span"])
        flip = {k: w[::-1] for k, w in obs.items()}
        results.append((features(obs), features(flip)))
    clean()
    return results


def fit(x):
    # Paired differences, equal family weights, regularized in measured units.
    if len(x) != 3 or min(len(a) for a in x) < 15:
        raise ValueError("Insufficient comparisons")
    d = [a[:, 0] - a[:, 1] for a in x]
    mu = np.mean([a.mean(0) for a in d], 0)
    cen = np.mean([a.mean((0, 1)) for a in x], 0)
    cov = np.mean([(a - mu).T @ (a - mu) / len(a) for a in d], 0)
    v = np.linalg.solve(0.65 * cov + 0.35 * np.diag(cov.diagonal().clip(0.05)), mu)
    v /= v @ mu
    return dict(center=cen.tolist(), weights=v.tolist())


def project(x, model):
    return (np.asarray(x) - np.asarray(model["center"])) @ np.asarray(model["weights"])


@lru_cache(maxsize=1)
def models():
    return read(INDEX)["models"]


def measure(y, span):
    data = features(meter.observe(y, span))
    return {k: float(project(data[k], m)) for k, m in models().items()}


def assemble():
    d = read(families.INDEX)["groups"]
    old = read(rimes.INDEX)["pairs"]
    d.update({"old_" + k: g for k, g in old.items() if k != "fit"})
    return d


def series(x, groups):
    end = 0
    out = {}
    for key, g in groups.items():
        out[key] = x[end : end + len(g)]
        end += len(g)
    if end != len(x):
        raise ValueError("Pair count changed")
    for label in ("fit", "test", "male"):
        out[label] = np.concatenate([v for k, v in out.items() if k.startswith(label + "_")])
    return out


def run(groups, workers):
    records = [r for g in groups.values() for pair in g for r in pair]
    batch = [records[j : j + 42] for j in range(0, len(records), 42)]
    rows = [v for b in stream(readings, batch, workers) for v in b]
    models_ = {}
    result = {}
    for k in MODES:
        x = np.array([[a[k], b[k]] for a, b in rows]).round(8)
        mat = series(x.reshape(-1, 2, 2, x.shape[-1]), groups)
        m = fit([mat[name][:, :, 0] for name in TRAIN])
        models_[k] = m
        result[k] = {}
        for group, q in mat.items():
            y = project(q, m)
            f, g = y[:, :, 0], y[:, :, 1]
            d = f[:, 0] - f[:, 1]
            result[k][group] = dict(
                **meter.accuracy(f), gap=float(d.mean()), reverse=meter.accuracy(g)["order"]
            )
    ready = {
        k: all(
            q[u]["n"] >= 30 and q[u]["order"] >= 0.72 and q[u]["interval"][0] > 0.55
            for u in CRITICAL
        )
        for k, q in result.items()
    }
    ordered = all(
        result["change"][u]["order"] - result["change"][u]["reverse"] >= 0.12 for u in CRITICAL
    )
    return dict(models=models_, results=result, ready=ready, ordered=ordered)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    print(h, flush=True)
    if a.task in ("run", "report"):
        if a.task == "report" and not INDEX.exists():
            raise FileNotFoundError(INDEX)
        q = run(assemble(), a.workers)
        st.preserve(INDEX, dict(version=h, **q))
        print(CRITICAL, q["ordered"])
        for k, v in q["results"].items():
            print(k, q["ready"][k], [round(v[u]["order"], 3) for u in CRITICAL])


if __name__ == "__main__":
    main()
