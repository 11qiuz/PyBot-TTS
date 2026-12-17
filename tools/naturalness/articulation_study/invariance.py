"""W71a. Validate arc-length features and a fixed-Hz control before using either on clones."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.corpus import reference, read
from . import study as st, arc, meter, rimes, validation

NAME = "invariance"
INDEX = st.DOCS / (NAME + ".json")
TOOLS = {"arc": arc.sample, "grid": arc.regular}
DEPS = ("panel", "clocks", "meter", "rimes", "validation", "arc", NAME)


def tag(record=False):
    return st.lock(NAME, DEPS, record, (rimes.INDEX, validation.INDEX))


def measure(batch):
    observations = []
    for r in batch:
        x = arc.measure(reference(r), r["span"])
        z = arc.shifted(x)
        observations.append([[op(x), op(z)] for op in TOOLS.values()])
    clean()
    return observations


def summarize(pairs, workers):
    flat = [r for g in pairs.values() for pair in g for r in pair]
    jobs = [flat[i : i + 40] for i in range(0, len(flat), 40)]
    observations = np.array(
        [item for items in stream(measure, jobs, workers) for item in items]
    ).round(8)
    a = observations.reshape((-1, 2, *observations.shape[1:]))
    results = {}
    n = len(pairs["fit"])
    for i, key in enumerate(TOOLS):
        q = a[:, :, i, 0]
        model = meter.fit(q[:n], "path")
        x = meter.apply(q, model)
        z = meter.apply(a[:, :, i, 1], model)
        neg = meter.apply(q[:, :, ::-1], model)
        j = 0
        panel = {}
        for group, rows in pairs.items():
            b = j + len(rows)
            panel[group] = dict(
                original=meter.accuracy(x[j:b]),
                shifted=meter.accuracy(z[j:b]),
                reverse=meter.accuracy(neg[j:b]),
                mae=float(np.mean(abs(z[j:b] - x[j:b]))),
                p95=float(np.percentile(abs(z[j:b] - x[j:b]), 95)),
                parts={k: meter.accuracy(x[j:b][mask]) for k, mask in validation.slices(rows)},
            )
            j = b
        results[key] = dict(model=model, groups=panel)
    ok = all(validation.check(results["arc"]["groups"][g]["original"]) for g in rimes.GROUPS[1:])
    null = all(
        results["arc"]["groups"][g]["mae"] < 0.25 * results["grid"]["groups"][g]["mae"]
        for g in rimes.GROUPS[1:]
    )
    return dict(results=results, passed=ok, null=null)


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
        d = read(rimes.INDEX)
        if d["version"] != rimes.tag():
            raise ValueError("Pair change")
        q = summarize(d["pairs"], a.workers)
        st.preserve(INDEX, dict(version=h, **q))
        for k, result in q["results"].items():
            print(
                k,
                [
                    (
                        g,
                        round(x["original"]["auc"], 3),
                        round(x["original"]["balanced"], 3),
                        round(x["mae"], 4),
                    )
                    for g, x in result["groups"].items()
                ],
            )
        print(q["passed"], q["null"])


if __name__ == "__main__":
    main()
