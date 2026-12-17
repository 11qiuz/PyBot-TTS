"""W83a. Observe opening on matched TRAIN vowels before interpreting synthesis."""

from __future__ import annotations
import argparse
import numpy as np
from ..articulation_study import meter
from ..c0_dynamics.corpus import reference, read
from ..c0_dynamics.control import stream, clean
from ..segment_study import triples, duets, vowel
from . import study as st, aperture as ap

NAME = "opening"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (NAME, "aperture")
CHECKS = ("td", "male")


def tag(record=False):
    if vowel.tag() != read(vowel.INDEX)["version"]:
        raise ValueError("Changed pairs")
    return st.lock(NAME, DEPS, record, (triples.INDEX, duets.INDEX, vowel.INDEX))


def extract(group):
    rows = []
    for r in group:
        x, v = ap.coordinates(reference(r), r["span"])
        rows.append(np.vstack([x, v]))
    clean()
    return rows


def summarize(data, n):
    out = {}
    for j, b in enumerate(ap.MODE):
        arr = [ap.levels(row[j], row[-1]) for row in data]
        levels = {}
        for k in arr[0]:
            p = np.array([item[k] for item in arr]).reshape(-1, n)
            delta = p[:, 0] - p[:, 1]
            levels[k] = dict(
                **meter.accuracy(p[:, :2]),
                difference=float(delta.mean()),
                q=np.percentile(p, [10, 25, 50, 75, 90], axis=0).tolist(),
            )
        out[b] = levels
    return out


def run(workers):
    a, b = read(triples.INDEX)["groups"], read(duets.INDEX)["groups"]
    groups = dict(fit=a["fit"], other=a["other"], td=b["bz"], male=b["male"])
    keys = [r for g in groups.values() for row in g for r in row]
    tasks = [keys[j : j + 36] for j in range(0, len(keys), 36)]
    data = np.array([row for group in stream(extract, tasks, workers) for row in group]).round(10)
    res = {}
    pos = 0
    for k, rows in groups.items():
        n = len(rows[0])
        m = n * len(rows)
        if any((r[0]["rime"], r[1]["rime"]) != ("ie", "i") for r in rows):
            raise ValueError("Classes")
        pieces = data[pos : pos + m]
        pos += m
        summary = summarize(pieces, n)
        old = read(vowel.INDEX)["groups"][k]["metrics"]["increase"]
        if abs(summary["low"]["change"]["order"] - old["order"]) > 1.0e-8:
            raise ValueError("Prior comparison")
        mean = pieces.reshape(len(rows), n, 4, 7).mean(0)
        out = dict(mean=mean.tolist(), paired=summary, parts={})
        for tag, sel in (("end", True), ("mid", False)):
            indices = np.array([r[0]["released"] == sel for r in rows])
            nn = int(indices.sum())
            if nn >= 5:
                x = pieces.reshape(len(rows), n, 4, 7)[indices].reshape(-1, 4, 7)
                out["parts"][tag] = dict(n=nn, paired=summarize(x, n))
        res[k] = out
    rules = {}
    for metric in ("middle", "change", "salient", "energy", "rise"):
        rules[metric] = {
            m: all(
                res[g]["paired"][m][metric]["order"] >= 0.8
                and res[g]["paired"][m][metric]["interval"][0] > 0.62
                for g in CHECKS
            )
            for m in ap.MODE
        }
    return dict(groups=res, rules=rules)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "verify", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    print(h, flush=True)
    if a.task in ("run", "report"):
        if a.task == "report" and not INDEX.is_file():
            raise FileNotFoundError(INDEX)
        d = run(a.workers)
        st.preserve(INDEX, dict(version=h, **d))
        print(d["rules"])
        for g in CHECKS:
            for m, v in d["groups"][g]["paired"].items():
                print(g, m, [round(v[u]["order"], 3) for u in d["rules"]])


if __name__ == "__main__":
    main()
