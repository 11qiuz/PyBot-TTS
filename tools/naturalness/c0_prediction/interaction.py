"""Exploratory decompositions after inspecting P2 interactions. No new interventions."""

from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import numpy as np

from ..c0_dynamics.corpus import read, save, fingerprint
from ..c0_dynamics.stats import summarize
from .corpus import DOCS
from .factorial import CELLS


def report():
    path = DOCS / "controls.csv"
    table = defaultdict(dict)
    with path.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            if row["arm"] in CELLS:
                key = (row["speaker"], row["uid"])
                if row["arm"] in table[key]:
                    raise ValueError("Duplicate condition")
                table[key][row["arm"]] = row
    if len(table) != 72 or any(set(v) != set(CELLS) for v in table.values()):
        raise ValueError("Unbalanced intervention")
    output = {}
    prior = read(DOCS / "allocation.json")
    for field in ("repeat3", "pitch_far", "moments", "repeat1", "fine", "second"):
        data = {}
        for r in "po":
            scores = defaultdict(list)
            for (s, _), v in table.items():
                delta = [
                    float(v[e + r + "o" + m][field]) - float(v[e + r + "p" + m][field])
                    for e in "po"
                    for m in "po"
                ]
                scores[s].append(float(np.mean(delta)))
            data[r] = summarize(scores)
        rv = prior["scores"]["rv"][field]["mean"]
        if abs(data["o"]["mean"] - data["p"]["mean"] - rv) > 1.0e-9:
            raise ValueError("Interaction mismatch")
        output[field] = data
    return dict(csv=fingerprint(path), results=output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    target = DOCS / "interaction.json"
    result = report()
    if not p.parse_args().check and not target.exists():
        save(target, result)
    if read(target) != result:
        raise ValueError("Stale exploratory analysis")
    print(result["csv"])
