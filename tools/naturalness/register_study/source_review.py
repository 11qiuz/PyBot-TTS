"""Recompute the donor sensitivity analysis from saved results only."""

from __future__ import annotations
import argparse
import csv
from ..c0_dynamics.corpus import LIST, read, save, fingerprint
from ..cyber_r52.corpus import SETS, lines
from . import corpus, extended, source_test, source_pairs, stats

INDEX = corpus.DOCS / "source-review.json"


def review():
    old = read(LIST)["rows"]
    selected = {r["key"]: r for r in source_pairs.rows()}
    hashes = {r["source"] for r in selected.values()}
    overlap = [
        dict(uid=r["uid"], fold=r["fold"])
        for r in old
        if r["source"] in hashes or r["uid"] in selected
    ]
    r52 = {
        key: sum(r["uid"] in selected or r.get("source") in hashes for r in lines(key))
        for key in SETS
    }
    if any(r52.values()) or hashes & {r["source"] for r in corpus.rows() + extended.rows()}:
        raise ValueError("Unexpected overlap with evaluation sets")
    if overlap != [dict(uid="007483", fold="test")]:
        raise ValueError("Unexpected split")
    group = {}
    p = corpus.DOCS / "source_test.csv"
    with p.open(encoding="utf8", newline="") as fd:
        for r in csv.DictReader(fd):
            uid = r.pop("uid")
            sp, part, arm = r.pop("sp"), r.pop("part"), r.pop("arm")
            x = group.setdefault(uid, dict(uid=uid, part=part, sp=sp, scores={}))
            if arm in x["scores"]:
                raise ValueError("Duplicate group")
            x["scores"][arm] = {k: float(v) for k, v in r.items()}
    if set(group) != {r["uid"] for r in selected.values()}:
        raise ValueError("Changed sample list")
    full = stats.describe(list(group.values()), source_test.PRIMARY, source_test.EXTRA)
    prior = read(corpus.DOCS / "source_test.json")
    if full["means"] != prior["means"] or full["contrasts"] != prior["contrasts"]:
        raise ValueError("Unexpected summary")
    retained = [r for uid, r in group.items() if uid != "bz_007483"]
    return dict(
        source=fingerprint(p),
        old_inventory=fingerprint(LIST),
        overlap=overlap,
        r52_by_id_or_source=r52,
        original_count=len(group),
        **stats.describe(retained, source_test.PRIMARY, source_test.EXTRA),
    )


def run(check=False):
    z = review()
    if not check and not INDEX.exists():
        save(INDEX, z)
    if z != read(INDEX):
        # Tuples in PRIMARY become arrays in JSON.
        if dict(z, primary=[list(q) for q in z["primary"]]) != read(INDEX):
            raise ValueError("Changed donor sensitivity")
    print(z["count"], z["overlap"])
    for k, m in z["means"].items():
        print(k, round(m["rate"], 4), round(m["timing"], 4))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
