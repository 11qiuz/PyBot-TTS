"""Summarize the locked timing experiment, including negative and null contrasts."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv

import numpy as np

from .corpus import DOCS, save
from .control import select, load, DB, level
from .intervention import STEPS, pad, plan, PAD
from .stats import summarize
from .trials import ROOT, ID, TRIALS, paired_values, scores

REGIONS = {
    "shift": ("full", "edge", "inside", "uv", "active", "limited"),
    "dc": ("full", "edge", "inside", "uv", "active", "limited"),
    "local": ("local", "core"),
}
PRIMARIES = ("shift2/full/LS", "local2/local/LS")


def contrasts(r):
    c = pad(load(r))
    values, m = scores(r)
    db = level(c.log_env[PAD:-PAD]) / DB
    m["active"] = m["full"] & (db > np.percentile(db, 90) - 32)
    m["limited"] = m["full"]
    for region, mask in m.items():
        if not mask.any():
            continue
        selected = values[:, :, mask]
        if region == "limited":
            selected = np.maximum(selected, -3.0)
        y = selected.mean(axis=2)
        for j, bank in enumerate(("real", "c0")):

            def record(item, value):
                return dict(
                    uid=r["uid"],
                    sp=r["sp"],
                    ref=bank,
                    contrast=item,
                    frames=int(mask.sum()),
                    delta=float(value),
                )

            yield record("seed/" + region, abs(y[0, j] - y[1, j]))
            yield record("clean/" + region, y[0, j])
            for kind, regions in REGIONS.items():
                if region not in regions:
                    continue
                mode = "shift" if kind == "dc" else kind
                for step in ((2,) if kind == "dc" else STEPS[kind]):
                    for name, v in paired_values(y[:, j], mode, step, dc=kind == "dc"):
                        yield record(f"{kind}{step}/{region}/{name}", v)
    for step in STEPS["local"]:
        p = plan(c, "local", step)
        d = 10 * p.offset[PAD:-PAD][m["local"]]
        if len(d):
            yield dict(
                uid=r["uid"],
                sp=r["sp"],
                ref="geometry",
                contrast=f"local{step}/mean_relative_ms",
                frames=len(d),
                delta=float(d.mean()),
            )
            yield dict(
                uid=r["uid"],
                sp=r["sp"],
                ref="geometry",
                contrast=f"local{step}/peak_relative_ms",
                frames=len(d),
                delta=float(d.max()),
            )


def aggregate(rows):
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    seen = set()
    for r in rows:
        key = r["uid"], r["ref"], r["contrast"]
        if key in seen:
            raise ValueError("Repeated observation")
        seen.add(key)
        data[r["ref"]][r["contrast"]][r["sp"]].append(r["delta"])
    return {
        ref: {
            k: summarize(values, primary=k in PRIMARIES and ref == "real")
            for k, values in q.items()
        }
        for ref, q in data.items()
    }


def generate(fold):
    if fold == "test":
        from .register import verify

        verify()
    tests = select([fold])
    details = [row for r in tests for row in contrasts(r)]
    summary = aggregate(details)
    result = dict(
        id=ID,
        fold=fold,
        sentences=len(tests),
        renderings=len(tests) * len(TRIALS),
        primary=PRIMARIES,
        summary=summary,
    )
    dest = DOCS if fold == "test" else ROOT / "pilot"
    dest.mkdir(parents=True, exist_ok=True)
    save(dest / "factorial.json", result)
    with (dest / "factorial.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    print(fold, len(tests), len(details), flush=True)
    for ref in ("real", "c0"):
        for key in (
            *PRIMARIES,
            "seed/full",
            "seed/local",
            "shift2/edge/LS",
            "shift2/inside/LS",
            "dc2/full/LS",
        ):
            a = summary[ref][key]
            print(
                ref,
                key,
                a["sentences"],
                np.round([a[k] for k in ("mean", "lo", "hi")], 5),
                np.round(list(a["by_speaker"].values()), 4),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", choices=("pilot", "test"))
    generate(parser.parse_args().fold)
