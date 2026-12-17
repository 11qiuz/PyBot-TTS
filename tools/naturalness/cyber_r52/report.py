"""Verify the paired public renders and export per-recording and aggregate measurements."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from math import isfinite
from pathlib import Path

from tools.naturalness.cyber_r3.common import DEFAULT_OUT as R3, SPEAKERS, read
from tools.naturalness.cyber_r3.collect import load_entry
from tools.naturalness.cyber_r3.evidence import checked
from tools.naturalness.cyber_r4.corpus import OUT as R4
from tools.naturalness.cyber_r4.report import (
    PROBES,
    QUALITY,
    MotionDistance,
    combined,
    paired_mos,
    read_native,
    write,
)
from tools.naturalness.cyber_r5.corpus import PROOF
from tools.naturalness.cyber_r5.release_data import grid as previous_grid
from tools.naturalness.cyber_r5.report import paired
from .corpus import (
    ARMS,
    CLONE,
    DETAILED,
    DEVELOPMENT,
    FRESH,
    NATIVE,
    NEURAL,
    OTHER,
    OUT,
    SETS,
    grid,
    lines,
)
from .freeze import FOLDER, verify
from .diagnostics import diagnose, write_details

POOLS = {
    "development": DEVELOPMENT,
    "other": OTHER,
    "previous": (*DEVELOPMENT, *OTHER),
    "all": SETS,
}
PAIRS = (
    ("Narration", "Casual"),
    ("Converse", "Casual"),
    ("Expressive", "Casual"),
    ("Hushed", "Casual"),
    ("Converse", "Narration"),
    ("Expressive", "Converse"),
    ("Hushed", "Converse"),
    ("Calibrated", "Connected"),
    ("QuietClone", "Connected"),
    ("QuietClone", "Calibrated"),
)


def load_grid(out, name, arm, version):
    if arm == NEURAL:
        if name != "dev10":
            raise ValueError("The F5 reference is available only for DEV10")
        return previous_grid(PROOF, R4, R3, name, arm)
    return out, f"{name}_{arm}", grid(out, name, arm, version)


def audit_edits(rows):
    from tools.naturalness.cyber_r4.run import environment

    keys = ("text", "prediction", "uid", "n", "edits")
    payload = [{k: row[k] for k in keys} for row in rows]
    result = subprocess.run(
        [sys.executable, "-B", "-m", __package__ + ".audit_edits"],
        input=json.dumps(payload).encode(),
        check=True,
        env=environment("check"),
        stdout=subprocess.PIPE,
    )
    return json.loads(result.stdout.splitlines()[-1])


def measure(folder, group, rows, arm, name, full):
    checks = (read_native if arm in NATIVE else checked)(folder, group, rows)
    result = []
    extended = full and name in DETAILED
    for r, score in zip(rows, checks, strict=True):
        item = dict(score, corpus=name, variant=arm, seconds=r["frames"] / 24000)
        mos = (
            paired_mos(folder, r) if extended or arm == NEURAL else load_entry(folder, "quality", r)
        )
        item.update({k: mos[k] for k in QUALITY})
        if extended:
            probes = load_entry(folder, "physics", r)
            item["UTMOSv2"] = mos["UTMOSv2"]
            item.update({k: probes[k] for k in PROBES})
        if any(isinstance(x, float) and not isfinite(x) for x in item.values()):
            raise ValueError(f"Non-finite measurement at {group}/{r['uid']}")
        result.append(item)
    return result


def categories(items, labels):
    grouped = {}
    for row in items:
        grouped.setdefault(labels[row["uid"]], []).append(row)
    return {name: combined(rows) for name, rows in grouped.items()}


def aggregate(data, repeats=5000):
    pooled, by_sp, pairs = {}, {}, {}
    for view, names in {**POOLS, **{k: (k,) for k in SETS}}.items():
        arms = (*ARMS, NEURAL) if view == "dev10" else ARMS
        voices = [v for v in arms if v not in NATIVE]
        grouped = {arm: {n: data[arm][n] for n in names} for arm in arms}
        joint = {arm: [r for group in grouped[arm].values() for r in group] for arm in arms}
        if view in POOLS:
            pooled[view] = {arm: combined(rows) for arm, rows in joint.items()}
        by_sp[view] = {
            sp: {arm: combined([r for r in joint[arm] if r["sp"] == sp]) for arm in voices}
            for sp in SPEAKERS
        }
        contrasts = list(PAIRS)
        if view == "dev10":
            contrasts.extend((v, NEURAL) for v in CLONE)
        pairs[view] = {
            f"{a}_vs_{b}": paired(grouped[a], grouped[b], repeats=repeats) for a, b in contrasts
        }
    labels = {r["uid"]: r["category"] for r in lines(FRESH)}
    by_category = {arm: categories(data[arm][FRESH], labels) for arm in ARMS}
    return dict(pooled=pooled, pair=pairs, by_speaker=by_sp, by_category=by_category)


def report(out=OUT, full=True):
    version = verify()
    distance = MotionDistance(R3)
    data = {v: {} for v in (*ARMS, NEURAL)}
    groups, all_rows, backends, sources = {}, [], set(), set()
    for name in SETS:
        arms = (*ARMS, NEURAL) if name == "dev10" else ARMS
        for arm in arms:
            folder, group, rows = load_grid(out, name, arm, version)
            backends.add(tuple(read(folder / "checks" / (group + ".json"))["backend"]))
            items = measure(folder, group, rows, arm, name, full)
            stats = combined(items)
            if arm not in NATIVE:
                sources.update(r["source"] for r in items)
                stats["W2V_L2_d1_FAD"] = distance.score(folder, rows)
            data[arm][name] = items
            groups[f"{name}_{arm}"] = stats
            all_rows.extend(items)
            print(name, arm, len(items), round(stats["cer"], 3), flush=True)
    if len(backends) != 1 or len(sources) != 1:
        raise ValueError("ASR backend or speaker references changed across comparisons")
    if len(all_rows) != 2794 or sum("UTMOSv2" in r for r in all_rows) != (1094 if full else 0):
        raise ValueError("Incomplete grid or missing extended measurements")
    edit_counts, details = diagnose(all_rows, audit_edits(all_rows))
    result = dict(
        complete=full,
        version=version,
        files=len(all_rows),
        backend=list(next(iter(backends))),
        source=next(iter(sources)),
        groups=groups,
        bootstrap_repeats=5000,
        edit_analysis=edit_counts,
        **aggregate(data),
    )
    return result, all_rows, details


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--dest", type=Path)
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    dest = args.dest or (args.out / "preliminary" if args.quick else FOLDER)
    if args.quick and dest.resolve() == FOLDER.resolve():
        p.error("Use a different output directory for preliminary measurements")
    result, rows, details = report(args.out, full=not args.quick)
    write(dest, result, rows)
    write_details(dest, details)


if __name__ == "__main__":
    main()
