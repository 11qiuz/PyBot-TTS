"""Check the calibration and all follow-up comparisons, then export compact tables."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from .checks import summarize
from .collect import load_entry
from .common import DEFAULT_OUT, GROUPS, PAIRED, SPEAKERS, TRAPS, VERSIONS, load_manifest, read, save, sha
from .replicate import SIZES, groups_for

TESTS = ("Motion", "Timing", "Joint", "Light", "HalfMotion")
ARMS = (*reversed(VERSIONS), "Source", "Converted", "BeforeStretch", "Rebuilt", *TESTS)
NEWS = "SSB03940170"
VOICE = ("ind_ecapa", "ind_campp")


def key(row):
    return row["sp"], row["uid"], row["text"], row["sha256"]


def checked(out, group, inputs):
    record = read(out / "checks" / f"{group}.json")
    rows = record["rows"]
    if list(map(key, rows)) != list(map(key, inputs)):
        raise ValueError(f"Input audio and scores disagree for {group}")
    if not all((r["sp"] != "sparkle") == (r.get(metric) is not None) for metric in VOICE for r in rows):
        raise ValueError(f"Wrong independent speaker references for {group}")
    if record["means"] != summarize(rows):
        raise ValueError(f"Unreproducible score summary for {group}")
    return rows


def compare(a, b, repeats=5000):
    """Paired, crossed resampling of speakers and texts, stratified by corpus."""
    rng = np.random.default_rng(20261214)
    speakers = rng.integers(0, 4, (repeats, 4, 1))
    totals = np.zeros((repeats, 2))
    total_diff, n, wins, losses = 0, 0, 0, 0
    for name, rows in a.items():
        if [(r["sp"], r["uid"], r["text"], r["n"]) for r in rows] != [
            (r["sp"], r["uid"], r["text"], r["n"]) for r in b[name]
        ]:
            raise ValueError("Mismatch in paired CER")
        k = len(rows) // len(SPEAKERS)
        if k < 1 or k != SIZES.get(name, k):
            raise ValueError("Unexpected prompt count")
        diff = np.array([r["edits"] - v["edits"] for r, v in zip(rows, b[name])]).reshape(4, k)
        count = np.array([r["n"] for r in rows]).reshape(4, k)
        total_diff += int(diff.sum())
        n += int(count.sum())
        wins += int((diff < 0).sum())
        losses += int((diff > 0).sum())
        ids = rng.integers(0, k, (repeats, 1, k))
        totals[:, 0] += diff[speakers, ids].sum(axis=(1, 2))
        totals[:, 1] += count[speakers, ids].sum(axis=(1, 2))
    ci = np.percentile(100.0 * totals[:, 0] / totals[:, 1], [2.5, 97.5])
    return dict(
        delta_edits=total_diff,
        delta_cer_pp=100.0 * total_diff / n,
        ci95_pp=ci.tolist(),
        fewer_errors=wins,
        more_errors=losses,
        tied=sum(map(len, a.values())) - wins - losses,
    )


def assemble(out):
    manifest = load_manifest(out)
    audit = read(out / "candidate_metrics_audit.json")
    if not audit["complete"] or audit["counts"] != {g: len(manifest[g]) for g in GROUPS}:
        raise ValueError("Calibration has not finished")
    if audit["summary"]["W2V_L2_d1_FAD"]["values"] != {
        g: r["FAD"] for g, r in read(out / "features" / "W2V_L2_d1.json")["values"].items()
    }:
        raise ValueError("Changed calibration results")
    files = ["replication.json"] + [
        f"{p}_{n}.json" for n in SIZES for p in ("stages", "trial", "followup", "half")
    ]
    extra = groups_for(out, files)
    inputs = {g: manifest[g] for g in PAIRED}
    inputs.update(extra)
    data = {g: checked(out, g, items) for g, items in inputs.items()}
    if len({r["source"] for rows in data.values() for r in rows}) != 1:
        raise ValueError("Scoring backends or enrollment references changed")
    views = {arm: {} for arm in ARMS}
    quality = {}
    table, voice_rows, reproduction = [], {}, {}
    diagnostics = read(out / "robustness.json")
    for name in SIZES:
        report = read(out / f"replay_{name}.json")
        if len(report) != 4 * SIZES[name]:
            raise ValueError("Missing control records")
        reproduction[name] = dict(
            count=len(report),
            archive_min=min(r["replay"] for r in report),
            archived_below_099999=sum(r["replay"] < 0.99999 for r in report),
        )
        fad = read(out / "replication" / name / "W2V_L2_d1.json")
        if any(
            not np.isclose(
                fad["values"][g]["FAD"], diagnostics[name]["measurements"]["dimensions"]["64"][g]
            )
            for g in VERSIONS
        ):
            raise ValueError("Unmatched W2V checks")
        arms = list(ARMS)
        if name == "dev10":
            arms += ["F5_Direct", *TRAPS]
        for arm in arms:
            group = name + "_" + arm
            if name == "dev10" and arm in PAIRED:
                group = arm
            if name == "dev10" and arm == "Source":
                group = "u_src_NatV4"
            rows = data[group]
            stage = "mos" if group in PAIRED else "quality"
            raw = [load_entry(out, stage, row) for row in inputs[group]]
            quality[name, arm] = {k: float(np.mean([r[k] for r in raw])) for k in ("DistillMOS", "DNSMOS")}
            if arm in ARMS:
                views[arm][name] = rows
            if arm in TRAPS:
                value = audit["summary"]["W2V_L2_d1_FAD"]["values"][arm]
            else:
                if [r["sha256"] for r in rows] != fad["inputs"][arm]:
                    raise ValueError(f"Missing matched W2V features for {group}")
                value = fad["values"][arm]["FAD"]
            without = [r for r in rows if r["uid"] != NEWS]
            table.append(
                dict(
                    corpus=name,
                    arm=arm,
                    **summarize(rows),
                    w2v_l2_d1_fad=value,
                    **quality[name, arm],
                    ind_count=sum("ind_ecapa" in r for r in rows),
                    dev10_edits_without_news=summarize(without)["edits"] if name == "dev10" else None,
                )
            )
            voice_rows[group] = {sp: summarize([r for r in rows if r["sp"] == sp]) for sp in SPEAKERS}
    totals, paired, tests = {}, {}, {}
    for arm, sets in views.items():
        rows = [r for sub in sets.values() for r in sub]
        combined = {
            k: sum(quality[name, arm][k] * n for name, n in SIZES.items()) / sum(SIZES.values())
            for k in ("DistillMOS", "DNSMOS")
        }
        totals[arm] = dict(
            **summarize(rows), **combined, excluding_news=summarize([r for r in rows if r["uid"] != NEWS])
        )
    pairs = [
        ("CyberV4", "CyberV3"),
        ("CyberV4", "CyberV2"),
        ("Rebuilt", "CyberV4"),
        ("Converted", "Source"),
        ("BeforeStretch", "Converted"),
        ("Rebuilt", "BeforeStretch"),
        *((arm, "Rebuilt") for arm in TESTS),
    ]
    for a, b in pairs:
        record = dict(overall=compare(views[a], views[b]))
        for name in SIZES:
            r1, r2 = views[a][name], views[b][name]
            av, bv = summarize(r1), summarize(r2)
            d = {k: av[k] - bv[k] for k in VOICE}
            record[name] = dict(**compare({name: r1}, {name: r2}), voice_delta=d)
        paired[a + "_minus_" + b] = record
        if a in TESTS:
            fields = [record[n] for n in SIZES]
            improved = sum(r["delta_edits"] < 0 for r in fields)
            minimum = min(v for r in fields for v in r["voice_delta"].values())
            tests[a] = dict(
                improved_corpora=improved,
                worst_voice_delta=minimum,
                passes=improved >= 2 and minimum >= -0.01 and record["overall"]["delta_edits"] < 0,
            )
    verified = read(out / "source_verification.json")
    if verified["forbidden_imports"]:
        raise ValueError("Unexpected dependencies in the source render")
    result = dict(
        protocol=audit["protocol"],
        counts=dict(
            calibration=sum(audit["counts"].values()),
            judges=sum(map(len, data.values())),
            interventions=len(TESTS) * sum(SIZES.values()) * len(SPEAKERS),
        ),
        versions=verified["hashes"],
        replay=reproduction,
        totals=totals,
        paired=paired,
        tests=tests,
        per_voice=voice_rows,
        robustness={n: r["summary"] for n, r in diagnostics.items()},
        status=Counter(r["status"] for r in audit["summary"].values()),
        inputs={file: sha(out / file) for file in ["anchors_manifest.json", *files]},
    )
    return result, table


def export(out):
    result, rows = assemble(out)
    save(out / "development_summary.json", result)
    with (out / "development.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(result["counts"], result["status"])
    for arm, s in result["totals"].items():
        print(arm, s["edits"], "/", s["n"], "independent", *(round(s[k], 4) for k in VOICE))
    print(result["tests"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    export(parser.parse_args().out)
