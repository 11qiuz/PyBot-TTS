"""Validate the released grids and export the paired R4 measurements. No model inference."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from tools.naturalness.cyber_r3.checks import summarize
from tools.naturalness.cyber_r3.collect import CROPS, load_entry
from tools.naturalness.cyber_r3.common import REPO, SPEAKERS, read, save, sha
from tools.naturalness.cyber_r3.distribution import transform, pca, gaussian, psd_root, fad
from tools.naturalness.cyber_r3.evidence import checked, compare, key

from .corpus import SETS, OUT, R3
from .release_data import NATIVE, VARIANTS, grid

DEST = REPO / "docs" / "gates" / "cyber_r4"
QUALITY = ("DistillMOS", "DNSMOS")
PROBES = (
    "Warble_10_25Hz_dB",
    "Chatter_25_60Hz_dB",
    "F0_MicroJump_P99_st",
    "StopBurst_2ms_P95_dB",
    "Pause_Ratio",
)
METRICS = (*QUALITY, "UTMOSv2", *PROBES)
GROUPS = {"all": SETS, "selection": SETS[:2], "additional": SETS[2:4], "new_text": SETS[-1:]}
COLUMNS = (
    "corpus",
    "variant",
    "sp",
    "uid",
    "text",
    "prediction",
    "edits",
    "n",
    "seconds",
    "ind_ecapa",
    "ind_campp",
    "ecapa",
    "campp",
    *METRICS,
    "sha256",
)


def _features(folder, rows):
    z = []
    for r in rows:
        e = load_entry(folder, "w2v", r)
        z.append(transform(e["W2V_L2"], e["mask"], "d1"))
    return z


class MotionDistance:
    """Use the R3 Real_Ref anchor for the four-speaker DEV grids, never for a single narrator."""

    def __init__(self, prior):
        anchors = read(prior / "anchors_manifest.json")["Real_Ref"]
        if len(anchors) != 36 or any(sha(prior / r["wav"]) != r["sha256"] for r in anchors):
            raise ValueError("Changed R3 distribution anchor")
        ref = _features(prior, anchors)
        self.mean, self.proj = pca(ref)
        self.reference = self._stats(ref)
        self.root = psd_root(self.reference[1])

    def _stats(self, rows):
        return gaussian((np.concatenate(rows) - self.mean) @ self.proj)

    def score(self, folder, rows):
        return float(fad(*self._stats(_features(folder, rows)), *self.reference, self.root))


def combined(rows):
    means = summarize(rows)
    for field in METRICS:
        if all(field in r for r in rows):
            means[field] = float(np.mean([r[field] for r in rows]))
    return means


def read_native(folder, group, rows):
    checks = read(folder / "checks" / (group + ".json"))
    data = checks["rows"]
    if list(map(key, data)) != list(map(key, rows)) or summarize(data) != checks["means"]:
        raise ValueError(f"Native grid does not match ASR results for {group}")
    if any(r["backend"] != checks["backend"] or r["sp"] != "studio" for r in data):
        raise ValueError("Invalid native voice record")
    return data


def paired_mos(folder, row):
    entry = load_entry(folder, "mos", row)
    expected = int(hashlib.sha256(f"20261214/{row['sp']}/{row['uid']}".encode()).hexdigest()[:8], 16)
    if (
        entry["seed"] != expected
        or len(entry["crops"]) != CROPS
        or not np.isclose(entry["UTMOSv2"], np.mean(entry["crops"]))
    ):
        raise ValueError("Expected the frozen, paired UTMOS crop schedule")
    return entry


def scores(folder, group, rows, variant, name, full):
    if variant in NATIVE:
        checks = read_native(folder, group, rows)
    else:
        checks = checked(folder, group, rows)
    records = []
    for r, c in zip(rows, checks, strict=True):
        result = dict(c, corpus=name, variant=variant, seconds=r["frames"] / 24000)
        if variant == "F5_Direct" or (full and name in ("dev10", "room24")):
            mos = paired_mos(folder, r)
            result["UTMOSv2"] = mos["UTMOSv2"]
            probes = load_entry(folder, "physics", r)
            for field in PROBES:
                result[field] = probes[field]
        else:
            mos = load_entry(folder, "quality", r)
        result.update({k: mos[k] for k in QUALITY})
        records.append(result)
    return records


def report(out: Path = OUT, prior: Path = R3, full=True):
    distance = MotionDistance(prior)
    data = {v: {} for v in VARIANTS}
    tables = {}
    all_rows = []
    signatures = set()
    backends = set()
    for name in (*SETS, "scenes"):
        variants = (*VARIANTS, "F5_Direct") if name == "dev10" else VARIANTS
        for v in variants:
            folder, g, rows = grid(out, prior, name, v)
            backends.add(tuple(read(folder / "checks" / (g + ".json"))["backend"]))
            measured = scores(folder, g, rows, v, name, full)
            stats = combined(measured)
            if v not in NATIVE:
                signatures.update(r["source"] for r in measured)
                stats["W2V_L2_d1_FAD"] = distance.score(folder, rows)
            if v in data:
                data[v][name] = measured
            tables[g] = stats
            all_rows.extend(measured)
            print(g, len(rows), round(stats["cer"], 3), flush=True)
    if len(backends) != 1 or len(signatures) != 1:
        raise ValueError("Backend or speaker references changed during scoring")
    pooled = {}
    pair = {}
    by_speaker = {}
    for view, names in GROUPS.items():
        grouped = {v: [r for n in names for r in data[v][n]] for v in VARIANTS}
        pooled[view] = {v: combined(rows) for v, rows in grouped.items()}
        pair[view] = compare({n: data["Clear"][n] for n in names}, {n: data["Rebuilt"][n] for n in names})
        by_speaker[view] = {
            sp: {v: combined([r for r in grouped[v] if r["sp"] == sp]) for v in ("Rebuilt", "Clear")}
            for sp in SPEAKERS
        }
    for n in SETS:
        pair[n] = compare({n: data["Clear"][n]}, {n: data["Rebuilt"][n]})
    result = dict(
        complete=full,
        files=len(all_rows),
        backend=list(next(iter(backends))),
        source=next(iter(signatures)),
        groups=tables,
        pooled=pooled,
        pair=pair,
        by_speaker=by_speaker,
    )
    return result, all_rows


def write(dest, result, all_rows):
    if result["files"] != len(all_rows):
        raise ValueError("Missing evaluated rows")
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "utterances.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    save(dest / "metrics.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--prior", type=Path, default=R3)
    p.add_argument("--dest", type=Path)
    p.add_argument(
        "--quick",
        action="store_true",
        help="Skip new UTMOS and physics scores, write a separate preliminary report",
    )
    args = p.parse_args()
    destination = args.dest or (args.out / "preliminary" if args.quick else DEST)
    write(destination, *report(args.out, args.prior, full=not args.quick))
