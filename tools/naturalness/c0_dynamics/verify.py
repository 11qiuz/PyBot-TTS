"""Validate locked inputs, numerical models, panels, arithmetic and listening files locally."""

from __future__ import annotations

from collections import defaultdict
import csv
from pathlib import Path
import wave
import numpy as np

from . import additional, ap_features, register, moment_study, recovery, sweep
from .control import clean
from .corpus import DOCS, REPO, read, fingerprint, digest, inventory
from .listen import DEST

COUNTS = {
    "audit": 206,
    "coherence": 5472,
    "domain": 800,
    "factorial": 36528,
    "global": 1224,
    "joint": 2688,
    "period": 576,
    "power": 720,
    "restore": 2664,
    "sampling": 936,
    "source": 1152,
    "transfer": 110,
    "units": 1600,
    "pulse": 720,
}
PANELS = {
    "joint": ("reserve", 28),
    "source": ("source", 16),
    "sampling": ("sampling", 13),
    "pulse": ("replicate", 10),
}
STUDIES = (
    "power",
    "restore",
    "transfer",
    "coherence",
    "period",
    "joint",
    "domain",
    "units",
    "sampling",
    "source",
    "pulse",
)


def verify_locks():
    root = register.verify()
    if read(DOCS / "factorial-lock.json")["id"] != read(DOCS / "factorial.json")["id"]:
        raise ValueError("Mismatched intervention")
    for name in STUDIES:
        rec = read(DOCS / (name + "-lock.json"))
        for rel, sha in rec["inputs"].items():
            f = (REPO / rel).resolve()
            if not f.is_relative_to(REPO) or fingerprint(f) != sha:
                raise ValueError(f"Changed analysis input {rel}")
        tag = digest(root + "".join(f"{k} {v}\n" for k, v in sorted(rec["inputs"].items())))
        if (root, tag, tag) != (
            rec["base"],
            rec["sha256"],
            read(DOCS / (name + ".json"))["version"],
        ):
            raise ValueError(f"Unexpected digest {name}")
    for name, func in (
        ("restore", recovery.trained),
        ("joint", moment_study.parameters),
        ("units", ap_features.parameters),
        ("sampling", sweep.parameters),
    ):
        if func() != read(DOCS / (name + "-fits.json")):
            raise ValueError(f"Changed fit {name}")
    all_rows = inventory() + [r for b in additional.BLOCKS for r in additional.rows(b)]
    if len(all_rows) != 786:
        raise ValueError("TRAIN sample mismatch")
    return all_rows


def check_audio(folder=DEST):
    unique = set()
    for header, n in (("manifest.json", 10), ("pulse.json", 2)):
        m = read(folder / header)
        gap = m.get("header", m)["gap"]
        if gap != 13200:
            raise ValueError("Unknown gap")
        if len(m["items"]) != n:
            raise ValueError("Missing comparisons")
        for item in m["items"]:
            name = item["file"]
            if name in unique or Path(name).name != name or not name.endswith(".wav"):
                raise ValueError("Unexpected comparison")
            unique.add(name)
            f = folder / name
            if fingerprint(f) != item["sha256"]:
                raise ValueError(f"Changed audio {name}")
            with wave.open(str(f), "rb") as w:
                if (w.getnchannels(), w.getframerate(), w.getsampwidth(), w.getnframes()) != (
                    1,
                    24000,
                    3,
                    item["frames"],
                ):
                    raise ValueError("Unexpected audio parameters")
                b = (
                    np.frombuffer(w.readframes(w.getnframes()), np.uint8)
                    .reshape(-1, 3)
                    .astype(np.int32)
                )
            vals = ((b[:, 0] << 8) | (b[:, 1] << 16) | (b[:, 2] << 24)).astype(float) / (2**31)
            if np.max(abs(vals)) >= 1 - 2**-23:
                raise ValueError("Clipping")
            scales = []
            start = 0
            for i, take in enumerate(item["takes"]):
                if i:
                    if np.any(vals[start : start + gap]):
                        raise ValueError("Comparison gap is not silent")
                    start += gap
                if take["start"] != start or not 0 < take["gain"] <= 1.0:
                    raise ValueError("Invalid transition or gain")
                scales.append(np.mean(vals[start : start + take["frames"]] ** 2) ** 0.5)
                start += take["frames"]
            if start != len(vals) or min(scales) <= 0.004 or np.ptp(scales) > 1.0e-7:
                raise ValueError("Unmatched comparison level")
    return sorted(unique)


def check_paired(name, rows, expected_ids, number):
    """Recompute all table means and primary contrasts without the resampling code."""
    table = read(DOCS / (name + ".json"))
    group = table["values" if name == "joint" else "scores"]
    indexed = {(r["speaker"], r["uid"], r["arm"]): r for r in rows}
    if (
        len(group) != number
        or len(indexed) != len(rows)
        or set(indexed) != {(s, u, a) for s, u in expected_ids for a in group}
    ):
        raise ValueError(f"Missing arm or subject in {name}")
    for arm, fields in group.items():
        values = [indexed[s, u, arm] for s, u in expected_ids]
        for k, detail in fields.items():
            if abs(np.mean([float(row[k]) for row in values]) - detail["mean"]) > 1.0e-10:
                raise ValueError(f"Aggregate mismatch {name} {arm} {k}")
    for entry in table["primary"]:
        a, b, k = entry[-3:]
        x = [float(indexed[s, u, a][k]) - float(indexed[s, u, b][k]) for s, u in expected_ids]
        detail = table["contrasts"][a + "-" + b][k]
        if (
            abs(np.mean(x) - detail["mean"]) > 1.0e-10
            or sum(v < 0 for v in x) != detail["negative"]
            or abs(detail["coverage"] - (1.0 - 0.05 / len(table["primary"]))) > 1.0e-10
        ):
            raise ValueError(f"Paired result mismatch {name} {entry}")


def check_units(rows):
    summary = read(DOCS / "units.json")
    data = {(r["corpus"], r["speaker"], r["uid"], r["arm"]): r for r in rows}
    if len(data) != len(rows):
        raise ValueError("Duplicated AP trial")
    for family, a, b, m in summary["primary"]:
        obs = []
        for (g, s, u, arm), r in data.items():
            if arm != a or ((g == "units") != (family == "train")) or s == "studio":
                continue
            obs.append(float(r[m]) - float(data[g, s, u, b][m]))
        entry = summary[family]["contrasts"][a + "-" + b][m]
        if family == "text":
            entry = entry["clones"]
        if (
            len(obs) != (72 if family == "train" else 88)
            or abs(np.mean(obs) - entry["mean"]) > 1.0e-10
        ):
            raise ValueError("Aperiodicity panel mismatch")


def validate():
    all_rows = verify_locks()
    ids = defaultdict(set)
    for r in all_rows:
        ids[r["fold"]].add((r["sp"], r["uid"]))
    for name, n in COUNTS.items():
        with (DOCS / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != n or any(None in r or None in r.values() for r in rows):
            raise ValueError(f"Incomplete CSV {name}")
        if name in PANELS:
            key, number = PANELS[name]
            check_paired(name, rows, ids[key], number)
        if name == "units":
            check_units(rows)
    audio = check_audio()
    clean()
    print(
        "Verified",
        1 + len(STUDIES),
        "locks,",
        len(all_rows),
        "distinct TRAIN items,",
        sum(COUNTS.values()),
        "CSV rows,",
        len(audio),
        "level-matched WAVs",
    )
    return audio


if __name__ == "__main__":
    validate()
