"""Data contract shared by synthesis, independent scoring and analysis."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
WORKSPACE = REPO.parent
CACHE = WORKSPACE / ".cache"
DEFAULT_OUT = CACHE / "cyber_r3"
SPEAKERS = ("welt", "ssb0073", "ssb0005", "sparkle")
REAL = ("Real_Ref", "Real_Eval", "Real_WORLD_NatV4", "Real_Our50_NatV4")
VERSIONS = ("CyberV4", "CyberV3", "CyberV2")
TRAPS = ("Trap1_v2_HPF", "Trap2_v2_PinkAir", "Trap3_v2_HFShelf", "Trap4_v2_All3")
PAIRED = ("F5_Direct", "u_src_NatV4", *VERSIONS, *TRAPS)
GROUPS = (*REAL[:2], PAIRED[0], *REAL[2:], *PAIRED[1:])
SR = 24000


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, obj):
    """Leave the previous complete checkpoint intact on interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_manifest(mf: dict, folder: Path | None = None):
    if set(mf) != set(GROUPS):
        raise ValueError("Expected exactly the 13 calibration groups")
    keys = {}
    for group, rows in mf.items():
        keys[group] = [(r["sp"], r["uid"]) for r in rows]
        expected = 40 if group in PAIRED else (36 if group == "Real_Ref" else 35)
        if len(set(keys[group])) != len(rows) or len(rows) != expected:
            raise ValueError(f"Missing or duplicate {group} items")
        if {r["sp"] for r in rows} != set(SPEAKERS):
            raise ValueError(f"Only the four DEV voices are allowed in {group}")
        for row in rows:
            path = Path(row["wav"])
            if (
                not re.fullmatch(r"[\w.-]+", row["uid"])
                or path != Path("wavs") / group / f"{row['sp']}_{row['uid']}.wav"
                or row["wav"] != path.as_posix()
            ):
                raise ValueError(f"Invalid manifest path {path}")
            if folder is not None and sha(folder / path) != row["sha256"]:
                raise ValueError(f"Changed WAV: {path}")
    for field in ("sha256", "input_sha256"):
        if {r[field] for r in mf["Real_Ref"]} & {r[field] for r in mf["Real_Eval"]}:
            raise ValueError(f"Overlapping reference/evaluation audio ({field})")
    if set(keys["Real_Ref"]) & set(keys["Real_Eval"]):
        raise ValueError("Overlapping reference/evaluation IDs")
    if any(keys[g] != keys["Real_Eval"] for g in REAL[2:]):
        raise ValueError("Mismatched real resynthesis pairs")
    ref = mf["F5_Direct"]
    check_prompts(ref, 10)
    for group in PAIRED:
        if keys[group] != keys["F5_Direct"] or [r["text"] for r in mf[group]] != [r["text"] for r in ref]:
            raise ValueError(f"Mismatched DEV10 pairs for {group}")
        if any(r["frames"] != v["frames"] for r, v in zip(mf[group], mf["CyberV2"])) and group in TRAPS:
            raise ValueError(f"Duration changed for {group}")


def check_prompts(rows, count):
    """Order is used for the odd/even split and the paired bootstrap."""
    prompts = [(r["uid"], r["text"]) for r in rows[:count]]
    expected = [(sp, uid, text) for sp in SPEAKERS for uid, text in prompts]
    actual = [(r["sp"], r["uid"], r["text"]) for r in rows]
    if len({uid for uid, _ in prompts}) != count or actual != expected:
        raise ValueError(f"Expected the same {count} prompts in order for all speakers")


def load_manifest(folder: Path) -> dict:
    mf = read(folder / "anchors_manifest.json")
    check_manifest(mf, folder)
    return mf
