"""The development and prospective scripts are used only by offline evaluation."""

from __future__ import annotations

import re
from pathlib import Path

from tools.naturalness.cyber_r3.common import CACHE, DEFAULT_OUT as R3, SPEAKERS, read, sha
from tools.naturalness.cyber_r5.corpus import SETS as OLD, lines as previous
from tools.naturalness.cyber_r5.release_data import _check_audio
from .prompts import BATCHES

OUT = CACHE / "cyber_r52"
FRESH = "story40"
DEVELOPMENT = ("dev10", "fresh12")
OTHER = tuple(n for n in OLD if n not in DEVELOPMENT)
SETS = (*DEVELOPMENT, *OTHER, FRESH)
DETAILED = (*DEVELOPMENT, FRESH)
NATIVE = {
    "Casual": "casual",
    "Narration": "narration",
    "Converse": "converse",
    "Expressive": "expressive",
    "Hushed": "hushed",
}
CLONE = {
    "Connected": "connected_speech",
    "Calibrated": "calibrated_speech",
    "QuietClone": "hushed_speech",
}
ARMS = (*NATIVE, *CLONE)
NEURAL = "F5_Direct"


def lines(name: str, prior: Path = R3):
    if name in OLD:
        return previous(name, prior)
    if name != FRESH or len(BATCHES) != 4 or any(len(group) != 10 for group in BATCHES.values()):
        raise ValueError(f"Invalid corpus or category counts for {name}")
    texts = [(label, text) for label, batch in BATCHES.items() for text in batch]
    return [
        dict(corpus=name, category=label, text=text, uid=f"story_{j+1:02d}", seed=9300 + j)
        for j, (label, text) in enumerate(texts)
    ]


def check_prompts(prior: Path = R3):
    """Reject repeats, including earlier developmental comparison sentences."""
    old = [r for n in (*OLD, "scenes") for r in previous(n, prior)]
    new = lines(FRESH, prior)

    def normalized(row):
        return re.sub(r"[^一-鿿0-9]", "", row["text"])

    for key in (normalized, lambda r: r["uid"]):
        chosen = {key(r) for r in new}
        if "" in chosen or len(chosen) != len(new) or chosen.intersection(key(r) for r in old):
            raise ValueError("Duplicate or invalid prospective text or ID")


def schedule(name: str, arm: str, prior: Path = R3):
    if arm not in ARMS:
        raise ValueError(f"Unknown voice setting {arm}")
    speakers = ("studio",) if arm in NATIVE else SPEAKERS
    prompts = lines(name, prior)
    return [dict(sp=sp, **r) for sp in speakers for r in prompts]


def check_item(out, group, row, expected, version):
    rel = Path("wavs") / group / f"{expected['sp']}_{expected['uid']}.wav"
    if (
        row.get("version") != version
        or any(row.get(k) != v for k, v in expected.items())
        or row.get("wav") != rel.as_posix()
        or row.get("sha256") != sha(out / rel)
    ):
        raise ValueError(f"Unexpected voice, text, seed, version or audio at {rel}")
    _check_audio(out, [row])


def grid(out: Path, name: str, arm: str, version: str, prior: Path = R3):
    group = f"{name}_{arm}"
    rows = read(out / "mf" / (group + ".json"))
    for actual, expected in zip(rows, schedule(name, arm, prior), strict=True):
        check_item(out, group, actual, expected, version)
    return rows
