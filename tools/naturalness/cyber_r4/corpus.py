"""Evaluation and audition input lists. Synthesis itself does not import this module."""

from __future__ import annotations

import re
from pathlib import Path

from tools.naturalness.cyber_r3.common import CACHE, DEFAULT_OUT as R3, SPEAKERS, read
from tools.naturalness.cyber_r3.probe import TEXTS

from .prompts import ROOM24, SCENES

OUT = CACHE / "cyber_r4"
SETS = ("dev10", "fresh12", "conversation16", "new24", "room24")
SIZES = dict(dev10=10, fresh12=12, conversation16=16, new24=24, room24=24, scenes=8)
SEED = dict(dev10=2026, fresh12=2026, conversation16=2026, new24=2426, room24=3126, scenes=4226)


def lines(name: str, prior: Path = R3):
    if name in ("new24", "room24", "scenes"):
        words, prefix = {"new24": (TEXTS, "new"), "room24": (ROOM24, "room"), "scenes": (SCENES, "scene")}[
            name
        ]
        pairs = [(f"{prefix}_{i + 1:02d}", text) for i, text in enumerate(words)]
    else:
        if name == "dev10":
            rows = read(prior / "anchors_manifest.json")["CyberV4"]
        else:
            rows = read(prior / "replication.json")[f"{name}_CyberV4"]
        pairs = [(r["uid"], r["text"]) for r in rows if r["sp"] == SPEAKERS[0]]
    if len(pairs) != SIZES[name] or any(not re.fullmatch(r"[A-Za-z0-9_-]+", uid) for uid, _ in pairs):
        raise ValueError(f"Inconsistent {name} manifest")
    return [
        dict(uid=uid, text=text, corpus=name, seed=SEED[name] + i) for i, (uid, text) in enumerate(pairs)
    ]


def script(names, prior: Path = R3):
    rows = [r for name in names for r in lines(name, prior)]
    labels = {r["uid"] for r in rows}
    normalized = {re.sub(r"[^一-鿿0-9]", "", r["text"]) for r in rows}
    if not len(labels) == len(normalized) == len(rows):
        raise ValueError("Duplicate test text or ID")
    return rows
