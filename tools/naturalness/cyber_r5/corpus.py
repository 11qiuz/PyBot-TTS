"""R5 release inputs. Only this offline tool sees evaluation scripts."""

from __future__ import annotations

from pathlib import Path
import re

from tools.naturalness.cyber_r3.common import CACHE, DEFAULT_OUT as R3
from tools.naturalness.cyber_r4.corpus import SETS as PREVIOUS, lines as earlier_lines
from .prompts import WINDOW36

OUT = CACHE / "cyber_r5"
PROOF = OUT / "dec15"
FRESH = "window36"
SETS = (*PREVIOUS, FRESH)
NATIVE = {"Soft": "soft", "Crisp": "clear", "Lively": "lively", "Low": "low", "Casual": "casual"}
CLONE = {"Natural": "natural_speech", "Connected": "connected_speech"}
BASE = {"Clear": "clear_speech", "Dialogue": "conversation", "LowRegister": "low"}


def lines(name, prior: Path = R3):
    if name == FRESH:
        if len(WINDOW36) != 36:
            raise ValueError("The additional grid requires 36 texts")
        return [
            dict(corpus=name, text=t, uid=f"window_{j + 1:02d}", seed=7400 + j)
            for j, t in enumerate(WINDOW36)
        ]
    return earlier_lines(name, prior)


def script(names, prior: Path = R3):
    rows = [r for name in names for r in lines(name, prior)]
    ids = {r["uid"] for r in rows}
    texts = {re.sub(r"[^一-鿿0-9]", "", r["text"]) for r in rows}
    if not len(ids) == len(texts) == len(rows):
        raise ValueError("Duplicate ID or normalized test text")
    return rows
