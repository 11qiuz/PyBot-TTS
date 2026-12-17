"""Alternating Mandarin readings from a line-delimited script."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from exp_20_pybot_larynx import SR
from .dialogue import DialogueVoice


@dataclass
class Reading:
    wav: np.ndarray
    meta: dict
    sr: int = SR

    @property
    def duration_s(self):
        return len(self.wav) / self.sr


def read_exchange(
    voice: DialogueVoice,
    script: str,
    *,
    rate: float = 1.0,
    seed: int = 2026,
    gap_ms: int = 170,
    low_first: bool = False,
) -> Reading:
    """Read one turn per nonempty line. Preserve the natural tail of every turn."""
    lines = [line.strip() for line in script.splitlines() if line.strip()]
    if len(lines) < 2:
        raise ValueError("轮流对读需要至少两行台词，每次换人请另起一行。")
    if not 0.3 <= rate <= 2.6 or not isinstance(gap_ms, int) or gap_ms < 0:
        raise ValueError("Invalid speaking rate or gap")
    gap = np.zeros(round(gap_ms * SR / 1000), dtype=np.float32)
    audio = []
    cursor = 0
    turns = []
    for i, line in enumerate(lines):
        # The first question sets the pace. Short replies come a little quicker,
        # and leave room for a more relaxed closing phrase.
        count = sum(ch.isalnum() for ch in line)
        pace = 1.0 if i == 0 else 0.975 if i == len(lines) - 1 else 1.045 if count <= 7 else 1.015
        style = "low" if (i + int(low_first)) % 2 else "conversation"
        speed = float(np.clip(rate * pace, 0.3, 2.6))
        result = voice.speak(line, style=style, rate=speed, seed=seed + i)
        if i:
            cursor += len(gap)
            audio.append(gap)
        turns.append(
            dict(style=style, rate=speed, seed=seed + i, text=line, offset=cursor, frames=len(result.wav))
        )
        cursor += len(result.wav)
        audio.append(result.wav)
    return Reading(
        np.concatenate(audio), dict(engine="exchange_r4", cloned=False, gap_ms=gap_ms, turns=turns)
    )
