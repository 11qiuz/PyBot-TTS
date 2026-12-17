"""Alternating Mandarin readings with pauses chosen for each exchange."""

from __future__ import annotations

import numpy as np

from exp_20_pybot_larynx import SR
from .exchange import Reading
from .spoken import SpokenVoice


def _turn(text, previous, last):
    """Return pace, extra inter-turn silence (ms), level (dB), and delivery."""
    short = sum(ch.isalnum() for ch in text) <= 6
    question = text.rstrip("”’」").endswith(("?", "？"))
    prompt = previous.rstrip("”’」").endswith(("?", "？"))
    alert = text.endswith(("!", "！")) or text.startswith(("快", "等等", "别动", "哎"))
    gentle = text.startswith(("嗯", "其实", "好吧", "没事", "没什么", "我想", "对不起"))
    quick = short and (alert or (question and not prompt))
    beat = 86 if quick else 138 if prompt else 182
    if previous.endswith(("…", "...", "——")) or gentle:
        beat += 142
    if last and not alert:
        beat += 62
    speed = 1.05 if quick else 0.98 if last or gentle else 1.0
    level = -1.45 if gentle else -0.65 if last else 0.0
    style = "lively" if (question or alert) and not gentle else "soft"
    return speed, beat, level, style


def read_scene(
    voice: SpokenVoice,
    script: str,
    *,
    rate: float = 1.0,
    seed: int = 2026,
    low_first: bool = False,
    gap_ms: int | None = None,
) -> Reading:
    """One role per line. Both registers are synthesized from one TRAIN speaker."""
    lines = [line.strip() for line in script.splitlines() if line.strip()]
    if len(lines) < 2 or any(not any(ch.isalnum() for ch in line) for line in lines):
        raise ValueError("轮流对读至少需要两行，每行一句台词。")
    if not 0.3 <= rate <= 2.6 or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Invalid speaking rate or seed")
    if gap_ms is not None and (not isinstance(gap_ms, int) or gap_ms < 0):
        raise ValueError("The gap must be a nonnegative number of milliseconds")
    turns = []
    parts = []
    cursor = 0
    seed = int(seed)
    for i, line in enumerate(lines):
        pace, beat, db, style = _turn(line, lines[i - 1] if i else "", i == len(lines) - 1)
        if (i + int(low_first)) % 2:
            style = "low"
        speed = float(np.clip(rate * pace, 0.3, 2.6))
        gap = (beat if gap_ms is None else gap_ms) if i else 0
        if gap:
            silence = np.zeros(round(gap * SR / 1000), np.float32)
            parts.append(silence)
            cursor += len(silence)
        clip = voice.speak(line, style=style, seed=seed + i, rate=speed)
        parts.append((clip.wav * 10.0 ** (db / 20.0)).astype(np.float32))
        turns.append(
            dict(
                text=line,
                style=style,
                seed=seed + i,
                rate=speed,
                gap_ms=gap,
                level_db=db,
                offset=cursor,
                frames=len(clip.wav),
            )
        )
        cursor += len(clip.wav)
    return Reading(
        np.concatenate(parts),
        dict(
            engine="scene_r5",
            speaker="studio",
            source="bz_train",
            cloned=False,
            gap_ms=gap_ms,
            turns=turns,
        ),
    )
