"""Verified, ordered grids for listening and scoring. No trial outputs enter here."""

from __future__ import annotations

from pathlib import Path
import wave

from tools.naturalness.cyber_r3.common import SPEAKERS, read, sha
from tools.naturalness.cyber_r4.release_data import grid as older_grid
from .corpus import SETS, FRESH, NATIVE, CLONE, BASE, lines

READERS = ("Dialogue", "LowRegister", *NATIVE)
VOICES = ("Clear", *CLONE)
VARIANTS = (*READERS, *VOICES)
NEURAL = "F5_Direct"
NAMES = {
    "Soft": "R5 轻声叙述",
    "Crisp": "R5 清晰朗读",
    "Lively": "R5 明快对话",
    "Low": "R5 低声区",
    "Casual": "R5.1 日常口语",
    "Natural": "R5 自然语气",
    "Connected": "R5.1 连贯语气",
    "Clear": "R4 清晰度优先",
    "Dialogue": "R4 对话女声",
    "LowRegister": "R4 低声区",
    NEURAL: "F5-TTS 参考",
}
TITLES = {
    "scenes": "生活片段",
    "dev10": "同句对照",
    "fresh12": "日常交流",
    "conversation16": "短对话",
    "new24": "播报与叙述",
    "room24": "生活口语",
    FRESH: "新增 36 句",
}


def _check_audio(folder: Path, rows):
    for row in rows:
        with wave.open(str(folder / row["wav"]), "rb") as stream:
            frames = stream.getnframes()
            if (
                (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) != (1, 24000, 3)
                or not frames
                or frames != row["frames"]
                or len(stream.readframes(frames)) != 3 * frames
            ):
                raise ValueError(f"Unexpected format or frame count for {row['wav']}")


def grid(out: Path, previous: Path, prior: Path, name: str, arm: str):
    """Check identity, text, order, unique paths and the bytes scored by each judge."""
    if name not in (*SETS, "scenes"):
        raise ValueError(f"Unknown corpus {name}")
    if arm == NEURAL or (name != FRESH and arm in BASE):
        folder, group, rows = older_grid(previous, prior, name, arm)
        _check_audio(folder, rows)
        return folder, group, rows
    if arm not in VARIANTS:
        raise ValueError(f"Unexpected voice configuration {arm}")
    group = f"{name}_{arm}"
    rows = read(out / "mf" / f"{group}.json")
    prompts = lines(name, prior)
    speakers = ("studio",) if arm in READERS else SPEAKERS
    expected = [(sp, r) for sp in speakers for r in prompts]
    if len(rows) != len(expected):
        raise ValueError(f"Incomplete grid {group}")
    for row, (sp, r) in zip(rows, expected, strict=True):
        uid = r["uid"]
        if row["sp"] != sp or any(row[k] != r[k] for k in ("uid", "text", "seed")):
            raise ValueError(f"Wrong voice, order, text or seed at {group}/{sp}/{uid}")
        if row.get("corpus", name) != name:
            raise ValueError(f"Unexpected corpus in {group}")
        rel = Path("wavs") / group / f"{sp}_{uid}.wav"
        if row["wav"] != rel.as_posix() or sha(out / rel) != row["sha256"]:
            raise ValueError(f"Wrong path or hash for {rel}")
    _check_audio(out, rows)
    return out, group, rows
