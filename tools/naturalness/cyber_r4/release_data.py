"""Validated locations and texts shared by the listening set and paired comparisons."""

from __future__ import annotations

from pathlib import Path

from tools.naturalness.cyber_r3.common import SPEAKERS, read, sha

from .corpus import SETS, lines

REBUILT = {
    "dev10": "followup_dev10",
    "fresh12": "stages_fresh12",
    "conversation16": "stages_conversation16",
    "new24": "new24",
}
NATIVE = ("Dialogue", "Neutral", "LowRegister")
VARIANTS = (*NATIVE, "Rebuilt", "Clear")
NAMES = {
    "Dialogue": "对话女声",
    "Neutral": "平读女声",
    "LowRegister": "低声区",
    "Rebuilt": "原版 v4",
    "Clear": "新版 R4",
    "F5_Direct": "F5-TTS 参考",
}
TITLES = {
    "scenes": "生活片段",
    "room24": "新句复测",
    "dev10": "同句对照",
    "fresh12": "日常交流",
    "conversation16": "短对话",
    "new24": "播报与叙述",
}


def grid(out: Path, prior: Path, name: str, variant: str):
    """Return the source root, experiment ID and verified speaker-major grid."""
    if name not in (*SETS, "scenes"):
        raise ValueError(f"Unknown set {name}")
    if variant == "F5_Direct":
        if name != "dev10":
            raise ValueError("The F5 comparison is limited to DEV10")
        folder, group = prior, variant
        rows = read(prior / "anchors_manifest.json")[group]
    elif variant in VARIANTS:
        group = f"{name}_{variant}"
        if variant == "Rebuilt" and name in REBUILT:
            folder = prior
            rows = read(folder / (REBUILT[name] + ".json"))[group]
        else:
            folder = out
            rows = read(folder / "mf" / (group + ".json"))
    else:
        raise ValueError(f"Unknown voice configuration {variant}")
    voices = ("studio",) if variant in NATIVE else SPEAKERS
    prompts = lines(name, prior)
    expected = [(sp, r) for sp in voices for r in prompts]
    for (sp, r), item in zip(expected, rows, strict=True):
        uid = r["uid"]
        if any(item[k] != r[k] for k in ("uid", "text")) or item["sp"] != sp:
            raise ValueError(f"Unexpected speaker, text or order in {group}")
        if variant != "F5_Direct" and item.get("seed") != r["seed"]:
            raise ValueError(f"Mismatched seed for {uid}")
        rel = Path("wavs") / group / f"{sp}_{uid}.wav"
        if item["wav"] != rel.as_posix() or sha(folder / rel) != item["sha256"]:
            raise ValueError(f"Wrong source or hash for {group}/{sp}/{uid}")
    return folder, group, rows
