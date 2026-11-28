"""Render BDL's text and measured-envelope comparisons with same-sentence references."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from exp_20_pybot_larynx.clone.build_c0_listening_page import (
    Trial,
    render_page,
    trial_markup,
    wav_uri,
)

LABELS = {
    "v8": "原来的 V8 文字合成",
    "mean12": "从文字合成，用 BDL 其他 12 条录音的同类音素平均谱形",
    "shape": "只换入同一句真人的谱形，沿用 V8 逐帧包络能量",
    "level": "只换入同一句真人的相对包络能量，沿用 V8 谱形",
}


def build(folder: Path, dest: Path):
    data = json.loads((folder / "speaker_trajectories.json").read_text("utf-8"))
    rows = {row["id"]: row for row in data["rows"]}
    trials = (
        Trial("BDL · Do you… 的两段文字合成", "bdl_a0230", "mean12", "v8"),
        Trial("BDL · Do you… 的两种实测替换", "bdl_a0230", "level", "shape"),
        Trial("BDL · Accept… 的两段文字合成", "bdl_a0140", "v8", "mean12"),
    )
    cards = [
        trial_markup(
            trial,
            rows[trial.uid],
            folder,
            wav_uri(folder, trial.uid, "real"),
            index,
            labels=LABELS,
            identity_only=True,
        )
        for index, trial in enumerate(trials, 1)
    ]
    dest.write_text(
        render_page(
            cards[:2],
            cards[2:],
            title="BDL 音色对照",
            intro="先听同一句真人参考。再听 A、B，凭音色选哪段更像同一个人。",
            core_label="Do you… 的两组对照",
            more_label="展开 Accept… 的文字合成对照",
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    build(**vars(parser.parse_args()))
