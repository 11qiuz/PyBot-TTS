"""Build two identity comparisons on held-out text using the same playback controls."""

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
    "v8": "V8 原音色克隆",
    "target": "保留同样的合成计划，直接用 BDL 的目标声道谱形",
    "swap": "保留同样的合成计划，直接用 RMS 的目标声道谱形",
}


def build(folder: Path, dest: Path):
    rows = {
        item["id"]: item
        for item in json.loads((folder / "target_voice.json").read_text("utf-8"))[
            "rows"
        ]
    }
    trials = (
        Trial("BDL · 同一句换声道", "bdl_a0240", "swap", "target"),
        Trial("BDL · 新方案与 V8", "bdl_a0290", "target", "v8"),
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
            cards[:1],
            cards[1:],
            title="BDL 音色盲听",
            intro="先听同一句真人参考，再在 A、B 里选音色更像的一段。差不多也可以选。",
            core_label="同一句换声道",
            more_label="展开新方案与 V8 的对照",
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    build(**vars(parser.parse_args()))
