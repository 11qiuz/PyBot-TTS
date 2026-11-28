"""Listen to a single pitch intervention and two matched envelope comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from exp_20_pybot_larynx.clone.build_c0_listening_page import Trial, render_page, trial_markup, wav_uri
from exp_20_pybot_larynx.clone.probe_english_resynthesis_gap import ANCHOR

LABELS = {
    "v8": "当前 V8 文字合成",
    "pitch": "只用同句真人录音修正句尾最后约 300 毫秒的音高走向",
    "three64": "三个时点，每个时点用 64 项倒谱",
    "three_full": "三个时点，每个时点保留完整谱形",
    "frame64": "逐帧表示，每帧用 64 项倒谱",
}


def card(folder, row, title, pair, index, *, reading=False):
    uid = row["id"]
    return trial_markup(
        Trial(title, uid, *pair),
        row,
        folder,
        wav_uri(folder, uid, "voice"),
        index,
        acceptance=True,
        labels=LABELS,
        reading=reading,
    )


def build(detail_dir: Path, pitch_dir: Path, dest: Path):
    pitch = json.loads((pitch_dir / "ending_pitch.json").read_text("utf-8"))["rows"]
    bdl, aew = (next(row for row in pitch if row["speaker"] == name) for name in ("bdl", "aew"))
    records = json.loads((detail_dir / "phone_detail.json").read_text("utf-8"))["rows"]
    original = next(row for row in records if row["id"] == ANCHOR)
    core = [card(pitch_dir, bdl, "BDL · 新句的句尾音高", ("v8", "pitch"), 1, reading=True)]
    extra = [
        card(pitch_dir, aew, "AEW · 同一句的句尾音高", ("pitch", "v8"), 2, reading=True),
        card(detail_dir, original, "BDL · 只比较包络的时间细节", ("frame64", "three64"), 3),
        card(detail_dir, original, "BDL · 只比较包络的频谱精度", ("three64", "three_full"), 4),
    ]
    dest.write_text(
        render_page(
            core,
            extra,
            title="英语句尾与包络细节盲听",
            intro="先听 BDL 这一组。两段只改变句尾音高走向，留意最后几个词听起来是否更像自然说话。",
            core_label="句尾音高对照",
            more_label="展开另一位说话人与包络对照",
            acceptance=True,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detail_dir", type=Path)
    parser.add_argument("pitch_dir", type=Path)
    parser.add_argument("dest", type=Path)
    build(**vars(parser.parse_args()))
