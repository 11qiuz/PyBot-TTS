"""Create a short blind listening page with the BDL resynthesis controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from exp_20_pybot_larynx.clone.build_c0_listening_page import Trial, render_page, trial_markup, wav_uri

LABELS = {
    "real": "同句原声",
    "c0": "原声分析后完整重合成的 C0",
    "vowel_three": "上一轮只换入部分元音的三点包络版",
    "shape": "用 V8 的音高、时序和激励，换入可对齐的逐帧真人包络",
    "shape_source": "同样换入真人包络，再换用 C0 的激励设置和实测非周期性",
    "shape_level": "换入逐帧真人包络，并沿用其相对音量变化",
    "shape_pitch": "恢复逐帧真人包络和 C0 激励设置后，再换入真人音高",
    "c0_on_v8": "将完整的 C0 参数按时间对齐拉伸到 V8 后再合成",
    "roundtrip": "完整的 C0 参数在两条时间轴间往返插值后重合成",
}


def build(folder: Path, dest: Path):
    report = json.loads((folder / "resynthesis_gap.json").read_text("utf-8"))
    uid = report["anchor"]
    row = next(row for row in report["rows"] if row["id"] == uid)
    whole = {key: value for key, value in row.items() if key != "focus"}
    voice = wav_uri(folder, uid, "voice")
    pairs = (
        ("BDL · 完整重合成", "c0", "real", whole),
        ("BDL · 包络覆盖", "vowel_three", "shape", row),
        ("BDL · 逐帧音量对照", "shape", "shape_level", row),
        ("BDL · 激励对照", "shape_source", "shape", row),
        ("BDL · 音高对照", "shape_pitch", "shape_source", row),
        ("BDL · 完整重合成与逐帧包络", "shape_level", "c0", whole),
        ("BDL · 时间轴对照", "c0_on_v8", "c0", whole),
        ("BDL · 往返插值对照", "c0", "roundtrip", whole),
    )
    cards = [
        trial_markup(Trial(title, uid, a, b), sample, folder, voice, index, acceptance=True, labels=LABELS)
        for index, (title, a, b, sample) in enumerate(pairs, 1)
    ]
    page = render_page(
        cards[:3],
        cards[3:],
        title="BDL 同句重合成盲听",
        intro="先听第一组，确认这句的完整重合成听起来如何。第二组比较包络覆盖，第三组比较音量起伏。各组都按同一整句电平回放。",
        core_label="BDL 主要对照",
        more_label="展开激励、音高与时间轴对照",
        acceptance=True,
    )
    dest.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    build(**vars(parser.parse_args()))
