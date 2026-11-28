"""Compare a text-only phoneme candidate and the reference-envelope controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from exp_20_pybot_larynx.clone.build_c0_listening_page import Trial, render_page, trial_markup, wav_uri
from exp_20_pybot_larynx.clone.probe_english_resynthesis_gap import ANCHOR

LABELS = {
    "v8": "当前 V8 文字合成",
    "shape": "同时为元音和辅音预测包络修正，保留 V8 的能量",
    "joint": "同时为元音和辅音预测包络与相对能量修正",
    "all_vowels": "只换入可对齐的真人元音包络",
    "all_shape": "换入可对齐的逐帧真人包络",
    "phone_three": "按音素用至多三点表示真人谱形",
    "phone_frames": "在同一批音素帧上使用真人逐帧谱形",
}


def card(title, row, pair, folder, index):
    uid = row["id"]
    whole = {"text": row["text"]}
    return trial_markup(
        Trial(title, uid, *pair),
        whole,
        folder,
        wav_uri(folder, uid, "voice"),
        index,
        acceptance=True,
        labels=LABELS,
    )


def build(generation_dir: Path, coverage_dir: Path, dest: Path, candidate: str):
    generated = json.loads((generation_dir / "phone_generation.json").read_text("utf-8"))["rows"]
    by_coverage = json.loads((coverage_dir / "phone_coverage.json").read_text("utf-8"))["rows"]
    bdl = next(row for row in generated if row["speaker"] == "bdl")
    aew = next(row for row in generated if row["speaker"] == "aew")
    anchor = next(row for row in by_coverage if row["id"] == ANCHOR)
    core = [card("BDL · 新句文字合成", bdl, ("v8", candidate), generation_dir, 1)]
    other = [
        card("AEW · 同一句文字合成", aew, (candidate, "v8"), generation_dir, 2),
        card("BDL · 旧句包络覆盖", anchor, ("all_shape", "all_vowels"), coverage_dir, 3),
        card("BDL · 全音素的三点包络", anchor, ("phone_three", "phone_frames"), coverage_dir, 4),
    ]
    dest.write_text(
        render_page(
            core,
            other,
            title="英语全音素包络盲听",
            intro="第一组是 BDL 的一句新文本。两段都由文字生成，请分别比较音色、电流感和能否接受。",
            core_label="文字合成",
            more_label="展开另一位说话人和真人包络对照",
            acceptance=True,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generation_dir", type=Path)
    parser.add_argument("coverage_dir", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--candidate", choices=("shape", "joint"), default="joint")
    build(**vars(parser.parse_args()))
