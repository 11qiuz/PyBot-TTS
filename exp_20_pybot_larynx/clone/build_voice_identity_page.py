"""Compare voice identity against the actual speaker reading the same sentence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from exp_20_pybot_larynx.clone.build_c0_listening_page import Trial, render_page, trial_markup, wav_uri

LABELS = {
    "v8": "V8 的文字合成",
    "vowel_anchor": "保持 V8 的音高、时长和声门，用 BDL 原建档录音的同类元音谱形校准",
    "coverage": "保持 V8 的音高、时长和声门，用元音覆盖更好的三条 BDL 录音校准元音谱形",
    "three_refs": "用另外三条 BDL 录音重新建档并校准元音谱形的文字合成",
    "measured": "用同一句 BDL 真人的实测包络和相对能量做的重合成对照",
}


def build(folder: Path, dest: Path, *, candidate: str):
    report = json.loads((folder / "voice_identity.json").read_text("utf-8"))
    rows = {row["id"]: row for row in report["rows"]}
    do_you = rows["bdl_a0230"]
    accept = rows["bdl_a0140"]

    def card(row, title, pair, index):
        uid = row["id"]
        return trial_markup(
            Trial(title, uid, *pair),
            row,
            folder,
            wav_uri(folder, uid, "real"),
            index,
            labels=LABELS,
            identity_only=True,
        )

    main = [card(do_you, "BDL · Do you…", ("v8", "measured"), 1)]
    more = [
        card(do_you, "BDL · Do you… 的两段文字合成", (candidate, "v8"), 2),
        card(accept, "BDL · Accept… 的两段文字合成", ("v8", candidate), 3),
    ]
    dest.write_text(
        render_page(
            main,
            more,
            title="BDL 音色盲听",
            intro="先听同一句的真人 BDL。再听 A、B，选哪段更像同一个人。",
            core_label="同一句的音色对照",
            more_label="展开两句文字合成对照",
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--candidate", choices=("vowel_anchor", "coverage", "three_refs"), default="coverage")
    build(**vars(parser.parse_args()))
