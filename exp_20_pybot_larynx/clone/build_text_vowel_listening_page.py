"""Listen to one new text-only candidate and its aligned real-envelope comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from exp_20_pybot_larynx.clone.build_c0_listening_page import Trial, render_page, trial_markup, wav_uri


def build(folder, c0_dir, dest):
    rows = json.loads((folder / "text_vowel_controls.json").read_text("utf-8"))["rows"]
    bdl = next(row for row in rows if row["speaker"] == "bdl" and "focus" in row)
    voice = wav_uri(c0_dir, "bdl_0007", "voice")
    primary = Trial("BDL · 两段都从文字合成", bdl["id"], "half", "v8")
    diagnostic = Trial("BDL · 同句包络对照", bdl["id"], "half", "oracle")
    core = [trial_markup(primary, bdl, folder, voice, 1, acceptance=True)]
    more = [trial_markup(diagnostic, bdl, folder, voice, 2, acceptance=True)]
    dest.write_text(
        render_page(
            core,
            more,
            title="英语文字生成盲听",
            intro="先听 BDL 的新句。A、B 的文字和整句电平一致。「差不多」记录相对听感，也可以选两段都能接受或两段都有问题。",
            core_label="文字生成 A/B",
            more_label="展开同句真人包络对照",
            acceptance=True,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("c0_dir", type=Path)
    parser.add_argument("dest", type=Path)
    build(**vars(parser.parse_args()))
