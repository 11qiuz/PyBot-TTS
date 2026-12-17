"""Build the native audio for the first R5 development listening session."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from pybot_cyber_larynx import SpokenVoice
from pybot_cyber_larynx.scene import read_scene
from tools.naturalness.cyber_r3.anchors import FORBIDDEN
from tools.naturalness.cyber_r3.common import WORKSPACE, save, sha
from tools.naturalness.cyber_r4.say import write_wave
from .examples import EXAMPLES, SCENES

DELIVERY = WORKSPACE / "Downloads" / "PyBotTTS-R5-20261214"


def make(dest: Path = DELIVERY):
    voice = SpokenVoice()
    clips = []

    def add(number, title, text, mode, seed):
        r = (
            read_scene(voice, text, seed=seed)
            if mode == "exchange"
            else voice.speak(text, style=mode, seed=seed)
        )
        path = dest / "audio" / (number + ".wav")
        write_wave(path, r.wav, r.sr)
        clips.append(
            dict(
                title=title,
                text=text,
                mode=mode,
                seed=seed,
                file=path.name,
                meta=r.meta,
                frames=len(r.wav),
                sha256=sha(path),
            )
        )
        print(path.name, f"{len(r.wav) / r.sr:.2f}s", flush=True)

    for i, ((title, script), name) in enumerate(
        zip(SCENES, ["01-Light", "02-Phone", "03-Spring", "04-Dinner"], strict=True)
    ):
        add(name, title, script, "exchange", 6200 + 10 * i)
    for i, (name, title, j, style) in enumerate(
        [
            ("05-Voice", "先别挂", 0, "soft"),
            ("06-The-Road", "小时候的路", 1, "soft"),
            ("07-Petal", "花瓣", 2, "soft"),
            ("08-Window", "窗户", 5, "clear"),
            ("09-Listen", "听得见吗", 3, "lively"),
            ("10-Night", "这么晚了", 4, "low"),
        ]
    ):
        add(name, title, EXAMPLES[j], style, 2026 + j)
    for i, style in enumerate(("soft", "clear", "lively", "low")):
        add(f"{11 + i}-{style}", "围巾", "等会儿，你的围巾还在我这儿呢。", style, 2026)
    hidden = FORBIDDEN.intersection(sys.modules)
    if hidden:
        raise RuntimeError(f"Unexpected evaluator dependencies {hidden}")
    save(dest / "native.json", clips)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DELIVERY)
    make(parser.parse_args().dest)
