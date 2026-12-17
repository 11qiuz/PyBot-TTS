"""Small, original performances for the R5.1 audition. No effects or reference playback."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

from pybot_cyber_larynx import CyberLarynxStudio, SpokenVoice
from tools.naturalness.cyber_r3.anchors import FORBIDDEN
from tools.naturalness.cyber_r3.common import WORKSPACE, save, sha
from tools.naturalness.cyber_r4.say import write_wave
from . import readings

DELIVERY = WORKSPACE / "Downloads" / "PyBotTTS-R5.1-20261215"


@dataclass(frozen=True)
class Line:
    text: str
    gap_ms: int = 0
    speaker: str = "studio"
    rate: float = 1.0


# Gaps are before the line. No stretching or pitch change of finished audio.
SCRIPTS = (
    (
        "01-Umbrella",
        "那把伞",
        "语音留言",
        (
            Line("喂？是我。", rate=1.04),
            Line("你落[la4]在我这儿的那把伞，我找到了。", 200, rate=1.06),
            Line("嗯……也没什么事。", 440, rate=0.96),
            Line("就是，今天又下雨了。", 360, rate=0.94),
        ),
    ),
    (
        "02-Ticket",
        "车票背面",
        "日常口语",
        (
            Line("你猜，我刚才翻到了什么？", rate=1.08),
            Line("一张旧车票。背面还有你写的字呢。", 175),
            Line("别坐过站。", 290, rate=0.94),
            Line("旁边，还画了一只特别丑的猫。", 180, rate=1.04),
        ),
    ),
    (
        "03-Summer",
        "整个夏天",
        "短篇独白",
        (
            Line("小时候，家里只有一台电扇。"),
            Line("它转到我这边，我就赶紧说话。", 100, rate=1.05),
            Line("因为那样，声音就会一抖一抖的。", 90, rate=1.08),
            Line("就这么玩了整整一个夏天。", 210, rate=0.97),
        ),
    ),
    (
        "04-Moon",
        "对面那盏灯",
        "双人对话",
        (
            Line("快看，月亮出来了！", rate=1.08),
            Line("哪儿呢？", 90, "welt"),
            Line("就在对面楼顶上。", 50, rate=1.04),
            Line("我还以为，是谁忘了关灯呢。", 240, "welt"),
        ),
    ),
    (
        "05-Photo",
        "再拍一张",
        "双人对话",
        (
            Line("等一下，先别动。", speaker="ssb0073"),
            Line("怎么了？", 70, rate=1.08),
            Line("你头发上，落了一片花瓣。", 125, "ssb0073"),
            Line("那你倒是帮我拿下来呀。", 75, rate=1.06),
            Line("等我再拍一张。", 140, "ssb0073"),
        ),
    ),
    (
        "06-Call",
        "留着呢",
        "双人克隆",
        (
            Line("喂，爸爸？", speaker="ssb0005"),
            Line("哎，怎么啦？", 115, "welt"),
            Line("我房间里那架小飞机，还在吗？", 165, "ssb0005"),
            Line("在啊，上个星期刚换了电池。", 110, "welt"),
            Line("你怎么知道我要回来？", 220, "ssb0005"),
            Line("我哪知道啊。", 155, "welt"),
            Line("我每年都换。", 415, "welt"),
        ),
    ),
    (
        "07-Window",
        "第一场雪",
        "双人克隆",
        (
            Line("你快到窗边来。", speaker="sparkle"),
            Line("怎么了？", 80, "ssb0073"),
            Line("下雪啦！", 70, "sparkle"),
            Line("真的？", 110, "ssb0073"),
            Line("嗯。你那边呢？", 95, "sparkle"),
            Line("我这边啊，太阳刚出来。", 230, "ssb0073"),
        ),
    ),
)


def make(dest=DELIVERY, selected=()):
    speaker = SpokenVoice()
    studio = None
    voices = {}
    for number, (code, title, kind, script) in enumerate(SCRIPTS):
        if selected and code not in selected:
            continue
        parts, cues = [], []
        cursor = 0
        for j, line in enumerate(script):
            seed = 8120 + 20 * number + j
            if line.speaker == "studio":
                take = readings.read(speaker, line.text, rate=line.rate, seed=seed, style="casual")
                version, mode = "spoken_r5_1", "casual"
            else:
                if line.rate != 1.0:
                    raise ValueError("Cloned speech follows the enrollment pace")
                if studio is None:
                    studio = CyberLarynxStudio()
                if line.speaker not in voices:
                    voices[line.speaker] = studio.enroll_dev(line.speaker)
                version, mode = "cyber_larynx_r5_1", "connected_speech"
                take = studio.speak(
                    line.text, voice=voices[line.speaker], preset=mode, seed_idx=seed - 2026
                )
            if (
                take.meta.get("engine") != version
                or take.meta.get("fallback")
                or take.engine_mode != "cycles"
                or take.sr != 24000
            ):
                raise ValueError(f"Unexpected voice for {code}/{j}")
            gap = line.gap_ms * 24
            if gap:
                parts.append(np.zeros(gap, dtype=take.wav.dtype))
                cursor += gap
            parts.append(take.wav)
            cues.append(
                dict(
                    text=readings.parse(line.text)[0],
                    script=line.text,
                    gap_ms=line.gap_ms,
                    speaker=line.speaker,
                    rate=line.rate,
                    seed=seed,
                    mode=mode,
                    engine=version,
                    offset=cursor,
                    frames=len(take.wav),
                )
            )
            cursor += len(take.wav)
        if FORBIDDEN.intersection(sys.modules):
            raise RuntimeError("Unexpected runtime dependencies")
        audio = dest / "stories" / f"{code}.wav"
        write_wave(audio, np.concatenate(parts), 24000)
        save(
            audio.with_suffix(".json"),
            dict(
                title=title,
                kind=kind,
                file=audio.relative_to(dest).as_posix(),
                frames=cursor,
                sample_rate=24000,
                sha256=sha(audio),
                cues=cues,
            ),
        )
        print(f"{code}  {cursor/24000:.2f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DELIVERY)
    parser.add_argument("--only", nargs="+", choices=[s[0] for s in SCRIPTS])
    args = parser.parse_args()
    make(args.dest, args.only)
