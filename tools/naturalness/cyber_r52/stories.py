"""Render the listening edition with the normal reader and the public two-speaker interface."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from pybot_cyber_larynx.mandarin import MandarinReader
from tools.naturalness.cyber_r3.common import WORKSPACE, read, save, sha
from tools.naturalness.cyber_r4.say import write_wave
from tools.naturalness.cyber_r5.listening import payload, envelope
from tools.naturalness.cyber_r5.render import _check_deps
from .duet import Duet, _performance
from .examples import SCENES
from .freeze import verify

DELIVERY = WORKSPACE / "Downloads" / "PyBotTTS-R5.2-20261215"


@dataclass(frozen=True)
class Story:
    code: str
    title: str
    partner: str
    script: str
    seed: int
    kind: str = "双人对话"
    hushed: bool = False
    partner_first: bool = False
    style: str = "narration"


SCRIPTS = (
    Story(*SCENES[0], 2951),
    Story(*SCENES[1], 2961),
    Story(*SCENES[2], 2971, kind="普通对话"),
    Story("05-Hushed", "晚安 · 轻声", *SCENES[2][2:], 2971, kind="轻声对话", hushed=True),
    Story(*SCENES[3], 2981),
    Story(
        "06-Letter",
        "写给明天",
        "sparkle",
        "你在给谁写信啊？\n给明天的我。\n那你写了什么？\n明天再告诉你。",
        2991,
        partner_first=True,
    ),
    Story(
        "07-Echo",
        "回声",
        "",
        "小时候，我总觉得山的那边也住着一个小孩。我喊一声，他就答一声。我不说话，他也不说话。",
        3001,
        kind="短篇独白",
    ),
    Story(
        "08-Key",
        "钥匙",
        "",
        "喂，是我。钥匙找到了。你猜在哪儿？就在我手里。我还拿着它找了半天呢。",
        3011,
        kind="语音留言",
        style="converse",
    ),
)


def check_story(dest: Path, story: Story, version: str):
    path = dest / "stories" / (story.code + ".wav")
    data = read(path.with_suffix(".json"))
    raw = payload(path)
    if (
        data["title"],
        data["kind"],
        data["file"],
        data["version"],
        data["sha256"],
        data["sample_rate"],
        3 * data["frames"],
    ) != (
        story.title,
        story.kind,
        path.relative_to(dest).as_posix(),
        version,
        sha(path),
        24000,
        len(raw),
    ):
        raise ValueError(f"Wrong performance for {story.code}")
    lines = story.script.splitlines()
    cursor = 0
    for i, (text, cue) in enumerate(zip(lines, data["cues"], strict=True)):
        cloned = bool(story.partner) and bool(i % 2) != story.partner_first
        if cloned:
            speaker = story.partner
            engine = "cyber_larynx_r5_2"
            mode = "hushed_speech" if story.hushed else "calibrated_speech"
        else:
            speaker, engine = "studio", "spoken_r5_2"
            if story.partner:
                _, rate, mode = _performance(text, lines[i - 1] if i else "", i + 1 == len(lines))
                if story.hushed:
                    mode = "hushed"
            else:
                rate, mode = 1.0, story.style
            if cue["rate"] != rate:
                raise ValueError(f"Unexpected playback speed for {story.code}")
        if (
            cue["text"],
            cue["speaker"],
            cue["seed"],
            cue["engine"],
            cue["preset" if cloned else "style"],
        ) != (text, speaker, story.seed + i, engine, mode):
            raise ValueError(f"Wrong cue in {story.code}")
        gap = cue["gap_frames"]
        if (
            gap < 0
            or (i == 0 and gap != 0)
            or cue["frames"] <= 0
            or cue["offset"] != cursor + gap
            or any(raw[cursor * 3 : cue["offset"] * 3])
        ):
            raise ValueError(f"Invalid break in {story.code}")
        cursor += gap + cue["frames"]
    if data["frames"] != cursor:
        raise ValueError(f"Unexpected duration for {story.code}")
    return dict(data, wave=envelope(raw))


def record(story, cast):
    if story.partner:
        clip = cast.perform(
            story.script,
            partner=story.partner,
            seed=story.seed,
            hushed=story.hushed,
            partner_first=story.partner_first,
        )
        return clip, clip.meta["turns"]
    clip = cast.reader.speak(story.script, style=story.style, seed=story.seed)
    if clip.sr != 24000 or clip.engine_mode != "cycles" or clip.meta.get("fallback"):
        raise ValueError("Unexpected reader")
    cue = dict(
        text=story.script,
        frames=len(clip.wav),
        offset=0,
        gap_frames=0,
        **{k: clip.meta[k] for k in ("engine", "style", "seed", "rate", "speaker")},
    )
    return clip, [cue]


def make(dest=DELIVERY, selected=()):
    version = verify()
    cast = Duet(reader=MandarinReader())
    for story in SCRIPTS:
        if selected and story.code not in selected:
            continue
        path = dest / "stories" / (story.code + ".wav")
        if not path.with_suffix(".json").exists():
            clip, cues = record(story, cast)
            _check_deps(native=cast.cloner is None)
            write_wave(path, clip.wav, 24000)
            save(
                path.with_suffix(".json"),
                dict(
                    file=path.relative_to(dest).as_posix(),
                    title=story.title,
                    kind=story.kind,
                    sha256=sha(path),
                    sample_rate=24000,
                    frames=len(clip.wav),
                    version=version,
                    cues=cues,
                ),
            )
        item = check_story(dest, story, version)
        print(story.code, f"{item['frames']/24000:.2f}s", flush=True)
    if verify() != version:
        raise ValueError("Source changed during performance")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=DELIVERY)
    p.add_argument("--only", nargs="+", choices=[s.code for s in SCRIPTS])
    args = p.parse_args()
    make(args.dest, args.only)
