"""Copy verified PCM24 takes into short, labelled comparison tracks."""

import argparse
from pathlib import Path
import wave

from tools.naturalness.cyber_r3.common import read, save, sha
from tools.naturalness.cyber_r5.listening import payload
from .corpus import NEURAL, OUT
from .freeze import verify
from .report import load_grid
from .stories import DELIVERY, SCRIPTS, check_story

NAMES = {
    "Casual": "R5.1 日常口语",
    "Narration": "R5.2 朗读",
    "Converse": "R5.2 对话",
    "Expressive": "R5.2 强调",
    "Hushed": "R5.2 轻声",
    "Connected": "R5.1 连贯语气",
    "Calibrated": "R5.2 音色校准",
    "QuietClone": "R5.2 轻声克隆",
    NEURAL: "F5-TTS 参考",
}
EDITION = ("Connected", "Calibrated", NEURAL)
PROBES = (
    ("01-Question", "SSB02730124", "welt"),
    ("02-Try", "SSB03940005", "sparkle"),
    ("03-Numbers", "SSB02730128", "ssb0073"),
    ("04-Question", "SSB02730124", "ssb0005"),
)
PAUSE = 14400


def join(dest, code, text, sources, *, check):
    folder = dest / "compare"
    path = folder / f"{code}.wav"
    pcm = bytearray()
    takes = []
    for label, file, item in sources:
        data = payload(file)
        if len(data) != 3 * item["frames"] or sha(file) != item["sha256"]:
            raise ValueError(f"Unexpected source bytes at {file}")
        if pcm:
            pcm.extend(bytes(3 * PAUSE))
        takes.append(
            dict(
                version=label,
                offset=len(pcm) // 3,
                frames=item["frames"],
                sha256=item["sha256"],
            )
        )
        pcm.extend(data)
    target = path if check else path.with_suffix(".tmp.wav")
    if not check:
        folder.mkdir(parents=True, exist_ok=True)
        with wave.open(str(target), "wb") as stream:
            stream.setparams((1, 3, 24000, 0, "NONE", "not compressed"))
            stream.writeframes(pcm)
    if payload(target) != pcm:
        raise ValueError(f"Comparison PCM differs from originals in {code}")
    record = dict(file=path.name, text=text, sample_rate=24000, sha256=sha(target), takes=takes)
    meta = path.with_suffix(".json")
    if check:
        if read(meta) != record:
            raise ValueError(f"Invalid comparison metadata for {code}")
    else:
        target.replace(path)
        save(meta, record)
    print(code, round(len(pcm) / 72000, 2), flush=True)
    return record


def make(dest=DELIVERY, out=OUT, *, check=False):
    version = verify()
    sources = {}
    for arm in EDITION:
        folder, _, rows = load_grid(out, "dev10", arm, version)
        for row in rows:
            sources[row["sp"], row["uid"], arm] = (NAMES[arm], folder / row["wav"], row)
    records = []
    for code, uid, sp in PROBES:
        takes = [sources[sp, uid, a] for a in EDITION]
        texts = {row["text"] for _, _, row in takes}
        if len(texts) != 1:
            raise ValueError(f"Different prompts for {code}")
        records.append(join(dest, code, texts.pop(), takes, check=check))
    scenes = [r for r in SCRIPTS if r.code in ("03-Goodnight", "05-Hushed")]
    if len(scenes) != 2 or scenes[0].script != scenes[1].script or scenes[0].seed != scenes[1].seed:
        raise ValueError("Expected two performances of the same script")
    parts = []
    for story in scenes:
        data = check_story(dest, story, version)
        parts.append((data["kind"], dest / data["file"], data))
    records.append(join(dest, "05-Goodnight", scenes[0].script, parts, check=check))
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=DELIVERY)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--check", action="store_true")
    make(**vars(p.parse_args()))
