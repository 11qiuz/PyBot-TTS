"""Rebuild every R5.2 comparison via its public API with per-recording recovery."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from pybot_cyber_larynx import SpokenVoice, CyberLarynxStudio
from pybot_cyber_larynx.mandarin import MandarinReader, MandarinCloner
from tools.naturalness.cyber_r3.common import read, save, sha
from tools.naturalness.cyber_r4.say import write_wave
from tools.naturalness.cyber_r5.render import _check_deps

from .corpus import ARMS, CLONE, NATIVE, OUT, SETS, check_item, grid, schedule
from .freeze import verify


class Voices:
    """Run the original speaker and the new one independently."""

    def __init__(self):
        self.readers = {}
        self.engines = {}
        self.voices = {}

    def speak(self, arm, row):
        key = row["sp"]
        text, seed = row["text"], row["seed"]
        if arm in NATIVE:
            factory = SpokenVoice if arm == "Casual" else MandarinReader
            if factory not in self.readers:
                self.readers[factory] = factory()
            result = self.readers[factory].speak(text, style=NATIVE[arm], seed=seed)
            engine = "spoken_r5_1" if arm == "Casual" else "spoken_r5_2"
            setting = result.meta.get("style") == NATIVE[arm]
        else:
            factory = CyberLarynxStudio if arm == "Connected" else MandarinCloner
            if factory not in self.engines:
                self.engines[factory] = factory()
            speaker = self.engines[factory]
            if (factory, key) not in self.voices:
                self.voices[factory, key] = speaker.enroll_dev(key)
            result = speaker.speak(
                text, voice=self.voices[factory, key], preset=CLONE[arm], seed_idx=seed - 2026
            )
            engine = "cyber_larynx_r5_1" if arm == "Connected" else "cyber_larynx_r5_2"
            setting = result.meta.get("preset") == CLONE[arm]
        _check_deps(native=arm in NATIVE)
        if (
            result.engine_mode != "cycles"
            or result.meta.get("engine") != engine
            or result.meta.get("speaker") != key
            or result.meta.get("seed") != seed
            or result.meta.get("fallback")
            or not setting
        ):
            raise RuntimeError(f"Unexpected result at {arm}/{key}/{row['uid']} {result.meta}")
        return result


def render_item(voices, out, name, arm, row, version):
    group = f"{name}_{arm}"
    slug = f"{row['sp']}_{row['uid']}"
    checkpoint = out / "partial" / group / (slug + ".json")
    if checkpoint.is_file():
        item = read(checkpoint)
        check_item(out, group, item, row, version)
        return item
    result = voices.speak(arm, row)
    rel = Path("wavs") / group / (slug + ".wav")
    # Use the desktop PCM24 writer for both editions, without resampling
    # or normalizing the wave a second time.
    write_wave(out / rel, result.wav, result.sr)
    item = dict(
        **row, version=version, wav=rel.as_posix(), frames=len(result.wav), sha256=sha(out / rel)
    )
    check_item(out, group, item, row, version)
    save(checkpoint, item)
    return item


def render(out, names, arms):
    if not arms or len({a in NATIVE for a in arms}) != 1:
        raise ValueError("Run native readings and enrolled voices in separate processes")
    version = verify()
    started = time.perf_counter()
    voices = Voices()
    for arm in arms:
        for name in names:
            group = f"{name}_{arm}"
            manifest = out / "mf" / (group + ".json")
            if manifest.exists():
                grid(out, name, arm, version)
                print(group, "verified", flush=True)
                continue
            rows = []
            expected = schedule(name, arm)
            for row in expected:
                rows.append(render_item(voices, out, name, arm, row, version))
                if len(rows) % 5 == 0 or len(rows) == len(expected):
                    print(
                        group,
                        len(rows),
                        len(expected),
                        round(time.perf_counter() - started, 1),
                        flush=True,
                    )
            if verify() != version:
                raise RuntimeError("Speech version changed during rendering")
            save(manifest, rows)
            grid(out, name, arm, version)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--names", nargs="+", choices=SETS, default=SETS)
    p.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    a = p.parse_args()
    render(a.out, a.names, a.arms)


if __name__ == "__main__":
    main()
