"""Publish the four fixed W85b comparisons without identifying the conditions."""

from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import numpy as np
import soundfile as sf
from ..c0_dynamics.corpus import read, fingerprint
from ..c0_dynamics.public import pcm_hash
from ..cyber_r4.say import write_wave
from . import study as st, factor

KEY = st.DOCS / "factor-key.json"
OUT = st.DEST / "Blind"
SR = 24000
GROUPS = (("huo", "original"), ("huo", "short"), ("welt", "original"), ("zhuang", "original"))


def key(n, k):
    return hashlib.sha256(f"85003|{n}|{k}".encode("ascii")).hexdigest()


def make(n, sp, name, observed):
    arms = sorted(("base", "shape", "both", "level"), key=lambda v: key(n, v))
    clips = []
    for v in arms:
        file = factor.path(sp, name, v)
        x, sr = sf.read(file)
        if sr != SR or x.ndim != 1 or pcm_hash(x) != observed[v]["sha256"]:
            raise ValueError("Modified take")
        clips.append(x)
    if len(set(map(len, clips))) != 1:
        raise ValueError("Clock changed")
    x = np.stack(clips)
    gain = min(1.0, 0.8 / np.max(np.abs(x)))
    y = [np.zeros(6000)]
    index = []
    for arm, clip in zip(arms, clips, strict=True):
        start = sum(map(len, y))
        y.extend([clip * gain, np.zeros(19680)])
        index.append(
            dict(arm=arm, start=start, stop=start + len(clip), sha256=observed[arm]["sha256"])
        )
    y[-1] = np.zeros(7200)
    v = np.concatenate(y)
    return v, dict(sha256=pcm_hash(v), speaker=sp, case=name, gain=float(gain), entries=index)


def run(publish):
    version = factor.tag()
    src = read(factor.INDEX)
    if src["version"] != version or (not publish and not KEY.is_file()):
        raise ValueError("Version")
    cases = factor.check(src["cases"])
    rows = {}
    for n, (sp, name) in enumerate(GROUPS, 148):
        y, row = make(n, sp, name, cases[st.key(sp, name)]["arms"])
        file = OUT / f"{n}-Tone.wav"
        if not file.exists() and publish:
            write_wave(file, y, SR)
        if fingerprint(file) != row["sha256"]:
            raise ValueError("Wrong comparison")
        rows[file.name] = row
        print(n, round(len(y) / SR, 2), flush=True)
    st.preserve(
        KEY,
        dict(
            source=fingerprint(factor.INDEX),
            code=fingerprint(Path(__file__).resolve()),
            auditions=rows,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("publish", "verify"))
    run(parser.parse_args().task == "publish")
