"""Render an entire fixed list on the native voice without loading an evaluator."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pybot_cyber_larynx.dialogue import DialogueVoice
from tools.naturalness.cyber_r3.anchors import FORBIDDEN
from tools.naturalness.cyber_r3.common import DEFAULT_OUT as R3, save, sha

from .corpus import SETS, OUT, script
from .say import write_wave

NAMES = {"conversation": "Dialogue", "neutral": "Neutral", "low": "LowRegister"}


def render(out, prior, names, styles):
    samples = script(names, prior)
    voice = DialogueVoice()
    for style in styles:
        for name in names:
            key = f"{name}_{NAMES[style]}"
            rows = []
            for r in samples:
                if r["corpus"] != name:
                    continue
                result = voice.speak(r["text"], seed=r["seed"], style=style)
                rel = Path("wavs") / key / f"studio_{r['uid']}.wav"
                write_wave(out / rel, result.wav, result.sr)
                rows.append(
                    dict(
                        **r, sp="studio", wav=rel.as_posix(), sha256=sha(out / rel), frames=len(result.wav)
                    )
                )
            deps = (FORBIDDEN | {"exp17", "exp18_timbre", "exp30_final", "soundfile"}) & sys.modules.keys()
            if deps:
                raise RuntimeError(f"Unexpected native dependencies {deps}")
            save(out / "mf" / f"{key}.json", rows)
            print(key, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--prior", type=Path, default=R3)
    p.add_argument("--sets", nargs="+", choices=(*SETS, "scenes"), default=(*SETS, "scenes"))
    p.add_argument("--styles", nargs="+", choices=NAMES, default=["conversation"])
    a = p.parse_args()
    render(a.out, a.prior, a.sets, a.styles)
