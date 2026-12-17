"""Generate the two original, unscored conversational examples via the public reader."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pybot_cyber_larynx import DialogueVoice
from pybot_cyber_larynx.exchange import read_exchange
from tools.naturalness.cyber_r3.anchors import FORBIDDEN
from tools.naturalness.cyber_r3.common import save, sha

from .listening import DELIVERY
from .prompts import EXCHANGES
from .say import write_wave


def render(dest: Path):
    voice = DialogueVoice()
    rows = []
    for name, script in EXCHANGES:
        result = read_exchange(voice, "\n".join(script))
        path = dest / name
        write_wave(path, result.wav, result.sr)
        rows.append(dict(file=name, frames=len(result.wav), sha256=sha(path), **result.meta))
        print(name, result.duration_s, flush=True)
    if FORBIDDEN.intersection(sys.modules):
        raise RuntimeError("Unexpected evaluator dependency")
    save(dest / "dialogues.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DELIVERY)
    render(parser.parse_args().dest)
