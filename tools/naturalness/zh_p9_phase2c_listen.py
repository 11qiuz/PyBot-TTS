"""Create a self-contained, balanced, local-only P8 vs 2C listening test."""
from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import random

import soundfile as sf

from .zh_nat_p6_bank import _read_24k_pcm
from .zh_p9_phase2c_eval import LIGHT, ROOT, SR, _corpus, _references, _source, _speakers


def schedule(texts, speakers, seed=20261212):
    """Use every R1 sentence once, before looking at any metric."""
    rng = random.Random(seed)
    names = sorted(speakers)
    prompts = list(texts)
    if len(names) < 2 or len(prompts) != 20:
        raise ValueError("The listening protocol needs 20 sentences and at least two speakers")
    rng.shuffle(prompts)
    # Each full rotation contains all six speakers in a different order.
    order = []
    while len(order) < len(prompts):
        rng.shuffle(names)
        if order and names[0] == order[-1]:
            names[0], names[1] = names[1], names[0]
        order.extend(names)
    sides = ["A", "B"] * (len(prompts) // 2)
    rng.shuffle(sides)
    return [(uid, text, sp, side) for (uid, text), sp, side in zip(prompts, order, sides)]


def _uri(path):
    samples, _ = _read_24k_pcm(path)
    stream = io.BytesIO()
    sf.write(stream, samples, SR, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def build():
    speakers = _speakers("heldout")
    rows = []
    refs = {}
    for uid, text, sp, side in schedule(_corpus("r1"), speakers):
        if sp not in refs:
            refs[sp] = _uri(_references(speakers[sp])[0])
        audio = {label: _uri(_source("r1", sp, LIGHT if label == side else "p8_full", uid))
                 for label in ("A", "B")}
        if audio["A"] == audio["B"]:
            raise ValueError(f"Identical stimuli for {uid}")
        rows.append(dict(text=text, uid=uid, sp=sp, side=side, **audio))
    payload = json.dumps(dict(rows=rows, refs=refs), ensure_ascii=False).replace("<", r"\u003c")
    version = hashlib.sha256(payload.encode()).hexdigest()[:16]
    template = Path(__file__).with_name("zh_p9_phase2c_listen.html").read_text(encoding="utf-8")
    page = template.replace("__VERSION__", version).replace("__DATA__", payload)
    output = ROOT / "p9_2c_blind.html"
    output.write_text(page, encoding="utf-8")
    return output


if __name__ == "__main__":
    print(build())
