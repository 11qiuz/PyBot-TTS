"""Render complete, ordered DEV grids via the same studio API used for interactive speech."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from pybot_cyber_larynx import CyberLarynxStudio
from tools.naturalness.cyber_r3.anchors import FORBIDDEN, record_audio
from tools.naturalness.cyber_r3.common import DEFAULT_OUT as R3, SPEAKERS, save

from .corpus import OUT, SETS, script

PRESETS = {"Clear": "clear_speech", "Rebuilt": "max_likeness"}


def render(out: Path, prior: Path, names, baselines: bool = False):
    out = out.resolve()
    prompts = script(names, prior.resolve())
    studio = CyberLarynxStudio()
    start = time.perf_counter()
    voices = {sp: studio.enroll_dev(sp) for sp in SPEAKERS}
    print(f"Enrolled {len(voices)} voices in {time.perf_counter() - start:.1f}s", flush=True)
    for name in names:
        items = [p for p in prompts if p["corpus"] == name]
        for variant, preset in PRESETS.items():
            # R3 already contains matched recomputations for the first four sets.
            if variant == "Rebuilt" and not baselines and name not in ("room24", "scenes"):
                continue
            group = f"{name}_{variant}"
            mf = {group: []}
            for sp, voice in voices.items():
                for row in items:
                    seed = row["seed"]
                    res = studio.speak(row["text"], voice=voice, preset=preset, seed_idx=seed - 2026)
                    if variant == "Clear" and res.engine_mode != "cycles":
                        raise RuntimeError("Missing cycle-synchronous excitation")
                    record_audio(out, mf, group, sp, row["uid"], res.wav, row["text"], seed=seed)
                print(group, sp, len(mf[group]), f"{time.perf_counter() - start:.1f}s", flush=True)
            loaded = FORBIDDEN.intersection(sys.modules)
            if loaded:
                raise RuntimeError(f"Unexpected evaluator dependencies {loaded}")
            save(out / "mf" / f"{group}.json", mf[group])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--prior", type=Path, default=R3)
    p.add_argument("--sets", nargs="+", choices=(*SETS, "scenes"), default=(*SETS, "scenes"))
    p.add_argument(
        "--baselines", action="store_true", help="Also regenerate the four existing R3 v4 grids"
    )
    a = p.parse_args()
    render(a.out, a.prior, a.sets, a.baselines)
