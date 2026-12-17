"""Render paired R5 grids through the offline public API, with optional R4 controls."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from pybot_cyber_larynx import CyberLarynxStudio, DialogueVoice, SpokenVoice
from tools.naturalness.cyber_r3.anchors import FORBIDDEN, record_audio
from tools.naturalness.cyber_r3.common import DEFAULT_OUT as R3, SPEAKERS, save, sha
from tools.naturalness.cyber_r4.say import write_wave

from .corpus import PROOF, BASE, CLONE, NATIVE, SETS, script


def _check_deps(*, native):
    blocked = FORBIDDEN | ({"exp17", "exp18_timbre", "exp30_final", "soundfile"} if native else set())
    loaded = blocked.intersection(sys.modules)
    if loaded:
        raise RuntimeError(f"Unexpected runtime dependencies {loaded}")


def render_native(out, groups, variants):
    readers = {}
    for arm in variants:
        is_new = arm in NATIVE
        if is_new not in readers:
            readers[is_new] = SpokenVoice() if is_new else DialogueVoice()
        voice = readers[is_new]
        style = (NATIVE if is_new else BASE)[arm]
        for name, items in groups.items():
            key = f"{name}_{arm}"
            rows = []
            for r in items:
                result = voice.speak(r["text"], seed=r["seed"], style=style)
                if is_new:
                    expected = "spoken_r5_1" if arm == "Casual" else "spoken_r5"
                    if result.meta.get("engine") != expected or result.meta.get("style") != style:
                        raise RuntimeError(f"Unexpected native edition for {key}/{r['uid']}")
                rel = Path("wavs") / key / f"studio_{r['uid']}.wav"
                write_wave(out / rel, result.wav, result.sr)
                rows.append(
                    dict(
                        **r,
                        sp="studio",
                        wav=rel.as_posix(),
                        sha256=sha(out / rel),
                        frames=len(result.wav),
                    )
                )
            _check_deps(native=True)
            save(out / "mf" / f"{key}.json", rows)
            print(key, len(rows), flush=True)


def render_clones(out, groups, variants):
    start = time.perf_counter()
    studio = CyberLarynxStudio()
    voices = {sp: studio.enroll_dev(sp) for sp in SPEAKERS}
    print(f"Enrolled {len(voices)} speakers in {time.perf_counter() - start:.1f}s", flush=True)
    for name, items in groups.items():
        for arm in variants:
            preset = (CLONE if arm in CLONE else BASE)[arm]
            key = f"{name}_{arm}"
            mf = {key: []}
            for sp, voice in voices.items():
                for r in items:
                    seed = r["seed"]
                    result = studio.speak(r["text"], voice=voice, preset=preset, seed_idx=seed - 2026)
                    if result.engine_mode != "cycles":
                        raise RuntimeError("Missing cycle-synchronous excitation")
                    expected = {
                        "Connected": "cyber_larynx_r5_1",
                        "Natural": "cyber_larynx_r5",
                        "Clear": "cyber_larynx_r4",
                    }[arm]
                    if result.meta.get("engine") != expected or result.meta.get("fallback"):
                        raise RuntimeError(f"Unexpected fallback for {sp} / {r['uid']}: {result.meta}")
                    record_audio(out, mf, key, sp, r["uid"], result.wav, r["text"], seed=seed)
                print(key, sp, len(mf[key]), f"{time.perf_counter() - start:.1f}s", flush=True)
            _check_deps(native=False)
            save(out / "mf" / f"{key}.json", mf[key])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["native", "clones"])
    p.add_argument("--out", type=Path, default=PROOF)
    p.add_argument("--prior", type=Path, default=R3)
    p.add_argument("--sets", nargs="+", choices=(*SETS, "scenes"), default=SETS)
    p.add_argument("--variants", nargs="+")
    a = p.parse_args()
    native = a.mode == "native"
    defaults = NATIVE if native else CLONE
    variants = a.variants or list(defaults)
    allowed = (*defaults, "Dialogue", "LowRegister") if native else (*defaults, "Clear")
    if set(variants).difference(allowed) or len(set(variants)) != len(variants):
        p.error(f"Choose unique variants from {allowed}")
    rows = script(a.sets, a.prior.resolve())
    groups = {k: [r for r in rows if r["corpus"] == k] for k in a.sets}
    (render_native if native else render_clones)(a.out.resolve(), groups, variants)


if __name__ == "__main__":
    main()
