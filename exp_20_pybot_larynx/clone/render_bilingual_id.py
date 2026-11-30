"""Reproduce the historical BDL/RMS projection and donor-only controls.

The old result directories retain their original names. The "v10" condition
projects English onto one Mandarin base voice without reading a target profile.
The "dense" condition uses the enrolment profile for English donor transport
and skips the studio's final adaptation to the target voice. Neither fits
speaker-specific phone trajectories. The two readers also have different seeds
for the same prompt. The "c0" condition uses same-recording analysis tracks.

For paired three-clip and 200-clip cloning through the studio entry point,
see the route audit in samples/bdl_rms_route_audit.

    python -m exp_20_pybot_larynx.clone.render_bilingual_id --branch v10
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import bilingual_id_common as C

CACHE = C.OUT / "profiles"
RENDERS = C.OUT / "renders"


def build_profile(speaker: str, n_enroll: int, *, seed_pool: list[str] | None = None):
    """Build a clone profile from the first `n_enroll` enrollment sentences."""
    from exp_20_pybot_larynx.clone.profile import extract_clone_profile_from_wavs

    man = C.load_manifest()
    rows = C.items(man, speaker, "enroll")
    if seed_pool is not None:
        rows = [r for r in rows if r["sentence"] in set(seed_pool)]
    rows = rows[:n_enroll]
    if not rows:
        raise ValueError(f"no enrollment rows for {speaker} n={n_enroll}")
    tag = f"n{len(rows)}"
    if seed_pool is not None:
        import hashlib
        h = hashlib.sha1("|".join(sorted(seed_pool)).encode()).hexdigest()[:8]
        tag = f"{tag}_{h}"
    path = CACHE / f"{speaker}_{tag}.json"
    if path.is_file():
        from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile
        return VoiceCloneProfile.from_json(path.read_text(encoding="utf8"))

    t0 = time.perf_counter()
    prof = extract_clone_profile_from_wavs(
        [C.REPO / r["path"] for r in rows],
        name=f"{speaker}_{tag}",
        profile_id=f"{speaker}_{tag}",
    )
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(prof.to_dict(), ensure_ascii=False), encoding="utf8")
    print(f"  built profile {speaker} from {len(rows)} sentences in {time.perf_counter() - t0:.1f}s",
          flush=True)
    return prof


def _params(seed: int):
    from pybot_webui.presets import VoiceParams
    return VoiceParams(seed=seed)


def render_text(text: str, *, branch: str, speaker: str | None, profile, seed: int,
                f0_hz: float):
    """Render one sentence. Returns float32 24 kHz mono."""
    from exp_20_pybot_larynx.crossling.en_stage10_renderer import build_stage10_en_control
    from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2

    vp = _params(seed)
    if branch == "v10":
        ctrl, _ = build_stage10_en_control(text, f0_hz, vp, project_to_zh_speaker=True)
    elif branch == "dense":
        ctrl, _ = build_stage10_en_control(
            text, f0_hz, vp,
            project_to_zh_speaker=False,
            clone_target_profile=profile,
        )
    else:
        raise ValueError(branch)
    wav = synthesize_larynx_v2(ctrl, seed=seed)
    return np.asarray(wav, dtype=np.float32)


def render_c0(real: np.ndarray, seed: int):
    """Resynthesise the recording from its own analyser tracks (parameter ceiling)."""
    from exp_20_pybot_larynx.larynx.synth import LarynxControl
    from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2

    env, f0, voiced, bap = analyze_true_harmonic_env(real, bap_scale=1.0)
    ctrl = LarynxControl(f0, voiced, env, bap, n_samples=len(real))
    wav = synthesize_larynx_v2(ctrl, seed=seed)
    return np.asarray(wav, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--branch", required=True, choices=("v10", "dense", "c0"))
    ap.add_argument("--n-enroll", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    man = C.load_manifest()
    split = C.load_split()
    CACHE.mkdir(parents=True, exist_ok=True)
    RENDERS.mkdir(parents=True, exist_ok=True)

    out_dir = RENDERS / args.branch / f"n{args.n_enroll}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fixed input pitch for these historical controls. Neither calls the
    # studio's final target-pitch and voice adaptation step.
    base_f0 = 118.0
    profiles = {}
    if args.branch == "dense":
        for spk in C.SPEAKERS:
            profiles[spk] = build_profile(spk, args.n_enroll)

    todo = [(spk, it) for spk in C.SPEAKERS for it in C.items(man, spk, "test")]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{args.branch}: {len(todo)} sentences -> {out_dir}", flush=True)

    index = []
    for i, (spk, it) in enumerate(todo):
        dst = out_dir / f"{spk}_{it['sentence']}.wav"
        seed = 7100 + i
        if not dst.is_file():
            t0 = time.perf_counter()
            if args.branch == "c0":
                real = C.read_wav_24k(C.REPO / it["path"])
                wav = render_c0(real, seed)
            else:
                wav = render_text(it["text"], branch=args.branch, speaker=spk,
                                  profile=profiles.get(spk), seed=seed, f0_hz=base_f0)
            write_wav(dst, wav)
            print(f"  [{i + 1}/{len(todo)}] {spk} {it['sentence']} "
                  f"{len(wav) / SR:.2f}s in {time.perf_counter() - t0:.2f}s", flush=True)
        index.append({"speaker": spk, "sentence": it["sentence"], "text": it["text"],
                      "branch": args.branch, "n_enroll": args.n_enroll,
                      "path": str(dst.relative_to(C.REPO)).replace("\\", "/")})

    (out_dir / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf8")
    print("done:", out_dir)


def write_wav(path: Path, x: np.ndarray):
    import wave
    y = np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0)
    pcm = (y * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


if __name__ == "__main__":
    main()
