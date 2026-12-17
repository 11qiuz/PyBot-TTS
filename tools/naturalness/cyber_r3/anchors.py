"""Resume calibration using immutable recorded inputs, without loading any judges."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.fft import rfft, irfft, rfftfreq
from scipy.signal import butter, sosfiltfilt

from .common import (
    CACHE,
    DEFAULT_OUT,
    GROUPS,
    REAL,
    REPO,
    SPEAKERS,
    SR,
    TRAPS,
    VERSIONS,
    check_manifest,
    read,
    save,
    sha,
)

NOMINAL_F0 = dict(welt=103.0, ssb0073=148.0, ssb0005=205.0, sparkle=260.0)
FORBIDDEN = {
    "torch",
    "torchaudio",
    "onnxruntime",
    "transformers",
    "faster_whisper",
    "funasr",
    "modelscope",
    "speechbrain",
    "pyworld",
    "distillmos",
    "utmosv2",
}


def postfilters(x, speaker, seed):
    """The three R3 controls, including the 48 Hz rolloff in the room-air arm."""
    from pybot_cyber_larynx.core import _add_room_air, _normalize_mono

    def highpass(y):
        freq = np.clip(0.74 * NOMINAL_F0[speaker], 52.0, 195.0)
        return _normalize_mono(sosfiltfilt(butter(4, freq, "high", fs=SR, output="sos"), y))

    def room(y):
        mixed = _add_room_air(np.asarray(y, dtype=np.float64), -54.0, seed)
        return _normalize_mono(sosfiltfilt(butter(2, 48.0, "high", fs=SR, output="sos"), mixed))

    hz = rfftfreq(len(x), 1.0 / SR)
    u = np.clip((hz - 2650.0) / 4350.0, 0.0, 1.0)
    gain_db = 4.0 * u * u * (3 - 2 * u) * np.clip((11800.0 - hz) / 2300.0, 0.0, 1.0)
    shelf = _normalize_mono(irfft(rfft(x) * 10 ** (gain_db / 20.0), n=len(x)))
    return highpass(x), room(x), shelf, room(highpass(shelf))


def render_source(studio, voice, text, idx):
    """Tap the real v4 planner output before timbre conversion.

    Only the enrolled instance is observed, in this single-process offline job.
    A copy protects the input from any mutation by the downstream converter.
    """
    model = studio.clone_engine._v4_profiles[voice.name].m30.base_h["model"]
    convert = model.convert
    inputs = []

    def capture(u_src, *args, **kwargs):
        inputs.append(u_src.control.copy())
        return convert(u_src, *args, **kwargs)

    with patch.object(model, "convert", capture):
        current = studio.speak(text, voice=voice, preset="max_likeness", seed_idx=idx)
    if len(inputs) != 1 or current.meta["engine"] != "cyber_larynx_v4":
        raise ValueError("The production planning path changed")
    raw = studio.clone_engine.larynx.render(inputs[0], mode="harmonic", seed=2026 + idx)
    return raw.wav, current.wav


def record_audio(out, mf, group, sp, uid, audio, text=None, **extra):
    from pybot_cyber_larynx.core import _normalize_mono
    import soundfile as sf

    rel = Path("wavs") / group / f"{sp}_{uid}.wav"
    dest = out / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(f".{os.getpid()}.tmp.wav")
    if isinstance(audio, Path):
        shutil.copyfile(audio, tmp)
    else:
        if not np.isfinite(audio).all():
            raise ValueError(f"Invalid samples for {rel}")
        sf.write(tmp, _normalize_mono(audio), SR, subtype="PCM_24")
    wave, sr = sf.read(tmp, dtype="float64")
    peak = float(np.max(np.abs(wave)))
    if sr != SR or wave.ndim != 1 or not 0.01 < peak <= 0.95001 or sf.info(tmp).subtype != "PCM_24":
        raise ValueError(f"Format / peak check failed: {rel}")
    tmp.replace(dest)
    row = dict(sp=sp, uid=uid, wav=rel.as_posix(), frames=len(wave), sha256=sha(dest), **extra)
    if text is not None:
        row["text"] = text
    mf[group].append(row)
    return wave


def build(scratch, out):
    from pybot_cyber_larynx import CyberLarynxStudio

    studio = CyberLarynxStudio()
    import soundfile as sf
    from tools.naturalness.zh_p9_trajectory_eval import (
        _independent,
        _references,
        _speakers,
        corpus,
        normalize_zh_cjk,
    )

    frozen = scratch / "swarm_r3_metrics" / "wavs"
    versions = scratch / "swarm_verify" / "baselines"
    dev = _speakers("dev")
    other = _independent(dev)
    prompts = corpus("dev10")
    table = read(CACHE / "cloud_out" / "p9_f5_targets" / "manifest.json")["records"]
    f5 = {
        (r["target"], r["id"]): r["text"]
        for r in table
        if r["target"] in SPEAKERS and r["split_kind"] == "dev10" and r.get("sanity_ok", True)
    }
    if len(f5) != 40 or any(
        normalize_zh_cjk(text) != normalize_zh_cjk(f5[sp, uid]) for sp in SPEAKERS for uid, text in prompts
    ):
        raise ValueError("Unexpected F5 manifest or transcript mismatch")
    mf = {k: [] for k in GROUPS}
    drift = []
    out.mkdir(parents=True, exist_ok=True)

    record = partial(record_audio, out, mf)

    for sp in SPEAKERS:
        # Match the alternating per-speaker split used to create the frozen WAVs.
        paths = list(dict.fromkeys(Path(p).resolve() for p in [*_references(dev[sp]), *other[sp]]))
        for i, p in enumerate(paths):
            for group in REAL[1:] if i % 2 else REAL[:1]:
                folder = group + "_24k" if group in REAL[:2] else group
                src = frozen / folder / f"{sp}_{p.stem}.wav"
                record(group, sp, p.stem, src, input_sha256=sha(p))
        for uid, text in prompts:
            record("F5_Direct", sp, uid, frozen / "F5_Direct" / f"{sp}_{uid}.wav", text)
            for group in VERSIONS:
                src = versions / ("cyber_larynx_v" + group[-1]) / "speech" / "dev10" / sp / (uid + ".wav")
                y, sr = sf.read(src, dtype="float64")
                if sr != SR or y.ndim != 1:
                    raise ValueError(f"Unexpected input format: {src}")
                v = record(group, sp, uid, y, text, input_sha256=sha(src))
                if group == "CyberV2":
                    seed = 2026 + len(mf[group]) - 1
                    for arm, filt in zip(TRAPS, postfilters(v, sp, seed)):
                        record(arm, sp, uid, filt, text, seed=seed)
    print("Frozen, baseline and postfilter groups ready", {k: len(v) for k, v in mf.items()}, flush=True)

    for sp in SPEAKERS:
        voice = studio.enroll_dev(sp)
        route = studio.clone_engine._v4_profiles[sp].m30.base_h["route"]
        for idx, (uid, text) in enumerate(prompts):
            raw, current = render_source(studio, voice, text, idx)
            record("u_src_NatV4", sp, uid, raw, text, route=route, seed=2026 + idx)
            frozen_v4, _ = sf.read(out / "wavs" / "CyberV4" / f"{sp}_{uid}.wav")
            if len(frozen_v4) != len(current):
                raise ValueError(f"Clock drift for {sp}/{uid}")
            drift.append(
                dict(
                    sp=sp,
                    uid=uid,
                    corr=float(np.corrcoef(frozen_v4, current)[0, 1]),
                    rmse=float(np.mean((frozen_v4 - current) ** 2) ** 0.5),
                )
            )
        print(f"Pre-conversion source: {sp} / {route} complete", flush=True)

    loaded = sorted(FORBIDDEN.intersection(sys.modules))
    if loaded:
        raise RuntimeError(f"Unexpected modules in render process: {loaded}")
    check_manifest(mf, out)
    if min(x["corr"] for x in drift) < 0.99999:
        raise ValueError("Synthesizer output differs from archived v4")
    save(
        out / "source_verification.json",
        dict(
            hashes={
                k: sha(REPO / "pybot_cyber_larynx" / (k + ".py")) for k in ("core", "clone", "studio")
            },
            forbidden_imports=loaded,
            fresh_vs_frozen_v4=drift,
        ),
    )
    save(out / "anchors_manifest.json", mf)
    print(
        "Checked",
        sum(map(len, mf.values())),
        "clips. Min fresh vs archived v4 correlation",
        min(x["corr"] for x in drift),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scratch", type=Path, required=True, help="Original R3 scratch directory, read only"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    build(args.scratch.resolve(), args.out.resolve())
