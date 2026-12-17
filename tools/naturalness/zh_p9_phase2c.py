"""Opt-in Mandarin P9 2C synthesis. No evaluation models or frozen datasets needed."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.clone.audio_io import _read_wav_bytes_raw
from exp_20_pybot_larynx.clone.profile import extract_clone_profile_from_wavs
from exp_20_pybot_larynx.clone.zh_p7_runtime import enroll_zh_p7_speaker
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm
from pybot_webui.engine import LarynxStudioEngine

from .zh_p9_transport import correct_timbre, reference_shapes


def _reference_wave(path: Path) -> np.ndarray:
    # The profile decoder and the P7 acoustic pool use different pre-processing.
    # Match the raw -20 dBFS pool used by the Phase 0 ladder, without soundfile.
    x, rate, _ = _read_wav_bytes_raw(path.read_bytes())
    x = x[:30 * rate]
    if rate != SR:
        x = resample_poly(x, SR, rate)
    return _rms_norm(x, target_dbfs=-20.0)


def _pcm16(x: np.ndarray) -> np.ndarray:
    # Reproduce the intermediate PCM16 round-trip used for the offline comparisons.
    wav = _rms_norm(x, target_dbfs=-20.0)
    return np.floor(wav.astype(np.float32) * 32768).astype("<i2")


class Mandarin2C:
    """Keep one speaker in memory. No enrollment files are saved to the WebUI."""

    def __init__(self, refs: list[Path], *, policy: str = "auto", pid: str = "p9_2c"):
        if not refs:
            raise ValueError("At least one reference WAV is required")
        self.engine = LarynxStudioEngine(clone_dir=EXP_DIR / "samples" / "zh_nat_p9" / "phase2c" / "evaluation_only")
        self.engine.ensure_ready()
        prof = extract_clone_profile_from_wavs(refs, name=pid, profile_id=pid)
        waves = [_reference_wave(p) for p in refs]
        prof.p7_data = enroll_zh_p7_speaker(waves, prof)
        self.engine._clone_profiles[pid] = prof
        self.pool = reference_shapes(waves)
        self.pid = pid
        self.policy = policy

    def source(self, text: str, *, preset: str, strength: float, seed: int) -> np.ndarray:
        rec = self.engine.synthesize_segment(
            text,
            dict(engine_mode="multilingual_s13", quality_tier="realtime",
                 base_voice_policy=self.policy, clone_profile_id=self.pid,
                 imitation_strength=strength, habit_imitation_strength=0.0,
                 deep_habit=False, clone_f0=True, clone_rate=False,
                 clone_preset=preset, seed=seed),
        )
        if rec.clone_preset != preset or rec.clone_stage not in ("p7", "p8"):
            raise RuntimeError("需要纯中文文本与完整的 P7/P8 中文声库。")
        return rec.samples

    def synthesize(self, text: str, *, amount: float = .45, seed: int = 2026) -> np.ndarray:
        """Return 24 kHz mono floating-point samples. .45 is light, .70 is stronger."""
        base = self.source(text, preset="p8_full", strength=.65, seed=seed)
        x = _pcm16(base).astype(np.float64) / 32768
        return _rms_norm(correct_timbre(x, self.pool, amount=amount), target_dbfs=-20.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", nargs="+", type=Path, required=True, help="One speaker, one or more WAVs")
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base", choices=["auto", "male_s16", "female_sf"], default="auto")
    parser.add_argument("--amount", type=float, default=.45)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix.lower() != ".wav":
        parser.error("--out must be a new .wav path")
    if not 0 <= args.amount <= 1:
        parser.error("--amount must be in [0, 1]")
    speaker = Mandarin2C(args.ref, policy=args.base)
    result = speaker.synthesize(args.text, amount=args.amount, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        wavfile.write(f, SR, np.floor(result.astype(np.float32) * 32768).astype("<i2"))
    print(f"{args.out.resolve()} ({len(result)/SR:.2f} s, {SR} Hz)")


if __name__ == "__main__":
    main()
