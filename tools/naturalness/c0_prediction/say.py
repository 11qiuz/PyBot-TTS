"""Offline Mandarin research renderer. No TRAIN labels or matching recording at inference."""

from __future__ import annotations

import argparse
from pathlib import Path

from threadpoolctl import threadpool_limits
from ..c0_dynamics.control import clean, SR
from ..c0_dynamics.listen import publish
from ..c0_dynamics.public import pcm_hash
from ..cyber_r4.say import DEV_VOICES, write_wave
from .synth import Renderer

MODES = ("base", "local", "anchor", "joint")
VOICES = ("studio", *DEV_VOICES)


def from_text(text, voice="studio", seed=2026, *, voices=None):
    """Reuse the original text planner. Reference waveforms never enter the research renderer."""
    from ..cyber_r52.render import Voices

    if voice not in VOICES or not isinstance(text, str) or not any(c.isalnum() for c in text):
        raise ValueError("请指定有效的中文短句和内置声音。")
    if seed < 2026:
        raise ValueError("示例声音的种子须至少为 2026。")
    studio = voice == "studio"
    original = (Voices() if voices is None else voices).speak(
        "Narration" if studio else "Calibrated",
        dict(text=text.strip(), seed=seed, sp=voice, uid="speech"),
    )
    # Some planners leave the optional sample count implicit. The generated
    # clip supplies only its duration and the baseline checksum below.
    control = original.ctrl.copy()
    control.n_samples = len(original.wav)
    engine = Renderer(control, seed, "BZ" if studio else "transfer", text=True)
    if pcm_hash(original.wav) != pcm_hash(engine.render("base").signal):
        raise ValueError("研究管线未能还原 R5.2 基线。")
    clean()
    return engine


def write(text, voice, seed, mode, path):
    path = Path(path).resolve()
    if path.suffix.lower() != ".wav" or not path.stem:
        raise ValueError("请给出 WAV 输出路径。")
    if path.exists():
        raise FileExistsError(f"文件已存在，请另取文件名 {path}")
    if mode not in (*MODES, "compare"):
        raise ValueError("未知研究版本。")
    with threadpool_limits(limits=1):
        engine = from_text(text, voice, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        if mode == "compare":
            waves = [engine.render(k).signal for k in ("base", "anchor")]
            publish(
                path.parent,
                path.stem,
                ["R5.2", "功率与高频调制"],
                waves,
                uid="custom",
                sp=voice,
                text=text,
                kind="text",
                check=False,
            )
        else:
            write_wave(path, engine.render(mode).signal, SR)
    clean()
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("text", help="单句普通话文本")
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--voice", choices=VOICES, default="studio")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument(
        "--mode",
        choices=(*MODES, "compare"),
        default="compare",
        help="compare 依次输出等均方根的 R5.2 和 anchor。joint 为诊断版。",
    )
    args = p.parse_args()
    try:
        print(write(args.text, args.voice, args.seed, args.mode, args.output))
    except (ValueError, OSError) as e:
        p.error(str(e))
