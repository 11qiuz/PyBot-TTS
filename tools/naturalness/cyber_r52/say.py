"""Synthesize local Mandarin narration, clone a voice, or perform a dialogue."""

from __future__ import annotations

import argparse
from pathlib import Path

from pybot_cyber_larynx.mandarin import MandarinReader, MandarinCloner, STYLES, PRESETS
from tools.naturalness.cyber_r4.say import DEV_VOICES, write_wave
from tools.naturalness.cyber_r5.readings import read
from .duet import Duet


def synthesize(args):
    """Delay loading the acoustic banks until input validation has passed."""
    seed = args.seed
    rate = args.rate if args.rate is not None else 1.0
    if not args.text.strip() or not any(c.isalnum() for c in args.text):
        raise ValueError("请输入要朗读的中文。")
    if not 0.3 <= rate <= 2.6:
        raise ValueError("语速须在 0.3 至 2.6 之间。")
    refs = [p.resolve() for p in args.reference or ()]
    using_voice = bool(args.dev_voice or refs)
    if args.output.suffix.lower() != ".wav":
        raise ValueError("请用 .wav 扩展名保存。")
    if any(not p.is_file() or p.suffix.lower() != ".wav" for p in refs):
        raise ValueError("请检查参考音频的 WAV 路径。")
    output = args.output.resolve()
    if any(p == output or (output.exists() and output.samefile(p)) for p in refs):
        raise ValueError("不能覆盖参考音频。")
    if seed < (2026 if using_voice or args.duet else 0):
        raise ValueError("原生种子须为非负整数。克隆或双人对话的种子须大于等于 2026。")
    if args.partner_first and not args.duet:
        raise ValueError("--partner-first 仅用于双人对话。")
    if (using_voice or args.duet) and ("[" in args.text or "]" in args.text):
        raise ValueError("拼音标注只用于原生单人朗读。")
    if args.duet:
        if args.preset or args.style not in (None, "hushed"):
            raise ValueError("双人对话自动安排语气，可加 --style hushed 选择轻声。")
        cast = Duet()
        partner = args.dev_voice or "welt"
        if refs:
            cast.cloner = MandarinCloner()
            partner = cast.cloner.enroll("local", refs)
        clip = cast.perform(
            args.text,
            partner=partner,
            rate=rate,
            seed=seed,
            hushed=args.style == "hushed",
            partner_first=args.partner_first,
        )
    elif using_voice:
        if args.style or args.rate is not None:
            raise ValueError("单人克隆沿用参考语速，请用 --preset 选择语气。")
        cloner = MandarinCloner()
        identity = cloner.enroll("local", refs) if refs else cloner.enroll_dev(args.dev_voice)
        clip = cloner.speak(
            args.text, voice=identity, seed_idx=seed - 2026, preset=args.preset or PRESETS[0]
        )
        if clip.meta.get("fallback"):
            raise ValueError(f"未生成所选预设，请检查参考音频。原因为 {clip.meta['fallback']}")
    else:
        if args.preset:
            raise ValueError("--preset 需要参考音频或示例声音。")
        clip = read(
            MandarinReader(), args.text, style=args.style or STYLES[0], rate=rate, seed=seed
        )
    write_wave(output, clip.wav, clip.sr)
    return clip


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("text", help="朗读的文字。双人对话每行一句。")
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--style", choices=STYLES)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--rate", type=float, help="原生朗读语速，默认 1")
    p.add_argument("--preset", choices=PRESETS)
    voice = p.add_mutually_exclusive_group()
    voice.add_argument("--dev-voice", choices=DEV_VOICES)
    voice.add_argument("--reference", type=Path, action="append", help="本地参考 WAV，可指定多个")
    p.add_argument("--duet", action="store_true", help="原生与另一位说话人交替朗读，默认搭档 welt")
    p.add_argument("--partner-first", action="store_true", help="双人对话由搭档先说")
    args = p.parse_args(argv)
    try:
        clip = synthesize(args)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    print(f"{clip.meta['engine']}  {clip.duration_s:.2f} s  {args.output.resolve()}")


if __name__ == "__main__":
    main()
