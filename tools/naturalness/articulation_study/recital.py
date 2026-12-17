"""W73 普通话排演。可分别控制早期读音、表面字调、韵内运动和停顿。"""

from __future__ import annotations

import json
from ..c0_dynamics.corpus import digest
from ..phrase_study import lexical, stage
from . import speak, study as st


def marked(overrides):
    out = []
    for t in overrides:
        tone = int(t.pinyin[-1])
        if tone == 5:
            raise ValueError("轻声没有固定调形，请省去 --reading-tone")
        out.append(lexical.Mark(t.unit, tone))
    return tuple(out)


def take(person, text, *, reading_tone=False, **opts):
    """An optional independent pitch target on top of an explicit pronunciation."""
    if type(reading_tone) is not bool or "marks" in opts:
        raise ValueError("请用 [字调] 和 --reading-tone 指定表面字调")
    targets = ()
    if reading_tone:
        _, overrides = speak.compile_line(
            text, opts.get("mode", "auto"), opts.get("timing", "shared")
        )
        if not overrides:
            raise ValueError("--reading-tone 需要先用 [读音] 指定拼音")
        targets = marked(overrides)
    out = person.speak(text, marks=targets, **opts)
    changes = out.receipt["edits"]
    for t in targets:
        if not any(v["unit"] == t.unit and v["applied"] and v["tone"] == t.tone for v in changes):
            raise ValueError("无法在指定读音上实现字调")
    out.receipt["reading_tone"] = reading_tone
    return out


def arguments():
    p = stage.arguments()
    p.description = __doc__
    p.set_defaults(clock="fixed")
    p.add_argument(
        "--reading-tone",
        action="store_true",
        help="兼用所标拼音中的 1 至 4 声作为后期调形目标。连读变调处请谨慎选择",
    )
    p.add_argument(
        "--word-clock",
        choices=("native", "onset"),
        default="native",
        help="onset 可把停顿和后字重叠的安静闭塞计入停顿",
    )
    p.add_argument(
        "--motion",
        choices=("base", "free", "follow"),
        default="base",
        help="韵内谱形运动，默认关闭",
    )
    p.add_argument("--motion-strength", type=float, default=1.0, help="运动修正倍率，0 至 2")
    p.add_argument("--release", type=float, default=0.0, help="字头送气强度，0 至 1")
    p.add_argument(
        "--scope",
        choices=("dental", "rime", "all"),
        default="dental",
        help="默认 t/d 加 ian/ie，另可诊断全部 ian/ie 或全句",
    )
    return p


def options(args):
    return dict(
        **stage.options(args),
        diction=speak.Diction(args.motion, args.motion_strength, args.release, args.scope),
        word_clock=args.word_clock,
        reading_tone=args.reading_tone,
    )


def main():
    p = arguments()
    args = p.parse_args()
    try:
        opts = options(args)
        out = take(speak.Actor(args.reference), args.text, **opts)
        if args.out is None:
            h = out.receipt["sha256"][:14]
            token = digest(json.dumps(out.receipt, sort_keys=True))[:8]
            args.out = st.DEST / "renders" / f"voice-{h}-{token}.wav"
            args.out.parent.mkdir(parents=True, exist_ok=True)
            if args.receipt is None:
                args.receipt = args.out.with_suffix(".json")
        stage.save(out, args)
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
