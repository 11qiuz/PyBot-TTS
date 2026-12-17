"""用文字控制音色、字调、发声状态、表演、停顿和独立发声。"""

from __future__ import annotations
import json
from functools import partial
from ..c0_dynamics.corpus import digest
from ..source_study import perform
from . import study as st, actor, player, breath, cues, lexical, respire, timeline


def from_plan(
    a,
    p,
    *,
    identity,
    resonance=None,
    amount=1.0,
    style=actor.Style(),
    accent="protected",
    state=None,
    voice=player.Voice(core="global"),
    tones="off",
    marks=(),
    clock="threshold",
    air="flow",
    strict=False,
):
    if clock not in ("threshold", "fixed") or air not in respire.MODES:
        raise ValueError("时钟或呼吸模型无效")
    if p.cues and resonance is None:
        raise ValueError("独立发声需要同一声线的共鸣参数")
    flags = dict(
        identity=identity,
        text=p.original,
        amount=amount,
        style=style,
        accent=accent,
        state=state,
        mode=p.mode,
        timing=p.timing,
        strict=strict,
    )
    q = player.render(
        a, p.speech, p.lengths, voice=voice, tones=tones, marks=(*marks, *p.tones), **flags
    )
    if clock == "fixed":
        base = actor.speak(a, p.speech, p.lengths, **flags)
        q = timeline.align(q, base)
    out = timeline.insert(q, p, resonance, emitter=partial(respire.emit, mode=air), strict=strict)
    out.receipt.update(breath_model=air, reference_clock=clock)
    return out


class Actor(player.Actor):
    """A reusable actor, with no hidden evolving performance or audio cache."""

    def __init__(self, references=()):
        super().__init__(references)
        self._resonance = None

    @property
    def resonance(self):
        if self._resonance is None:
            self._resonance = breath.calibration(self.base(breath.CARRIER, st.SEED))
        return self._resonance

    def speak(self, text, *, seed=st.SEED, mode="auto", timing="shared", **options):
        plan = cues.compile_line(text, mode, timing)
        voice = self.resonance if plan.cues else None
        a = self.base(plan.speech.text, seed)
        return from_plan(a, plan, identity=self.identity, resonance=voice, **options)


def arguments():
    p = perform.options()
    p.description = __doc__
    p.add_argument(
        "--intent", choices=actor.INTENTS, default="phrase", help="整句动作或早期逐字动作"
    )
    p.add_argument("--ending", choices=actor.ENDINGS, default="free", help="末尾保留振动的方式")
    p.add_argument("--strength", type=float, default=1.0, help="额外动作和收尾调节倍率 0–1.5")
    p.add_argument("--no-pace", action="store_true", help="沿用 W61 时长，不附加动作时长")
    p.add_argument("--accent", choices=("full", "protected"), default="protected")
    p.add_argument(
        "--clock",
        choices=("threshold", "fixed"),
        default="threshold",
        help="用实际静段边界，或锁定同一字长下 W65 的坐标",
    )
    p.add_argument(
        "--phonation",
        choices=("off", "drive", "no_break", "bounded"),
        default="bounded",
        help="off 保留 W65，drive 不附加音高，no_break 去掉局部收口，bounded 联动发声",
    )
    p.add_argument(
        "--depth", type=float, default=1.0, help="额外发声状态倍率 0–1.5，不改静段和独立发声"
    )
    p.add_argument(
        "--core",
        choices=("off", "global", "low", "flat"),
        default="global",
        help="漏气韵核的周期支撑策略",
    )
    p.add_argument(
        "--tones",
        choices=lexical.POLICIES,
        default="off",
        help="原表面调、平声修整或三声分组，单字可加 [字调 3]",
    )
    p.add_argument(
        "--air",
        choices=respire.MODES,
        default="flow",
        help="单独的气流、抽气、叹气、笑声等事件的合成方式",
    )
    return p


def options(args):
    return dict(
        seed=args.seed,
        mode=args.mode,
        timing=args.timing,
        amount=args.amount,
        accent=args.accent,
        style=actor.Style(args.intent, args.ending, not args.no_pace, args.strength),
        voice=player.Voice(args.depth, args.phonation, args.core),
        tones=args.tones,
        clock=args.clock,
        air=args.air,
        strict=args.strict,
    )


def save(q, args):
    doc = q.receipt
    token = digest(json.dumps(doc, sort_keys=True))[:8]
    dest = args.out or st.DEST / "renders" / ("take-" + doc["sha256"][:16] + "-" + token + ".wav")
    path = args.receipt or (dest.with_suffix(".json") if args.out is None else None)
    saved = q.save(dest, path)
    print(
        json.dumps(
            dict(**saved, **{k: doc[k] for k in ("lengths", "events", "edits", "catches")}),
            ensure_ascii=False,
        )
    )


def main():
    p = arguments()
    a = p.parse_args()
    try:
        q = Actor(a.reference).speak(a.text, **options(a))
        save(q, a)
    except (ValueError, OSError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
