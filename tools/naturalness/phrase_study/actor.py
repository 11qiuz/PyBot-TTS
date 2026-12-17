"""W65　将说话目的、收尾发声、局部节奏和指定时长分别控制。"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import numpy as np
from ..c0_dynamics.control import SR, clean
from ..c0_dynamics.public import pcm_hash
from ..register_study import cadence
from ..harmonic_study import flow, performance as pf
from ..source_study import (
    acting,
    focus,
    articulation as ar,
    local_engine,
    room,
    perform,
    rests,
    take,
    timed,
)
from . import action, arc, carry, study as st

INTENTS = ("off", "direct", "phrase")
ENDINGS = ("keep", "carry", "free")


@dataclass(frozen=True)
class Style:
    intent: str = "phrase"
    ending: str = "free"
    pace: bool = True
    strength: float = 1.0

    def __post_init__(self):
        if (
            self.intent not in INTENTS
            or self.ending not in ENDINGS
            or type(self.pace) is not bool
            or not 0.0 <= self.strength <= 1.5
        ):
            raise ValueError("表演参数超出范围")


@dataclass(frozen=True)
class Session:
    original: object
    direction: object
    score: object
    literal: tuple
    parsed: object
    amount: float
    accent: str
    moving: object


def prepare(a, script, req, *, amount=1.0, accent="protected", state=None):
    if not 0.0 <= amount <= 1.5 or accent not in ("full", "protected"):
        raise ValueError("表演强度或重音处理方式无效")
    if all(
        m.direction.styles == ("neutral",) and not m.focus and not m.direction.action
        for m in script.marks
    ):
        amount = 0.0
    r = focus.prepare(a, script.parts, amount=amount, state=state)
    d = focus.fields(a, r, accent)
    moving = flow.voice(a, "moving")
    original = acting.command(a, r.plan, d=d, base=moving, amount=amount)
    return Session(original, d, r.plan, tuple(req), script, amount, accent, moving)


def automatic(item, ratio, req):
    """Apply rate differences to vowel runs on the W61 clock.

    Exact score requests have priority. No time may be borrowed from a stop,
    gap, unvoiced onset or another contracted vowel.
    """
    if len(item.pos) != len(ratio) or np.min(ratio) <= 0 or not np.isfinite(ratio).all():
        raise ValueError("自动时长倍率无效")
    explicit = {i for r in req for i in range(r.first, r.end)}
    v = item.src.control.voiced
    extra = []
    for i, (_, b, e) in enumerate(item.spans):
        if i in explicit:
            continue
        sizes = np.array([s - r for r, s in cadence.runs(v[b:e])], int)
        if not len(sizes):
            continue
        floor = np.maximum(np.minimum(sizes, 7), (sizes + 1) // 2)
        upper = np.where(sizes < 3, sizes, 3 * sizes)
        change = round(float(np.sum((ratio[b:e] - 1.0) * v[b:e])))
        target = int(np.clip(change, (floor - sizes).sum(), (upper - sizes).sum()))
        if target:
            extra.append(ar.Length(i, i + 1, int(e - b) + target, True))
    return tuple(extra)


@dataclass(frozen=True)
class Passage:
    item: object
    grid: object
    requests: tuple
    explicit: tuple
    automatic: tuple
    enabled: tuple


def stage(a, s, style):
    p = s.score
    d = s.direction
    amount = min(1.5, style.strength * s.amount)
    enabled = tuple(
        bool(b.action.kind and b.action.strength > 0 and not b.truncate) for b in p.beats
    )
    if not any(enabled):
        amount = 0.0
    if style.intent == "off":
        field = d
    elif style.intent == "direct":
        field = action.adapt(a, p, d, "raw", 0.75 * amount)
    else:
        field = arc.phrase(a, p, d, amount, pace=style.pace)
    # Anchor the random streams to the same underlying speaker performance.
    # No second drift in the V/UV or consonant clock.
    q = (
        s.original
        if field is d
        else acting.command(a, p, d=replace(field, clock=d.clock), base=s.moving)
    )
    more = ()
    if style.pace and not np.array_equal(field.clock, d.clock):
        more = automatic(q, pf.interp(field.clock / d.clock, q.pos), s.literal)
    requests = tuple(sorted((*s.literal, *more)))
    item, grid = take.shift(q, a, requests)
    if style.ending != "keep" and amount > 0.0:
        src, _ = carry.route(
            item.src,
            item.spans,
            a.words,
            style.ending,
            strength=min(1.0, amount),
            enabled=enabled,
        )
        item = replace(item, src=src)
    hand, auto = [], []
    for req, log in zip(requests, grid.logs, strict=True):
        (auto if req in more else hand).append(log)
    return Passage(item, grid, requests, tuple(hand), tuple(auto), enabled)


def emit(s, t, strict):
    z = local_engine.build(s.original, t.item, "both")
    y = room.render(s.original, t.item, z, t.grid)
    events = rests._locate(t.item, y, s.parsed.rests)
    return y, rests._write(y, events, strict)


def output(a, s, t, result, *, identity, text, style, mode, timing):
    script = s.parsed
    clock = take.units(t.item.spans, len(result.y), result.events)
    units = [
        dict(
            **u,
            char=w["hanzi"],
            pronunciation=w["pinyin"],
            action=b.action.kind,
            center=bool(b.action.kind and not b.action.distance),
            explicit_focus=bool(m.focus),
        )
        for w, b, m, u in zip(a.words, s.score.beats, script.marks, clock, strict=True)
    ]
    notice = ["无标点处插入逗号并重新规划发音。"] if script.inserted else []
    for e in result.events:
        if e.stop - e.start != e.requested:
            notice.append(
                f"第 {e.after} 个单元后保留了弱音，实际间隔 {(e.stop-e.start)*1000/SR:g} 毫秒。"
            )
    r = dict(
        version="W65",
        source="text",
        text=script.text,
        script=script.annotated,
        original_script=text,
        voice=identity,
        seed=int(a.plan.seed),
        amount=s.amount,
        mode=mode,
        timing=timing,
        accent=s.accent,
        address="event",
        style=vars(style).copy(),
        sample_rate=SR,
        frames=len(result.y),
        units=units,
        rests=[e.log() for e in result.events],
        lengths=take.lengths(units, s.literal, t.explicit),
        gesture_lengths=list(t.automatic),
        inserted_breaks=list(script.inserted),
        explicit=list(script.explicit),
        sha256=pcm_hash(result.y),
        notice=notice,
    )
    clean()
    return perform.Performance(result.y, r, s.score.state)


def speak(
    a,
    script,
    req,
    *,
    identity,
    text,
    amount=1.0,
    mode="auto",
    timing="shared",
    state=None,
    accent="protected",
    style=Style(),
    strict=False,
):
    s = prepare(a, script, req, amount=amount, accent=accent, state=state)
    t = stage(a, s, style)
    _, result = emit(s, t, strict)
    return output(
        a, s, t, result, identity=identity, text=text, style=style, mode=mode, timing=timing
    )


class Actor(perform.Actor):
    def speak(
        self,
        text,
        *,
        seed=6391,
        amount=1.0,
        mode="auto",
        timing="shared",
        strict=False,
        state=None,
        accent="protected",
        style=Style(),
    ):
        p, req = timed.parse(text, mode, timing)
        a = self.base(p.text, seed)
        return speak(
            a,
            p,
            req,
            identity=self.identity,
            text=text,
            amount=amount,
            mode=mode,
            timing=timing,
            strict=strict,
            state=state,
            accent=accent,
            style=style,
        )


def main():
    p = perform.options()
    p.description = __doc__
    p.add_argument(
        "--intent",
        choices=INTENTS,
        default="phrase",
        help="off 关闭动作（收尾另控），direct 使用原动作，phrase 使用整句起伏",
    )
    p.add_argument(
        "--ending",
        choices=ENDINGS,
        default="free",
        help="keep 原收尾，carry 在分句内调配，free 局部保留振动",
    )
    p.add_argument(
        "--strength", type=float, default=1.0, help="说话动作倍率 0–1.5，0 关闭附加动作和收尾调节"
    )
    p.add_argument(
        "--no-pace", action="store_true", help="保留 W61 时钟和手写长度，不增加动作带来的时长变化"
    )
    p.add_argument("--accent", choices=("full", "protected"), default="protected")
    args = p.parse_args()
    try:
        style = Style(args.intent, args.ending, not args.no_pace, args.strength)
        result = Actor(args.reference).speak(
            args.text,
            seed=args.seed,
            amount=args.amount,
            mode=args.mode,
            timing=args.timing,
            strict=args.strict,
            accent=args.accent,
            style=style,
        )
        dest = args.out or st.DEST / "renders" / (
            "take-" + result.receipt["sha256"][:16] + ".wav"
        )
        saved = result.save(dest, args.receipt)
        print(
            json.dumps(
                dict(**saved, style=vars(style), lengths=result.receipt["lengths"]),
                ensure_ascii=False,
            )
        )
    except (ValueError, OSError) as err:
        p.error(str(err))


if __name__ == "__main__":
    main()
