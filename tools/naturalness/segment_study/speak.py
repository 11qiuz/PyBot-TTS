"""W79 可选的塞音、韵内运动、收声保护和一声控制。沿用 W73 的表演与时间指令。"""

from __future__ import annotations

from dataclasses import dataclass, replace, asdict
from functools import partial
import json
import numpy as np
from ..c0_dynamics.control import HOP
from ..c0_dynamics.corpus import digest
from ..harmonic_study import performance as pf
from ..register_study import (
    register,
    calibrate,
    body,
    recital,
    performance as perf,
    expression,
    coherent,
)
from ..phrase_study import actor, player, respire, timeline, stage
from ..articulation_study import speak as previous, wordclock
from . import study as st, diction as dc, sustain

compile_line = previous.compile_line
PRESETS = {
    "off": dc.Options(),
    "basic": dc.Options(1.0, 0.64, 1.0),
    "core": dc.Options(1.0, 0.64, 1.0, 1.0),
    "read": dc.Options(1.0, 0.64, 1.0, 1.0, 0.62),
}


@dataclass(frozen=True)
class Diction:
    settings: dc.Options = dc.Options()
    units: tuple[int, ...] = ()

    def __post_init__(self):
        if not isinstance(self.settings, dc.Options) or not isinstance(self.units, tuple):
            raise TypeError("需要发音选项及一组字序号")
        if any(type(i) is not int or i < 1 for i in self.units) or len(set(self.units)) != len(
            self.units
        ):
            raise ValueError("字序号从 1 开始，不可重复")

    def indices(self, words):
        if self.units:
            if max(self.units) > len(words):
                raise ValueError("指定的字超出台词")
            return [j - 1 for j in sorted(self.units)]
        return previous.Diction().indices(words)


def preset(key="off", units=(), **strengths):
    if key not in PRESETS:
        raise ValueError("未知发音方式")
    return Diction(replace(PRESETS[key], **strengths), tuple(units))


def cost(a):
    """Recover the realized W20 contribution before any display-clock reassignment."""
    if not a.earlier:
        return None
    p = recital.BASE
    raw, e = a.earlier[1]
    v = register.apply(raw, calibrate.load("welt"))
    src = body.adjust(v, body.load("welt"), "split")
    first = perf.settle(src, a.words, a.stage.t, p)
    level = coherent.change(first, p.release * e.db)
    after = expression.apply(first, e, p.release, p.exhale)
    if any(
        not np.array_equal(getattr(after, key), getattr(a.stage.src, key))
        for key in ("magnitude_h", "magnitude_n")
    ):
        raise ValueError("收声估计与文字底座不一致")
    return sustain.release(first, level, after)


def articulate(plan, item, diction, expense, locked):
    ids = diction.indices(plan.plan.words)
    if not ids or not any(vars(diction.settings).values()):
        return item, dict(units=[], tone_priority=[])
    spans = np.searchsorted(item.pos, plan.spans - 0.5)
    t = replace(item, spans=spans)
    motion = tuple(pf.interp(field, item.pos) for field in plan.motion)
    c = (
        None
        if expense is None
        else sustain.Cost(pf.interp(expense.db, item.pos), pf.interp(expense.rotation, item.pos))
    )
    # Explicit lexical changes outrank automatic recovery of a weak first tone.
    words = [dict(w, tone=0) if k + 1 in locked else w for k, w in enumerate(plan.plan.words)]
    active = [
        k
        for k in ids
        if spans[k, 1] < spans[k, 2]
        and (words[k]["onset"] not in ("d", "t") or spans[k, 0] < spans[k, 1])
    ]
    u, details = dc.perform(
        t, words, active, diction.settings, center=plan.center, delta=motion, cost=c
    )
    old, new = t.src.control, u.src.control
    if not np.array_equal(new.voiced, old.voiced):
        raise ValueError("发音改变了清浊边界")
    keep = np.ones(len(old.voiced), bool)
    for i in details["lift"]:
        a, b = spans[i - 1, 1:]
        keep[a:b] = False
    if not np.array_equal(new.f0_hz[keep], old.f0_hz[keep]):
        raise ValueError("发音改变了其他字的音高")
    x = old.voiced[:-1] & old.voiced[1:]

    def leaps(q):
        return abs(np.diff(12.0 * np.log2(np.maximum(1.0, q.f0_hz))))[x]

    if np.any(leaps(new) > np.maximum(0.62, leaps(old)) + 1.0e-6):
        raise ValueError("发音引入基频跳变")
    log = dict(
        units=[int(k) + 1 for k in active],
        skipped=[int(k) + 1 for k in ids if k not in active],
        tone_priority=sorted(set(locked) & {k + 1 for k in ids}),
        **details,
    )
    return replace(u, spans=item.spans), log


def render(
    plan,
    diction,
    expense,
    script,
    req,
    *,
    identity,
    text,
    voice=player.Voice(),
    style=actor.Style(),
    amount=1.0,
    accent="protected",
    state=None,
    tones="off",
    marks=(),
    strict=False,
    mode="auto",
    timing="shared",
):
    a = plan.plan
    b = player.build(
        a,
        script,
        req,
        voice=voice,
        style=style,
        amount=amount,
        accent=accent,
        state=state,
        tones=tones,
        marks=marks,
    )
    s, t = b.session, b.passage
    locked = {m.unit for m in marks} | {x["unit"] for x in b.changes}
    updated, log = articulate(plan, t.item, diction, expense, locked)
    t = replace(t, item=updated)
    _, result = actor.emit(s, t, strict)
    q = actor.output(
        a, s, t, result, identity=identity, text=text, style=style, mode=mode, timing=timing
    )
    doc = q.receipt
    caught = []
    for event in b.field.events if b.field else ():
        p = doc["units"][event.unit - 1]
        pos = p["rime"] + (int(event.at) - int(t.item.spans[event.unit - 1, 1])) * HOP + HOP // 2
        if not p["rime"] <= pos < p["end"]:
            raise ValueError("收口位置无效")
        caught.append(
            dict(
                unit=event.unit,
                center=pos,
                width_ms=5.0 * event.width,
                strength=b.force * event.depth,
            )
        )
    for w, u in zip(a.words, doc["units"], strict=True):
        u["lexical_tone"] = int(w["lexical_tone"])
        u["initial_reading"] = w["pinyin"]
    for r in b.changes:
        if r["applied"]:
            doc["units"][r["unit"] - 1]["pronunciation"] = r["after"]
        else:
            doc["notice"].append(f'第 {r["unit"]} 字有声区过短，保留原字调。')
    doc.update(
        articulation=log,
        phonation=vars(voice).copy(),
        effective_depth=b.force,
        catches=caught,
        tones=tones,
        edits=b.changes,
        retained_pairs=b.retained,
    )
    return q


class Actor(previous.Actor):
    """前端和 W73 共用，每次合成独立选择发音指令。"""

    def speak(self, text, *, seed=st.SEED, mode="auto", timing="shared", **opts):
        p, overrides = compile_line(text, mode, timing)
        plan, changes = self.prepare(p, overrides, seed)
        return perform(
            plan,
            p,
            identity=self.identity,
            resonance=self.resonance if p.cues else None,
            changes=changes,
            **opts,
        )


def perform(
    plan,
    p,
    *,
    identity,
    resonance=None,
    diction=Diction(),
    changes=(),
    amount=1.0,
    style=actor.Style(),
    accent="protected",
    state=None,
    voice=player.Voice(core="global"),
    tones="off",
    marks=(),
    clock="fixed",
    word_clock="native",
    air="flow",
    strict=False,
):
    if clock not in ("threshold", "fixed") or air not in respire.MODES:
        raise ValueError("时钟或呼吸模型无效")
    if p.cues and resonance is None:
        raise ValueError("发声事件缺少本人声线")
    expense = (
        cost(plan.plan) if diction.settings.support and diction.indices(plan.plan.words) else None
    )
    plan, changes_of_time = wordclock.move(plan, p, word_clock)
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
    q = render(
        plan,
        diction,
        expense,
        p.speech,
        p.lengths,
        voice=voice,
        tones=tones,
        marks=(*marks, *p.tones),
        **flags,
    )
    if clock == "fixed":
        anchor = actor.speak(plan.plan, p.speech, p.lengths, **flags)
        q = timeline.align(q, anchor)
    out = timeline.insert(q, p, resonance, emitter=partial(respire.emit, mode=air), strict=strict)
    out.receipt.update(
        version="W79",
        breath_model=air,
        reference_clock=clock,
        word_clock=word_clock,
        initial_silence=changes_of_time,
        diction=dict(settings=asdict(diction.settings), units=list(diction.units)),
        readings=list(changes),
    )
    return out


def main():
    parser = stage.arguments()
    parser.description = __doc__
    parser.set_defaults(clock="fixed")
    parser.add_argument(
        "--word-clock",
        choices=("native", "onset"),
        default="native",
        help="onset 可把上一停顿与字头重叠的安静闭塞分给停顿，至少保留爆破前 20 ms",
    )
    parser.add_argument(
        "--clarity",
        choices=tuple(PRESETS),
        default="off",
        help="默认关闭。basic 加发音运动与塞音，core 加收声保护，read 再照顾偏低的一声。默认范围为 t/d 加 ian/ie",
    )
    parser.add_argument(
        "--unit",
        type=int,
        action="append",
        default=[],
        help="只作用于指定字，按发音顺序从 1 数，可重复使用。指定其他音节属探索",
    )
    for name, note in (
        ("motion", "韵内相对运动"),
        ("aspiration", "t 送气"),
        ("stop", "弱 d 闭塞与短释放"),
        ("support", "Welt 收声保护"),
        ("first", "低一声修正"),
    ):
        parser.add_argument("--" + name, type=float, help=note + "，0 到 1，覆盖预设")
    args = parser.parse_args()
    try:
        scales = {k: getattr(args, k) for k in vars(dc.Options()) if getattr(args, k) is not None}
        d = preset(args.clarity, args.unit, **scales)
        q = Actor(args.reference).speak(
            args.text, diction=d, word_clock=args.word_clock, **stage.options(args)
        )
        if args.out is None:
            key = digest(json.dumps(q.receipt, sort_keys=True))[:8]
            args.out = (
                st.DEST / "renders" / ("voice-" + q.receipt["sha256"][:14] + "-" + key + ".wav")
            )
            args.out.parent.mkdir(parents=True, exist_ok=True)
            if args.receipt is None:
                args.receipt = args.out.with_suffix(".json")
        stage.save(q, args)
    except (ValueError, OSError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
