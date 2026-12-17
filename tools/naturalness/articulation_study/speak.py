"""把读音选择、清晰度、字调与 W68 表演指令分开控制。"""

from __future__ import annotations
from dataclasses import dataclass, replace, asdict
from functools import partial
import json
import numpy as np
from ..c0_dynamics.control import HOP
from ..c0_dynamics.corpus import digest
from ..harmonic_study import performance as pf
from ..phrase_study import actor, player, cues, respire, timeline, stage
from . import reading, threadclock, spell, wordclock, study as st


@dataclass(frozen=True)
class Diction:
    motion: str = "base"
    strength: float = 1.0
    release: float = 0.0
    scope: str = "dental"

    def __post_init__(self):
        if self.motion not in ("base", "follow", "free") or self.scope not in (
            "dental",
            "rime",
            "all",
        ):
            raise ValueError("发音控制模式无效")
        if not 0 <= self.strength <= 2 or not 0 <= self.release <= 1:
            raise ValueError("频谱运动为 0 到 2，送气为 0 到 1")

    @property
    def active(self):
        return bool(self.release or (self.motion != "base" and self.strength))

    def indices(self, words):
        return [
            i
            for i, w in enumerate(words)
            if self.scope == "all"
            or (w["rime"] in ("ian", "ie") and (self.scope == "rime" or w["onset"] in ("t", "d")))
        ]


def articulate(plan, item, diction):
    orig = item.spans
    ids = diction.indices(plan.plan.words)
    units = []
    if not ids or not diction.active:
        return item, dict(units=[], stops=[])
    real = np.searchsorted(item.pos, plan.spans - 0.5)
    t = replace(item, spans=real)
    delta = tuple(pf.interp(field, item.pos) for field in plan.motion)
    result, units, changes = spell.edit(
        t,
        plan.plan.words,
        delta,
        ids,
        motion=diction.motion,
        strength=diction.strength,
        release=diction.release,
    )
    for k in ("f0_hz", "voiced"):
        if not np.array_equal(getattr(item.src.control, k), getattr(result.src.control, k)):
            raise ValueError("发音控制不应改变音高或清浊")
    return replace(result, spans=orig), dict(units=[i + 1 for i in units], stops=changes)


def render(
    plan,
    diction,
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
    updated, log = articulate(plan, t.item, diction)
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


def compile_line(text, mode="auto", timing="shared"):
    line, overrides = reading.extract(text)
    p = cues.compile_line(line, mode, timing)
    if {k.unit for k in overrides} & {k.unit for k in p.tones}:
        raise ValueError("同一个字请只指定读音或字调其中一项")
    return replace(p, original=text), overrides


class Actor(stage.Actor):
    """Reuse one enrollment. An override belongs to one request only."""

    def __init__(self, references=()):
        super().__init__(references)
        if self.cloner is None:
            from ..cyber_r52.render import Voices

            self.reader = Voices()

    def prepare(self, p, overrides, seed):
        with reading.override(self, overrides) as pin:
            plan = threadclock.read(self, p.speech.text, seed)
            changes = pin.changes if pin else []
        return plan, changes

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
        version="W73",
        breath_model=air,
        reference_clock=clock,
        word_clock=word_clock,
        initial_silence=changes_of_time,
        diction=asdict(diction),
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
        "--motion",
        choices=("base", "free", "follow"),
        default="base",
        help="韵内频谱运动。follow 用当前文字的中性运动作参照",
    )
    parser.add_argument("--motion-strength", type=float, default=1.0, help="运动幅度，0 至 2")
    parser.add_argument(
        "--release", type=float, default=0.0, help="t 的送气控制，0 至 1，不新增时间"
    )
    parser.add_argument(
        "--scope",
        choices=("dental", "rime", "all"),
        default="dental",
        help="dental 限定 t/d 加 ian/ie。rime 扩到全部 ian/ie，all 扩到全句，后两者属诊断",
    )
    args = parser.parse_args()
    try:
        d = Diction(args.motion, args.motion_strength, args.release, args.scope)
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
