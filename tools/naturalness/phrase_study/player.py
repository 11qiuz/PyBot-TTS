"""W67. Add phonation and explicit surface tones to the clocked W65 actor."""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from ..c0_dynamics.control import HOP
from ..register_study import scripts
from ..harmonic_study import mixture, say
from ..source_study import delivery, timed, speakers
from . import actor, states, comb, lexical


@dataclass(frozen=True)
class Voice:
    """Additional effort. Suppression and calls are different script states."""

    depth: float = 1.0
    source: str = "bounded"
    core: str = "off"

    def __post_init__(self):
        if (
            not 0.0 <= self.depth <= 1.5
            or self.source not in ("off", "bounded", "drive", "no_break")
            or self.core not in ("off", "global", "low", "flat")
        ):
            raise ValueError("发声强度或方式无效")


@dataclass(frozen=True)
class Work:
    session: object
    passage: object
    field: object
    changes: list
    retained: int
    force: float


def build(
    a,
    script,
    req,
    *,
    voice=Voice(),
    style=actor.Style(),
    amount=1.0,
    accent="protected",
    state=None,
    tones="off",
    marks=(),
):
    s = actor.prepare(a, script, req, amount=amount, accent=accent, state=state)
    t = actor.stage(a, s, style)
    q, x = states.apply(a, s, t, voice.depth, component=voice.source)
    force = min(1.5, voice.depth * s.amount) if x is not None else 0.0
    item = comb.adjust(q.item, x, force, voice.core)
    bad, _ = delivery.verify_tone(a.plan, item, a.words)
    if bad:
        raise ValueError("发声状态损坏原字调")
    adjusted, edits = lexical.revise(a, item, a.words, tones, marks)
    mask = {e["unit"] for e in edits if e["applied"]}
    untargeted = [dict(w, tone=0) if i in mask else w for i, w in enumerate(a.words, 1)]
    bad, n = delivery.verify_tone(a.plan, adjusted, untargeted)
    if bad:
        raise ValueError("发音改动影响了其他字")
    before = t.item.src.control
    after = adjusted.src.control
    k = before.voiced[:-1] & before.voiced[1:]

    def step(c):
        return abs(np.diff(12.0 * np.log2(np.maximum(1.0, c.f0_hz))))[k]

    if np.any(step(after) > np.maximum(0.62, step(before)) + 1e-6):
        raise ValueError("附加状态在相邻帧产生过大的跳变")
    return Work(s, replace(q, item=adjusted), x, edits, n, force)


def render(
    a,
    script,
    req,
    *,
    identity,
    text,
    voice=Voice(),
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
    b = build(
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
        version="W67",
        phonation=vars(voice).copy(),
        effective_depth=b.force,
        catches=caught,
        tones=tones,
        edits=b.changes,
        retained_pairs=b.retained,
    )
    return q


class Actor(actor.Actor):
    """Reuse a text planner and local enrolment. No audio bound to a script."""

    def __init__(self, references=()):
        super().__init__(references)
        self.reader = say.planner() if self.cloner is None else None

    def base(self, text, seed):
        if type(seed) is not int or not 2026 <= seed < 2**31:
            raise ValueError("需要 2026 至 2147483647 之间的整数种子")
        if self.cloner is None:
            from ..cyber_r52.render import MandarinCloner

            c, w, t = scripts.from_text(text, seed, self.reader)
            planner = self.reader.engines[MandarinCloner]._planner
            words = lexical.underlying(w, planner.plan(text).units)
            return mixture.setup(c, seed, words, t)
        (c, _, w, t), _ = speakers.native(self.cloner, self.voice, text, seed)
        words = lexical.underlying(w, self.cloner._planner.plan(text).units)
        return speakers.setup((c, seed, words, t))

    def speak(self, text, *, seed=6391, mode="auto", timing="shared", **options):
        script, req = timed.parse(text, mode, timing)
        a = self.base(script.text, seed)
        return render(
            a, script, req, identity=self.identity, text=text, mode=mode, timing=timing, **options
        )
