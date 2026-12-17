"""W60. Mandarin phrase, syllable or rime duration instructions."""

from __future__ import annotations
from dataclasses import replace
from decimal import Decimal
import re
import numpy as np
from ..harmonic_study import performance as pf
from . import score, pause_plan, articulation as ar, acting, focus

TIME = re.compile(
    r"^(时长|字长|韵长|span|syllable|rime)\s*(?:[=：:]\s*)?(\d+(?:\.\d+)?|\.\d+)\s*(ms|s|秒|毫秒)$",
    re.I,
)


def parse(text, mode="auto", timing="shared"):
    if not isinstance(text, str):
        raise ValueError("需要台词")
    seq = []
    pos = count = 0
    opened = None
    req = []
    for token in score.script._TOKEN.finditer(text):
        s = text[pos : token.start()]
        seq.append(s)
        pos = token.end()
        count += sum(bool(score.script._HAN.fullmatch(c)) or "0" <= c <= "9" for c in s)
        directive = (token[1] or token[2] or "").strip().lower()
        m = TIME.fullmatch(directive)
        if directive in ("/时长", "/span"):
            if opened is None:
                raise ValueError("缺少时长起点")
            first, frames = opened
            req.append(ar.Length(first, count, frames))
            opened = None
        elif m:
            if opened is not None:
                raise ValueError("不能在时长区间内嵌套时间长度")
            ms = Decimal(m[2]) * (1 if m[3] in ("ms", "毫秒") else 1000)
            steps = ms / ar.MS
            if steps != int(steps):
                raise ValueError("发音长度按 5 毫秒一帧设置，例如 [字长 195ms]")
            if m[1] in ("时长", "span"):
                opened = (count, int(steps))
            else:
                req.append(ar.Length(count, count + 1, int(steps), m[1] in ("韵长", "rime")))
        else:
            seq.append(token[0])
    if opened is not None:
        raise ValueError("请在时长区间末尾加 [/时长]")
    seq.append(text[pos:])
    script = pause_plan.compile_script("".join(seq), mode, timing)
    breaks = [s for p in script.parts for s in p.breaks]
    last = 0
    for r in req:
        if r.end > len(breaks) or r.first < last:
            raise ValueError("时长位置超出正文或重叠")
        if any(breaks[r.first : r.end - 1]):
            raise ValueError("时长区间请放在同一段连续发音内，标点两侧可分别指定")
        last = r.end
    return script, tuple(req)


def transport(a, item, changed, g):
    """Preserve the mapping from the original Mandarin tone after a second warp.

    On each marked rime y-.70x was monotone in the base log pitch x.
    Interpolate that monotone function at the new x, instead of independently
    interpolating both time paths. Unchanged frames retain their exact values.
    """
    if not g.touched.any():
        return item
    old, new = item.src.control, changed.src.control
    basic = a.plan.control.f0_hz

    def st(f):
        return 12.0 * np.log2(np.maximum(f, 1.0) / 102.0)

    before = st(pf.interp(basic, item.pos))
    after = st(pf.interp(basic, changed.pos))
    delta = st(old.f0_hz) - 0.7 * before
    y = st(new.f0_hz)
    move = np.zeros_like(after)
    for word, (_, i, j), (_, b, e) in zip(a.words, item.spans, g.spans, strict=True):
        take = np.flatnonzero(g.touched[b:e] & new.voiced[b:e]) + b
        if not len(take) or word["tone"] not in (1, 2, 3, 4):
            continue
        ix = np.flatnonzero(old.voiced[i:j]) + i
        ix = ix[np.argsort(before[ix], kind="stable")]
        if not len(ix) or np.any(np.diff(delta[ix]) < -1.0e-6):
            raise ValueError("原表演未满足字调条件")
        pred = 0.7 * after[take] + np.interp(
            after[take], before[ix], np.maximum.accumulate(delta[ix])
        )
        move[take] = pred - y[take]
    move[np.abs(move) < 1.0e-10] = 0.0
    if not np.any(move):
        return changed
    v = acting.retune(changed.src, move)
    same = ~g.touched
    for k in ("magnitude_h", "magnitude_n"):
        getattr(v, k)[same] = getattr(changed.src, k)[same]
    return replace(changed, src=v)


def perform(a, script, req=(), *, amount=1.0, state=None, accent="full"):
    if accent not in ("full", "protected"):
        raise ValueError("Unknown focus treatment")
    if accent == "protected" and any(m.focus for m in script.marks):
        r = focus.prepare(a, script.parts, amount=amount, state=state)
        item = focus.render(a, r, accent)
        after = r.plan.state
    else:
        # Keep the parsed initial mode and the original neutral shortcut.
        r = score.plan(a, script.parts, state)
        if all(
            m.direction.styles == ("neutral",) and not m.focus and not m.direction.action
            for m in script.marks
        ):
            amount = 0.0
        item = acting.command(a, r, amount=amount)
        after = r.state
    if not req:
        return item, after, ()
    g = ar.plan(item, req)
    edited = transport(a, item, ar.warp(item, g), g)
    ar.verify(item, edited, g)
    return edited, after, g.logs
