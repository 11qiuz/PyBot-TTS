"""Output sample coordinates for generated speech, quiet intervals and cues."""

from __future__ import annotations
import copy
from dataclasses import replace
import numpy as np
from ..c0_dynamics.control import SR
from ..c0_dynamics.public import pcm_hash
from ..register_study.playlist import active
from ..source_study import rests
from . import breath


def finish(q, doc, y, edits):
    """An edit after i units moves unit i+1 and later, never its own vowel."""

    def offset(i):
        return sum(change for k, change in edits.items() if k < i)

    for i, u in enumerate(doc["units"], 1):
        for k in ("start", "rime", "end"):
            u[k] += offset(i)
        if not (0 <= u["start"] <= u["rime"] <= u["end"] <= len(y)):
            raise ValueError("Invalid articulation clock")
    for r in doc["lengths"]:
        r["start"] += offset(r["first"])
        r["end"] += offset(r["last"])
        if r["end"] - r["start"] != r["target_ms"] * 24:
            raise ValueError("Duration changed")
    for r in doc["catches"]:
        r["center"] += offset(r["unit"])
    if len(y) != len(q.audio) + sum(edits.values()):
        raise ValueError("Timing drift")
    doc.update(sha256=pcm_hash(y), frames=len(y))
    return replace(q, audio=y, receipt=doc)


def align(q, anchor):
    """Freeze the W65 clock. Never cut active sound to meet a deadline.

    The reference defines coordinates, not a sound source. Resizing takes
    place inside the generated branch's own safe unvoiced editing interval.
    """
    doc = copy.deepcopy(q.receipt)
    old = anchor.receipt
    if doc["text"] != old["text"] or doc["seed"] != old["seed"] or doc["voice"] != old["voice"]:
        raise ValueError("Clock reference from incompatible speech")
    pieces = []
    edits = {}
    last = shift = 0
    for r, b in zip(doc["rests"], old["rests"], strict=True):
        i = r["after"]
        if (i, r["requested"]) != (b["after"], b["requested"]) or any(
            k["stop"] - k["start"] != k["requested"] for k in (r, b)
        ):
            raise ValueError("绝对时间锁定需要可完整保留的同一组停顿")
        change = (r["old_stop"] - r["old_start"]) - (b["old_stop"] - b["old_start"])
        a, z = r["edit_start"], r["edit_stop"]
        width = z - a + change
        if width < 0:
            raise ValueError(f"第 {i} 个单元后没有足够的安全静区用于对齐")
        pieces.extend((q.audio[last:a], rests._fill(q.audio[a:z], width)))
        last = z
        r.update(
            edit_start=a + shift,
            edit_stop=z + shift + change,
            detected_start=r["start"] + shift,
            detected_stop=r["stop"] + shift + change,
            start=b["start"],
            stop=b["stop"],
            clock_adjustment=change,
        )
        edits[i] = change
        shift += change
    pieces.append(q.audio[last:])
    doc["clock"] = "W65"
    out = finish(q, doc, np.concatenate(pieces), edits)
    fields = ("start", "rime", "end")
    if len(out.audio) != old["frames"] or any(
        any(u[k] != w[k] for k in fields) for u, w in zip(doc["units"], old["units"], strict=True)
    ):
        raise ValueError("原发音时钟不兼容，不能仅靠静区对齐")
    return out


def insert(q, plan, resonance, *, emitter=breath.emit, strict=False):
    """Events add time. No part of the requested silence is used for them."""
    doc = copy.deepcopy(q.receipt)
    doc.update(version="W68", events=[], automatic_gaps=list(plan.automatic))
    doc.setdefault("clock", "threshold")
    if plan.automatic:
        doc["notice"].append("事件处新增了标点停顿，位置在 automatic_gaps 中。")
    if not plan.cues:
        return replace(q, receipt=doc)
    slots = {c.after: c for c in plan.cues}
    rests_by = {r["after"]: r for r in doc["rests"]}
    stops = sorted(set(slots) | set(rests_by))
    n = len(doc["units"])
    signal = active(np.asarray(q.audio, float))
    edits = {}
    offset = last = 0
    pieces = []
    for i in stops:
        c = slots.get(i)
        r = rests_by.get(i)
        if r:
            start, stop = r["start"], r["stop"]
            for k in (
                "start",
                "stop",
                "edit_start",
                "edit_stop",
                "detected_start",
                "detected_stop",
            ):
                if k in r:
                    r[k] += offset
        elif i in (0, n):
            start = stop = len(q.audio) if i else 0
        else:
            raise ValueError("事件处缺少停顿")
        if c is None:
            continue
        length = stop - start
        low = max(0, r["edit_start"] - offset - start) if r else 0
        high = min(length, r["edit_stop"] - offset - start) if r else 0
        if low > high:
            raise ValueError("无可用的安全静区")
        if not c.at:
            share = 0.68 if c.events[0].kind in ("breath", "refill", "gasp", "catch") else 0.45
            at = (round(length * share),) * len(c.events)
        else:
            at = c.at
        # Protect consonants and weak releases. Whole-pause instructions
        # adjacent to a cue may require moving it inside the silent window.
        adjusted = tuple(min(high, max(low, t)) for t in at)
        if c.manual and adjusted != at:
            if strict:
                raise ValueError(f"第 {i} 个单元后指定事件会侵入发音，请延长相邻的停顿")
            doc["notice"].append(
                f"第 {i} 个单元后保留原有弱音，事件位置已移至安全静区，静默总长不变。"
            )
        cursor = start + offset
        quiet = []
        added = 0
        for j, (tick, source, event) in enumerate(zip(adjusted, at, c.events, strict=True)):
            position = start + tick
            if position < last:
                raise ValueError("非言语事件时间倒置")
            idx = breath.address(doc["seed"], i, j, event.kind)
            y = emitter(resonance, event, idx, signal)
            if len(y) != event.ms * 24 or y[0] or y[-1] or not np.isfinite(y).all():
                raise ValueError("事件时长或边缘错误")
            pieces.extend((q.audio[last:position], y))
            last = position
            begin = position + offset
            end = begin + len(y)
            quiet.append([cursor, begin])
            doc["events"].append(
                dict(
                    **vars(event),
                    after=i,
                    ordinal=j,
                    seed=idx,
                    start=begin,
                    end=end,
                    requested_offset=source,
                    quiet_before=tick,
                    sha256=pcm_hash(y),
                )
            )
            cursor = end
            added += len(y)
            offset += len(y)
        quiet.append([cursor, stop + offset])
        if any(a > b for a, b in quiet) or sum(b - a for a, b in quiet) != length:
            raise ValueError("静默时长已改变")
        if r:
            r["stop"] += added
            r["edit_stop"] += added
            if "detected_stop" in r:
                r["detected_stop"] += added
            r.update(quiet=quiet, event_samples=added, span_ms=1000 * (length + added) / SR)
        edits[i] = added
    pieces.append(q.audio[last:])
    y = np.concatenate(pieces)
    x = last = 0
    for e in doc["events"]:
        width = e["start"] - last
        if width < 0 or not np.array_equal(y[last : e["start"]], q.audio[x : x + width]):
            raise ValueError("事件改变了正文")
        last = e["end"]
        x += width
    if not np.array_equal(y[last:], q.audio[x:]):
        raise ValueError("事件改变了收尾")
    return finish(q, doc, y, edits)
