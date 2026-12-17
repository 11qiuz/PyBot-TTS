"""Independent controls for fixed-clock stop release and voiced rime motion."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from ..register_study import aspirate
from . import bend


def pronounce(item, words, indices, *, level=1.0):
    if not np.isfinite(level) or not 0.0 <= level <= 1.0:
        raise ValueError("送气强度应位于 0 至 1 之间")
    if not level:
        return item, []
    src = item.src
    changes = []
    for k in indices:
        if words[k]["onset"] != "t":
            continue
        site = aspirate.locate(src, words, item.spans, k)
        if site is None:
            continue
        a, j, b = map(int, item.spans[k])
        start = max(site.first, a)
        if not start < site.rise < site.last <= b:
            continue
        site = replace(site, first=start)
        # Take time only from the wholly aperiodic closure in this very onset.
        # Release decisions made upstream may already have provided enough air.
        delay = site.last - site.rise
        scale = min(1.0, max(0.0, (16 - delay) / 5.0)) * level
        if scale == 0:
            continue
        cue = aspirate.Cue(
            advance=int(round(5 * level)),
            drive=0.72 * scale,
            seal=6 * scale,
            color=0.75 * scale,
            aim=15,
        )
        left, right = aspirate.positions(site, cue)
        src, t = aspirate.apply(src, item.spans, site, cue)
        if (
            not np.array_equal(t, item.spans)
            or not np.array_equal(src.control.voiced, item.src.control.voiced)
            or not np.array_equal(src.control.f0_hz, item.src.control.f0_hz)
        ):
            raise ValueError("Stop altered timing or pitch")
        changes.append(
            dict(
                unit=int(k) + 1,
                before_ms=int(5 * delay),
                after_ms=5 * len(right),
                closure_ms=5 * len(left),
                strength=float(scale),
            )
        )
    return replace(item, src=src), changes


def edit(t, words, delta, ids, *, motion="follow", strength=1.0, release=0.0, limit=6.0):
    ids = tuple(ids)
    if len(set(ids)) != len(ids) or any(i < 0 or i >= len(words) for i in ids):
        raise ValueError("发音单元无效")
    out, changes = pronounce(t, words, ids, level=release)
    if motion == "base":
        return out, [], changes
    field, used = bend.shape(t, ids, delta, motion, strength, limit)
    return bend.apply(out, field), used, changes
