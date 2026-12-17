"""Text-only changes in diction and phrasing. All durations are in 5 ms ticks."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..register_study import channels
from . import actuation as ac, performance as pf, recite, gesture as gs, chain
from . import cross, features as ft, landmarks as lm

RATE = 0.14
ARMS = (
    "plan",
    "pitch",
    "clear",
    "firm",
    "hint",
    "diction",
    "constant",
    "rotate",
    "broad",
    "slow",
)


def spans(words):
    start = 0
    for i, w in enumerate(words):
        if w["punctuation"] or i == len(words) - 1:
            yield slice(start, i + 1)
            start = i + 1


def distribute(weights, extra):
    """Nonnegative extra time, bounded by 70% per frame, with exact total budget."""
    if not np.all(weights > 0) or not 0 <= extra <= len(weights) * 0.5:
        raise ValueError("Invalid speech budget")
    out = np.zeros_like(weights, dtype=float)
    free = weights > 0
    while np.any(free):
        w = weights[free]
        out[free] = w * ((extra - out[~free].sum()) / w.sum())
        hit = free & (out > 0.70)
        if not np.any(hit):
            break
        out[hit] = 0.70
        free[hit] = False
    if not np.isclose(out.sum(), extra) or out.min() < -1e-9:
        raise ValueError("Budget did not close")
    return out


def clock(item, words, mode, rate=RATE):
    """An integer budget per phrase. Pauses and silence outside segments never grow."""
    if mode not in ("constant", "rotate", "broad") or not 0 <= rate <= 0.28:
        raise ValueError("Unsupported tempo")
    t = item.spans
    c = item.src.control
    if len(t) != len(words) or np.any(t[1:, 0] < t[:-1, 2]):
        raise ValueError("Invalid segments")
    allocation = np.zeros(len(c.voiced))
    on = allocation.astype(bool)
    # Sustained voiced regions and word-final accents have room to unfold.
    # A small floor preserves frication. Do not extend an already opened /t/.
    for j, (w, (lo, mid, hi)) in enumerate(zip(words, t)):
        on[lo:hi] = True
        accent = 0.48 + 0.90 * float(channels.fade((w["strength"] + 0.49) / 0.99))
        accent += 0.24 * int(w["word_end"]) + 0.24 * int(
            bool(w["punctuation"]) or j == len(words) - 1
        )
        if w["light"]:
            accent *= 0.70
        allocation[lo:mid] = 0.08 if w["onset"] == "t" else 0.32 + 0.12 * accent
        u = (np.arange(hi - mid) + 0.5) / max(1, hi - mid)
        temporal = 0.72 + 0.62 * np.exp(-0.5 * ((u - 0.52) / 0.25) ** 2)
        allocation[mid:hi] = 0.18 + accent * temporal * (0.42 + 0.98 * c.voiced[mid:hi])
    allocation = gaussian_filter1d(allocation, 1.6, mode="nearest")
    ratio = np.ones_like(allocation)
    want = 0
    for s in spans(words):
        inside = np.flatnonzero(on[t[s][0, 0] : t[s][-1, 2]]) + t[s][0, 0]
        if not len(inside):
            continue
        extra = round(len(inside) * rate)
        w = allocation[inside]
        if mode == "constant":
            w = np.ones_like(w)
        elif mode == "rotate":
            w = np.roll(w, len(w) // 2)
        ratio[inside] += distribute(w, extra)
        want += extra
    if not np.allclose(ratio[~on], 1.0) or abs(np.sum(ratio - 1.0) - want) > 1e-6:
        raise ValueError("Timing budget drift")
    return ratio


def stretch(item, words, mode="broad", rate=RATE):
    s = clock(item, words, mode, rate)
    moved = pf.time(item.src, item.spans, s)
    if len(moved.pos) != round(s.sum()):
        raise ValueError("Timer drift")
    return replace(moved, pos=pf.interp(item.pos, moved.pos))


def base(a, which):
    if which == "plan":
        return pf.time(a.plan, a.stage.t)
    if which not in ARMS:
        raise ValueError("Unknown reading")
    source = (
        a.plan if which == "pitch" else cross.create(a, "split" if which == "firm" else "mix")
    )
    if which not in ("pitch", "clear", "firm"):
        g, y = ft.predict(a, "path")
        source = lm.apply(
            source, lm.expand(g, y), lm.support(a.plan, a.stage.t), volume=0.46, color=0.58
        )
    d = chain.infer(gs.inputs(a), "mode", seed=a.plan.seed)
    return ac.execute(
        a, d, replace(ac.NORMAL, duration=0.0, level=0.0, air=0.0, body=0.0), source
    )


def read(a, which="diction"):
    item = base(a, which)
    if which in ("plan", "pitch", "clear", "firm", "hint"):
        return item
    out = recite.release(item, a.words, "soft")
    if which == "diction":
        return out
    if which == "slow":
        return stretch(out, a.words, "broad", 0.24)
    return stretch(out, a.words, which)
