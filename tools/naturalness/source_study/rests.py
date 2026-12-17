"""Sample-exact rests on a freshly generated performance.

The only public synthesis input is a Reading of real-valued controls. Silence
editing is the final write step of one deterministic render. No recording or
waveform file is accepted. Events are indexed by spoken unit, independent of
the language or notation of the front-end.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
from ..c0_dynamics.control import SR, HOP
from ..register_study import pressure
from ..harmonic_study import examples as ex, mixture as m
from .pause_plan import Rest

THRESHOLD = -42.0


@dataclass(frozen=True)
class Slot:
    after: int
    want: int
    left: int
    right: int
    enter: int
    leave: int

    @property
    def held(self):
        return self.enter - self.left + self.right - self.leave

    @property
    def length(self):
        return max(self.held, self.want)


@dataclass(frozen=True)
class Event:
    after: int
    requested: int
    start: int
    stop: int
    old_start: int
    old_stop: int
    edit_start: int
    edit_stop: int
    removed: int

    def log(self):
        return dict(
            **asdict(self),
            milliseconds=(self.stop - self.start) * 1000.0 / SR,
            requested_ms=self.requested * 1000.0 / SR,
        )


@dataclass(frozen=True)
class Result:
    y: np.ndarray
    events: tuple


def frame_rms(y, count):
    n = count * HOP
    a = np.pad(np.asarray(y[:n], float), (0, max(0, n - len(y))))
    return np.sqrt(np.mean(a.reshape(count, HOP) ** 2, axis=1))


def _locate(item, y, requests):
    c = item.src.control
    t = item.spans
    v = c.voiced
    if not all(isinstance(r, Rest) for r in requests) or len(
        set(q.after for q in requests)
    ) != len(requests):
        raise ValueError("Duplicate or invalid pause")
    if not len(t) or np.any(np.diff(t.ravel()) < 0):
        raise ValueError("Invalid syllable timing")
    # Only very quiet, unvoiced frames entirely outside onset and rime are editable.
    rms = frame_rms(y, len(v))
    quiet = rms <= 10.0 ** (THRESHOLD / 20.0)
    predicted = pressure.db(m.power(item.src))
    guard = (~v) & quiet & (predicted < np.percentile(predicted, 90.0) - 28.0)
    slots = []
    for r in sorted(requests):
        i = r.after
        if i > len(t):
            raise ValueError("Pause past end of speech")
        if i in (0, len(t)):
            k = len(y) if i else 0
            slots.append(Slot(i, r.samples, k, k, k, k))
            continue
        a, b = int(t[i - 1, 2]), int(t[i, 0])
        runs = np.flatnonzero(np.diff(np.r_[False, guard[a:b], False])).reshape(-1, 2) + a
        if not len(runs):
            raise ValueError(f"第 {i} 个音节后没有独立静段，请在此处加标点")
        u, w = max(runs, key=lambda z: z[1] - z[0])
        lo, hi = int(u), int(w)
        # Count nearby below-threshold time, including any quiet shoulders
        # which are part of the articulation and must never be removed.
        while lo > int(t[i - 1, 1]) and quiet[lo - 1]:
            lo -= 1
        while hi < max(int(t[i, 1]), b) and quiet[hi]:
            hi += 1
        slot = Slot(i, r.samples, lo * HOP, hi * HOP, int(u) * HOP, int(w) * HOP)
        if (
            slot.enter >= slot.leave
            or slot.leave > len(y)
            or (slots and slots[-1].right > slot.left)
        ):
            raise ValueError("Overlapping or empty rest")
        slots.append(slot)
    return slots


def _fill(old, n):
    # Keep up to 6 ms of newly synthesized quiet bed at either edge.
    # Interior samples are digital silence. The pass-through branch is exact.
    if len(old) == n:
        return old
    y = np.zeros(n, dtype=old.dtype)
    k = min(round(0.006 * SR), len(old) // 2, n // 2)
    if k > 0:
        fade = np.cos(np.linspace(0.0, np.pi / 2, k)) ** 2
        y[:k] = old[:k] * fade
        y[-k:] = old[-k:] * fade[::-1]
    return y


def _write(y, slots, strict):
    offset = last = 0
    pieces = []
    events = []
    for s in slots:
        if strict and s.want < s.held:
            raise ValueError(
                f"第 {s.after} 个音节后受保护的弱音占 {s.held*1000/SR:g} 毫秒，"
                f"短于此值会侵入发音，请加长停顿或选用保留弱音模式"
            )
        width = s.length - s.held
        pieces.append(y[last : s.enter])
        pieces.append(_fill(y[s.enter : s.leave], width))
        at = s.left + offset
        start = s.enter + offset
        events.append(
            Event(
                s.after,
                s.want,
                at,
                at + s.length,
                s.left,
                s.right,
                start,
                start + width,
                s.leave - s.enter,
            )
        )
        last = s.leave
        offset += s.length - (s.right - s.left)
    pieces.append(y[last:])
    out = np.concatenate(pieces) if slots else y
    verify(y, out, events)
    return Result(out, tuple(events))


def verify(before, after, events):
    # Validate identity of every unedited sample, regardless of the new offsets.
    x = y = 0
    for e in events:
        n = e.edit_start - y
        if n < 0 or not np.array_equal(before[x : x + n], after[y : y + n]):
            raise ValueError("A pause edit changed adjacent speech")
        x += n + e.removed
        y = e.edit_stop
    if not np.array_equal(before[x:], after[y:]):
        raise ValueError("Changed release")


def render(item, requests, *, strict=True):
    y = ex.render(item.src)
    return _write(y, _locate(item, y, tuple(requests)), strict)
