"""Small, time-aligned pitch bends from the two TRAIN gestures of a reading.

One gesture carries the intended surface tone. The other is the articulation
that was actually selected. Their slow pitch curves need not agree. In
particular, neither gesture can override a planned lexical tone here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from tools.naturalness.zh_p9_clone.articulation import rime

from . import _dialogue_plan as flow
from ._contour import limit, rms_db, semitones
from ._reading import _CONFIG, _SELECTION


@dataclass(frozen=True)
class Gesture:
    bend: np.ndarray
    energy: np.ndarray
    breath: np.ndarray
    noise: np.ndarray
    duration: np.ndarray


def smooth(x, sigma):
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest")


def _reject_glitches(pitch):
    center = median_filter(pitch, size=3, mode="nearest")
    return center + limit(pitch - center, 1.24)


def _pitch_detail(tone, phone, planned):
    tone = _reject_glitches(tone)
    phone = _reject_glitches(phone)

    def turn(x):
        return smooth(x, 1.38) - smooth(x, 5.44)

    a, b, baseline = map(turn, (tone, phone, planned))
    agreement = np.exp(-0.57 * smooth(abs(a - b), 3.05))
    fast = tone - smooth(tone, 2.36)
    local = phone - smooth(phone, 2.2)
    # The very short articulation-linked fluctuation survives even in a
    # different tone. A broader bend requires agreement between both donors.
    return limit(fast + 0.44 * (a - baseline), 1.41) + 0.82 * limit(
        (1.0 + 0.31 * agreement) * local + 0.44 * (b - baseline) * agreement, 1.07
    )


def gestures(events, reading, rate=1.0):
    """Revisit the selected controls before pitch transfer and level matching."""
    c = reading.control
    planned = semitones(c)
    tone = planned.copy()
    phone = planned.copy()
    level = rms_db(c.log_env)
    voice = c.voiced.copy()
    noise = c.bap.copy()
    gate = c.voiced.astype(float)
    duration = np.ones(len(voice))
    selection = replace(_SELECTION, level=0.17, lanczos=0.98)
    for i, (word, (a, m, b)) in enumerate(zip(reading.units, reading.spans, strict=True)):
        voiced, _, pitch, _ = flow.grid(events, reading, i, _CONFIG)
        tone[a:b] = pitch
        gate[a:b] = voiced
        if "onset_from" in word:
            # A substituted onset has a different time map.
            continue
        join = word["join"]
        frames, split, _ = rime(events.v, word, join, selection, 0.93 * rate)
        if len(frames) != b - a or split != m - a:
            continue
        voice[a:b] = frames[:, 0] > 61.0
        voiced_at = np.flatnonzero(voice[a:b])
        phone[voiced_at + a] = 12.0 * np.log2(frames[voiced_at, 0] / 238.0)
        level[a:b] = frames[:, 1]
        noise[a:b] = frames[:, 2:8]

        def length(token):
            return int(token["end"]) - int(token["start"]) - int(token["split"])

        left, right = events.v.tokens[join.head], events.v.tokens[join.tail]
        natural = length(left) * join.incoming + length(right) * (1.0 - join.outgoing)
        if m > a:
            duration[a:m] = np.clip(left["split"] / (rate * (m - a)), 0.76, 1.28)
        if b > m:
            duration[m:b] = np.clip(natural / (rate * (b - m)), 0.62, 1.44)
    idx = np.flatnonzero(voice)
    if len(idx):
        phone = np.interp(np.arange(len(voice)), idx, phone[idx])
    return Gesture(_pitch_detail(tone, phone, planned), level, 1.0 - gate, noise, duration)
