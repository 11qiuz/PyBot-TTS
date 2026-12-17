"""Phrase and syllable controls inferred from E25 beats on the unmodified text clock."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..register_study import channels
from . import intonation


@dataclass(frozen=True)
class Direction:
    pitch: np.ndarray
    power: np.ndarray
    clock: np.ndarray
    press: np.ndarray
    leak: np.ndarray
    smile: np.ndarray
    jaw: np.ndarray
    grain: np.ndarray


def shape(u, center, width):
    return np.exp(-0.5 * ((u - center) / width) ** 2)


def notes(a, plan, *, amount=1.0, protect=True):
    if not 0.0 <= amount <= 1.5 or len(plan.beats) != len(a.words):
        raise ValueError("Unexpected acting strength or score")
    n = len(a.want)
    c = a.plan.control
    hz = np.where(c.voiced, c.f0_hz, 102.0)
    semitone = 12.0 * np.log2(hz / 102.0)
    # A shared slowly varying phrase state plus an effort beginning ahead of
    # the voiced centre, a late smile/release, and a short word nucleus.
    key = np.zeros((len(a.words), 7))
    fields = np.zeros((n, 7))
    clock = np.ones(n)
    weight = np.full(n, 0.16)
    centers = []
    for i, (word, span, b) in enumerate(zip(a.words, a.stage.t, plan.beats, strict=True)):
        lo, mid, hi = map(int, span)
        t = b.target
        q = b.shape
        focus = b.focus
        light = word["tone"] == 5 or word["light"]
        accent = t.accent * (b.accent - 0.34)
        peak = 0.68 * accent + 0.80 * focus + 0.72 * b.shock
        local = plan.register[i] - t.pitch - 0.72 * float("？" in b.edge)
        register = 2.24 * np.tanh(0.82 * t.pitch / 2.24) + 0.84 * local
        if word["tone"] == 5 and i and word["hanzi"] == a.words[i - 1]["hanzi"]:
            register -= 0.65 * focus
        gain = 0.68 * t.level + 0.81 * q.gain + 1.68 * peak + 1.16 * focus - 0.77 * b.post
        centers.append(float(mid + 0.4 * max(1, hi - mid) - 0.5))
        key[i] = (
            register,
            gain,
            t.press + 0.29 * peak + q.pressure,
            t.leak,
            t.smile,
            t.jaw + 0.17 * peak,
            t.rough + 0.15 * t.shake,
        )
        if hi <= lo:
            continue
        run = slice(lo, hi)
        idx = np.arange(lo, hi)
        u = (idx - mid + 0.5) / max(1, hi - mid)
        early = shape(u, 0.18, 0.245)
        core = shape(u, 0.47, 0.29)
        support = shape(u, 0.62, 0.23)
        release = channels.fade((u - 0.55) / 0.52)
        v = c.voiced[run] & (idx >= mid)
        weight[run] = 0.44 + v * (1.55 + core * 1.65 + 0.38 * focus)
        if np.any(v):
            tone = semitone[run] - np.mean(semitone[run][v])
            fields[run, 0] += (plan.stretch[i] - 1.0) * 0.78 * tone * v
        fields[run, 0] += (
            0.64 * q.lift * (support - 0.49)
            + 0.22 * q.attack * (early - 0.36)
            + 0.29 * peak * (core - 0.47)
        )
        if b.tail:
            fields[run, 0] += (0.42 * float("？" in b.edge and light) - 0.19 * q.loss) * release
        fields[run, 1] += (
            0.84 * peak * (core - 0.6)
            + 0.93 * q.attack * (early - 0.32)
            + 0.80 * q.lift * (support - 0.48)
        )
        fields[run, 1] -= (1.05 * q.loss + 0.98 * t.leak + 0.38 * float(b.tail)) * release
        fields[run, 2] += 0.18 * q.attack * early - 0.17 * q.loss * release
        fields[run, 3] += (
            0.10 + 0.16 * float(b.tail)
        ) * q.loss * release + 0.13 * t.leak * release
        fields[run, 4] += 0.06 * t.smile * support
        fields[run, 5] += 0.15 * t.jaw * support
        # Keep stop/sibilant attacks recognisable, make time for the vowel.
        rate = -b.pace
        rate += 0.12 * focus + 0.033 * accent + 0.082 * b.head * t.delay
        rate += 0.064 * b.weight("relief") * b.head + 0.048 * t.sob * b.tail + 0.78 * q.lengthen
        rate += 0.04 * (not light) + 0.015
        body = 0.34 + 0.85 * core
        duration = amount * (np.where(idx < mid, 0.22 * (-b.pace) + 0.015 * focus, rate * body))
        clock[run] = np.exp(np.clip(duration, -0.22, 0.38))
    centers = np.array(centers)
    if np.any(np.diff(centers) < 0):
        raise ValueError("Clock backwards")
    if len(centers) > 1:
        centers = np.maximum.accumulate(centers + 1.0e-4 * np.arange(len(centers)))
    t = np.arange(n)
    # Different muscles need not reach their maxima together.
    for k, lead in enumerate((1.5, 1.0, 2.5, -2.0, -1.5, 0.5, 0.0)):
        fields[:, k] += np.interp(t + lead, centers, key[:, k])
    fields *= amount
    pitch = intonation.constrain(
        c,
        a.stage.t,
        [q["tone"] for q in a.words],
        5.0 * np.tanh(fields[:, 0] / 5.0),
        weight,
        protect=protect,
    )
    power = gaussian_filter1d(7.2 * np.tanh(fields[:, 1] / 7.2), 2.16, mode="nearest")
    # Do not let an accented vowel increase the following stop closure or room bed.
    power *= np.where(c.voiced, 1.0, 0.72)
    p, e, s, j, g = gaussian_filter1d(fields[:, 2:], 2.42, axis=0, mode="nearest").T
    return Direction(
        pitch,
        power,
        clock,
        p.clip(-0.83, 1.0),
        e.clip(-0.18, 0.94),
        s.clip(-0.55, 1.12),
        j.clip(-0.60, 0.85),
        g.clip(0.0, 0.85),
    )
