"""Place a complete phrase gesture on the current voice's syllable clock."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.special import expit

from .._contour import DB, limit, reflow, rms_db, semitones
from ._phrases import sections, select
from ._timing import map_spans


@dataclass(frozen=True)
class Delivery:
    """Blend weights for the original performance, lexical tones and a TRAIN phrase."""

    deviation: float = 0.61
    alignment: float = 0.44
    vowel: float = 0.48
    onset: float = 0.34
    tone: float = 0.32
    pressure: float = 0.55
    rate: float = 1.033
    release: float = 0.56
    pitch_range: float = 1.0
    breath: float = 0.44
    rise: float = 0.65
    flow: float = 0.70
    alternate: int = 0
    emphasis: float = 0.51


def _tone(tone, duration, last, question):
    """Five relative pitch anchors. Short vowels have less room for a pitch sweep."""
    room = np.clip((duration - 12) / 24.0, 0.0, 1.0)
    if tone == 1:
        return [1.31, 1.66, 1.68, 1.84, 1.92]
    if tone == 2:
        return [-0.76, -1.18, -1.19, 0.11 + 0.37 * room, 0.94 + 0.83 * room]
    if tone == 3:
        return [-0.90, -2.11, -2.86, -3.11, -2.80 + (0.87 if last else 0.25)]
    if tone == 4:
        return [2.61, 2.01, 1.17, -0.36, -1.37 - 1.15 * room]
    return [-0.55, -1.1, -1.48, -1.83 + 0.33 * question, -2.01 + 0.59 * question]


def _vowel(voice, middle, stop):
    indices = np.arange(middle, stop)
    voiced = indices[voice[indices]]
    return voiced, indices


def _register(voice, pitch, level, expect, spans, scale):
    """Match register and level once for the phrase, preserving relative stress."""
    anchors = []
    for row, (_, middle, stop) in zip(expect, spans, strict=True):
        voiced, _ = _vowel(voice, middle, stop)
        if len(voiced):
            anchors.append(
                [
                    np.median(pitch[voiced]) - scale * row[:16].mean(),
                    np.percentile(level[voiced], 70) - row[16],
                ]
            )
    if not anchors:
        return None
    offset, center = np.median(anchors, axis=0)
    return limit(offset, 3.35), center


def _arc(phase, phrase, mark, continues):
    attack = np.exp(-phase * 7.2)
    end = np.clip((phase - 0.59) / 0.41, 0, 1) ** 1.76
    arc = 0.53 * attack + 0.32 * (0.5 - phase)
    if phrase.question:
        arc += 0.46 + end * (1.86 if phrase.interrogative else 3.66)
    elif mark in ("!", "！"):
        arc += 0.96 + 1.15 * attack - end * 1.21
    elif continues:
        arc += end * 1.04 + 0.16
    else:
        arc -= end * 1.42
    return arc, 0.63 * attack - 1.16 * end


class _Performance:
    def __init__(self, control, options):
        self.voice = control.voiced
        self.hz = float(np.median(control.f0_hz[self.voice]))
        self.pitch = semitones(control, self.hz)
        self.scale = np.clip(self.pitch[self.voice].std() / 3.15, 0.61, 1.24)
        self.level = rms_db(control.log_env)
        self.bend, self.gain, self.tail, self.light = np.zeros((4, len(self.voice)))
        self.dt = np.ones(len(self.voice))
        self.options = options

    def phrase(self, words, spans, gesture, next_start):
        o = self.options
        start, end = spans[0, 0], spans[-1, 2]
        if end <= start:
            return
        at = np.arange(start, end)
        short = 0.74 if len(words) <= 2 else 1.0
        phase = (at - start + 0.5) / len(at)
        arc, stress = _arc(phase, gesture, words[-1]["punct_after"], next_start is not None)
        self.bend[at] += self.scale * (0.42 + 0.58 * short) * o.rise * arc
        self.gain[at] += o.release * stress
        expect = np.asarray([w["expect"] for w in words])
        register = _register(self.voice, self.pitch, self.level, expect, spans, self.scale)
        if register is None:
            return
        rate = o.rate ** (0.64 + 0.36 * short)
        if next_start is not None:
            self.dt[end:next_start] *= np.clip((1 - 0.16 * o.flow) / rate, 0.51, 1.0)
        for i, (word, span) in enumerate(zip(words, spans, strict=True)):
            if span[2] - span[1] <= 1:
                continue
            self.syllable(word, span, i, gesture, register, rate)
            if i + 1 != len(words) and word["is_word_final"] and word["prosodic_break"] >= 1:
                self.boundary(start, end, span[2], word["prosodic_break"])

    def boundary(self, start, end, point, strength):
        at = np.arange(max(start, point - 17), min(end, point + 19))
        t = (at - point) / 7.48
        settle = np.exp(-((t + 0.4) ** 2))
        lift = np.exp(-((t - 1.42) ** 2))
        amount = self.options.flow * (0.61 if strength == 1 else 1.0)
        self.bend[at] += amount * self.scale * (0.78 * lift - 0.62 * settle)
        self.gain[at] += amount * (0.81 * lift - 1.14 * settle)
        self.dt[at] *= 1.0 + amount * (0.126 * settle - 0.07 * lift)

    def syllable(self, word, span, i, gesture, register, rate):
        o = self.options
        offset, center = register
        start, middle, end = span
        last = i + 1 == len(gesture.focus)
        weak, accent = gesture.reduction[i], gesture.focus[i]
        dur = end - middle
        at = np.arange(start, end)
        phase = np.clip((at - middle + 0.5) / dur, 0, 1)
        peak = np.sin(phase * np.pi) ** 0.68
        voiced, vowel = _vowel(self.voice, middle, end)
        if len(voiced) < 2:
            voiced = vowel
        # Pitch belongs to the actual voiced part, even after long aspiration.
        q = np.clip((at - voiced[0] + 0.5) / (voiced[-1] - voiced[0] + 1), 0.0, 1.0)
        axis = np.linspace(0.012, 0.988, 16)
        expected = np.interp(q, axis, word["expect"][:16])
        target = np.interp(q, axis, gesture.pitch[i])
        tone = _tone(word["tone"], dur, last, gesture.question)
        contour = np.interp(q, [0, 0.21, 0.47, 0.76, 1], tone)
        goal = offset + self.scale * (expected + o.deviation * target)
        error = limit(goal - self.pitch[at], 5.33)
        onset = 0.31 + 0.17 * (word["onset"] in ("m", "n", "l", "r"))
        align = np.where(at < middle, onset, 1.0)
        self.bend[at] += align * (
            o.alignment * error + self.scale * (1.0 - o.alignment) * o.deviation * target
        )
        local = contour - expected
        mean = local[voiced - start].mean()
        self.bend[at] += align * (
            self.scale * o.tone * limit((local - mean) + 0.22 * mean, 2.61)
            + o.emphasis * self.scale * (0.81 * accent - 0.51 * weak) * peak
        )
        level = (0.79 * accent - 1.16 * weak) * o.emphasis
        difference = word["expect"][16] + center - np.percentile(self.level[voiced], 70)
        level += 0.36 * limit(difference, 4.22) + gesture.level[i]
        self.gain[at] += o.pressure * ((0.47 + 0.53 * peak) * align) * limit(level, 4.64)
        if middle > start:
            change = gesture.onset[i] - 0.089 * np.clip((middle - start - 15) / 11.0, 0, 1)
            self.dt[start:middle] *= np.exp(o.onset * limit(change, 0.276)) / rate**0.84
        stretch = o.vowel * (
            gesture.rime[i]
            + 0.058 * accent
            - 0.091 * weak
            - 0.038 * np.clip((dur - 22) / 21.0, -1, 1)
        )
        if last and dur >= 42:
            stretch -= o.flow * 0.112
        if i == 0 and not last:
            stretch += 0.027
        self.dt[middle:end] *= np.exp(limit(stretch, 0.306)) / rate
        if last:
            self.tail[at] = phase**1.78
            self.gain[at] -= phase**1.86 * o.release * (1.07 + 0.84 * weak)
        else:
            self.light[at] = weak

    def apply(self, control):
        o, v = self.options, self.voice
        bend = smooth(self.bend, 2.13)
        bend = limit(bend - 0.26 * np.median(bend[v]), 5.3)
        gain = limit(smooth(self.gain, 1.63), 5.78)
        pitch = self.pitch * o.pitch_range + bend
        pitch += 0.74 * 0.33 * limit(self.pitch - smooth(self.pitch, 2.62), 0.88)
        control.f0_hz[v] = np.clip(self.hz * np.exp2(pitch[v] / 12), 62.0, 478.0)
        relative = self.level - np.percentile(self.level[v], 73)
        control.log_env += DB * (gain * np.clip((relative + 48.0) / 16.0, 0, 1))[:, None]
        breath = 0.28 * self.tail[v] + 0.048 * self.light[v] + 0.094 * expit(-gain[v] - 1.56)
        control.bap[v] = np.clip(
            control.bap[v] + o.breath * breath[:, None] * (0.976 - control.bap[v]), 0.004, 0.981
        )
        control.rd[v] = np.clip(
            control.rd[v] + o.breath * (0.063 * self.tail[v] - 0.046 * gain[v] - 0.027 * bend[v]),
            0.57,
            1.89,
        )
        dt = smooth(self.dt, 1.46).clip(0.56, 1.55)
        return reflow(control, dt) if np.max(abs(dt - 1.0)) > 1e-4 else control


def inflect(control, events, reading, options):
    """Modify a working control copy. No duration or pitch changes to rendered sound."""
    if control.voiced.sum() < 4:
        return control
    words = reading.units
    spans = map_spans(reading.spans, reading.control.voiced, control.voiced)
    performance = _Performance(control, options)
    for i, j in sections(words, reading.spans):
        gesture = select(events, words[i:j], alternate=options.alternate)
        next_start = spans[j, 0] if j < len(words) else None
        performance.phrase(words[i:j], spans[i:j], gesture, next_start)
    return performance.apply(control)
