"""Local performance edits on a Mandarin control trajectory and its timed syllables."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from exp_20_pybot_larynx.arbiter import SyllableSpan
from exp_20_pybot_larynx.larynx.synth import LarynxControl, retime


@dataclass(frozen=True)
class WordDirection:
    """Pick a literal sequence of spoken syllables, counting matches from one."""

    text: str
    emphasis: float = 0.0  # 0..1; maximum +3.2 semitones and +2.4 dB
    lengthen: float = 1.0  # 1..2; applies to voiced parts of each final
    occurrence: int = 1

    def __post_init__(self):
        if not self.text or not self.text.strip():
            raise ValueError("WordDirection requires a spoken word")
        if type(self.occurrence) is not int or self.occurrence < 1:
            raise ValueError("occurrence must be a positive integer")
        if not 0 <= self.emphasis <= 1 or not 1 <= self.lengthen <= 2:
            raise ValueError("emphasis must be in [0,1] and lengthen in [1,2]")


@dataclass(frozen=True)
class ZhDirection:
    """ending_st shifts the tail register by up to four semitones in either direction."""

    words: tuple[WordDirection, ...] = ()
    ending_st: float = 0.0

    def __post_init__(self):
        if not -4 <= self.ending_st <= 4:
            raise ValueError("ending_st must be in [-4,4]")


def _word_indices(spans, word):
    occurrence = 0
    for i in range(len(spans)):
        text = ""
        for j in range(i, len(spans)):
            if j > i and spans[j].start_fr != spans[j-1].end_fr:
                break
            text += spans[j].hanzi
            if text == word.text:
                occurrence += 1
                if occurrence == word.occurrence:
                    return slice(i, j + 1)
                break
            if not word.text.startswith(text):
                break
    raise ValueError(f"Cannot find occurrence {word.occurrence} of {word.text!r} in spoken syllables")


def _lengthen(ctrl, spans, factors):
    chunks, updated = [], []
    cursor = shift = 0
    for s, factor in zip(spans, factors):
        extra = 0
        if factor > 1:
            mask = ctrl.voiced[s.split_fr:s.end_fr]
            edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
            for a, b in edges.reshape(-1, 2) + s.split_fr:
                base = b - a
                count = round(base * factor)
                if count > base:
                    chunks.extend((np.arange(cursor, a), np.linspace(a, b-1, count)))
                    cursor = b
                    extra += count - base
        updated.append(replace(s, start_fr=s.start_fr + shift, split_fr=s.split_fr + shift,
                               end_fr=s.end_fr + shift + extra))
        shift += extra
    if not shift:
        return ctrl.copy(), spans
    chunks.append(np.arange(cursor, len(ctrl.voiced)))
    pos = np.concatenate(chunks)
    sample_count = None if ctrl.n_samples is None else ctrl.n_samples + shift * ctrl.hop
    out = retime(ctrl, pos, sample_count)
    # The logarithmic pitch interpolator would round even unmoved frames.
    exact = pos == np.floor(pos)
    out.f0_hz[exact] = ctrl.f0_hz[pos[exact].astype(int)]
    return out, updated


def _smooth(u):
    return u * u * (3.0 - 2.0 * u)


def apply_zh_direction(
    ctrl: LarynxControl, spans: list[SyllableSpan], direction: ZhDirection | None,
) -> tuple[LarynxControl, list[SyllableSpan]]:
    """Edit a finished plan. An empty direction returns its two inputs verbatim.

    Focus uses the strong-focus register and gain from Stage 8. The final phrase
    moves through at most three syllable registers. A full lexical tone receives
    one offset over its rime so its shape survives. On a neutral-tone rime the
    register moves continuously; voiced onsets join the adjacent register.
    Word selection cannot cross a pause. No random numbers or recordings enter.
    """
    if direction is None or (not direction.words and not direction.ending_st):
        return ctrl, spans
    previous = 0
    for s in spans:
        if not previous <= s.start_fr <= s.split_fr <= s.end_fr <= len(ctrl.voiced):
            raise ValueError("Syllables must be in order on the supplied control clock")
        previous = s.end_fr
    focus = np.zeros(len(spans))
    duration = np.ones(len(spans))
    for word in direction.words:
        selected = _word_indices(spans, word)
        if word.emphasis:
            if np.any(focus[selected]):
                raise ValueError("Overlapping emphasis edits")
            focus[selected] = word.emphasis
        if word.lengthen != 1:
            if np.any(duration[selected] != 1):
                raise ValueError("Overlapping length edits")
            duration[selected] = word.lengthen
    if not spans or (not np.any(focus) and not np.any(duration != 1) and not direction.ending_st):
        return ctrl, spans
    out, updated = _lengthen(ctrl, spans, duration)
    tail = len(updated) - 1
    while (tail > max(0, len(updated)-3) and updated[tail-1].end_fr == updated[tail].start_fr
           and updated[tail-1].prosodic_break < 3):
        tail -= 1
    registers = np.zeros(len(updated) + 1)
    # Most of the terminal movement falls on the final syllable.
    progress = np.arange(1, len(updated) - tail + 1) / (len(updated) - tail)
    registers[tail+1:] = direction.ending_st * progress ** 3
    for i, s in enumerate(updated):
        before, after = registers[i:i+2]
        if not (focus[i] or before or after):
            continue
        frames = np.flatnonzero(out.voiced[s.start_fr:s.end_fr]) + s.start_fr
        onset = frames < s.split_fr
        rise = np.ones(len(frames))
        rise[onset] = _smooth(np.arange(1, onset.sum()+1) / (onset.sum()+1))
        register = before + (after - before) * rise
        if s.tone in (0, 5) and np.any(~onset):
            # Extend the transition over a neutral vowel, reaching its target on its last voiced frame.
            register = before + (after - before) * _smooth(np.arange(1, len(frames)+1) / len(frames))
        out.f0_hz[frames] *= np.exp2((register + 3.2 * focus[i] * rise) / 12.0)
        if focus[i]:
            out.log_env[frames] += (2.4 * np.log(10) / 20.0) * (focus[i] * rise[:, None])
    return out, updated
