"""Mandarin studio voice from the TRAIN articulatory bank, without an enrollment.

This path is independent of the speaker converter. It uses the same 5 ms
controls and harmonic synthesizer as the rest of Cyber Larynx.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth

from .core import CyberLarynx, LarynxControl, NaturalV4Config, RenderConfig, RenderResult
from tools.naturalness.zh_p9_trajectory_match import DB, rms_db

_REFERENCE_HZ = 238.0
STYLES = ("conversation", "neutral", "low")
_QUESTION_WORDS = ("为什么", "哪", "怎么", "什么", "多少", "谁", "几", "是不是", "有没有")


def _pitch_path(control: LarynxControl) -> np.ndarray:
    voice = np.flatnonzero(control.voiced)
    if not len(voice):
        return np.zeros(len(control.voiced))
    return np.interp(
        np.arange(len(control.voiced)),
        voice,
        12.0 * np.log2(control.f0_hz[voice] / _REFERENCE_HZ),
    )


def _time_words(words: list[dict]) -> None:
    """Set durations before picking the articulation units, leaving stop onsets intact."""
    for i, word in enumerate(words):
        last = i == len(words) - 1
        final = last or word["pause_after_ms"] >= 35
        mark = word.get("punct_after", "")
        if final and not last:
            pause = word["pause_after_ms"]
            if not mark and pause < 116:
                word["pause_after_ms"] = 0.0
                final = False
            elif mark in ("，", ","):
                word["pause_after_ms"] = float(np.clip(pause * (0.82 if i < 3 else 0.94), 89, 227))

        weak = word["is_func_word"] or word["tone"] == 5
        first = i == 0 or words[i - 1]["pause_after_ms"] >= 35
        scale = 1.0
        if word["hanzi"] == "儿" and word["tone"] == 5:
            scale = 0.9
        elif final:
            scale = 1.105 if last else 1.04
        elif weak and not first:
            scale = 0.95
        elif word["is_word_final"]:
            scale = 1.04
        elif first:
            scale = 1.025
        onset = word["onset_ms"]
        word["duration_ms"] = onset + (word["duration_ms"] - onset) * scale


def _phrase_curves(units, spans, text: str, count: int):
    """Plan a phrase register, breath pressure and offset for every voiced region."""
    pressure = np.zeros(count)
    register = np.zeros(count)
    tail = np.zeros(count)
    start = 0
    for i, (word, (_, _, end)) in enumerate(zip(units, spans, strict=True)):
        if i + 1 < len(units) and spans[i + 1][0] - end < 3:
            continue
        phrase = "".join(item["hanzi"] for item in units[start : i + 1])
        begin = spans[start][0]
        span = slice(begin, end)
        time = np.linspace(0, 1, end - begin)
        last = i == len(units) - 1
        mark = word["punct_after"]
        question = (
            mark in ("？", "?")
            or (phrase.endswith(("吗", "么", "呢", "嘛", "吧")) and word["tone"] == 5)
            or (last and text.endswith(("？", "?")))
        )
        fall = (0.9 if i - start >= 3 else 0.4) + (0.43 if last else 0.0)
        reset = 0.68 if start else 1.1
        if mark in ("！", "!"):
            reset += 0.76
        gate = np.sin(0.5 * np.pi * np.clip((time - 0.58) / 0.42, 0, 1)) ** 2
        offset = reset * (1 - time) ** 1.4 - fall * time**1.8
        if question:
            # A wh-question needs less final rise than a yes/no question.
            offset += (1.75 if any(w in phrase for w in _QUESTION_WORDS) else 2.8) * gate
        elif mark in ("，", ",", "、"):
            offset += 1.25 * gate
        tail[span] = gate * (0.55 if question else 1.0)
        register[span] = offset
        pressure[span] = 0.54 * offset + 0.65 * np.sin(time * np.pi * 1.1)
        for j in range(start, i + 1):
            part = units[j]
            a, _, b = spans[j]
            if part["is_func_word"] or part["tone"] == 5:
                if j != i:
                    pressure[a:b] -= 0.84
            elif part["is_word_final"]:
                pressure[a:b] += 0.46
        start = i + 1
    return register, pressure, tail


def _phonation(c: LarynxControl, tail: np.ndarray) -> None:
    """Soften the folds and admit a little more aspiration on low-pressure endings."""
    voice = c.voiced
    db = rms_db(c.log_env)
    relative = np.clip(smooth(db - np.percentile(db, 92), 3, mode="nearest") / 12, -2, 0.4)
    activity = np.clip(0.6 * relative + 0.4 * smooth(_pitch_path(c), 3) / 6.0, -1, 1)
    edge = np.clip(smooth(1 - voice.astype(float), 2.4, mode="nearest"), 0, 0.55)
    air = np.clip(0.30 - 0.44 * activity + 0.35 * tail + 0.38 * edge, 0.0, 1.0)
    bands = np.array([0.012, 0.052, 0.12, 0.17, 0.20, 0.22])
    c.bap[voice] = np.clip(c.bap[voice] + air[voice, None] * bands, 0.004, 0.95)
    c.rd[voice] = np.clip(1.09 + 0.22 * air[voice] - 0.08 * activity[voice], 0.87, 1.42)
    c.jitter_frac[voice] = 0.004 + 0.002 * air[voice]
    c.shimmer_frac[voice] = 0.020 + 0.023 * air[voice]


def _shape_phrase(utterance, text: str) -> LarynxControl:
    control = utterance.control.copy()
    voice = control.voiced
    if not voice.any():
        return control
    register, pressure, tail = _phrase_curves(utterance.units, utterance.spans, text, len(voice))
    st = _pitch_path(control)
    db = rms_db(control.log_env)
    broad = smooth(st, 3)
    high = smooth(st, 0.86) - broad
    mid = broad - smooth(st, 17)
    slow = smooth(st, 19) - smooth(st, 55)
    shift = smooth(register + 0.115 * mid + 0.09 * slow + 0.34 * high, 1.3)
    target = st + 0.55 + 0.92 * shift + 0.17 * (smooth(st, 1.27) - st)
    control.f0_hz[voice] = _REFERENCE_HZ * np.exp2(np.clip(target[voice], -12, 11.25) / 12)
    gain = smooth(pressure, 4) + 0.235 * np.clip(smooth(target, 3) - smooth(target, 22), -4, 4)
    gain += 0.24 * np.clip(smooth(target, 23), -4, 4)
    gain *= np.clip((db - np.percentile(db[voice], 90) + 35) / 14, 0, 1)
    control.log_env += DB * np.clip(0.92 * gain, -3, 2.6)[:, None]
    _phonation(control, tail)
    return control


class DialogueVoice:
    """A single Mandarin narrator. Initialize once and reuse for multiple lines."""

    def __init__(self):
        # The trajectory bank and planner are optional until this voice is constructed.
        from tools.naturalness.zh_p9_clone.voice import Planner
        from ._dialogue_plan import Events, DialoguePath

        self._events = Events(Planner.load())
        self._path = DialoguePath(self._events.v)
        self._renderer = CyberLarynx(
            RenderConfig(
                mode="harmonic",
                wide_glottal=True,
                natural_v3=True,
                natural_v4=True,
                nat_v4_cfg=NaturalV4Config.for_speech(),
            )
        )

    def speak(
        self, text: str, *, rate: float = 1.0, seed: int = 2026, style: str = "conversation"
    ) -> RenderResult:
        """Read Mandarin in conversational, neutral or low-register conversational style."""
        from . import _dialogue_plan as flow
        from tools.naturalness.zh_p9_clone.articulation import Selection

        if not isinstance(text, str) or not any(c.isalnum() for c in text):
            raise ValueError("Enter Mandarin text to synthesize")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("Use a nonnegative integer seed")
        seed = int(seed)
        if not 0.3 <= rate <= 2.6:
            raise ValueError("The Mandarin planner supports rates from 0.3 to 2.6")
        if style not in STYLES:
            raise ValueError("Choose conversation, neutral or low")
        lively = style != "neutral"
        text = text.strip()
        plan = flow.Config()
        selection = Selection(
            beam=52,
            tone=1.05,
            duration=0.85,
            blend=0.87,
            texture=0.1,
            lanczos=0.68,
            pitch=0.77 if lively else 0.73,
        )
        words = flow.plan(self._events, text, plan)
        if not words:
            raise ValueError("The Mandarin planner did not find any pronounceable syllables")
        if lively:
            _time_words(words)
        utterance = flow.articulate(self._path, words, rate * (0.966 if lively else 1.0), p=selection)
        flow.transfer(self._events, utterance, plan)
        control = _shape_phrase(utterance, text) if lively else utterance.control
        if style == "low":
            from ._register import lower_register

            control = lower_register(control)
        result = self._renderer.render(control, seed=seed)
        result.meta.update(
            engine="dialogue_r4",
            task="speak",
            speaker="studio",
            style=style,
            rate=rate,
            seed=seed,
            syllables=len(words),
            source="bz_train",
            cloned=False,
        )
        return result
