"""Opt-in Mandarin reading, using the resident TRAIN voice only."""

from __future__ import annotations

from numbers import Integral, Real

from .._casual import casual_controls
from .._cycles import render_spoken
from ..core import NaturalV4Config, RenderConfig, RenderResult
from ._cadence import Delivery, inflect
from ._planner import SpeechPlanner
from ._hush import hush
from ._narration import restore_vowels
from ._timing import map_spans

STYLES = ("narration", "converse", "expressive", "hushed")
_CONVERSE = Delivery()
_EXPRESSIVE = Delivery(
    deviation=1.39,
    alignment=0.74,
    vowel=1.34,
    onset=0.83,
    tone=0.51,
    pressure=0.98,
    rate=1.09,
    release=1.26,
    pitch_range=1.06,
    rise=1.36,
    emphasis=1.01,
)


def _utterance(text, seed):
    if not isinstance(text, str) or not any(ch.isalnum() for ch in text):
        raise ValueError("请输入要朗读的中文。")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("种子须为非负整数。")
    return text.strip(), int(seed)


class MandarinReader:
    """Reusable single-speaker reader. The rate scales the syllable planner."""

    def __init__(self):
        self.planner = SpeechPlanner()
        self.cfg = RenderConfig(
            mode="harmonic",
            wide_glottal=True,
            natural_v3=True,
            natural_v4=True,
            nat_v4_cfg=NaturalV4Config.for_speech(),
        )

    def speak(
        self, text: str, *, style: str = "narration", rate: float = 1.0, seed: int = 2026
    ) -> RenderResult:
        text, seed = _utterance(text, seed)
        if isinstance(rate, bool) or not isinstance(rate, Real) or not 0.3 <= rate <= 2.6:
            raise ValueError("语速须在 0.3 至 2.6 之间。")
        if style not in STYLES:
            raise ValueError("请选择 " + " 或 ".join(STYLES))
        rate = float(rate)
        reading = self.planner.plan(text, rate)
        control = casual_controls(self.planner.events, reading, rate, seed)
        if style != "narration":
            options = _EXPRESSIVE if style == "expressive" else _CONVERSE
            control = inflect(control, self.planner.events, reading, options)
        if style == "hushed":
            spans = map_spans(reading.spans, reading.control.voiced, control.voiced)
            control = hush(control, text, first_span=spans[0])
        else:
            restore_vowels(control)
        audio = render_spoken(control, self.cfg, seed)
        audio.meta.update(
            engine="spoken_r5_2",
            task="speak",
            speaker="studio",
            source="bz_train",
            cloned=False,
            style=style,
            seed=seed,
            rate=rate,
            syllables=len(reading.units),
        )
        return audio
