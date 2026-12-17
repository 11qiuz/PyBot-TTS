"""Optional R5 native Mandarin reading with no enrollment or neural inference."""

from __future__ import annotations

import numpy as np

from .core import NaturalV4Config, RenderConfig, RenderResult
from ._cycles import render_cycles, render_spoken

STYLES = ("soft", "clear", "lively", "low", "casual")


class SpokenVoice:
    """Reusable reader. All registers come from the same Mandarin TRAIN voice."""

    def __init__(self):
        from ._reading import SpeechPlanner

        self.planner = SpeechPlanner()
        self.cfg = RenderConfig(
            mode="harmonic",
            wide_glottal=True,
            natural_v3=True,
            natural_v4=True,
            nat_v4_cfg=NaturalV4Config.for_speech(),
        )

    def speak(
        self, text: str, *, rate: float = 1.0, seed: int = 2026, style: str = "soft"
    ) -> RenderResult:
        from ._expression import speak_controls

        if not isinstance(text, str) or not any(c.isalnum() for c in text):
            raise ValueError("Enter Mandarin text to synthesize")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("Use a nonnegative integer seed")
        if not 0.3 <= rate <= 2.6:
            raise ValueError("The Mandarin planner supports rates from 0.3 to 2.6")
        if style not in STYLES:
            raise ValueError("Choose one of " + ", ".join(STYLES))
        seed = int(seed)
        utterance = self.planner.plan(text.strip(), rate)
        if style == "casual":
            from ._casual import casual_controls

            control = casual_controls(self.planner.events, utterance, rate, seed)
            result = render_spoken(control, self.cfg, seed)
        else:
            control = speak_controls(utterance, style, seed)
            result = render_cycles(control, self.cfg, seed, phase_offset=0.81, dispersion=0.41)
        result.meta.update(
            engine="spoken_r5_1" if style == "casual" else "spoken_r5",
            task="speak",
            speaker="studio",
            style=style,
            rate=rate,
            seed=seed,
            syllables=len(utterance.units),
            source="bz_train",
            cloned=False,
        )
        return result
