"""Use the pitch slice on both sides of each Mandarin syllable boundary."""

from __future__ import annotations

from tools.naturalness.zh_p9_clone.predictors import PITCH

from .. import _dialogue_plan as flow
from .. import _reading


class SpeechEvents(_reading.SpeechEvents):
    def edges(self, i, A, B, X, Y, w, c):
        # The historic scorer estimates the boundary by subtracting the
        # final two values in row i from the first two in row i+1. The full
        # prediction ends in voicing probabilities, not F0. Preserve the
        # other columns for duration, energy and voicing decisions elsewhere.
        pitch = Y[:, PITCH]
        if pitch.shape[1] != 16:
            raise ValueError("Expected 16 pitch estimates per syllable")
        return super().edges(i, A, B, X, pitch, w, c)


class SpeechPlanner(_reading.SpeechPlanner):
    """Share immutable TRAIN data but keep the choice of scorer per reader."""

    def __init__(self, planner=None):
        if planner is None:
            from tools.naturalness.zh_p9_clone.voice import Planner

            planner = Planner.load()
        self.events = SpeechEvents(planner)
        self.path = flow.DialoguePath(self.events.v)
