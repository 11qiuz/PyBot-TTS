"""Syllable transitions must compare like acoustic quantities."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from tools.naturalness.zh_p9_clone.predictors import PITCH, VOICING, WIDTH
from pybot_cyber_larynx import _reading as previous
from pybot_cyber_larynx.mandarin._planner import SpeechEvents


class Transitions(TestCase):
    def setUp(self):
        self.events = SpeechEvents.__new__(SpeechEvents)
        self.events.a = SimpleNamespace(F=np.zeros((3, 16)), r=np.zeros((3, WIDTH)))
        self.events.reg = np.zeros(3)
        self.events.link = np.array([False, False, False])
        self.events.x = SimpleNamespace(next=np.array([2, 0, 0]), prev=np.array([0, 4, 4]))
        self.context = SimpleNamespace(kind=np.array([1, 1]), tone=np.array([4, 2]))
        self.y = np.zeros((2, WIDTH))
        self.y[:, VOICING] = 1.0
        self.y[0, 14:16] = (-3.0, -4.0)
        self.y[1, :2] = (3.0, 4.0)

    def cost(self, y, method=SpeechEvents.edges):
        return method(
            self.events, 0, np.array([0]), np.array([1, 2]), self.context, y, None, previous._CONFIG
        )

    def test_predictor_layout(self):
        original = self.y.copy()
        expected = self.cost(self.y[:, PITCH], previous.SpeechEvents.edges)
        np.testing.assert_array_equal(self.cost(self.y), expected)
        np.testing.assert_array_equal(self.y, original)

    def test_voicing_does_not_change_pitch_penalty(self):
        alternate = self.y.copy()
        alternate[0, VOICING] = 0.0
        np.testing.assert_array_equal(self.cost(self.y), self.cost(alternate))
        # This fixture detects the historical mix-up.
        old = previous.SpeechEvents.edges
        self.assertFalse(np.array_equal(self.cost(self.y, old), self.cost(alternate, old)))

    def test_previous_pitch_and_next_pitch_both_matter(self):
        initial = self.cost(self.y)
        for i, cols in ((0, slice(14, 16)), (1, slice(0, 2))):
            with self.subTest(side=i):
                new = self.y.copy()
                new[i, cols] *= -1
                self.assertTrue(np.all(self.cost(new) < initial))

    def test_bad_width(self):
        with self.assertRaisesRegex(ValueError, "16 pitch"):
            self.cost(self.y[:, :14])
