"""Boundary checks for the opt-in Mandarin reader."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from pybot_cyber_larynx.mandarin import MandarinReader
from pybot_cyber_larynx.mandarin import _reader as reader


class Inputs(TestCase):
    def setUp(self):
        self.voice = MandarinReader.__new__(MandarinReader)

    def test_ignores_punctuation_only(self):
        for text in [None, [], "？……", "", "  \t  "]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.voice.speak(text)

    def test_rates(self):
        for rate in [0.0, True, np.inf, np.nan, "1.0", 2.61, 0.2999, None]:
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                self.voice.speak("没事。", rate=rate)

    def test_seeds(self):
        for seed in [-2, True, None, 1.0, "3"]:
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                self.voice.speak("没事。", seed=seed)

    def test_unknown_style(self):
        with self.assertRaises(ValueError):
            self.voice.speak("没事。", style="casual")

    @patch.object(reader, "restore_vowels")
    @patch.object(reader, "render_spoken")
    @patch.object(reader, "inflect")
    @patch.object(reader, "casual_controls")
    def test_routing(self, casual, inflect, render, restore):
        seen = []
        utterance = SimpleNamespace(units=[{}, {}])

        def plan(text, pace):
            seen.append((text, pace))
            return utterance

        self.voice.planner = SimpleNamespace(plan=plan, events=object())
        self.voice.cfg = object()
        render.return_value = SimpleNamespace(meta={})
        result = self.voice.speak("  没事。 ", seed=np.int64(17), rate=1.2, style="expressive")
        self.assertEqual(seen, [("没事。", 1.2)])
        self.assertEqual(result.meta["syllables"], 2)
        self.assertEqual(result.meta["seed"], 17)
        self.assertEqual(result.meta["style"], "expressive")
        self.assertFalse(result.meta["cloned"])
        self.assertEqual(inflect.call_args.args[2], utterance)
        restore.assert_called_once_with(inflect.return_value)
        render.assert_called_once_with(inflect.return_value, self.voice.cfg, 17)
        casual.assert_called_once_with(self.voice.planner.events, utterance, 1.2, 17)
