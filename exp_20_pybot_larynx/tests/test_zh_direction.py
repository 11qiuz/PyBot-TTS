"""Regression tests for local edits on voiced, unvoiced and paused syllable spans."""
from dataclasses import fields
import unittest

import numpy as np

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS
from exp_20_pybot_larynx.arbiter import SyllableSpan
from exp_20_pybot_larynx.expressive.zh_direction import WordDirection, ZhDirection, apply_zh_direction
from exp_20_pybot_larynx.larynx.synth import LarynxControl


class TestZhDirection(unittest.TestCase):
    def setUp(self):
        voiced = np.ones(32, dtype=bool)
        voiced[[0, 1, 7, 8, 9, 10, 15, 21, 30, 31]] = False
        pitch = np.linspace(270, 200, len(voiced)) * voiced
        env = np.random.default_rng(0).normal(size=(32, N_BINS))
        self.ctrl = LarynxControl(pitch, voiced, env, np.full((32, N_BAP), 0.4), n_samples=32*HOP-17)
        self.spans = [SyllableSpan(i, char, "", "a", tone, start, split, end)
                      for i, (char, tone, start, split, end) in enumerate(
                          [("你", 3, 0, 2, 8), ("你", 3, 10, 12, 21), ("呀", 5, 21, 22, 32)])]

    def edit(self, *words, ending=0):
        return apply_zh_direction(self.ctrl, self.spans, ZhDirection(words, ending))

    def test_lengthened_second_match_preserves_pause_and_unaffected_frames(self):
        out, spans = self.edit(WordDirection("你", lengthen=2, occurrence=2))
        added = int(self.ctrl.voiced[12:21].sum())
        self.assertEqual(out.n_samples, self.ctrl.n_samples + HOP * added)
        self.assertEqual(spans[2].start_fr, 21 + added)
        self.assertEqual((~out.voiced).sum(), (~self.ctrl.voiced).sum())
        for f in fields(out):
            old = getattr(self.ctrl, f.name)
            if isinstance(old, np.ndarray):
                new = getattr(out, f.name)
                np.testing.assert_array_equal(new[:12], old[:12])
                np.testing.assert_array_equal(new[21+added:], old[21:])

    def test_focus_tone_and_terminal_motion(self):
        out, _ = self.edit(WordDirection("你", emphasis=1, occurrence=2), ending=3)
        offsets = np.zeros_like(out.f0_hz)
        v = out.voiced
        offsets[v] = 12*np.log2(out.f0_hz[v]/self.ctrl.f0_hz[v])
        np.testing.assert_array_equal(out.f0_hz[:10], self.ctrl.f0_hz[:10])
        np.testing.assert_allclose(offsets[12:21][v[12:21]], 3.2 + 3/8)
        self.assertTrue(np.all(np.diff(offsets[22:30]) > 0))
        self.assertAlmostEqual(offsets[29], 3.0)
        np.testing.assert_array_equal(out.log_env[~v], self.ctrl.log_env[~v])
        self.assertFalse(out.f0_hz[~v].any())

    def test_empty_and_invalid_requests(self):
        out, spans = self.edit()
        self.assertIs(out, self.ctrl)
        self.assertIs(spans, self.spans)
        for word in (WordDirection("你你"), WordDirection("你", occurrence=3)):
            with self.assertRaises(ValueError):
                self.edit(word)
        with self.assertRaises(ValueError):
            self.edit(WordDirection("你", emphasis=1), WordDirection("你", emphasis=.5))
        with self.assertRaises(ValueError):
            self.edit(ending=np.nan)
