"""Register, first-syllable and voicing invariants of the hushed voice."""

from unittest import TestCase

import numpy as np

from pybot_cyber_larynx.core import NaturalV4Config, RenderConfig
from pybot_cyber_larynx._cycles import render_spoken
from pybot_cyber_larynx.mandarin._hush import _interjection, hush
from .test_timbre import vowel


class Hushed(TestCase):
    def test_word_and_isolated_interjection(self):
        c, _ = vowel()
        ix = np.flatnonzero(c.voiced)
        for text in ("嘘寒问暖。", "唏嘘。", "嘘声。", "晚安。"):
            mask, noise = _interjection(text, c.f0_hz, ix, (1, 7, 33))
            self.assertFalse(mask.any() or noise.any())
        lead, onset = _interjection("“嘘！”声音小点。", c.f0_hz, ix, (1, 7, 33))
        self.assertTrue(lead[:33].all())
        self.assertFalse(lead[33:].any())
        self.assertTrue(onset[:7].all())
        self.assertFalse(onset[7:].any())

    def test_no_final_pulse_on_standalone_interjection(self):
        c, _ = vowel()
        result = hush(c, "嘘！", first_span=(1, 7, 84))
        self.assertFalse(result.voiced.any())
        self.assertFalse(result.f0_hz.any())
        cfg = RenderConfig(nat_v4_cfg=NaturalV4Config.for_speech())
        x = render_spoken(result, cfg, 2026).wav
        self.assertTrue(np.isfinite(x).all())
        self.assertGreater(float(np.max(np.abs(x))), 0.01)

    def test_voiced_and_breathier(self):
        c, _ = vowel()
        before = c.copy()
        result = hush(c, "睡着了。", first_span=(1, 7, 33))
        self.assertGreater(result.voiced.sum(), 0)
        self.assertTrue((result.f0_hz[~result.voiced] == 0).all())
        self.assertTrue((result.f0_hz[result.voiced] > 55).all())
        self.assertLess(np.median(result.f0_hz[result.voiced]), 200)
        self.assertGreater(result.bap[result.voiced].mean(), before.bap[before.voiced].mean())

    def test_no_voice(self):
        c, _ = vowel()
        c.voiced[:] = False
        c.f0_hz[:] = 0.0
        self.assertIs(hush(c, "嘘。", first_span=(0, 1, 2)), c)
