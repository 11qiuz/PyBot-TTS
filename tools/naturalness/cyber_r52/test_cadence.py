"""Short, long, and unvoiced phrases. Keep the registered controls immutable."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from pybot_cyber_larynx.mandarin import _cadence as cadence
from pybot_cyber_larynx.mandarin import _phrases as phrases
from pybot_cyber_larynx.mandarin._narration import restore_vowels
from .test_timbre import vowel


def word(ch, tone=2, mark=""):
    return dict(
        hanzi=ch,
        tone=tone,
        onset="m",
        final="a",
        expect=np.r_[np.zeros(16), -20.0],
        is_word_final=True,
        is_func_word=False,
        prosodic_break=0,
        punct_after=mark,
        prominence=[0.2],
    )


class Phrasing(TestCase):
    def test_bounded_unpunctuated_input(self):
        for n in (1, 4, 21, 57, 140):
            spans = [[i * 32, i * 32 + 6, (i + 1) * 32] for i in range(n)]
            for last in (True, False):
                words = [{"is_word_final": last}] * n
                blocks = list(phrases.sections(words, spans))
                self.assertEqual([i for a, b in blocks for i in range(a, b)], list(range(n)))
                self.assertTrue(all(1 <= b - a <= 24 for a, b in blocks))

    def test_pause_starts_new_phrase(self):
        spans = [[0, 2, 28], [38, 50, 69], [69, 77, 101]]
        self.assertEqual(list(phrases.sections([word("呀")] * 3, spans)), [(0, 1), (1, 3)])

    def test_tone_shapes_and_intent(self):
        for duration in (3, 17, 42):
            for t in range(1, 6):
                pitch = cadence._tone(t, duration, True, False)
                self.assertEqual(len(pitch), 5)
                if t == 4:
                    self.assertGreater(pitch[0], pitch[-1])
                if t == 2:
                    self.assertGreater(pitch[-1], pitch[0])
        sample = np.linspace(0, 1, 32)
        talk = SimpleNamespace(question=False)
        query = SimpleNamespace(question=True, interrogative=False)
        closed, _ = cadence._arc(sample, talk, "。", False)
        opened, _ = cadence._arc(sample, query, "？", False)
        self.assertGreater(opened[-1], closed[-1])

    def test_focus(self):
        words = [word("哪"), word("里", 3), word("呢", 5, "？")]
        stress, weak = phrases._focus(words, True)
        self.assertGreater(stress[0], stress[-1])
        self.assertGreater(weak[2], weak[0])
        self.assertAlmostEqual(stress.mean(), 0.0)

    def test_no_voiced_intervals(self):
        c, _ = vowel()
        c.voiced[:] = False
        c.f0_hz[:] = 0.0
        self.assertIs(cadence.inflect(c, None, None, cadence.Delivery()), c)

    def test_gesture_does_not_mutate_the_plan(self):
        c, _ = vowel()
        before = c.copy()
        reading = SimpleNamespace(
            control=c, units=[word("麻"), word("吗", 5, "？")], spans=[[0, 8, 45], [45, 53, 91]]
        )
        z = np.zeros(2)
        mock = phrases.Phrase(z, z, True, False, np.zeros((2, 16)), z, z, z)
        with patch.object(cadence, "select", return_value=mock):
            result = cadence.inflect(c.copy(), None, reading, cadence.Delivery())
        self.assertTrue(np.isfinite(result.log_env).all())
        self.assertTrue((result.f0_hz[~result.voiced] == 0).all())
        np.testing.assert_array_equal(c.log_env, before.log_env)
        np.testing.assert_array_equal(c.f0_hz, before.f0_hz)

    def test_narration_preserves_unvoiced_controls(self):
        c, _ = vowel()
        before = c.copy()
        restore_vowels(c)
        for key in ("voiced", "f0_hz", "jitter_frac"):
            np.testing.assert_array_equal(getattr(c, key), getattr(before, key))
        for key in ("log_env", "bap", "rd", "shimmer_frac"):
            now, old = getattr(c, key), getattr(before, key)
            np.testing.assert_array_equal(now[~c.voiced], old[~c.voiced])
            self.assertFalse(np.array_equal(now, old))
            self.assertTrue(np.isfinite(now).all())
