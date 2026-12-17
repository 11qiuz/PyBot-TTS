"""Physical and timing invariants for unvoiced Mandarin onsets."""

from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from pybot_cyber_larynx.mandarin._consonants import balance, onset_adjustment
from pybot_cyber_larynx._contour import DB, FREQ


def sample(onset="s", strength=-14.0):
    voiced = np.zeros(64, bool)
    voiced[28:48] = True
    env = np.full((len(voiced), len(FREQ)), -18.0)
    env[voiced] = -2.0
    env[10:28] = -2.0 + DB * strength
    return SimpleNamespace(voiced=voiced, log_env=env), [dict(onset=onset)], [[10, 28, 48]]


class Consonants(TestCase):
    def test_no_changes_to_voiced_frames_or_remote_silence(self):
        c, words, spans = sample()
        first = c.log_env.copy()
        mask = c.voiced.copy()
        balance(c, words, spans)
        np.testing.assert_array_equal(c.voiced, mask)
        np.testing.assert_array_equal(c.log_env[mask], first[mask])
        np.testing.assert_array_equal(c.log_env[48:], first[48:])
        np.testing.assert_array_equal(c.log_env[:5], first[:5])
        self.assertGreater(c.log_env[16, 300], first[16, 300])
        self.assertTrue(np.isfinite(c.log_env).all())

    def test_faint_and_overstrong_bursts(self):
        for db, sign in ((-13.0, 1), (-3.0, -1)):
            gain, dental = onset_adjustment(*sample(strength=db))
            self.assertGreater(sign * gain[16], 0.0)
            self.assertTrue(np.all((gain >= -2.8) & (gain <= 6.4)))
            self.assertGreater(dental[16], 0.5)
        _, other = onset_adjustment(*sample(onset="f"))
        self.assertFalse(other.any())

    def test_sonorants_and_zero_strength_are_exact(self):
        for onset, weight in (("", 1.0), ("r", 1.0), ("l", 1.0), ("s", 0.0)):
            c, words, spans = sample(onset)
            before = c.log_env.copy()
            balance(c, words, spans, amount=weight)
            np.testing.assert_array_equal(c.log_env, before)

    def test_monotone_voicing_and_short_phones(self):
        for state in (False, True):
            c, words, spans = sample()
            c.voiced[:] = state
            self.assertFalse(np.any(onset_adjustment(c, words, spans)))
        c, words, _ = sample()
        self.assertFalse(np.any(onset_adjustment(c, words, [[27, 28, 32]])))
