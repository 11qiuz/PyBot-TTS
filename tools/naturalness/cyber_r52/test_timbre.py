"""Check known-pitch analysis, level invariance, and bounded speaker correction."""

from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from pybot_cyber_larynx.core import LarynxControl
from pybot_cyber_larynx._alignment import power
from pybot_cyber_larynx._contour import FREQ, rms_db
from pybot_cyber_larynx._speaker_motion import reference_motion
from pybot_cyber_larynx.mandarin._timbre import calibrate, observe


def vowel(n=91):
    f = np.full(n, 200.0)
    f[:7] = f[-7:] = 0.0
    v = f > 0
    env = -3.2 + np.random.default_rng(12).normal(0, 0.12, (n, 513))
    env[~v] -= 3
    c = LarynxControl(f, v, env, np.full((n, 6), 0.36))
    t = np.arange(120 * n) / 24000
    x = np.sin(2 * np.pi * t * 200) + 0.34 * np.sin(2 * np.pi * t * 600)
    return c, x * 0.21


class Measurement(TestCase):
    def test_harmonics_and_constant_gain(self):
        c, wav = vowel(543)
        first, level = observe(wav, c)
        second, other = observe(wav * 2, c)
        self.assertEqual(first.shape, (c.voiced.sum(), len(FREQ)))
        # Allow the noise floor to remain fixed.
        active = first[320] > -3.0
        np.testing.assert_allclose(first[320, active], second[320, active], atol=1.0e-6)
        np.testing.assert_allclose(other - level, 20 * np.log10(2))
        self.assertLess(abs(FREQ[np.argmax(first[320])] - 200.0), 24)

    def test_no_voicing_and_short_tail(self):
        c, wav = vowel()
        c.voiced[:] = False
        c.f0_hz[:] = 0.0
        shape, level = observe(wav[:30], c)
        self.assertEqual(shape.shape, (0, 513))
        self.assertFalse(len(level))
        calibrate(c, wav, None)
        c.voiced[0] = True
        with self.assertRaises(ValueError):
            observe(wav, c)

    def test_finite_and_protected(self):
        c, wav = vowel()
        base = c.copy()
        ix = np.flatnonzero(c.voiced)
        env = power(c.log_env[ix])
        level = rms_db(c.log_env[ix])
        ref = SimpleNamespace(
            shape=env,
            pitch=np.zeros(len(ix)),
            level=level,
            noise=c.bap[ix],
            motion=reference_motion(env, level, ix),
        )
        samples = wav.copy()
        calibrate(c, wav, ref)
        np.testing.assert_array_equal(base.voiced, c.voiced)
        np.testing.assert_array_equal(samples, wav)
        np.testing.assert_array_equal(base.log_env[~c.voiced], c.log_env[~c.voiced])
        np.testing.assert_array_equal(base.bap[~c.voiced], c.bap[~c.voiced])
        self.assertTrue(np.isfinite(c.log_env).all())
        self.assertTrue(np.all((c.bap >= 0.0) & (c.bap <= 1.0)))
        self.assertTrue(np.all(c.f0_hz[~c.voiced] == 0))
        self.assertGreater(np.max(np.abs(c.log_env[ix] - base.log_env[ix])), 0.0)
