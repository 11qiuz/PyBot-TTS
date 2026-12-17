import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from .power import HZ, integral, harmonic_sum, estimate, change, correction
from .control import split
from .test_intervention import artificial


class TestPower(unittest.TestCase):
    def test_flat_band(self):
        filt = np.ones((3, 513))
        pitch = np.array([100.0, 120.0, 200.0])
        assert_allclose(integral(filt), 1.0)
        # The formula omits DC and the exact Nyquist component.
        assert_allclose(harmonic_sum(filt, pitch), 1.0 - pitch / 12000)
        with self.assertRaises(ValueError):
            harmonic_sum(filt, np.zeros(3))

    def test_parseval_periodic(self):
        p = np.array([64, 128, 256])
        f0 = 24000.0 / p
        mag = np.stack(
            [np.exp(-(((HZ - 730) / 198) ** 2)) + 0.4 * np.exp(-(((HZ - 3200) / 300) ** 2))]
            * len(p)
        )
        expected = harmonic_sum(mag, f0)
        for period, h, goal in zip(p, mag, expected, strict=True):
            excitation = np.zeros(1024)
            excitation[::period] = np.sqrt(period)
            h[[0, -1]] = 0.0
            y = np.fft.irfft(h * np.fft.rfft(excitation))
            self.assertAlmostEqual(goal, np.mean(y * y), 12)

    def test_invariants(self):
        c = artificial()
        p = estimate(c)
        assert_allclose(p.offset("full"), p.offset("smooth") + p.offset("sampled"), atol=1e-10)
        assert_allclose(p.offset("full"), p.offset("hp") + p.offset("nofilter"), atol=1e-10)
        assert_allclose(correction(p), -correction(p, sign=1))
        self.assertLessEqual(np.max(np.abs(correction(p))), 6.0)
        d = change(c, correction(p))
        assert_allclose(split(c.log_env)[1], split(d.log_env)[1], atol=1.0e-12)
        for k in ("f0_hz", "bap", "rd", "voiced", "shimmer_frac", "jitter_frac"):
            assert_array_equal(getattr(c, k), getattr(d, k))
