"""Numerical checks of the real-gain synthesis and separated cross-band readout."""

from __future__ import annotations
from types import SimpleNamespace
import unittest
import numpy as np

from ..c0_dynamics.control import load, select
from . import aperture_fit as gain, cycle_probe, spread


class AnalysisTests(unittest.TestCase):
    def test_disjoint(self):
        for n in (13999, 24000, 48000):
            windows = cycle_probe.windows(n)
            for i, x in enumerate(windows):
                self.assertEqual(x.max(), 1.0)
                for y in windows[i + 1 :]:
                    self.assertEqual((x * y).sum(), 0.0)

    def test_covariance_control(self):
        a = cycle_probe.illustration()
        self.assertAlmostEqual(a["same"], 0.0625)
        self.assertAlmostEqual(a["absent"], 0.0)
        self.assertAlmostEqual(a["opposite"], -0.0625)

    def test_interpolation(self):
        a = gain.interpolate(4617, 12)
        np.testing.assert_allclose(a @ np.ones(a.shape[1]), 1.0, atol=1.0e-12)
        np.testing.assert_allclose(a @ np.arange(a.shape[1]), np.arange(4617) / 12, atol=1.0e-12)

    def test_gain_transpose(self):
        rng = np.random.default_rng(450)
        n = 43
        c = SimpleNamespace(
            voiced=np.ones(n, bool), f0_hz=np.linspace(125.0, 200.0, n), log_env=np.zeros((n, 513))
        )
        fit = gain.Gain(c, 0, 0.05 * rng.normal(size=n * 120))
        length = fit.cells.shape[0]
        m, d = rng.uniform(0.05, 0.4, (2, length))
        for opt in (gain.Settings(), spread.ZERO):
            obj, a = fit.objective(m, d, opt)
            x = rng.normal(size=a.shape[1]) * 0.2
            loss, g = obj(x)
            self.assertGreater(loss, 0.0)
            for v in rng.normal(size=(4, *x.shape)):
                delta = 1.0e-5
                p, q = [obj(x + scalar * delta * v)[0] for scalar in (1.0, -1.0)]
                self.assertAlmostEqual((p - q) / (2 * delta), g @ v, places=7)

    def test_placebo_timing(self):
        c = load(select(["pilot"])[1])
        d = np.linspace(0.0, 0.85, len(spread.cycle_labels.locations(c)))
        mean, flip = spread.placebos(c, d)
        np.testing.assert_array_equal(np.sort(flip), d)
        self.assertAlmostEqual(mean.sum(), d.sum())
        self.assertTrue(
            np.all(spread.bounded(0.9 * np.ones_like(d), flip) ** 2 + 0.81 <= 1.0 + 1.0e-12)
        )
