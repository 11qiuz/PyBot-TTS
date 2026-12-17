"""No measured cycle angle enters synthesis. Check analytic and numerical properties."""

from __future__ import annotations
from dataclasses import replace
import unittest
import numpy as np
from numpy.testing import assert_allclose

from .aperture import Analysis
from .gating import Settings, Synth
from .pulse_study import CONFIG
from .pulsation import identity, loud_gate, theoretical, Meter
from .test_intervention import artificial


class ClockTests(unittest.TestCase):
    def test_counterexample(self):
        d = identity()
        for k in ("max_psd", "max_acf"):
            self.assertLess(d[k], 1.0e-10)
        self.assertAlmostEqual(d["together"]["mod"], 0.96)
        self.assertLess(d["spread"]["mod"], 1.0e-10)

    def test_depth(self):
        x = np.cos(np.arange(2048) * 2 * np.pi / 2048)
        for a in (0.0, 0.09, 0.34, 0.91):
            g, d = loud_gate(a, x)
            p = g * g
            self.assertAlmostEqual(p.mean(), 1.0)
            self.assertAlmostEqual(np.mean(p * x), theoretical(a))
            assert_allclose(
                (loud_gate(a + 1.0e-6, x)[0] - loud_gate(a - 1.0e-6, x)[0]) / 2.0e-6, d, atol=1.0e-8
            )

    def test_time_reversal(self):
        y = np.random.default_rng(2907).normal(size=7200)
        f = np.array([153.0])
        a = Meter(f, Analysis(f, 3600)).encode(y)
        b = Meter(f, Analysis(f, 3599)).encode(y[::-1])
        assert_allclose(a, b, atol=1.0e-11)

    def test_gradient(self):
        c = artificial()
        q = Synth(c, 4567, guard=0)
        y = np.roll(q.core.output.total, 25)
        t = q.core.analysis.encode(y)
        m = q.meter.encode(y)
        rng = np.random.default_rng(3531)
        for cfg in (Settings(), CONFIG, replace(CONFIG, direction=-1.0)):
            fun = q.objective(t, m, cfg)
            z = rng.uniform(-0.14, 0.14, size=3 * t.db.size + len(m))
            z[-len(m) :] += 0.35
            d = rng.normal(size=z.shape)
            eps = 1.0e-6
            value, grad = fun(z)
            derivative = (fun(z + eps * d)[0] - fun(z - eps * d)[0]) / (2 * eps)
            self.assertTrue(np.isfinite(value))
            assert_allclose(derivative, grad @ d, rtol=2.0e-6, atol=1.0e-6)
        with self.assertRaises(ValueError):
            q.objective(t, y, CONFIG)
        with self.assertRaises(ValueError):
            q.objective(t, m, replace(CONFIG, direction=0.0))

    def test_no_observation(self):
        c = artificial()
        q = Synth(c, 459, guard=0)
        t = q.core.analysis.encode(q.core.output.total)
        rule = replace(CONFIG, level=0.0, fit=replace(CONFIG.fit, steps=2))
        a = q.solve(t, np.zeros(len(t.db)), rule)
        b = q.solve(t, np.ones(len(t.db)), rule)
        for x, z in zip(a, b, strict=True):
            assert_allclose(x, z, atol=1.0e-10)


if __name__ == "__main__":
    unittest.main()
