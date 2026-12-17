"""Analytic transposes, moment inequalities, feasible-set bounds, and synthesis invariants."""

import unittest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from .aperture import Analysis, Target, ellipse
from .feasible import bounds, position, lower, recover, reverse
from .feedback import Engine, Rule, factors
from .test_intervention import artificial
from .source_code import concentration
from .coherence import interior


class Feasibility(unittest.TestCase):
    def test_real_gain_ellipse(self):
        rng = np.random.default_rng(219)
        strengths = rng.uniform(0.2, 5.0, (12, 31, 1, 1))
        vec = rng.normal(size=(12, 31, 2))
        cov = vec[:, :, :, None] * vec[:, :, None, :] * strengths
        u = rng.uniform(-1.0, 1.0, size=strengths.shape)
        q = cov.sum(1)
        r = (cov * u).sum(1)
        s = (cov * lower(u)).sum(1)
        center, matrix, P = ellipse(q, r, s)
        angle = rng.uniform(0, 2 * np.pi, len(q))
        v = np.einsum("bij,bj->bi", P, np.column_stack([np.cos(angle), np.sin(angle)]))

        def quadratic(x):
            return np.einsum("bi,bij,bj->b", v, x, v)

        assert_allclose(quadratic(q), 1.0)
        point = np.column_stack([quadratic(r), quadratic(s)])
        unit = np.column_stack([np.cos(2 * angle), np.sin(2 * angle)])
        assert_allclose(center + np.einsum("bij,bj->bi", matrix, unit), point, atol=1.0e-12)
        lo, hi = bounds(q, r, s, point)
        assert_allclose(lo, 0.0, atol=1.0e-10)
        self.assertTrue((hi >= lo).all())
        q = np.eye(2)[None, :, :]
        r = np.array([np.diag([0.4, -0.4])])
        s = np.array([[[0.0, 0.4], [0.4, 0.0]]])
        lo, hi = bounds(q, r, s, np.zeros((1, 2)))
        self.assertGreater(lo[0], 0.392)
        self.assertAlmostEqual(hi[0], 0.4)
        with self.assertRaises(ValueError):
            ellipse(q * 0.0, r, s)

    def test_feasible_coordinate(self):
        r = np.zeros((4, 12))
        r[1] = 0.91
        r[2] = 0.20
        p = np.random.default_rng(519).uniform(0.1, 0.9, r.shape)
        m = Target(r, r, recover(r, p))
        assert_allclose(position(r, m.second), p)
        raw, paired = reverse(m, np.array([False, True, True, False]))
        self.assertTrue(np.any(raw.second < lower(r)))
        self.assertTrue(np.all(paired.second >= lower(r)))
        assert_array_equal(paired.first, r)
        assert_allclose(position(r, paired.second)[1:3], p[1:3][::-1])


class Adjoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c = artificial()
        cls.c = c
        cls.engine = Engine(c, 252, guard=0)
        cls.a = cls.engine.analysis
        raw = cls.engine.output.total
        cls.wave = raw
        cls.target = cls.a.encode(np.roll(raw, 47))

    def test_time_reversal_and_normalization(self):
        t = self.a.encode(self.wave)
        v = self.a.encode(-self.wave)
        assert_allclose(t.first, v.first)
        assert_allclose(t.second, v.second)
        self.assertTrue((t.second >= lower(t.first) - 1.0e-10).all())
        x = np.random.default_rng(37).normal(size=5000)
        a = Analysis(np.array([161.0]), origin=2500)
        y = a.encode(x)
        z = Analysis(np.array([161.0]), origin=2499).encode(x[::-1])
        assert_allclose(y.db, z.db, atol=1.0e-10)
        assert_allclose(y.first, z.first, atol=1.0e-10)
        assert_allclose(y.second, z.second, atol=1.0e-10)
        with self.assertRaises(ValueError):
            Target(t.db, t.first, t.first + 3.0)

    def test_exact_zero_filter(self):
        rng = np.random.default_rng(142)
        for mode in ("common", "ratio", "color", "sham", "partial", "twice"):
            z = np.zeros((len(factors(mode)), *self.target.db.shape))
            y = self.engine.apply(z, mode)
            assert_allclose(y, self.engine.output.normalized, atol=1.0e-7)
            fun = self.engine.loss(self.target, Rule(mode=mode))
            x = rng.normal(size=z.size) * 0.15
            d = rng.normal(size=z.size)
            value, gradient = fun(x)
            eps = 1.0e-6
            derivative = (fun(x + eps * d)[0] - fun(x - eps * d)[0]) / (2 * eps)
            self.assertTrue(np.isfinite(value))
            assert_allclose(derivative, gradient @ d, atol=3.0e-6, rtol=1.0e-5)

    def test_optimization(self):
        r = Rule(steps=4)
        initial = self.engine.loss(self.target, r)(np.zeros(3 * self.target.db.size))[0]
        result = self.engine.solve(self.target, r)
        self.assertLess(result.loss, initial)
        self.assertEqual(result.signal.shape, self.wave.shape)
        with self.assertRaises(ValueError):
            self.engine.solve(self.wave, r)
        ix = np.flatnonzero(interior(self.c))
        q = concentration(self.wave, self.c, ix)
        assert_allclose(q, concentration(-0.7 * self.wave, self.c, ix), atol=1.0e-10)


if __name__ == "__main__":
    unittest.main()
