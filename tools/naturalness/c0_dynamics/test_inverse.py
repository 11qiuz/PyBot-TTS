"""Physical, information-flow and numerical checks of the joint moment prototype."""

from __future__ import annotations
import unittest
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from . import peak
from .control import DB, HOP, level
from .decoding import reverse_voice, reroll
from .encoding import truncate, thin
from .excitation import generate, prepare
from .expected import calculate
from .intervention import runs
from .inverse import Decoder, Rule, direction, tilt
from .lattice import knots, encode, decode, approximate
from .moment_fit import solve
from .moments import UNITS, WIDTH, WINDOW, Moments, Pair, Forms, describe, from_emission
from .render import speech
from .test_intervention import artificial


class Covariance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = artificial()
        cls.seed = 62941

    def test_time_reversal_and_energy(self):
        x = np.random.default_rng(3).normal(size=WIDTH)
        pitch = np.array([150.0])
        for method in (describe, peak.describe):
            y = method(x, pitch, origin=WIDTH // 2)
            self.assertEqual(y.db.shape, (1, 12))
            self.assertAlmostEqual(
                np.sum(10.0 ** (0.1 * y.db)), np.sum((x * WINDOW) ** 2), places=12
            )
            for z in (x[::-1], -x):
                other = method(z, pitch, origin=WIDTH // 2)
                assert_allclose(other.db, y.db, atol=1.0e-10)
                assert_allclose(other.rho, y.rho, atol=1.0e-10)
            self.assertTrue(np.all(abs(y.rho) <= 1.0))
        with self.assertRaises(ValueError):
            Moments(y.db, y.rho + 2.0)

    def test_full_mixture_and_positive_cone(self):
        rng = np.random.default_rng(77)
        x = rng.normal(size=7200)
        z = 0.4 * x + 0.3 * rng.normal(size=len(x))
        q = SimpleNamespace(periodic=x, air=z)
        f = np.linspace(90, 285, len(x) // HOP)
        forms = from_emission(q, f, 60)
        for h, n in [(1.0, 1.0), (0.7, 1.3), (2.0, -0.5), (0.0, 1.0)]:
            power = forms.mix(h, n).normalized()
            oracle = describe(h * x + n * z, f, origin=60)
            assert_allclose(power.db, oracle.db, atol=1.0e-10)
            assert_allclose(power.rho, oracle.rho, atol=1.0e-10)
        fast = peak.from_emission(q, f, 60).mix().normalized()
        slow = peak.describe(x + z, f, origin=60)
        assert_allclose(fast.rho, slow.rho, atol=1.0e-10)
        self.assertTrue((fast.rho >= forms.mix().normalized().rho - 1.0e-10).all())

    def test_rayleigh_and_level_solution(self):
        a = np.ones((7, UNITS))
        terms = Forms(Pair(a, 0.9 * a), Pair(a * 0.1, a * 0.05), Pair(a * 0.2, a * 0.01))
        for target in (-6.0, 0.0, 9.0):
            test = terms.mix(n=np.exp(DB * target)).normalized()
            k = direction(terms, test.rho, Rule(regularize=0.0))
            assert_allclose(k, target)
            h, n = tilt(k, terms, test.db - 4.0)
            y = terms.mix(np.exp(DB * h), np.exp(DB * n)).normalized()
            assert_allclose(y.db, test.db - 4.0, atol=1.0e-10)
            assert_allclose(y.rho, test.rho)
        zeros = Forms(Pair(a, a * 0.7), Pair(a * 0.0, a * 0.0), Pair(a * 0.0, a * 0.0))
        assert_allclose(direction(zeros, 0.3 * a), 0.0)

    def test_renderer_and_zero_error(self):
        src = prepare(self.c, self.seed)
        seed = generate(src)
        assert_array_equal(seed.normalized, speech(self.c, self.seed))
        assert_allclose(seed.periodic + seed.air, seed.total, atol=1.0e-8)
        solver = Decoder(self.c, self.seed, observe=peak.from_emission)
        y, h, n = next(solver.run(solver.start))
        assert_allclose(h, 0.0, atol=1.0e-9)
        assert_allclose(n, 0.0, atol=1.0e-9)
        assert_allclose(y, seed.normalized, atol=1.0e-7)
        assert_allclose(
            reroll(solver, (h, n), self.seed + 3), speech(self.c, self.seed + 3), atol=1.0e-7
        )
        with self.assertRaises(ValueError):
            generate(src, np.asarray([np.nan]))
        with self.assertRaises(ValueError):
            list(solver.run(solver.start, steps=0))

    def test_preserved_marginal(self):
        m = calculate(self.c).analytic
        r = reverse_voice(m, self.c)
        assert_array_equal(m.db, r.db)
        assert_array_equal(reverse_voice(r, self.c).rho, m.rho)
        for a, b in runs(self.c.voiced):
            assert_array_equal(np.sort(m.rho[a:b], axis=0), np.sort(r.rho[a:b], axis=0))
            assert_allclose(
                abs(np.diff(m.rho[a:b], axis=0)), abs(np.diff(r.rho[a:b], axis=0))[::-1]
            )
        assert_allclose(thin(m, 4).db[::4], m.db[::4])
        assert_allclose(thin(m, 1).rho, m.rho)
        with self.assertRaises(ValueError):
            thin(m, 0)

    def test_fit_regularization(self):
        rng = np.random.default_rng(338)
        x = rng.normal(size=(48, 7))
        x[:, 0] = 1.0
        x[:, 4] = 0.75
        x[:, -1] = x[:, 1] - x[:, 2]
        w = solve(x.T @ x / len(x), 5)
        self.assertTrue(np.isfinite(w).all())
        self.assertLess(np.mean((x[:, :5] @ w[:, -1] - x[:, -1]) ** 2), 0.005)


class Coding(unittest.TestCase):
    def test_analytic_homogeneity(self):
        c = artificial()
        b = calculate(c)
        other = c.copy()
        other.log_env += DB * 3.0
        q = calculate(other)
        use = c.voiced
        self.assertTrue(np.isfinite(b.motion).all())
        self.assertTrue(np.isfinite(b.static).all())
        assert_allclose(q.analytic.db[use] - b.analytic.db[use], 3.0, atol=1.0e-8)
        assert_allclose(q.analytic.rho[use], b.analytic.rho[use], atol=1.0e-10)

    def test_knot_budget_and_reconstruction(self):
        for f in (70.0, 96.0, 167.0, 310.0, 420.0):
            for n in (12, 40, 64, 180):
                k = knots(f, n)
                self.assertLessEqual(len(k), n)
                self.assertTrue((np.diff(k) > 0.0).all())
                self.assertAlmostEqual(k[0], f)
                self.assertLess(k[-1], 12000.0)
        c = artificial()
        for width in (40, 64):
            x = encode(c, width)
            self.assertEqual(x.shape, (len(c.voiced), width))
            env = decode(x, c.voiced, c.f0_hz)
            assert_allclose(level(env), level(c.log_env), atol=1.0e-12)
            assert_allclose(encode(approximate(c, width), width), x, atol=1.0e-9)
            assert_allclose(
                approximate(c, width).log_env[~c.voiced],
                truncate(c, width).log_env[~c.voiced],
                atol=1.0e-10,
            )
        assert_allclose(truncate(c, 513).log_env, c.log_env, atol=1.0e-10)
        with self.assertRaises(ValueError):
            encode(c, 2)
