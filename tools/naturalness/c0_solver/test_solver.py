"""All fixtures are generated controls and random real vectors."""

from __future__ import annotations
from unittest import TestCase

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from ..c0_dynamics.control import clean
from ..c0_dynamics.gating import Synth
from ..c0_dynamics.pulse_study import CONFIG
from ..c0_dynamics.test_intervention import artificial
from . import solver


class QuadraticForm(TestCase):
    def test_diagonals(self):
        rng = np.random.default_rng(873)
        p = rng.dirichlet(np.ones(12), size=5)
        s = rng.uniform(0.05, 6, len(p))
        e = rng.standard_normal(p.shape)
        a = p[:, :, None] * p[:, None, :]
        b = a * np.eye(12)
        assert_allclose(np.diagonal(a, axis1=1, axis2=2), np.diagonal(b, axis1=1, axis2=2))
        self.assertLess(np.min(np.linalg.eigvalsh(a)), 1e-10)
        self.assertGreater(np.min(np.linalg.eigvalsh(a)), -1e-10)
        for mode, matrix in ((True, a), (False, b)):
            value, grad = solver.penalty(e, p, s, mode)
            expected = np.einsum("n,nij,nj->ni", s, matrix, e)
            assert_allclose(grad, expected, rtol=1e-11, atol=1e-13)
            self.assertAlmostEqual(value, np.sum(e * expected) * 0.5)

    def test_cancellation_and_reinforcement(self):
        weights = np.full((1, 12), 1 / 12)
        error = np.zeros_like(weights)
        error[0, :2] = [1, -1]

        def loss(mode):
            return solver.penalty(error, weights, np.ones(1), mode)[0]

        diagonal = loss(False)
        self.assertEqual(loss(True), 0.0)
        error[0, 1] = 1
        self.assertAlmostEqual(loss(False), diagonal)
        self.assertAlmostEqual(loss(True), 2 * diagonal)
        error[0, 1] = 0
        self.assertAlmostEqual(loss(False), loss(True))


class Synthesized(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Synth(artificial(93), 4857, guard=0)
        cls.n = n = len(cls.engine.core.bank.pitch)
        cls.x = solver.planted(n, 1237)
        cls.y = solver.raw(cls.engine, cls.x)
        cls.t = cls.engine.core.analysis.encode(cls.y)
        cls.m = cls.engine.meter.encode(cls.y)
        cls.pi = np.random.default_rng(824).dirichlet(np.ones(12), size=n)
        clean()

    def test_bounds(self):
        start, b = solver.initial(self.n)
        self.assertEqual(start.shape, self.x.shape)
        self.assertEqual(len(start), 37 * self.n)
        self.assertTrue(np.all((self.x > b[:, 0]) & (self.x < b[:, 1])))
        assert_array_equal(self.x, solver.planted(self.n, 1237))
        self.assertFalse(np.array_equal(self.x, solver.planted(self.n, 1238)))

    def test_constructive(self):
        y, z = solver.diagnostics(self.engine, self.t, self.m, self.x, self.pi)
        assert_array_equal(self.y, y)
        for k in ("q_raw", "r", "s", "power", "m"):
            self.assertEqual(z[k], 0.0)
        self.assertLess(z["loss"], z["regular"])
        self.assertGreater(z["regular"], 0.0)

    def test_gradient(self):
        rng = np.random.default_rng(1906)
        parent = self.engine.core.analysis
        for mode in ("rank", "diag", "free", "plain"):
            f = solver.plan(self.engine, self.t, self.m, self.pi, mode)
            self.assertIs(self.engine.core.analysis, parent)
            for _ in range(3):
                x = 0.43 * self.x + 0.55 * solver.initial(self.n)[0]
                d = rng.normal(size=len(x))
                eps = 2e-6
                _, gradient = f(x)
                num = (f(x + eps * d)[0] - f(x - eps * d)[0]) / (2 * eps)
                assert_allclose(gradient @ d, num, rtol=2e-6, atol=2e-6)

    def test_reproduces_prior_run(self):
        history, it = solver.invert(self.engine, self.t, self.m, self.pi, "plain")
        self.assertEqual(set(history), {22, 66})
        self.assertLessEqual(it, 66)
        y, fields, alpha = self.engine.solve(self.t, self.m, CONFIG)
        assert_allclose(history[22], np.r_[fields.ravel(), alpha], rtol=0, atol=1e-12)
        self.assertEqual(y.shape, self.y.shape)
        f = solver.plan(self.engine, self.t, self.m, self.pi, "plain")
        self.assertLessEqual(f(history[66])[0], f(history[22])[0] + 1e-10)
        clean()

    def test_invalid_requests(self):
        with self.assertRaises(ValueError):
            solver.raw(self.engine, self.x[:-1])
        with self.assertRaises(ValueError):
            solver.raw(self.engine, np.full_like(self.x, np.nan))
        for wrong in (self.pi[:-1], self.pi * 0.5, np.full_like(self.pi, np.nan)):
            with self.assertRaises(ValueError):
                solver.plan(self.engine, self.t, self.m, wrong, "rank")
        for mode in ("rank", "wave"):
            with self.assertRaises(ValueError):
                solver.invert(self.engine, self.y, self.m, self.pi, mode)
        with self.assertRaises(ValueError):
            solver.plan(self.engine, self.t, self.m, self.pi, "unknown")
        with self.assertRaises(ValueError):
            solver.invert(self.engine, self.t, self.m, self.pi, "plain", steps=99)
