"""Sparse field reconstruction and time-scale invariants."""

from __future__ import annotations
import unittest
import numpy as np
from ..c0_dynamics.control import DB
from . import mixture as m, landmarks as lm, tempo, cross, structure as sh
from .test_mixture import fixture


class SparseTest(unittest.TestCase):
    def setUp(self):
        self.t = np.array([[1, 1, 22], [22, 25, 38], [41, 52, 61], [61, 64, 69]])
        self.n = 69
        self.rng = np.random.default_rng(42154)

    def test_tridiagonal(self):
        for method in ("single", "cells", "thirds", "sixths"):
            g = lm.grid(self.t, self.n, method)
            x = self.rng.standard_normal((self.n, 31))
            w = self.rng.random(self.n)
            c = lm.fit(g, x, w)
            a = lm.expand(g, np.eye(g.count))
            b = a.T * w
            want = np.linalg.solve(b @ a + 0.65 * np.eye(g.count), b @ x)
            np.testing.assert_allclose(c, want, rtol=1.0e-10, atol=1.0e-10)
            np.testing.assert_array_equal(c, lm.reverse(g, lm.reverse(g, c)))
            np.testing.assert_allclose(a.sum(1), 1.0)

    def test_separate_budgets(self):
        src = fixture()
        y = lm.representation(src)
        self.assertEqual(y.shape, (self.n, 31))
        np.testing.assert_allclose(y[:, 1:].mean(1), 0.0, atol=1.0e-10)
        d = self.rng.standard_normal(y.shape) * 11.0
        mask = lm.support(src, self.t)
        for color in (0.0, 1.0):
            for volume in (0.0, 1.0):
                out = lm.apply(src, d, mask, color=color, volume=volume)
                expected = 18.0 * np.tanh(volume * d[:, 0] / 18.0) * mask
                np.testing.assert_allclose(
                    m.power(out), m.power(src) * np.exp(2.0 * DB * expected), atol=1.0e-14
                )
                np.testing.assert_allclose(m.ratio(out), m.ratio(src), atol=1.0e-13)
                self.assertIs(out.control, src.control)
        self.assertIs(src, lm.apply(src, np.zeros_like(y), mask))

    def test_group_norms(self):
        a = fixture()
        d = tempo.moves(a)
        for z in [*d.values(), cross.combine(d), cross.combine(d, True)]:
            for i, j in sh.BANDS:
                x = np.linalg.norm(z[:, i:j])
                y = np.linalg.norm(d["mild"][:, i:j])
                self.assertAlmostEqual(x, y, places=5)
        np.testing.assert_array_equal(
            cross.combine(d) + cross.combine(d, True), d["fast"] + d["mild"]
        )
