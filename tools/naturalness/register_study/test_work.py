"""Check structural assumptions in the level-only, same-clock diagnostics."""

from __future__ import annotations
import unittest
import numpy as np
from types import SimpleNamespace
from . import workform as wf, notches
from ..c0_dynamics.control import level, split


class WorkTests(unittest.TestCase):
    def test_reentry(self):
        # Overlap widths 4, 6, 3, 1 sum to 14, endpoint difference 0 -> excess 7.
        m = notches.events(np.array([0.0, 4.0, -2.0, 1.0, -0.0]))
        self.assertEqual(m["extra"], 7)
        self.assertEqual(m["dip"], 3)
        self.assertEqual(m["where"], 2)
        for f in (np.arange(9.0), -np.arange(9.0), np.zeros(8)):
            self.assertEqual(notches.events(f)["extra"], 0)

    def test_homogeneous(self):
        rng = np.random.default_rng(124)
        n = 54
        v = rng.random(n) > 0.5
        q = rng.normal(size=(n, len(wf.HZ)))
        g = rng.normal(0, 23, size=(n, 1))
        np.testing.assert_allclose(
            wf.input_shape(q + g, v), wf.input_shape(q, v), rtol=0, atol=1e-13
        )

    def test_local(self):
        import copy

        rng = np.random.default_rng(20)
        n = 60

        class C(SimpleNamespace):
            def copy(self):
                return copy.deepcopy(self)

        c = C(
            log_env=rng.normal(size=(n, 21)),
            voiced=np.ones(n, bool),
            n_samples=n * 120,
            f0_hz=np.full(n, 110),
            bap=np.full((n, 6), 0.35),
        )
        p = c.copy()
        p.log_env += rng.normal(size=(n, 1))
        for reverse in (False, True):
            t = notches.counter(c, p, 120, 240, reverse)
            a, b = level(c.log_env), level(t.log_env)
            m = notches.mask(n, 120, 240) > 0
            np.testing.assert_allclose(a[~m], b[~m], rtol=0, atol=1.0e-12)
            np.testing.assert_allclose(np.exp(2 * a[m]).sum(), np.exp(2 * b[m]).sum(), rtol=1.0e-11)
            np.testing.assert_allclose(
                split(c.log_env)[1], split(t.log_env)[1], rtol=0, atol=1.0e-12
            )

    def test_path(self):
        x = np.zeros((4, wf.SIZE))
        x[1, 0] = x[2, 1] = 1.0
        g = wf.potential(x)
        d = wf.flux(x, g, 1)
        np.testing.assert_allclose(d, -wf.flux(x[::-1], g[::-1], 1)[::-1])
        np.testing.assert_allclose(d[:, : g.shape[1]].sum(0), 0.0)
        self.assertEqual(d[:, g.shape[1] :].sum(), 1.0)

    def test_integral(self):
        rng = np.random.default_rng(209)
        n = 85
        expected = rng.normal(size=n)
        diff = [expected[k:] - expected[:-k] for k in wf.STEPS]
        result = wf.integrate(expected, diff)
        np.testing.assert_allclose(expected, result, rtol=0, atol=1.0e-12)
        for shift in (0, 1, 10):
            grid = wf.cells(n, 11, shift)
            known = grid @ expected
            np.testing.assert_allclose(
                wf.integrate(expected, diff, wf.REG, grid, known), expected, atol=1.0e-11
            )
            p = wf.integrate(expected + 2, diff, wf.REG, grid, known)
            np.testing.assert_allclose(grid @ p, known, atol=1.0e-11)
            np.testing.assert_allclose(p, expected, atol=1.0e-11)


if __name__ == "__main__":
    unittest.main()
