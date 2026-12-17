"""First and second variations, clock gauge and inference support."""

import unittest
import numpy as np
from . import clocks, clock_field as cf, loops
from .test_loops import syllables


class ClockTest(unittest.TestCase):
    def test_exact_variation(self):
        rng = np.random.default_rng(7136)
        for n in (2, 3, 30, 121):
            x = rng.normal(size=(n, cf.K))
            m = rng.normal(size=(3, cf.K))
            p = cf.tangent(x, m)
            J = cf.jacobian(x)
            np.testing.assert_allclose(
                cf.area(x + p) - cf.area(x) - cf.area(p), J @ m.ravel(), atol=3e-13
            )
            np.testing.assert_allclose(J[:, : cf.K].sum(1), 0.0, atol=2e-14)
            np.testing.assert_allclose(p[[0, -1]], 0.0, atol=1e-15)

    def test_families(self):
        self.assertEqual(cf.group("h"), -1)
        self.assertEqual(cf.group("sh"), 0)
        self.assertEqual(cf.group("j"), 1)
        self.assertEqual(cf.group("ch"), 2)
        for k, v in cf.profile().items():
            with self.subTest(model=k):
                np.testing.assert_allclose(v[:, 0].sum(1), 0.0, atol=1e-10)
        np.testing.assert_allclose(clocks.GRID.sum(0), clocks.TAPER)
        self.assertTrue(np.all(clocks.GRID >= 0.0))

    def test_support(self):
        w, t = syllables()
        rng = np.random.default_rng(202612)
        x = rng.normal(size=(144, loops.WIDTH))
        mask = np.zeros(len(x), bool)
        for a, b in ((16, 40), (64, 88), (88, 112)):
            mask[a + 1 : b] = True

        def change(key):
            return clocks.adjustment(x, w, t, key)

        for k in clocks.ARMS:
            if k in ("base", "early"):
                continue
            y = change(k)
            self.assertFalse(y[~mask].any())
            self.assertGreater(abs(y).sum(), 0)
            self.assertLessEqual(abs(y).max(), 9.0)
        np.testing.assert_array_equal(change("clock"), -change("back"))
        np.testing.assert_array_equal(change("magnitude"), -change("reverse"))
        self.assertFalse(clocks.adjustment(x, w[:1], t[:1], "total").any())

    def test_manufactured_data(self):
        m = np.zeros((3, cf.K))
        m[0] = np.linspace(-1.2, 1.2, cf.K)
        rng = np.random.default_rng(4728)
        x = [rng.normal(size=(40, cf.K)) for _ in range(80)]
        j = np.stack([cf.jacobian(q) for q in x])
        b = np.stack([cf.area(q) for q in x])
        y = b + j @ m.ravel()
        data = cf.Material(np.arange(len(x)), np.arange(len(x)) % 3, j, b, y)
        np.testing.assert_allclose(cf.estimate(data, "one", weight=0.0), m, atol=2e-7)
