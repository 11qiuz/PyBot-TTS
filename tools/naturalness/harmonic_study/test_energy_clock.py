"""Invariance checks for W49b, including onset of a sound next to silence."""

import unittest
from types import SimpleNamespace
import numpy as np
from . import reading_style as rs, energy_clock as ec


class Budget(unittest.TestCase):
    def test_growth_on_attack(self):
        h = np.array([[0.0, 0.0], [10.0, 16.0], [0.0, 0.0]])
        t = np.array([0.0, 1e-8, 0.99, 1.0, 1.999999, 2.0])
        x = ec.rms(h, t)
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue(
            np.allclose(x**2, np.minimum(t, 2.0 - t)[:, None] * h[1] ** 2, rtol=1e-11, atol=1e-18)
        )
        for bad in [[-0.01], [2.1], [np.nan]]:
            with self.assertRaises(ValueError):
                ec.rms(h, bad)
        with self.assertRaises(ValueError):
            ec.rms(-h, t)

    def test_budget(self):
        x = rs.distribute(np.array([100.0, 0.01, 0.001, 0.0001, 1.0, 1.0, 1.0]), 2.0)
        self.assertTrue((x >= 0).all() and (x <= 0.70).all())
        self.assertAlmostEqual(x.sum(), 2.0)
        self.assertAlmostEqual(x[0], 0.70)
        with self.assertRaises(ValueError):
            rs.distribute(np.zeros(3), 1)

    def test_equal_time(self):
        spans = np.array([[5, 13, 44], [44, 55, 81], [121, 122, 152], [154, 154, 171]])
        v = np.arange(180) % 27 > 3
        it = SimpleNamespace(spans=spans, src=SimpleNamespace(control=SimpleNamespace(voiced=v)))
        w = [
            dict(onset="t", word_end=True, light=False, strength=z, punctuation=p)
            for z, p in zip([0, 0.7, -0.4, 0.1], ["", "，", "", "。"])
        ]
        a, b, c = [rs.clock(it, w, k) for k in ("constant", "broad", "rotate")]
        for x in (a, b, c):
            self.assertTrue(np.all(x >= 1) and np.all(x <= 1.70))
            self.assertAlmostEqual(x.sum(), 180 + round(76 * 0.14) + round(48 * 0.14))
            self.assertTrue(np.all(x[81:121] == 1))
            self.assertTrue(np.all(x[152:154] == 1))
        self.assertTrue(np.allclose(np.sort(b), np.sort(c)))
        self.assertFalse(np.allclose(a, b))
        self.assertFalse(np.allclose(b, c))
