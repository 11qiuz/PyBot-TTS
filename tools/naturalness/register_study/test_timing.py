"""Properties of the analytic clocks and path costs."""

from __future__ import annotations
import unittest
import numpy as np
from . import infill, interruptions, syllabic as sy, path_length as pl, channels


class GapTest(unittest.TestCase):
    def test_whole_pulses(self):
        a, b = 150.0, 150.0 + 0.06 * 24000
        for f in (85.0, 105.0, 140.0):
            t, p = infill.lattice(a, b, f, f)
            n = round(0.06 * f)
            self.assertEqual(len(t), n - 1)
            self.assertTrue(np.all(p > 55.0))
            self.assertTrue(np.all(np.diff(np.r_[a, t, b]) > 0.0))
            # Closed integral of f plus the endpoint-preserving quadratic.
            u = (t - a) / (b - a)
            cycles = 0.06 * f * u + (n - 0.06 * f) * (3 * u**2 - 2 * u**3)
            np.testing.assert_allclose(cycles, np.arange(1, n), atol=2.0e-5)
        self.assertIsNone(infill.lattice(0.0, 205.0, 90.0, 101.0))

    def test_detection(self):
        w = [
            dict(onset=q, punctuation="，" if i == 1 else "")
            for i, q in enumerate(["m", "", "n", "sh"])
        ]
        b = 32 * np.arange(4)
        t = np.column_stack([b, b + 6, b + 32])
        v = np.ones(128, bool)
        v[32:39] = False
        v[64:70] = False
        v[96:100] = False
        d = interruptions.classify(w, t, v)
        self.assertEqual([(q.index, q.first, q.end) for q in d], [(1, 32, 39)])
        v[24:26] = False
        self.assertFalse(interruptions.classify(w, t, v))


class RhythmTest(unittest.TestCase):
    def test_parseval(self):
        t = np.arange(1539)
        y = np.column_stack([np.sin(2 * np.pi * f * t / 200) for f in (1.0, 5.5, 17.0, 38.0)])
        m = sy.mass(y, (*sy.INDEX, 100))
        self.assertTrue((np.argmax(m, axis=0) == [0, 2, 4, 6]).all())
        w = channels.fade((0.5 + np.minimum(t, t[::-1])) / 21.0)
        q = y - np.average(y, axis=0, weights=w)
        np.testing.assert_allclose(m.sum(0), np.average(q * q, weights=w**2, axis=0), atol=2e-13)

    def test_clock(self):
        x = np.arange(60).reshape(15, 4)
        a = np.array([0, 3, 7, 9, 14])
        b = np.array([0, 5, 7, 15, 16])
        np.testing.assert_array_equal(sy.remap(x, a, a), x)
        np.testing.assert_array_equal(sy.remap(x, a, b)[b], x[a])
        with self.assertRaises(ValueError):
            sy.remap(x, b, a)

    def test_geodesic(self):
        t = np.linspace(0.12, 0.92, 29)
        x = np.zeros((1, len(t), 10))
        p = np.column_stack([np.sin(t) ** 2, np.cos(t) ** 2])
        x[0, :, :2] = np.log10(p + 10**-4.8 - 1e-6)
        x[0, :, 2:8] = -4.8
        y = pl.distance(x)
        np.testing.assert_allclose(y.sum(1)[0, 3] * 2.55, t[-1] - t[0], atol=4.0e-5)
        np.testing.assert_allclose(pl.distance(x[:, ::-1])[:, ::-1], y, atol=2.0e-14)
        self.assertTrue(np.all(y >= 0))

    def test_price(self):
        rng = np.random.default_rng(972)
        d = rng.uniform(size=(500, 4, 3))
        x = rng.normal(size=(500, 3))
        y = 32 * (0.55 + 0.15 * d[:, :, 0].sum(1) - 0.065 * d[:, :, 1].sum(1))
        a = pl.fit(x, d, y)
        b = pl.fit(x, d, y, free=True)
        self.assertTrue(np.all(a.price >= 0.0))
        self.assertTrue(a.price[0] > 0.12 and a.price[1] == 0.0)
        self.assertLess(b.price[1], -0.05)
        self.assertEqual(pl.fit(x, d[:, :, :0], y).price.size, 0)
