"""The statistics and excitation for weak continuations cannot edit ongoing speech."""

import unittest
import numpy as np
from . import (
    quiet as q,
    exhalation as ex,
    falloff as fo,
    loops,
    falloff_test as ft,
    falloff_results,
)
from ..c0_dynamics.control import HOP
from ..c0_dynamics.corpus import read


class ExhaleTest(unittest.TestCase):
    def test_edges(self):
        db = np.r_[
            np.full(34, -42.0),
            np.zeros(15),
            np.full(38, -22.0),
            np.zeros(15),
            np.full(8, -20.0),
            np.zeros(15),
            np.full(11, -29.0),
        ]
        x = np.tile(db[:, None] * 0.1, (1, 10))
        self.assertEqual(q.cuts(x), [(49, 87)])
        a = q.measure(x, 5)
        self.assertEqual((a["pre"], a["internal"], a["short"], a["post"]), (34.0, 38.0, 8.0, 11.0))
        self.assertEqual(a["fall"] + a["rise"] + a["middle"], a["internal"])
        np.testing.assert_allclose(q.shape(x), 0.0, atol=1e-12)

    def test_signal(self):
        rng = np.random.default_rng(60)
        n = 170
        y = rng.normal(0.0, 0.05, size=n * HOP)
        y[30 * HOP : 100 * HOP] = 0.0
        y[138 * HOP :] = 0.0
        u = ex.observe(y, n)
        x = loops.observe(y, n)
        np.testing.assert_allclose(10 * x[:, 8], u.level, atol=3e-9)
        mask = np.zeros_like(y, dtype=bool)
        for a, b in fo.windows(u, fo.DEFAULT):
            mask[a * HOP : b * HOP] = True
        self.assertEqual(len(list(fo.windows(u, fo.DEFAULT))), 2)
        for k, p in fo.MODES.items():
            with self.subTest(name=k):
                z = fo.apply(y, u, 315, p)
                np.testing.assert_array_equal(z[~mask], y[~mask])
                if p is not None:
                    self.assertGreater(np.std(z[mask] - y[mask]), 1.0e-7)
                    np.testing.assert_array_equal(fo.apply(y, u, 315, p), z)
                    self.assertFalse(np.array_equal(fo.apply(y, u, 316, p), z))
                else:
                    self.assertIs(z, y)

    def test_variance(self):
        rng = np.random.default_rng(61)
        p = rng.uniform(0.0001, 5.0, size=100)
        s = rng.normal(0.0, 4.0, size=(len(p), ex.K))
        mag = fo.spectrum(p, s)
        k = (ex.HZ >= 60.0) & (ex.HZ <= 8620.0)
        obs = np.sum(mag[:, k] ** 2, axis=1) * np.sum(ex.HANN**2) * 2.0
        np.testing.assert_allclose(obs, p, rtol=2e-12)

    def test_export_order(self):
        z = read(falloff_results.corpus.DOCS / (ft.NAME + "_inside.json"))
        self.assertEqual(z["count"], 7)
        self.assertEqual(set(z["means"]), set(fo.MODES))
        self.assertGreater(len(ft.EDGE), 0)
        for a, b, k in ft.EDGE:
            self.assertIn(k, z["contrasts"][a + "-" + b])
