"""SV9 deterministic frequency, dynamics and identification controls."""

from __future__ import annotations
import unittest
import numpy as np
from . import bands, band_results as results


class Isolation(unittest.TestCase):
    def test_soft_boundaries(self):
        w = bands.weights(np.array([0.0, 300, 375, 450, 3300, 3660, 4020, 12000]))
        np.testing.assert_allclose(
            w,
            [
                [1, 1, 0.5, 0, 0, 0, 0, 0],
                [0, 0, 0.5, 1, 1, 0.5, 0, 0],
                [0, 0, 0, 0, 0, 0.5, 1, 1],
            ],
            rtol=0,
            atol=1e-14,
        )
        np.testing.assert_allclose(w.sum(0), 1)
        w = bands.weights(bands.HZ)
        self.assertEqual(w.shape, (3, 513))
        self.assertTrue(np.all(np.diff(w[0]) <= 0) and np.all(np.diff(w[2]) >= 0))

    def test_irregular_runs(self):
        z = np.arange(27).reshape((9, 3)).astype(float)
        flags = np.array([0, 0, 1, 1, 1, 0, 1, 0, 0], bool)
        q = bands.parts(z, flags)
        np.testing.assert_allclose(q["static"] + q["variation"], z)
        np.testing.assert_allclose(q["reverse"], z[[1, 0, 4, 3, 2, 5, 6, 8, 7]])
        np.testing.assert_allclose(bands.parts(q["reverse"], flags)["reverse"], z)
        for mask in (flags, ~flags):
            np.testing.assert_allclose(q["variation"][mask].sum(0), 0, atol=1e-14)
            np.testing.assert_allclose(q["static"][mask][0], z[mask].mean(0))
        np.testing.assert_allclose(bands.parts(z, np.ones(9, bool))["reverse"], z[::-1])
        with self.assertRaises(ValueError):
            bands.parts(z, flags[1:])

    def test_frequency_margins_and_dynamics(self):
        x = {}
        v = np.array([-3.0, 0.0, 1.0, 2.0])
        for k in bands.CELLS:
            a, b, c = map(int, k)
            x[k] = (1 + a + 2 * b + c - 2 * b * c + 3 * a * b * c) * v
        x.update(static=2 * v, variation=3 * v, reverse=4 * v)
        d = results.split(x)
        for k, w in (
            ("low", 2),
            ("mid", 2),
            ("high", 1),
            ("low_first", 1),
            ("low_last", 4),
            ("low_mid", 1.5),
            ("mid_high", -0.5),
            ("static", 2),
            ("variation", 3),
            ("joint", 2),
            ("timing", 2),
            ("full", 5),
        ):
            np.testing.assert_allclose(d[k], w * v, atol=1e-12, rtol=0)
        with self.assertRaises(ValueError):
            results.split({k: y for k, y in x.items() if k != "011"})
        with self.assertRaises(ValueError):
            results.split(dict(x, variation=v[1:]))


if __name__ == "__main__":
    unittest.main()
