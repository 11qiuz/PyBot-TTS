"""Analytical recovery, strict masking, and stability on an off-grid measurement."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from .identity import probes, witnesses
from .secant import echo, geometry, bending, OFFSETS, apply
from .sweep import HORIZONS, SR, amplitudes, select_hidden, MAX_ORDER


class Identifiability(unittest.TestCase):
    def test_witness(self):
        x = witnesses()
        self.assertLess(x["grid_max_abs"], 1.0e-10)
        self.assertAlmostEqual(x["half_shift"], -20 * np.log10(3.0))
        self.assertGreater(x["two_endpoints"]["mid_gap"], 9.0)
        for key in ("broad", "narrow"):
            assert_allclose(np.array(x["two_endpoints"][key])[[0, -1]], 0, atol=1.0e-9)
        with self.assertRaises(ValueError):
            echo([100.0], 160, reflection=1.0)
        z = probes(100)["experiments"]
        self.assertLess(z["pole_0_exact"]["pole"], 1.0e-8)
        self.assertLess(z["parabola_0_exact"]["sweep"], 1.0e-9)
        for a in (0.5, 1.0):
            y = z[f"parabola_{a:g}_exact"]
            self.assertAlmostEqual(y["sweep"], a * y["linear"], places=8)

    def test_arbitrary_gain(self):
        k = np.array([5.0, 9.0])
        pitch = np.array([[112.0, 120.0, 126.0], [278.0, 276.0, 266.0]])
        x = (k[:, None, None] + OFFSETS) * pitch[:, :, None] / pitch[:, [1], None] - k[
            :, None, None
        ]
        y = -2 * x * x + 2 * x + np.array([12.0, -5.0, 16.0])[None, :, None]
        mid, m, d = geometry(k, pitch, y)
        assert_allclose(mid + bending(m, d), -5.0)
        assert_array_equal(bending(m * 0.0, d), [0.0, 0.0])
        with self.assertRaises(ValueError):
            geometry(k + 1, pitch, y)

    def test_masked_input(self):
        n = 120
        f = np.linspace(100.0, 124.0, n)
        a = np.random.default_rng(78).normal(-26.0, 5.0, (n, MAX_ORDER + 1))
        left = select_hidden(f, a[:, ::2], HORIZONS[0])
        odd = left.held(a[:, 1::2]).copy()
        a[:, 1::2] += 13.0
        right = select_hidden(f, a[:, ::2], HORIZONS[0])
        self.assertTrue(np.all(left.odd % 2 == 1))
        self.assertTrue(np.all((left.odd[:, None] + OFFSETS) % 2 == 0))
        self.assertGreater(len(right.time), 0)
        assert_allclose(right.held(a[:, 1::2]) - odd, 13.0)
        p = left.data()
        q = right.data()
        assert_array_equal(p.directed, q.directed)
        beta = [np.zeros(z.shape[1]) for z in (p.static, p.neighborhood, p.directed)]
        for k, y in apply(p, beta).items():
            assert_array_equal(y, apply(q, beta)[k])

    def test_aperture(self):
        # No overlap across 50 ms even at the lowest permitted pitch.
        self.assertGreater(HORIZONS[0] * 120, 2 * 456)
        t = np.arange(4800) / SR
        for f in (80.0, 93.0, 121.0, 169.0, 335.0, 400.0):
            x = np.cos(2 * np.pi * 5 * f * t)
            m = amplitudes(x, [2400], [f])[0]
            self.assertLess(m[[4, 6]].max() - m[5], -50.0)
            self.assertAlmostEqual(m[5], 20 * np.log10(0.5), delta=0.04)
            assert_allclose(amplitudes(-x, [2400], [f])[0], m)
        with self.assertRaises(ValueError):
            amplitudes(x, [2400], [65.0])


if __name__ == "__main__":
    unittest.main()
