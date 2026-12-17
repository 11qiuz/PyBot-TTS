"""Mechanical checks of the pitch comparison instrument with known synthetic signals."""

from __future__ import annotations
import unittest

import numpy as np
from numpy.testing import assert_allclose
from .coherence import measure, correlations, interior
from .control import SR
from .test_intervention import artificial


class TestInstrument(unittest.TestCase):
    def test_overlap_norm(self):
        r = np.random.default_rng(810)
        q = r.standard_normal((3, 51))
        widths = np.array([34, 51, 45])
        for v, n in zip(q, widths, strict=True):
            v[n:] = 0.0
        out = correlations(q, widths, 16)
        for j, n in enumerate(widths):
            for k in range(17):
                a = q[j, : n - k]
                b = q[j, k:n]
                self.assertAlmostEqual(out[j, k], a @ b / np.sqrt((a @ a) * (b @ b)), places=12)
        with self.assertRaises(ValueError):
            correlations(q, widths, 34)

    def test_tones_and_lag(self):
        c = np.arange(2300, 22000, 199)
        t = np.arange(SR) / SR
        x = sum(
            np.cos(2 * np.pi * t * f + 0.2)
            for f in (200, 600, 800, 1000, 2000, 2400, 5000, 5600, 6000)
        )
        pitch = np.full(len(c), 200.0)
        m = measure(x, c, pitch)
        assert_allclose(m[:, :, :, 0], 1.0, atol=1.0e-7)
        guided = measure(x, c, pitch * 1.045)
        self.assertGreater(guided[:, 1, 0, 1].mean(), 0.99)
        self.assertLess(guided[:, 1, 0, 0].mean(), 0.85)
        self.assertAlmostEqual(guided[:, 1, 0, 2].mean(), 0.045, places=4)
        with self.assertRaises(ValueError):
            measure(x, c, pitch * 0.0)
        with self.assertRaises(ValueError):
            measure(x, np.zeros_like(c), pitch)

    def test_added_aspiration(self):
        c = np.arange(3000, 43000, 311)
        t = np.arange(SR * 2) / SR
        rnd = np.random.default_rng(746)
        n = rnd.standard_normal(len(t))
        s = sum(np.cos(2 * np.pi * t * f) / 12 for f in (500, 625, 750, 1000, 1125))
        out = [
            measure(x, c, np.full(len(c), 125.0), edges=((400, 1400),))[:, 0, 0].mean(0)
            for x in (s, s + n, n)
        ]
        self.assertGreater(out[0][1], out[1][1])
        self.assertGreater(out[1][1], out[2][1])
        self.assertLess(abs(out[2][0]), 0.05)

    def test_border(self):
        c = artificial()
        keep = interior(c)
        self.assertTrue(keep.any())
        self.assertFalse((keep & ~c.voiced).any())
