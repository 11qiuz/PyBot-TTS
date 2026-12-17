"""Tests for the constrained intervention and pitch measurement partitions."""

from __future__ import annotations
import unittest

import numpy as np
from ..c0_dynamics.aperture import Target
from ..c0_dynamics.feasible import lower, position
from . import support, pitch_readout


class SupportTests(unittest.TestCase):
    def test_projection(self):
        rng = np.random.default_rng(371)
        s = (81, 12)
        base = rng.uniform(-1.0, 1.0, s)
        mix = rng.uniform(-1.0, 1.0, s)
        w = support.importance(rng.normal(0.0, 23.0, s))
        target = support.aggregate(base, w)
        p = support.nearest(mix, w, target)
        self.assertTrue((abs(p) <= 1.0).all())
        np.testing.assert_allclose(support.aggregate(p, w), target, atol=1.0e-10)
        z = support.match_size(base, mix, p)
        np.testing.assert_allclose(
            np.linalg.norm(z - base, axis=1), np.linalg.norm(p - base, axis=1)
        )
        self.assertLessEqual(np.max(abs(z)), 1.0)
        # First-order condition for projection onto any convex set containing base.
        self.assertLess(np.max(((mix - p) * (base - p)).sum(1)), 1.0e-7)
        self.assertTrue(np.any(abs(p) == 1.0))

    def test_constraint_edges(self):
        r = np.zeros((2, 12))
        w = np.broadcast_to(np.eye(12)[0], r.shape)
        z = support.nearest(r, w, np.array([-1.0, 1.0]))
        self.assertEqual(z[0, 0], -1.0)
        self.assertEqual(z[1, 0], 1.0)
        self.assertFalse(z[:, 1:].any())
        with self.assertRaises(ValueError):
            support.nearest(r, w, np.full(2, -1.1))

    def test_variance_preserved(self):
        a = np.linspace(-0.9, 0.9, 12)[None, :]
        s = lower(a) + 0.22 * (1.0 - lower(a))
        t = Target(a * 0.0, a, s)
        other = support.replace_r(t, -a / 2)
        np.testing.assert_allclose(position(other.first, other.second), 0.22)

    def test_pitch_partition(self):
        strength = np.ones(5)
        r = pitch_readout.Estimate(np.array([120.0, 0.0, 0.0, 180.0, 200.0]), strength)
        b = pitch_readout.Estimate(np.array([122.0, 120.0, 0.0, 90.0, 0.0]), strength)
        o = pitch_readout.diff(r, b)
        for k in ("gross", "lost", "extra"):
            self.assertEqual(o[k], 0.2)
        self.assertAlmostEqual(o["mismatch"], 0.6)
        self.assertAlmostEqual(o["far"], 2.0 / 3.0)

    def test_tonal_search(self):
        t = np.arange(24000) / 24000
        y = np.cos(2 * np.pi * 150 * t) + 0.12 * np.sin(2 * np.pi * 300 * t)
        out = pitch_readout.read(y, np.arange(16, 180, 3), 0)
        for a in out.values():
            self.assertLess(np.max(abs(a.pitch - 150)), 1.0)
        silence = pitch_readout.read(np.zeros_like(t), np.arange(16, 180, 3), 0)
        for a in silence.values():
            self.assertFalse(a.pitch.any())
