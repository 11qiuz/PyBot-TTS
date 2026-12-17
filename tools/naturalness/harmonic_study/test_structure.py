"""Harmonic placement and invariant tests for W42c."""

import unittest
import numpy as np
from ..c0_dynamics.excitation import HZ
from ..register_study import ridges as rd
from . import structure as s, mixture as m
from .test_mixture import fixture


class StructureTest(unittest.TestCase):
    def test_harmonic_isolation(self):
        f = np.r_[56.01, 68.0, 75.0, 93.75, 108.0, 120.0, 190.0, 247.999]
        data = np.random.default_rng(737).normal(size=(len(f), s.N))
        data[:, 0] = 0.0
        curve = s.plateaus(f, data)
        i = np.arange(len(f))[:, None]
        j = (f[:, None] * np.arange(1, s.N + 1) / HZ[1]).astype(int)
        np.testing.assert_array_equal(curve[i, j], data)
        np.testing.assert_array_equal(curve[i, j + 1], data)
        self.assertTrue((curve[:, -1] == 0.0).all())

    def test_shape_and_power(self):
        a = fixture()
        g = s.boost(a)
        self.assertGreater(np.linalg.norm(g), 1.0)
        wrong = s.wrong_time(a.control, g)
        np.testing.assert_array_equal(s.wrong_time(a.control, wrong), g)
        self.assertGreater(np.linalg.norm(wrong - g), 0.1)
        for src in (a, m.redistribute(a, 0.7 * m.ratio(a))):
            d = s.lattice(a.control)
            for update in (g, wrong):
                out = s.apply(src, update)
                self.assertIs(src.magnitude_n, out.magnitude_n)
                self.assertIs(src.control, out.control)
                self.assertTrue(np.any(src.magnitude_h != out.magnitude_h))
                old = rd.command(src, d)[0][:, : s.N]
                new = rd.command(out, d)[0][:, : s.N]
                np.testing.assert_allclose(
                    s.remove_means(20 * np.log10(new / old)), update[d.row], atol=1.0e-9
                )

    def test_limits(self):
        a = fixture()
        zeros = np.zeros((len(a.control.voiced), s.N))
        self.assertIs(a, s.apply(a, zeros))
        with self.assertRaises(ValueError):
            s.apply(a, zeros + 15.0)
        with self.assertRaises(ValueError):
            s.apply(a, zeros[:, :-1])
