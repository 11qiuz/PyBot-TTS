"""Acoustic conservation, protected question endings, and identity checks."""

from __future__ import annotations
from types import SimpleNamespace
import unittest
import numpy as np
from . import actuation as ac, gesture as gs, mixture as m
from .test_mixture import fixture


class ActuationTest(unittest.TestCase):
    def test_turns(self):
        a = fixture()
        old = np.sin(gs.radius(a)) ** 2
        aim = old + 0.62 * (1.0 - old)
        b = ac.power_move(a, aim)
        ix = a.control.voiced
        np.testing.assert_allclose((np.sin(gs.radius(b)) ** 2)[ix], aim[ix], rtol=1.0e-8)
        c = ac.power_move(b, np.zeros_like(old))
        self.assertTrue((gs.radius(c)[ix] < gs.radius(b)[ix]).all())
        np.testing.assert_allclose(m.power(c), m.power(a), rtol=1.0e-8, atol=1.0e-12)
        np.testing.assert_array_equal(c.magnitude_n[~ix], a.magnitude_n[~ix])
        with self.assertRaises(ValueError):
            ac.power_move(a, aim + 1.0)

    def test_finals(self):
        src = fixture()
        a = SimpleNamespace(
            stage=SimpleNamespace(t=np.array([[0, 9, 29], [31, 39, 61]])),
            words=[dict(punctuation="", onset="t"), dict(punctuation="？", onset="m")],
            plan=src,
            want=m.power(src),
        )
        d = np.ones((2, gs.N)) * -6.0
        d[:, gs.OPEN] = 5.0
        scale, bend, level, air, tone = ac.curves(a, d)
        self.assertGreaterEqual(scale[39:61].sum(), 15.99)
        self.assertGreaterEqual(scale[:9].sum(), 8.99)
        self.assertGreaterEqual(level[49], -3.01)
        np.testing.assert_array_equal(scale[29:31], np.ones(2))
        changed = ac.execute(a, d)
        self.assertGreaterEqual(changed.spans[1, 2] - changed.spans[1, 1], 15)
        untouched = ac.execute(a, 0.0 * d)
        self.assertIs(untouched.src, src)
