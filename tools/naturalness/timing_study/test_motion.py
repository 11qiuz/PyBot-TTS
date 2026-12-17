"""Permutation and exposure checks, independent of any cached speech."""

from itertools import permutations
import unittest
import numpy as np
from . import base as b, motion as m


class TestMotion(unittest.TestCase):
    def setUp(self):
        self.v = np.r_[np.zeros(7, bool), np.ones(86, bool), np.zeros(2, bool), np.ones(31, bool)]
        self.span = np.array([[0, 7, 30], [30, 33, 56], [56, 65, 93], [96, 96, 125]])
        rng = np.random.default_rng(8390)
        self.power = np.exp(rng.normal(size=len(self.v)))
        self.d = rng.normal(size=(len(self.v), 19))
        self.active = np.ones_like(self.d, dtype=bool)
        self.active[::3, :4] = False
        self.g, self.op, self.meta = m.treatment(
            self.d, self.v, self.span, self.power, self.active
        )

    def test_involution(self):
        x = np.arange(len(self.v))
        for k in b.MASKS:
            idx = self.g.order(k)
            np.testing.assert_array_equal(idx[idx], x)
            np.testing.assert_array_equal(self.v[idx], self.v)
        for order in permutations(["100", "010", "001"]):
            idx = x.copy()
            for k in order:
                idx = idx[self.g.order(k)]
            np.testing.assert_array_equal(idx, self.g.index)
        u = np.concatenate([self.d[i:j][::-1] for i, j in ((0, 7), (7, 93), (93, 95), (95, 126))])
        np.testing.assert_array_equal(self.op("111"), u)
        self.assertTrue(all(np.any(mask) for mask in self.g.masks))
        np.testing.assert_array_equal(self.op("111")[self.g.index], self.d)

    def test_rime_protection(self):
        u = self.d.copy()
        for a, b0 in ((11, 26), (37, 52), (69, 89), (100, 121)):
            u[a:b0] = self.d[a:b0][::-1]
        np.testing.assert_array_equal(u, self.op("rime"))
        p = (self.g.local_depth < b.WINDOW) | ~self.g.vowel
        for k in ("rime", "smooth", "core_rime"):
            np.testing.assert_array_equal(self.d[p], self.op(k)[p])
        z = self.g.distance < b.WINDOW
        for k in ("011", "inside", "core_inside", "rim_inside"):
            np.testing.assert_array_equal(self.op(k)[z], self.d[z])

    def test_identity_and_taper(self):
        for k in b.KINDS:
            np.testing.assert_allclose(self.op(k).sum(0), self.d.sum(0), rtol=0, atol=1e-11)
        np.testing.assert_allclose(
            self.op("edge") + self.op("inside") - self.d, self.op("111"), rtol=0, atol=1e-12
        )
        np.testing.assert_array_equal(m.cosine(np.arange(4)), 0.0)
        self.assertEqual(m.cosine(8), 1.0)
        self.assertTrue(np.all(np.diff(m.cosine(np.arange(9))) >= 0.0))

    def test_matched(self):
        for a, c in (("rim_edge", "rim_inside"), ("core_inside", "core_rime")):
            x, y = (self.meta["actions"][k]["gain_db"] for k in (a, c))
            self.assertGreater(x, 0.0)
            self.assertAlmostEqual(x, y)
        np.testing.assert_allclose(
            m.spectral_norm(self.d, self.power, self.active),
            m.spectral_norm(self.d + self.power[:, None], self.power, self.active),
            rtol=1e-13,
        )

    def test_short(self):
        for n in range(1, 12):
            v = np.ones(n, bool)
            d = np.arange(n * 8).reshape(n, 8).astype(float)
            g, op, t = m.treatment(d, v, np.array([[0, 0, n]]), np.ones(n), np.ones_like(d, bool))
            np.testing.assert_array_equal(op("111"), d[::-1])
            if n <= 9:
                np.testing.assert_array_equal(op("rime"), d)
            self.assertEqual(t["actions"]["core_inside"]["gain_db"], 0.0)
            self.assertEqual(len(g.local), n)

    def test_reject(self):
        for s in (
            np.array([[0, 4, 2]]),
            np.array([[0, 0, 10], [9, 12, 14]]),
            np.array([[-1, 0, 2]]),
            np.array([[4.0, 7.0, 12.0]]),
        ):
            with self.assertRaises(ValueError):
                m.layout(self.v, s)
        for power in (-self.power, np.zeros_like(self.power), self.power[:-1]):
            with self.assertRaises(ValueError):
                m.treatment(self.d, self.v, self.span, power, self.active)
