"""Checks on synthetic outcomes, without loading the offline recognition stack."""

import unittest
import numpy as np
from . import effects as f, base as b


class TestEffects(unittest.TestCase):
    def test_shapley_interaction(self):
        u = np.array([0.2, -1.0, -0.3, 1.2])
        rows = {k: u * 0 + 3.0 for k in b.KINDS}
        for slot in b.MASKS:
            a, h, j = map(int, slot)
            rows[slot] += u * (2 * a + 4 * h - j + 3 * a * h * j + 6 * h * j)
        s = f.decompose(rows)
        for key, scale in [
            ("B", 3),
            ("C", 8),
            ("I", 3),
            ("111", 14),
            ("B_first", 2),
            ("C_last", 13),
            ("edge_interaction", 3),
            ("internal_interaction", 6),
        ]:
            np.testing.assert_allclose(s[key], scale * u, atol=1e-12, rtol=0)

    def test_exposures(self):
        raw = {k: np.array([0.3, 0.2]) for k in b.KINDS}
        raw["rim_inside"] += np.array([0.02, 0.03])
        raw["rim_edge"] += np.array([0.03, 0.01])
        s = f.decompose(raw)
        np.testing.assert_allclose(s["matched_IE"], [-0.01, 0.02])
        np.testing.assert_array_equal(s["matched_IL"], np.zeros(2))

    def test_negative(self):
        q = {k: np.ones(2) for k in b.KINDS}
        for v in (np.ones(1), np.array([1.0, np.nan]), np.ones((2, 2))):
            with self.assertRaises(ValueError):
                f.decompose({**q, "100": v})
        q.pop("000")
        with self.assertRaises(ValueError):
            f.decompose(q)

    def test_tied_sign_and_holm(self):
        a = f.sign(np.array([0.0, 1e-11, -1e-11, 1.0, 1.0, 1.0, 1.0]))
        self.assertEqual(a, dict(positive=4, negative=0, tied=3, p=0.125))
        self.assertEqual(f.sign(np.zeros(9))["p"], 1.0)
        q = f.holm(dict(a=0.036, b=0.035, c=0.8, d=0.82))
        np.testing.assert_allclose([q[x] for x in "abcd"], [0.14, 0.14, 1, 1])
        with self.assertRaises(ValueError):
            f.holm({"a": np.nan})
