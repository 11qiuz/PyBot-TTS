"""Independent checks of the two different crossed bootstrap procedures."""

from __future__ import annotations
import unittest
import numpy as np
from . import wiki_results as wk, enroll_results as er, stats


def norm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class Holdouts(unittest.TestCase):
    def test_reweighted_anchor_normalization(self):
        rng = np.random.default_rng(117)
        a, b, z = [norm(rng.normal(size=(n, 5))) for n in (8, 8, 12)]
        got = wk.bootstrap(a, b, z)
        fix = norm(z.mean(0))
        self.assertAlmostEqual(got["delta"], ((b - a) @ fix).mean(), places=12)
        raw = np.random.default_rng(85073).multinomial(12, np.ones(12) / 12, size=stats.REPS)
        refs = norm(raw @ z)
        points = refs @ (b - a).T
        all_points = (stats.weights(8) * points).sum(1) / 8
        np.testing.assert_allclose(
            got["interval"], np.quantile(all_points, [0.025, 0.975]), atol=1e-13, rtol=0
        )
        np.testing.assert_allclose(
            got["fixed_text_interval"],
            np.quantile(points.mean(1), [0.025, 0.975]),
            atol=1e-13,
            rtol=0,
        )
        self.assertEqual(got["improved_anchors"], int((((b - a) @ z.T).mean(0) > 0).sum()))

    def test_no_change_and_sign_swap(self):
        x = np.tile([1.0, 0], (3, 1))
        y = np.array([[1.0, 0], [0.0, 1], [0.0, 1]])
        refs = np.tile([0.0, 1], (12, 1))
        np.testing.assert_allclose(wk.bootstrap(y, y, refs)["interval"], [0.0, 0.0])
        got = wk.bootstrap(x, y, refs)
        self.assertEqual(got["improved_anchors"], 12)
        self.assertAlmostEqual(got["delta"], 2 / 3, places=13)
        self.assertEqual(got["interval"], stats.means([0, 1, 1])["interval"])
        np.testing.assert_allclose(
            wk.bootstrap(y, x, refs)["interval"], -np.asarray(got["interval"])[::-1]
        )

    def test_missing_pairs_and_bad_anchors(self):
        x = np.tile([1.0, 0], (6, 1))
        z = np.tile([0.0, 1], (12, 1))
        for a, b, c in (
            (x[:-1], x, z),
            (x, x, z[1:]),
            (x, x, z * 2),
            (x, x, np.r_[z[:6], -z[6:]]),
        ):
            with self.assertRaises(ValueError):
                wk.bootstrap(a, b, c)

    def test_changed_reference_by_sentence(self):
        rng = np.random.default_rng(126)
        item = rng.integers(-2, 4, (9, 12)).astype(float)
        den = rng.integers(4, 20, 9)
        result = er.double_sample(item, den)
        t = stats.weights(len(den))
        a = np.random.default_rng(85091).multinomial(12, [1 / 12] * 12, size=stats.REPS)
        direct = np.einsum("ij,jk,ik->i", t, item, a) * 100 / (t @ den) / 12
        np.testing.assert_allclose(
            result["both"], np.quantile(direct, [0.025, 0.975]), atol=1e-12
        )
        self.assertAlmostEqual(result["delta"], 100 * np.sum(item) / (12 * den.sum()))
        # If identical clips are repeated, reweighting clips has no effect.
        d = np.tile(item[:, 0:1], (1, 12))
        q = er.double_sample(d)
        np.testing.assert_allclose(q["interval"], q["both"], atol=1e-12)
        self.assertAlmostEqual(q["delta"], float(item[:, 0].mean()))
        for bad in (np.zeros((2, 11)), np.ones((1, 12)), np.full((2, 12), np.inf)):
            with self.assertRaises(ValueError):
                er.double_sample(bad)
        with self.assertRaises(ValueError):
            er.double_sample(d, np.zeros(9))

    def test_difference_of_changes(self):
        x = np.arange(7)
        y = x + np.arange(1, 8)
        n = 10 + np.arange(7)
        self.assertEqual(er.contrast(x, y, None)["delta"], 4)
        self.assertAlmostEqual(er.contrast(x, y, n)["delta"], 100 * 28 / n.sum())
        cases = [dict(uid=str(i), seed=5, text=str(i), n=1) for i in range(4)]
        with self.assertRaises(ValueError):
            er.compare_same((cases, cases, cases, cases[::-1]))


if __name__ == "__main__":
    unittest.main()
