"""Synthetic probes of the inverse and the orientation of the paired contrasts."""

from unittest import TestCase
import numpy as np
from . import actual as a, physical as p


class Checks(TestCase):
    def test_both_sides(self):
        for first, second in ((0.075, 0.050), (0.050, 0.075), (0.08, 0.08)):

            def fn(k, x):
                return (first if k == "rim_edge" else second) * x * x

            key, goal, alpha = a.solve(first, second, fn)
            self.assertEqual(key, "rim_inside" if first < second else "rim_edge")
            self.assertEqual(goal, min(first, second))
            self.assertAlmostEqual(alpha, np.sqrt(goal / max(first, second)), places=5)
            self.assertLess(abs(fn(key, alpha) - goal), 1e-5)

    def test_invalid_pair(self):
        for a0 in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                a.solve(a0, 0.01, lambda *_: 1.0)
        with self.assertRaises(ValueError):
            a.solve(0.1, 0.2, lambda *_: 0.5)

    def test_edge_minus_inside(self):
        def row(i, delta):
            return dict(
                text="例",
                uid=str(i),
                seed=i,
                frames=2400,
                n=1,
                carrier=0,
                edits=delta,
                gain_db=delta,
                f50=120.0,
                **{k: 0.6 - 0.01 * delta for k in p.MODELS},
                **{k: delta for k in p.MEASURES}
            )

        base, inner, edge, tuned = ([row(i, d) for i in range(22)] for d in (0, 1, 3, 2))
        cmp = p.compare(
            dict(control=p.paired(base, edge, inner), physical=p.paired(base, tuned, inner))
        )
        np.testing.assert_allclose(cmp["control"]["campp_ind"], 0.02)
        np.testing.assert_allclose(cmp["physical"]["ecapa_ind"], 0.01)
        np.testing.assert_allclose(cmp["difference"]["wavlm_ind"], -0.01)
        np.testing.assert_array_equal(cmp["control"]["cer"], 2.0)
        np.testing.assert_array_equal(cmp["physical"]["cer"], 1.0)
        with self.assertRaises(ValueError):
            p.paired(base, edge, inner[::-1])
