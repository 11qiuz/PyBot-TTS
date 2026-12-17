"""Second implementation of the W85b constrained least-squares test problem."""

from __future__ import annotations
import unittest

import numpy as np
from scipy.optimize import minimize, LinearConstraint

from .factor import split


class Decomposition(unittest.TestCase):
    def check_case(self, p, voiced, ids, d, rate=0.62):
        original = [np.copy(x) for x in (p, voiced, ids, d)]
        result = split(p, voiced, ids, d, rate)
        for before, after in zip(original, (p, voiced, ids, d), strict=True):
            np.testing.assert_array_equal(before, after)
        level, shape = result["level"], result["shape"]
        np.testing.assert_allclose(level + shape, d, atol=1e-11, rtol=0)
        self.assertAlmostEqual(float(np.mean(shape)), 0.0, places=10)
        edge = voiced[1:] & voiced[:-1]
        baseline = np.diff(p)[edge]
        limits = np.maximum(rate, np.abs(baseline))
        selection = np.eye(len(p))[:, ids]
        for name in ("base", "level", "shape", "both", "explicit"):
            steps = np.diff(p + selection @ result[name])[edge]
            self.assertTrue(np.all(np.abs(steps) <= limits + 1e-8), name)
        matrix = np.diff(selection, axis=0)[edge]
        correction = np.r_[baseline, baseline + matrix @ d]
        both = np.vstack([matrix, -matrix])
        bounds = np.tile(limits, 2)
        constraints = [LinearConstraint(np.ones((1, len(ids))), [d.sum()], [d.sum()])]
        if len(baseline):
            constraints.append(LinearConstraint(both, -bounds - correction, bounds - correction))
        opt = minimize(
            lambda u: 0.5 * ((u - d.mean()) ** 2).sum(),
            d,
            jac=lambda u: u - d.mean(),
            constraints=constraints,
            method="SLSQP",
            options={"ftol": 1e-12, "maxiter": 300},
        )
        self.assertTrue(opt.success, opt.message)
        np.testing.assert_allclose(level, opt.x, rtol=0, atol=2e-6)

    def test_with_both_boundaries_and_gaps(self):
        rng = np.random.default_rng(85018)
        for count in (7, 11, 16, 28):
            for i in range(14):
                n = count + 2
                ids = np.arange(1, n - 1, dtype=int)
                mask = np.ones(n, bool)
                if i % 4 == 1:
                    mask[[0, -1]] = False
                elif i % 4 == 2:
                    mask[-1] = False
                elif i % 4 == 3:
                    mask[n // 2] = False
                    ids = ids[mask[ids]]
                p = np.cumsum(rng.uniform(-0.32, 0.32, n))
                # Pin the first and last exteriors. Bridges guarantee that the whole
                # pitch intervention is feasible even with two voiced neighbours.
                path = np.cumsum(rng.uniform(-0.27, 0.27, n))
                path -= np.linspace(path[0], path[-1], n)
                scale = 0.3 / np.maximum(0.3, np.max(abs(np.diff(path))))
                self.check_case(p, mask, ids, path[ids] * scale)

    def test_symmetric_shifts_and_existing_steep_pitch(self):
        p = np.array([0, 0.0, 0.8, 1.1, 1.1, 1.25, 1.4, 1.4])
        d = np.array([0.2, 0.2, 0.5, 0.9, 1.1, 0.6])
        for sign in (-1, 1):
            self.check_case(sign * p, np.ones(len(p), bool), np.arange(1, 7), sign * d)

    def test_no_continuation(self):
        d = np.array([-4.8, -5.0, -5.1, -4.7])
        p = np.zeros(6)
        v = np.array([False, True, True, True, True, False])
        ids = np.arange(1, 5)
        y = split(p, v, ids, d)
        np.testing.assert_allclose(y["level"], d.mean(), atol=1e-12)
        self.check_case(p, v, ids, d)

    def test_invalid_targets(self):
        p = np.zeros(7)
        v = np.ones(7, bool)
        for ids in (
            [1, 3, 2, 4],
            [0, 1, 3, 3],
            [1, 2, 3],
            [1, 2, 3, 7],
            [-1, 1, 2, 3],
            np.arange(4, dtype=float),
        ):
            with self.assertRaises(ValueError):
                split(p, v, ids, np.zeros(len(ids)))
        for d in ([0, 0, 1, 0], [0, 0, 0, np.nan], [0, 0, 0], [-2] * 4):
            with self.assertRaises(ValueError):
                split(p, v, np.arange(1, 5), d)
        with self.assertRaises(ValueError):
            split(p, v, np.arange(4), np.zeros(4), rate=0)
        v[2] = False
        with self.assertRaises(ValueError):
            split(p, v, np.arange(4), np.zeros(4))


if __name__ == "__main__":
    unittest.main()
