"""Numerical invariants of held-out blind recovery. No fitted bank is needed."""

from __future__ import annotations
import unittest
from unittest.mock import patch
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from . import coincidence
from .control import DB, split
from .test_intervention import artificial
from .coordinates import levels, decompose, minimum, move
from .intervention import interp
from .lesion import lesion, known_bound
from .lag_filter import project
from .posterior import estimate
from .timing import global_estimate, motion
from .recovery import alternative, rotate, fixed, score


class TestClocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = artificial(320)
        cls.t = np.arange(len(cls.c.voiced))
        cls.x = levels(cls.c.log_env)

    def test_coordinate_is_homogeneous(self):
        rng = np.random.default_rng(48)
        m = rng.standard_normal((64, self.x.shape[1]))
        cov = m.T @ m
        w = minimum(cov)
        p, s = decompose(self.x, w)
        gain = np.cos(self.t * 0.2) * 5.0
        altered = levels(self.c.log_env + DB * gain[:, None])
        q, r = decompose(altered, w)
        assert_allclose(q, p + gain, atol=1.0e-10)
        assert_allclose(r, s, atol=1.0e-10)
        assert_allclose(q + r, altered[:, 0])
        self.assertAlmostEqual(1.0, w.sum())
        with self.assertRaises(ValueError):
            decompose(self.x, 2 * w)

    def test_global_search(self):
        u = np.random.default_rng(904).standard_normal(len(self.t))
        for lag in range(-8, 9):
            m = move(self.c, self.x[:, 0], self.t + lag)
            diff = interp(self.x[:, 0], self.t + lag) - self.x[:, 0]
            assert_allclose(levels(m.log_env), self.x + diff[:, None], atol=1.0e-9)
            self.assertEqual(global_estimate(motion(interp(u, self.t + lag)), motion(u))[0], -lag)
        self.assertEqual(global_estimate(motion(u * 0.0), motion(u))[0], 0)

    def test_lag_bound_and_sham(self):
        for b in (True, False):
            for seed in (14, 33, 41, 1009):
                item = lesion(self.c, seed, type_b=b)
                for path in (item.x, item.y):
                    self.assertTrue((np.diff(path) >= 0.28 - 1.0e-10).all())
                    assert_array_equal(path[~self.c.voiced], self.t[~self.c.voiced])
                assert_allclose(interp(item.y, self.t + item.inverse), item.x, atol=1.0e-9)
                q = alternative(self.c, item.x, item.y, item.clean, np.eye(self.x.shape[1])[0])
                assert_allclose(q.log_env, item.broken.log_env, atol=1.0e-10)
                assert_allclose(split(q.log_env)[1], split(item.clean.log_env)[1], atol=1.0e-10)
                assert_allclose(
                    fixed(q, item.inverse).log_env, known_bound(item).log_env, atol=1.0e-10
                )
                sham = lesion(self.c, seed, type_b=b, severity=0.0)
                assert_array_equal(sham.clean.log_env, sham.broken.log_env)
                assert_array_equal(sham.inverse, np.zeros_like(sham.inverse))
        v = self.c.voiced
        a = np.random.default_rng(30).normal(size=len(v)) * 90.0
        d = project(a, v)
        self.assertTrue((np.abs(np.diff(d)) <= 0.68 + 1.0e-10).all())
        self.assertTrue((d[~v] == 0).all())

    def test_balanced_within_run(self):
        def capture(desc, i, j):
            return np.column_stack([i, j])

        with patch.object(coincidence, "load", return_value=self.c), patch.object(
            coincidence, "cross", capture
        ):
            pairs, labels = coincidence.sample({"seed": 3})
        pos = pairs[labels == 1]
        neg = pairs[labels == 0]
        assert_array_equal(pos[:, 0], pos[:, 1])
        self.assertTrue((neg[:, 0] != neg[:, 1]).all())
        assert_array_equal(np.sort(neg, axis=0), np.sort(pos, axis=0))
        for i, j in neg.astype(int):
            self.assertTrue(self.c.voiced[min(i, j) : max(i, j) + 1].all())

    def test_noop_and_orientation(self):
        v = self.c.voiced
        a = np.zeros((len(v), 11))
        assert_allclose(estimate(a, v, penalty=7.0, minimum=0.3), 0.0)
        a[:, 8] = 4.0
        k = estimate(a, v, penalty=7.0, minimum=0.3)
        self.assertGreater(np.mean(k[v]), 1.0)
        assert_allclose(estimate(a[:, ::-1], v, penalty=7.0, minimum=0.3), -k, atol=1.0e-10)
        assert_array_equal(k[~v], np.zeros((~v).sum()))
        z = rotate(self.x)
        assert_allclose(z[:, 0], self.x[:, 0])
        assert_allclose(
            z - z[:, [0]], np.roll(self.x - self.x[:, [0]], len(v) // 2, axis=0), atol=1.0e-10
        )
        q = score(self.x, self.x + 2.0, v)
        self.assertAlmostEqual(q["audio"], 0.0)
        self.assertAlmostEqual(q["bands"], 0.0)
