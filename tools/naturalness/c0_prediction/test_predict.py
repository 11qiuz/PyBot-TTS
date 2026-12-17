"""Mathematical and interface checks. No raw TRAIN input required by these tests."""

from __future__ import annotations

import unittest
from unittest.mock import patch
import numpy as np

from ..c0_dynamics.aperture import Target
from ..c0_dynamics.control import clean, load, select
from ..c0_dynamics.feasible import lower
from ..c0_dynamics.intervention import runs
from . import depth, features, moments, factorial, evaluation, corpus


class MixtureTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(210)
        z = rng.uniform(-1, 1, (5, 14, 12, 5))
        g = np.stack([z.mean(-1), (2 * z**2 - 1).mean(-1), (z**2).mean(-1)], axis=-1)
        self.voiced = np.ones(14, bool)
        self.voiced[0] = False
        self.z = z
        self.g = g
        self.m = moments.combine(np.zeros((14, 12)), g, self.voiced)

    def test_mixture(self):
        m = self.m
        np.testing.assert_allclose(m.within[1:], self.z.var(-1).mean(0)[1:], atol=1e-12)
        np.testing.assert_allclose((m.within + m.between)[1:], self.z.var((0, 3))[1:], atol=1e-12)
        np.testing.assert_allclose(m.remove("both").second[1:], lower(m.mean.first)[1:], atol=1e-12)
        for key in ("between", "within", "both"):
            self.assertTrue(np.all(m.remove(key).second >= lower(m.mean.first) - 1e-10))
            self.assertFalse(m.remove(key).second[0].any())

    def test_impossible_mix(self):
        g = self.g.copy()
        g[..., 2] = -1.0
        with self.assertRaises(ValueError):
            moments.combine(self.m.mean.db, g, self.voiced)

    def test_four_axes(self):
        p = self.m.mean
        r = np.linspace(-1.0, 1.0, p.first.size).reshape(p.first.shape)
        t = Target(p.db + 1, r, lower(r))
        x = np.zeros(14)
        y = x + 0.6
        for cell in factorial.CELLS:
            h, m = factorial.mix(p, t, x, y, cell)
            self.assertTrue(np.all(h.second >= lower(h.first) - 1e-10))
            self.assertIs(m, x if cell[3] == "p" else y)
            self.assertIs(h.db, p.db if cell[0] == "p" else t.db)
            self.assertIs(h.first, p.first if cell[1] == "p" else t.first)
            if cell[1] == cell[2]:
                self.assertIs(h.second, p.second if cell[1] == "p" else t.second)

    def test_factorial_interactions(self):
        def trial(cell):
            a, b, c, d = [int(h == "o") for h in cell]
            return {"f": 2 * a + b - 3 * d + 4 * b * c}

        z = factorial.decompose({cell: trial(cell) for cell in factorial.CELLS})
        for k, x in (("e", 2), ("r", 3), ("v", 2), ("m", -3), ("rv", 4), ("em", 0)):
            self.assertAlmostEqual(z[k]["f"], x)


class PredictTests(unittest.TestCase):
    def test_placebo(self):
        x = np.array([0.0, 0.2, 0.3, 0.7, 0.0, 0.8, 0.0, 0.4, 0.3])
        v = x > 0.0
        z = evaluation.transform(x, v, "reverse")
        np.testing.assert_array_equal(evaluation.transform(z, v, "reverse"), x)
        y = evaluation.transform(x, v, "run_mean")
        for a, b in runs(v):
            self.assertAlmostEqual(x[a:b].mean(), y[a:b].mean())
            np.testing.assert_array_equal(
                np.sort(abs(np.diff(x[a:b]))), np.sort(abs(np.diff(z[a:b])))
            )
        self.assertEqual(y[~v].sum(), 0.0)

    def test_no_fit_leak(self):
        self.assertEqual(len(corpus.records()), 216)
        self.assertEqual(len(corpus.previous()), 786)
        for v in depth.VOICES:
            self.assertTrue(
                all(r["sp"] in moments.voices(v) and r["fold"] == "fit" for r in depth.training(v))
            )
            self.assertNotIn(v, moments.voices(v))

    def test_command_only(self):
        r = select(["pilot"])[0]
        c = load(r)
        old = c.copy()
        with patch.object(depth.labels, "fetch", side_effect=AssertionError):
            g = moments.estimate(c, r["sp"])
            x = depth.estimate(c, r["sp"], depth.KINDS)
        for k in ("voiced", "f0_hz", "log_env", "bap"):
            np.testing.assert_array_equal(getattr(c, k), getattr(old, k))
        self.assertTrue(np.all(g.mean.second >= lower(g.mean.first) - 1e-8))
        for m in x.values():
            self.assertTrue(np.all((0 <= m) & (m <= 1)))
            self.assertFalse(m[~c.voiced[::2]].any())
            self.assertEqual(len(m), len(g.mean.db))
        clean()

    def test_envelope_scale(self):
        c = load(select(["pilot"])[-1])
        x = features.potential(c)
        self.assertTrue(np.all((x[:, 0] >= 0.0) & (x[:, 0] <= 1.0)))
        self.assertTrue(np.all(x[:, 0] >= x[:, 1] - 1.0e-9))
        q = c.copy()
        q.log_env = q.log_env + 0.125
        v = c.voiced
        np.testing.assert_allclose(features.potential(q)[v, :8], x[v, :8], atol=0.001, rtol=1.0e-5)
