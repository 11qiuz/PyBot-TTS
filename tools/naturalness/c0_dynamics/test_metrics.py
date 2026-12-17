"""Check balance, statistical units, output axes and the two frame origins."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from .corpus import FOLD, SPEAKERS, inventory
from .features import bands, relative, context, Atlas
from .trials import TRIALS, paired_values, masks
from .test_intervention import artificial
from .stats import summarize, bootstrap


class TestStudy(unittest.TestCase):
    def test_split(self):
        rows = inventory()
        self.assertEqual(len(rows), 498)
        for s in SPEAKERS:
            for f, count in FOLD.items():
                self.assertEqual(sum(r["fold"] == f and r["sp"] == s for r in rows), count)

    def test_isolate_interaction(self):
        self.assertEqual(len(set(t.name for t in TRIALS)), 90)
        v = np.zeros(len(TRIALS))
        for i, t in enumerate(TRIALS):
            if t.kind == "local":
                a, b, c, d = [1 if s == "+" else -1 for s in t.signs]
                v[i] = 12 * a + b + 3 * c - 11 * d - 4 * a * b + 1.5 * b * c + 0.7 * a * b * c * d
        out = dict(paired_values(v, "local", 2))
        self.assertAlmostEqual(out["LS"], 8)
        self.assertAlmostEqual(out["SF"], -3)
        self.assertAlmostEqual(out["SA"], 0)
        self.assertAlmostEqual(out["FA"], 0)
        self.assertAlmostEqual(out["LF"], 0)
        self.assertAlmostEqual(out["LA"], 0)

    def test_statistical_unit(self):
        a = summarize({SPEAKERS[0]: [0.0], SPEAKERS[1]: [1.0] * 12}, primary=True)
        assert_allclose([a["mean"], a["lo"], a["hi"], a["coverage"]], [0.5, 0.5, 0.5, 0.975])
        self.assertEqual(a["sentences"], 13)
        assert_allclose(bootstrap((3, 4)).sum(axis=1), 1)

    def test_time_origins(self):
        synthetic = np.zeros(120 * 80)
        synthetic[3600] = 1.0
        shifted = np.pad(synthetic, (60, 0))[:-60]
        a = bands(synthetic, 80, 0)
        b = bands(shifted, 80, 60)
        assert_allclose(a, b, atol=1e-10)
        self.assertEqual(np.argmax(a[:, -1]), 30)

    def test_gain_invariance(self):
        x = np.random.default_rng(4).normal(size=12000)
        a = bands(x, 100, 0)
        b = bands(0.5 * x, 100, 0)
        self.assertEqual(a.shape, (100, 9))
        self.assertEqual(context(a).shape, (100, 16))
        assert_allclose(relative(a), relative(b), atol=1e-10)
        ref = Atlas([a])
        assert_allclose(ref.score(a), ref.score(b), atol=1e-10)

    def test_regions(self):
        ann = masks(artificial())
        self.assertFalse((ann["edge"] & ann["inside"]).any())
        self.assertFalse((ann["edge"] & ann["uv"]).any())
        self.assertTrue(np.all(ann["core"] == (ann["inside"] & ann["local"])))
        self.assertEqual(ann["full"].sum(), 184 - 16)
