"""Aperiodicity scales, leakage boundaries and repeated voice/text grouping."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from .additional import BLOCKS, rows
from .ap_features import recode
from .coherence import interior
from .domain import descriptor, per_frame
from .domain_study import weights
from .corpus import inventory
from .intervention import runs
from .paired import matrix, summaries
from .period_check import distance
from .public import example, VERSION, pcm_hash
from .test_intervention import artificial


class Domain(unittest.TestCase):
    def test_distinct_sets(self):
        experiments = inventory() + [r for b in BLOCKS for r in rows(b)]
        self.assertEqual(len(experiments), 786)
        for k in ("source", "content", "uid"):
            self.assertEqual(len({r[k] for r in experiments}), len(experiments))

    def test_dev_only(self):
        with self.assertRaises(ValueError):
            example(dict(version=VERSION, corpus="not_development"))
        self.assertEqual(pcm_hash(np.zeros(100)), pcm_hash(np.zeros(100, dtype=np.float32)))
        self.assertNotEqual(pcm_hash(np.zeros(99)), pcm_hash(np.zeros(100)))

    def test_voices_stay_together(self):
        items = [
            dict(corpus=g, sp=s, uid=str(i))
            for s in ("studio", "a", "b", "c", "d")
            for g, n in (("dev10", 10), ("fresh12", 12))
            for i in range(n)
        ]
        idx = matrix(items, True)
        assert_allclose(weights().sum(axis=1), 1.0)
        assert_allclose(weights()[:, :10].sum(axis=1), 10 / 22)
        x = np.array([5.0 if r["sp"] == "studio" else -1.0 for r in items])
        r = summaries(x[:, None], ["v"], idx, text=True, primary=["v"], n_primary=8)["v"]
        self.assertAlmostEqual(r["mean"], 0.2)
        self.assertAlmostEqual(r["clones"]["mean"], -1.0)
        self.assertAlmostEqual(r["clones"]["coverage"], 0.99375)
        self.assertEqual(r["clones"]["negative_texts"], 22)
        with self.assertRaises(ValueError):
            matrix(items[:-1], True)

    def test_units(self):
        c = artificial()
        h = c.bap.copy()
        v = c.voiced
        d = np.clip(np.arange(h.size).reshape(h.shape) / h.size, 0.004, 0.84)
        rev = recode(c, d, "reverse")
        root = recode(c, d, "root")
        for a, b in runs(v):
            assert_array_equal(rev.bap[a:b], root.bap[a:b][::-1])
        for k in ("root", "clip", "raw", "native_d", "blind", "half"):
            test = recode(c, d, k)
            assert_array_equal(test.bap[~v], h[~v])
            assert_array_equal(test.log_env, c.log_env)
            assert_array_equal(test.f0_hz, c.f0_hz)
        assert_array_equal(c.bap, h)
        assert_allclose((root.bap[v] * 2) ** 2, d[v])
        with self.assertRaises(ValueError):
            recode(c, -d, "root")

    def test_control_space(self):
        c = artificial()
        ix = np.flatnonzero(interior(c))
        self.assertGreater(len(ix), 1)
        features = descriptor(c, ix)
        self.assertEqual(features.shape, (len(ix), 10))
        q = c.copy()
        q.log_env += 0.1
        assert_allclose(features, descriptor(q, ix), atol=1.0e-10)
        y = np.sin(2 * np.pi * np.arange(c.n_samples) * 740 / 24000.0)
        assert_allclose(per_frame(y, c, ix, 0), per_frame(-y, c, ix, 0))
        assert_array_equal(
            distance(np.array([0.0, 200.0, 100.0]), np.array([100.0] * 3)), [12.0, 12.0, 0.0]
        )


if __name__ == "__main__":
    unittest.main()
