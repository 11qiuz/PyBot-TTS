"""Independent fixture tests of optional sensitivity analyses and matched controls."""

from __future__ import annotations
import unittest
import numpy as np
from . import balanced, independence, cross_results as cr


class Supplement(unittest.TestCase):
    def test_balanced(self):
        q = np.array([[0.8, 0.3], [0.3, 0.6]])
        negatives = [np.array([[0.4], [0.1]]), np.array([[0.1, 0.85], [0.08, 0.6]])]
        first, gap = balanced.enumerate_sets(q, negatives)
        np.testing.assert_array_equal(first, [1.0, 0.0, 0.5, 0.0])
        self.assertEqual(gap.shape, (4,))
        with self.assertRaises(ValueError):
            balanced.enumerate_sets(q, [np.array([[0.0]])])

    def test_partial_copy_amplitude_and_dc(self):
        rng = np.random.default_rng(25)
        clip = rng.standard_normal(2200)
        data = np.r_[rng.normal(size=183), -clip * 0.15 + 0.2, rng.normal(size=227)]
        out = independence.maximum(data, clip, rate=1400)
        self.assertAlmostEqual(out["absolute"], 1.0)
        self.assertEqual(out["polarity"], -1)
        self.assertEqual(out["lag_samples"], 183)
        self.assertEqual(out["overlap_samples"], len(clip))
        back = independence.maximum(clip, data, rate=1400)
        self.assertEqual(back["lag_samples"], -183)

    def test_short_clip(self):
        with self.assertRaises(ValueError):
            independence.maximum(np.ones(300), np.ones(300), rate=1000)

    def test_register_grid(self):
        groups = []
        for k, (amp, f, err) in enumerate(
            ((0.55, 120, 1), (0.38, 167, 2), (0.51, 120, 3), (0.44, 167, 1))
        ):

            def row(j):
                return dict(
                    sp="a",
                    clock=str(k // 2),
                    frames=100 + k // 2,
                    uid="u" + str(j),
                    text="字" + str(j),
                    n=10,
                    command=f,
                    f50=f,
                    edits=err,
                    offset=0.0,
                    rms_db=-22.0,
                    active=14,
                    guarded=0,
                    ecapa_prompt=amp,
                    campp_prompt=amp,
                    wavlm_prompt=amp,
                )

            groups.append([row(i) for i in range(4)])
        n, h, low, a = groups
        out = cr.register(n, a, h, low)
        self.assertAlmostEqual(out["ecapa"]["prompt"]["delta"], 0.10)
        self.assertAlmostEqual(out["cer"]["delta"], -30.0)
        self.assertEqual(out["operators"]["raised"]["median_abs_st"], 0.0)
        self.assertEqual(out["operators"]["lowered"]["active"], 56)
        for field, bad in (
            ("uid", "f"),
            ("clock", "bad"),
            ("frames", 23),
            ("command", 202.0),
            ("text", "句"),
        ):
            sub = [dict(a[0], **{field: bad}), *a[1:]]
            with self.assertRaises(ValueError):
                cr.register(n, sub, h, low)


if __name__ == "__main__":
    unittest.main()
