"""Fast, model-free checks for the statistical unit and cross-panel joins."""

from __future__ import annotations
import tempfile
from pathlib import Path
import unittest
import numpy as np

from . import blind, collect, observations as ob, stats, study as st


class EstimateTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5211)
        self.a, self.b = [
            np.stack([ob.center([row]) for row in rng.normal(size=(8, 5))]) for _ in range(2)
        ]

    def test_center(self):
        x = ob.center([[1, 0], [0, 1]])
        np.testing.assert_allclose(x, np.array([1, 1]) / np.sqrt(2))
        with self.assertRaises(ValueError):
            ob.center([[1, 0], [-1, 0]])

    def test_constant(self):
        x = np.tile(np.array([0.0, 1.0]), (12, 1))
        self.assertEqual(stats.stability(x)["count"], 66)
        self.assertEqual(stats.stability(x)["mean"], 1.0)
        self.assertEqual(stats.compare_stability(x, x)["interval"], [0.0, 0.0])
        self.assertEqual(stats.means(np.ones(9))["interval"], [1.0, 1.0])

    def test_pairs_exclude_self(self):
        z = stats.stability(np.eye(4))
        self.assertEqual(z["count"], 6)
        self.assertEqual(z["mean"], 0.0)
        self.assertEqual(stats.stability([[1.0, 0.0]]), {})
        with self.assertRaises(ValueError):
            stats.stability([[0.1, 0.1], [0.0, 1.0]])

    def test_paired_delete(self):
        def explicit(mat):
            return np.array(
                [stats.stability(np.delete(mat, i, axis=0))["mean"] for i in range(len(mat))]
            )

        a, b = self.a, self.b
        est = stats.compare_stability(a, b)
        np.testing.assert_allclose(stats.leave(a), explicit(a))
        d = explicit(b) - explicit(a)
        self.assertAlmostEqual(est["se"], np.std(d) * np.sqrt(len(d) - 1))
        self.assertAlmostEqual(
            est["delta"], stats.stability(b)["mean"] - stats.stability(a)["mean"]
        )
        np.testing.assert_allclose(
            stats.compare_stability(b, a)["interval"], -np.array(est["interval"])[::-1]
        )

    def test_synchronized_resampling(self):
        w = stats.weights(6)
        self.assertEqual(w.shape, (10000, 6))
        np.testing.assert_array_equal(w.sum(1), 6)
        np.testing.assert_array_equal(w, stats.weights(6))
        self.assertFalse(w.flags.writeable)
        self.assertIsNone(stats.means([1])["interval"])
        self.assertEqual(stats.means([0.0, 1.0, -1.0])["same"], 1)

    def test_cer_pooled_characters(self):
        a = [dict(uid="a", sp="x", n=2, edits=1), dict(uid="b", sp="x", n=8, edits=0)]
        b = [dict(a[0], edits=0), dict(a[1], edits=2)]
        self.assertEqual(stats.cer(a)["rate"], 10.0)
        self.assertEqual(stats.change(a, b)["delta"], 10.0)
        self.assertEqual(stats.change(a, b)["interval"], [-50.0, 25.0])
        with self.assertRaises(ValueError):
            stats.change(a, b[::-1])
        with self.assertRaises(ValueError):
            stats.change(a, [b[0], dict(b[1], n=4)])

    def test_align_by_text(self):
        rows = [dict(text=t, uid=str(k)) for k, t in enumerate(["雨", "晴", "风"])]
        a, b = collect.series(rows, rows[::-1][:2])
        self.assertEqual(a, rows[1:])
        self.assertEqual(b, a)
        for bad in ([rows[1], rows[1]], [dict(rows[0], text="雪")], [dict(rows[1], uid="8")]):
            with self.assertRaises(ValueError):
                collect.series(rows, bad)

    def test_different_voices(self):
        v = {}
        rows = []
        for sp in ("a", "b"):
            g = []
            for k, text in enumerate(["甲", "乙", "丙"]):
                h = sp + str(k)
                v[h] = {m: np.array([float(sp == "a"), float(sp == "b")]) for m in ob.MODELS}
                g.append(dict(uid=str(k), sp=sp, text=text, sha256=h))
            rows.append(g)
        r = collect.between(*rows, v)
        self.assertTrue(all(r[m]["gap"] == 1.0 for m in ob.MODELS))

    def test_path(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            with self.assertRaises(ValueError):
                st.checked(root, "../other.wav")
            with self.assertRaises(ValueError):
                st.checked(root, "a/../b")

    def test_pcm(self):
        import soundfile as sf
        import io

        t = 0.6 * np.sin(np.arange(900) * 0.043)
        y, sr = sf.read(io.BytesIO(blind.pack(t)))
        self.assertEqual(sr, 24000)
        np.testing.assert_allclose(y, t, atol=2**-24, rtol=0)
        with self.assertRaises(ValueError):
            blind.pack(t * 2)

    def test_csv(self):
        self.assertIn("'=SUM", ob.table([dict(x="=SUM(A2:A5)", y=-0.6)]).decode("utf-8-sig"))
        with self.assertRaises(ValueError):
            ob.table([dict(x=np.nan)])


if __name__ == "__main__":
    unittest.main()
