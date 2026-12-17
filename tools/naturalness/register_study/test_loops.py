"""Properties of the transition representation and energy transport."""

from __future__ import annotations
from dataclasses import dataclass
import unittest
import numpy as np
from . import advance as adv, loops as lp, interband as ib


@dataclass
class Source:
    magnitude_h: np.ndarray
    magnitude_n: np.ndarray


def syllables():
    w = [
        dict(onset=p, punctuation="，" if j == 1 else "")
        for j, p in enumerate(["", "x", "zh", "j", "c", "m"])
    ]
    j = np.arange(len(w)) * 24
    t = np.column_stack((j, j + 8, j + 24))
    return w, t


class LoopTest(unittest.TestCase):
    def test_geometry(self):
        d = lp.example()
        self.assertAlmostEqual(d["simple"], d["common"])
        self.assertAlmostEqual(d["simple"], -d["reverse"])
        self.assertGreater(abs(d["common"] - d["separate"]), 1.0)
        rng = np.random.default_rng(39992)
        x = rng.normal(size=(64, lp.WIDTH))
        p = rng.normal(size=(lp.WIDTH, lp.WIDTH))
        np.testing.assert_allclose(lp.area(x + 8), lp.area(x), atol=1.0e-12)
        np.testing.assert_allclose(lp.area(x @ p), p.T @ lp.area(x) @ p, atol=1.0e-12)

    def test_segment_integrals(self):
        rng = np.random.default_rng(92120)
        x = rng.normal(size=(240, lp.WIDTH))
        left = np.array([0, 1, 5, 33, 78, 103, 239])
        right = np.array([63, 133, 235, 34, 145, 103, 239])
        a, n, d = lp.segments(x, left, right)
        for i, (p, q) in enumerate(zip(left, right, strict=True)):
            v = x[p : q + 1]
            y = lp.area(v) if q > p else np.zeros((lp.WIDTH, lp.WIDTH))
            np.testing.assert_allclose(y[lp.LEFT, lp.RIGHT], a[i], atol=2.0e-12)
            self.assertAlmostEqual(n[i], np.linalg.norm(np.diff(v, axis=0), axis=1).sum())
            np.testing.assert_allclose(d[i], v[-1] - v[0])

    def test_punctuation(self):
        w, t = syllables()
        np.testing.assert_array_equal(ib.syllables(w), [1, 3, 4])
        windows = adv.fade_windows(w, t, 144, "sibilant")
        np.testing.assert_array_equal(windows, [[16, 41], [64, 89], [88, 113]])

    def test_energy_and_gates(self):
        w, t = syllables()
        rng = np.random.default_rng(4490)
        v = rng.random(size=(144, len(adv.HZ))) ** 2
        u = rng.random(size=v.shape)
        v[23:34] = 0.0
        u[:, 0] = 0.0
        v[:, 0] = 0.0
        src = Source(v, u)
        power = u * u + v * v
        for k, trial in adv.TRIALS.items():
            with self.subTest(arm=k):
                q = adv.apply(src, w, t, trial)
                self.assertFalse(q.magnitude_h[23:34].any())
                if trial.route == "air":
                    self.assertIs(q.magnitude_h, v)
                p = q.magnitude_n**2 + q.magnitude_h**2
                mask = np.zeros(len(p), bool)
                for a, b in adv.fade_windows(w, t, len(u), trial.events):
                    mask[a + 1 : b - 1] = True
                    np.testing.assert_allclose(power[a:b].sum(0), p[a:b].sum(0), atol=1.0e-12)
                np.testing.assert_allclose(p[~mask], power[~mask], atol=2.0e-15)
                np.testing.assert_allclose(power.sum(0), p.sum(0), atol=1.0e-12)
        np.testing.assert_array_equal(power, src.magnitude_h**2 + src.magnitude_n**2)

    def test_advance_impulse(self):
        w, t = syllables()
        g = np.zeros((144, len(adv.HZ)))
        g[30, :] = 1.0
        for label, location in (
            ("early", 29.0),
            ("late", 31.0),
            ("half", 29.5),
            ("ten", 28.0),
            ("symmetric", 30.0),
        ):
            y = adv.redistribute(g, w, t, adv.TRIALS[label])
            self.assertAlmostEqual(float(np.arange(len(g)) @ (y[:, -1] ** 2)), location)
            np.testing.assert_array_equal(y[:, 3], g[:, 3])
            self.assertAlmostEqual(float(np.sum(y[:, -1] ** 2)), 1.0)


if __name__ == "__main__":
    unittest.main()
