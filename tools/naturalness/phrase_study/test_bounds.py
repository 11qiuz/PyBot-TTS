"""Independent checks of the new pitch envelope and opt-in tone planner."""

from __future__ import annotations
import unittest
import numpy as np
from scipy.optimize import linprog
from . import constraints as cs, lexical as lex


def lp(c, target, low, high):
    n = c.n
    eye = np.eye(n)
    a = np.block(
        [
            [eye[c.i] - eye[c.j], np.zeros((len(c.i), 1))],
            [eye, -np.ones((n, 1))],
            [-eye, -np.ones((n, 1))],
        ]
    )
    b = np.r_[c.slack, target, -target]
    q = linprog(
        np.r_[np.zeros(n), 1.0],
        A_ub=a,
        b_ub=b,
        bounds=[*zip(low, high, strict=True), (0.0, None)],
        method="highs",
    )
    if not q.success:
        raise ValueError(q.message)
    return q.fun


class TestEnvelope(unittest.TestCase):
    def test_random_graphs(self):
        rng = np.random.default_rng(6391)
        for n in range(1, 25):
            for rep in range(5):
                i, j = rng.integers(n, size=(2, n * 3))
                slack = rng.uniform(0.0, 1.0, size=len(i))
                if rep == 0:
                    slack[::2] = 0.0
                c = cs.Limits(n, i, j, slack)
                goal = rng.normal(0.0, 3.0, size=n)
                lo = -rng.random(n) * 4.0
                hi = rng.random(n) * 4.0
                if rep > 1:
                    lo[::4] = hi[::4] = 0.0
                actual, bound = c.minimax(goal, lo, hi)
                self.assertLess(c.violation(actual), 1.0e-8)
                self.assertTrue((actual >= lo - 1.0e-8).all())
                self.assertTrue((actual <= hi + 1.0e-8).all())
                self.assertAlmostEqual(float(bound), float(lp(c, goal, lo, hi)), places=7)

    def test_lattice(self):
        p = np.array([1.0, -0.2, -0.5, 0.3, 0.1, 0.0, 1.0, 1.0, 3.0])
        v = np.ones(len(p), bool)
        v[5] = False
        g = cs.mandarin(p, p, v, [(0, 0, 5), (6, 6, 9)], [3, 1])
        z = np.array([-0.7, -1.0, 0.9, 0.4, 1.0, 0.0, 1.0, -2.0, -3.0])
        x, _ = g.minimax(z, np.minimum(z, 0.0), np.maximum(z, 0.0))
        self.assertAlmostEqual(x[6], x[7])
        self.assertEqual(x[5], 0.0)
        for r in (np.arange(5), np.arange(6, 9)):
            k = r[np.argsort(p[r])]
            self.assertTrue((np.diff((x + 0.3 * p)[k]) >= -1e-9).all())

    def test_invalid(self):
        g = cs.Limits(2, np.array([0]), np.array([1]), np.array([0.0]))
        with self.assertRaises(ValueError):
            g.minimax(np.ones(2), [1.0, 0.0], [1.0, 0.0])
        with self.assertRaises(ValueError):
            cs.Limits(2, np.array([0]), np.array([1]), np.array([-0.1]))

    def test_independent_ramp(self):
        rng = np.random.default_rng(4483)
        for n in (4, 11, 27, 145):
            v = rng.random(n) > 0.22
            old = rng.normal(size=n)
            delta = rng.normal(size=n) * v
            c = cs.mandarin(old, old, v, [], [])
            x, b = c.minimax(delta, np.minimum(delta, 0.0), np.maximum(delta, 0.0))
            np.testing.assert_allclose(x, lex.ramp(old, delta, v), atol=1e-8)

    def test_chain(self):
        words = [
            dict(
                lexical_tone=3,
                tone=2 if i < 4 else 3,
                punctuation="",
                pause=0.0,
                word_end=i in (1, 4),
            )
            for i in range(5)
        ]
        for policy, expected in (
            ("groups", [2, 2, 3, 2]),
            ("boundary", [2, 3, 2, 2]),
            ("surface", [2, 2, 2, 2]),
        ):
            q = lex.decisions(words, policy)
            self.assertEqual([v for v, k in q.values()], expected)
        self.assertEqual(lex.decisions(words, "off"), {})
        q = lex.decisions(words, "groups", [lex.Mark(3, 1)])
        self.assertEqual(q[2], (1, "explicit"))
        for bad in ((0, 1), (2, 5), (-1, 3), (True, 1)):
            with self.assertRaises(ValueError):
                lex.Mark(*bad)
        with self.assertRaises(ValueError):
            lex.decisions(words, "groups", [lex.Mark(3, 1), lex.Mark(3, 3)])
        words[2]["punctuation"] = "，"
        self.assertEqual(lex.decisions(words, "groups"), {})


if __name__ == "__main__":
    unittest.main()
