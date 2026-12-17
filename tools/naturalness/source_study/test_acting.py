from types import SimpleNamespace
import unittest
import numpy as np
from scipy.linalg import solveh_banded
from scipy.optimize import minimize
from ..harmonic_study import examples as ex, flow
from ..c0_dynamics.public import pcm_hash
from . import score, acting, texts, parts, intonation as it, delivery, local


class Order(unittest.TestCase):
    def test_matrix(self):
        w = np.linspace(0.3, 4.0, 16)
        m = np.diag(w)
        eye = np.eye(len(w))
        for order, s in [(1, 2.6), (2, 29.0)]:
            d = np.diff(eye, n=order, axis=0)
            m += s * d.T @ d
        q = np.arange(len(w)) * 0.2
        np.testing.assert_allclose(
            np.linalg.solve(m, q),
            solveh_banded(it.bands(len(w), w, 2.6, 29.0), q, lower=True),
            atol=1e-12,
        )

    def test_ties_neutral(self):
        x = np.array([107.0, 95.0, 88.0, 98.0, 107.0, 109.0, 110.0])
        c = SimpleNamespace(voiced=np.ones(len(x), bool), f0_hz=x)
        groups, lo, hi = it.limits(c, [(0, 0, 5), (5, 5, 7)], [3, 5])
        z = np.array([0.9, 1.0, 2.0, -0.7, -0.2, 1.0, -1.0])
        q = it.ordered(z, groups)
        self.assertEqual(q[0], q[4])
        self.assertTrue(np.min(np.diff((q + 0.3 * 12.0 * np.log2(x))[groups[0].ix])) >= -1e-9)
        np.testing.assert_array_equal(q[-2:], z[-2:])
        self.assertTrue(np.all((lo <= 0) & (hi >= 0)))

    def test_joint_optimizer(self):
        f = np.linspace(100.0, 103.0, 16)
        vals = 12.0 * np.log2(f / 102.0)
        c = SimpleNamespace(voiced=np.ones(len(f), bool), f0_hz=f)
        target = np.r_[np.full(6, 1.8), np.linspace(-0.6, -1.0, 10)]
        w = np.linspace(0.5, 1.8, len(f))
        u = it.constrain(c, [(0, 0, len(f))], [2], target, w)

        def fun(x):
            return (
                np.sum(w * (x - target) ** 2)
                + 2.6 * sum(np.diff(x) ** 2)
                + 29.0 * sum(np.diff(x, 2) ** 2)
            )

        opt = minimize(
            fun,
            np.zeros_like(f),
            method="SLSQP",
            constraints=({"type": "ineq", "fun": lambda z: np.diff(z + 0.3 * vals)},),
            options={"ftol": 1e-10, "maxiter": 300},
        )
        self.assertTrue(opt.success)
        self.assertLess(abs(fun(u) - opt.fun), 0.001)
        self.assertGreaterEqual(min(np.diff(u + 0.3 * vals)), -1.0e-9)

    def test_clipping_and_pitch_register(self):
        for median in (92.0, 220.0, 334.0):
            c = SimpleNamespace(f0_hz=np.full(13, median), voiced=np.ones(13, bool))
            q = it.constrain(c, [(0, 0, 13)], [1], np.full(13, 3.0), np.ones(13))
            np.testing.assert_allclose(q, 3.0, atol=0.0005)
            with self.assertRaises(ValueError):
                it.limits(c, [(0, 0, 7), (5, 5, 9)], [1, 2])


class Acting(unittest.TestCase):
    def test_zero_and_original(self):
        a = texts.state("rain")
        u = flow.voice(a, "moving")
        for s, amount in ((parts.RAIN, 0.0), ("[中性]" + texts.RAIN, 1.0)):
            z, _ = acting.perform(a, s, amount=amount)
            np.testing.assert_array_equal(u.magnitude_h, z.src.magnitude_h)
            self.assertEqual(pcm_hash(ex.render(z.src)), texts.PIN)

    def test_word_integrity(self):
        for uid, s in parts.SCENE.items():
            self.assertEqual(score.plain(score.parse(s)), texts.LINES[uid])
        for s in ("[真耳语]你听。", "[呵呵呵]你听。", "[叹气]你听。"):
            with self.assertRaises(ValueError):
                score.parse(s)

    def test_transfer(self):
        for s in ["welt", *local.LABELS]:
            a = texts.state("rain") if s == "welt" else local.state(s, "rain")
            f = flow.voice(a, "moving")
            old = f.control.f0_hz.copy()
            z, state = acting.perform(a, parts.RAIN)
            self.assertGreater(state.step, 0)
            self.assertEqual(delivery.verify_tone(f, z, a.words)[0], 0)
            np.testing.assert_array_equal(f.control.f0_hz, old)
            self.assertFalse(np.shares_memory(f.control.f0_hz, z.src.control.f0_hz))

    def test_wrong_score(self):
        a = texts.state("first")
        with self.assertRaises(ValueError):
            acting.perform(a, parts.RAIN)
        with self.assertRaises(ValueError):
            acting.perform(a, parts.SCENE["first"], amount=2.0)
