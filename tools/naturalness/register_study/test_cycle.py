"""Analytic checks with generated controls and small arrays, no source recordings."""

from __future__ import annotations
import unittest
import numpy as np
from scipy.fft import rfft
from . import arrow, cyclic as cy, cycle_fit as fit, pulse_text


def trial(seed=95831):
    rng = np.random.default_rng(seed)
    n = 11
    nx = arrow.standard(rng.normal(size=(n, cy.N)))
    s = rfft(nx, axis=1)
    s[:, [0, -1]] = 0
    a = abs(s)
    a /= np.sqrt(2 * (a * a).sum(1, keepdims=True)) / cy.N
    g = rng.uniform(0, 0.25, n)
    a *= np.sqrt(1.0 - g[:, None])
    inc = 2 - 4 * a**2 @ cy.COSINE / cy.N**2
    phi = rng.normal(size=(n, len(cy.K), 4))
    x = rng.normal(size=(n, cy.NF))
    return cy.Train(a, g, inc, phi, x)


class CycleTest(unittest.TestCase):
    def test_lag_identity(self):
        obj = arrow.example()
        self.assertLess(obj["power_error"], 1.0e-8)
        self.assertGreater(np.max(abs(np.array(obj["traces"]["orientation"][0]))), 0.025)

    def test_fft_direct_agree(self):
        rng = np.random.default_rng(31234)
        x = arrow.standard(rng.normal(size=(8, cy.N)))
        delta = np.column_stack(
            [np.mean((np.roll(x, int(t), axis=1) - x) ** 2, 1) for t in cy.LAGS]
        )
        direct = arrow.descriptors(x, cy.LAGS, circular=True)
        expected = np.column_stack(
            (direct["orientation"], direct["cubic"], direct["sharpness"], direct["asymmetry"] ** 2)
        )
        obs, _ = cy.cyclic_moments(rfft(x, axis=1), np.zeros(len(x)), delta)
        np.testing.assert_allclose(obs, expected, atol=2e-13, rtol=2e-12)

    def test_directional_gradients(self):
        tr = trial()
        rng = np.random.default_rng(34815)
        goal = cy.evaluate_form(tr, rng.normal(size=(3, 4)))[0]
        mass = np.arange(1, len(goal) + 1, dtype=float)
        data = fit.Data(tr, goal, mass / mass.sum(), [], 109.0)
        for mode in cy.MODES:
            with self.subTest(mode=mode):
                fn, coeff, weight = fit.objective(data, mode)
                x = rng.normal(size=weight.size) * 0.3
                h = 1.0e-4
                _, gradient = fn(x)
                for j, d in enumerate(np.eye(len(x))):
                    near = fn(x + h * d)[0] - fn(x - h * d)[0]
                    far = fn(x + 2 * h * d)[0] - fn(x - 2 * h * d)[0]
                    actual = (8.0 * near - far) / (12 * h)
                    self.assertAlmostEqual(actual, gradient[j], delta=6e-8)
                a = coeff(x)
                if mode in ("constant", "pitch"):
                    self.assertFalse(a[2].any())
                if mode == "constant":
                    self.assertFalse(a[1].any())

    def test_pure_gaussian_limit(self):
        z = np.zeros((3, len(cy.K)), complex)
        val, g = cy.cyclic_moments(z, np.ones(len(z)), np.ones((len(z), cy.D)))
        np.testing.assert_allclose(val[:, -2], np.log(3.0), atol=1.0e-12)
        self.assertFalse(val[:, :-2].any())
        self.assertFalse(val[:, -1].any())
        self.assertFalse(g(np.ones_like(val)).any())

    def test_quantiles_independent_of_order(self):
        q = np.arange(18, dtype=float).reshape(9, 2)
        d = pulse_text.compare({"x": q}, {"x": q[::-1]})
        self.assertEqual(d["pulse_x"], 0.0)
        self.assertGreater(pulse_text.compare({"x": q}, {"x": -q})["pulse_x"], 10.0)


if __name__ == "__main__":
    unittest.main()
