"""Sanity checks for the time orientation and exact moment bookkeeping."""

import unittest
import numpy as np
from . import flow as fl, flow_fit as ff


class Moments(unittest.TestCase):
    def test_reversal(self):
        rng = np.random.default_rng(789)
        x = rng.normal(size=(90, 16))
        even, linear, area = fl.flow(x)
        e, v, a = fl.flow(x[::-1])
        self.assertTrue(np.allclose(e[::-1], even))
        self.assertTrue(np.allclose(v[::-1], -linear))
        self.assertTrue(np.allclose(a[::-1], -area))
        self.assertTrue(np.allclose(fl.flow(x + 2.0)[2], area))
        self.assertFalse(np.allclose(area, 0.0))

    def test_basis(self):
        rng = np.random.default_rng(79)
        z = rng.normal(size=(56, 12))
        spec = fl.spectrum(z)
        self.assertTrue(np.allclose(fl.analysis(spec), z))
        self.assertTrue(np.allclose(np.mean(spec**2, 1), np.sum(z * z, 1)))
        self.assertTrue(np.allclose(np.mean(spec, 1), 0.0))
        self.assertTrue(np.allclose(fl.analysis(spec + 17.0), z))

    def test_statistic(self):
        rng = np.random.default_rng(3434)
        x = rng.normal(size=(67, 5))
        y = rng.normal(size=(67, 12))
        w = rng.uniform(size=(67, 1))
        w /= w.sum()
        coeff = rng.normal(size=(5, 12))
        test = dict(gram=x.T @ (x * w), cross=x.T @ (y * w), target=np.sum(y * y * w, axis=0))
        value = ff.loss(test, coeff)
        error = np.sum(w * (x @ coeff - y) ** 2, axis=0)
        self.assertAlmostEqual(value["spectrum"] ** 2, error.sum())
        self.assertAlmostEqual(value["wide"] ** 2, error[:3].sum())
        self.assertAlmostEqual(value["core"] ** 2, error[3:].sum())
