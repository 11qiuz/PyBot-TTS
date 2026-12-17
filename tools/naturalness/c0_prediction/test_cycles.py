"""Analytic identities, invariances and a sample-domain numerical derivative."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
import numpy as np
from .cycle_space import Projection, example, parts


class CycleTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(14)
        self.c = SimpleNamespace(voiced=np.ones(31, bool), f0_hz=np.full(31, 150.0))
        self.ix = np.arange(8, 24, 2)
        self.y = self.rng.normal(size=3601)

    def test_example(self):
        a, b = example()
        self.assertAlmostEqual(a["concentration"], b["concentration"])
        self.assertAlmostEqual(b["local"] ** 2, 0.35**2 + 0.25**2)
        self.assertAlmostEqual(b["variation"], 0.25)
        self.assertLess(a["variation"], 1.0e-7)

    def test_moments(self):
        e = self.rng.uniform(1, 2, (31, 5))
        z = self.rng.uniform(0, 1, e.shape) * np.exp(1j * self.rng.normal(size=e.shape))
        out = parts(e, e * z.real, e * z.imag)[0]
        np.testing.assert_allclose(
            out.local**2, out.concentration**2 + out.variation**2, atol=1.0e-12
        )
        np.testing.assert_allclose(
            out.variation**2, out.parallel**2 + out.transverse**2, atol=1.0e-12
        )
        q = z * np.exp(1j * 1.234)
        other = parts(e, e * q.real, e * q.imag)[0]
        for k in vars(out):
            np.testing.assert_allclose(getattr(out, k), getattr(other, k), atol=1.0e-12)

    def test_twist(self):
        n = len(self.y)
        a = Projection(self.c, self.ix, 0, n).encode(self.y)
        b = Projection(self.c, 30 - self.ix, 0, n).encode(-self.y[::-1] * 0.6)
        d = Projection(self.c, self.ix, 0, n, warp=True).encode(self.y)
        for k in vars(a):
            np.testing.assert_allclose(getattr(a, k), getattr(b, k), atol=2e-10)
            np.testing.assert_allclose(getattr(a, k), getattr(d, k), atol=2e-10)

    def test_gradient(self):
        self.c.f0_hz += np.linspace(-33.0, 68.0, len(self.c.voiced))
        for warp in (False, True):
            probe = Projection(self.c, self.ix, 0, len(self.y), warp=warp)
            targets = self.rng.uniform(size=(4, len(self.ix)))
            loss, g = probe.evaluate(self.y, *targets)
            self.assertGreater(loss, 0)
            for v in self.rng.normal(size=(3, len(g))):
                delta = 1.0e-5
                a, b = [probe.evaluate(self.y + s * delta * v, *targets)[0] for s in (1, -1)]
                self.assertAlmostEqual((a - b) / (2 * delta), g @ v, places=7)
