"""Check the energy decomposition, timing inverse and clock-independent guard."""

from types import SimpleNamespace
import unittest
import numpy as np
from . import facets as fc, carve


class SplitTests(unittest.TestCase):
    def test_partition(self):
        rng = np.random.default_rng(631)
        x = rng.normal(3.0, 2.0, (87, fc.COUNT))
        w = rng.uniform(0.0, 1.0, len(x))
        w[::4] = 0.0
        parts = fc.separate(x, w)
        self.assertTrue(np.allclose(parts.sum(0), x - x.mean(1, keepdims=True)))
        self.assertTrue(np.allclose(parts[0], parts[0, 0]))
        self.assertTrue(np.allclose(np.average(parts[1:], weights=w, axis=1), 0.0))
        weighted = (parts * np.sqrt(w)[None, :, None]).reshape(4, -1)
        cross = weighted @ weighted.T
        self.assertTrue(np.allclose(cross, np.diag(np.diag(cross))))
        with self.assertRaises(ValueError):
            fc.separate(x, np.zeros(len(w)))

    def test_time(self):
        x = np.array([0.0, 0.0, 1.0, 2.0, 2.0, 2.0, 5.0])
        u = carve.inverse(x, 6)
        self.assertTrue(np.allclose(u[[0, 1, 2, -1]], [0.5, 2.0, 4.0, 6.0]))
        self.assertTrue(np.all(np.diff(u) >= 0.0))
        with self.assertRaises(ValueError):
            carve.inverse(x[::-1], 6)

    def test_flip(self):
        rng = np.random.default_rng(322)
        v = np.array([True, False, True, True, False, True, True, True, False])
        s = SimpleNamespace(control=SimpleNamespace(voiced=v))
        z = fc.Controls(
            s, None, v.astype(float), rng.normal(size=(4, len(v), fc.COUNT)), v.astype(float)
        )
        from unittest.mock import patch

        with patch.object(fc, "apply", side_effect=lambda src, f, g, w: f):
            all_ = z.version("1111")
            flip = z.version("flip")
            fixed = z.blocks[[0, 1, 3]].sum(0)
            self.assertTrue(np.allclose((flip - fixed)[5:8], (all_ - fixed)[5:8][::-1]))
            self.assertTrue(np.allclose((flip - fixed)[~v], 0.0))
