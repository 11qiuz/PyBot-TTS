"""W58. Physical support and negative controls for the phase-free air experiment."""

from types import SimpleNamespace
import unittest
import numpy as np

from ..c0_dynamics.control import SR, HOP
from ..harmonic_study import flow
from ..register_study import pulse_form
from . import wind, stability, texts


class Air(unittest.TestCase):
    def test_tilt(self):
        n = wind.N
        f = wind.F[:n]
        hz = np.array([98.0, 212.0, 407.0])
        a = np.cos(2 * np.pi * f[None, :] / hz[:, None])
        cos = (a, 2 * a * a - 1)
        x = np.exp(0.45 * a - 0.24 * cos[1])
        ref = wind.moments(np.ones_like(x), cos)
        gain = wind.tilt(x, cos, ref, 0.9)
        np.testing.assert_allclose((x * gain).sum(1), x.sum(1), rtol=1e-12)
        before = np.linalg.norm(wind.moments(x, cos) - ref, axis=1)
        after = np.linalg.norm(wind.moments(x * gain, cos) - ref, axis=1)
        self.assertTrue(np.all(after < before))
        self.assertTrue(np.all(gain > 0))
        np.testing.assert_array_equal(gain[:, wind.BAND == 0], 1.0)
        np.testing.assert_array_equal(wind.tilt(np.zeros_like(x), cos, ref, 1.0), 1.0)
        with self.assertRaises(ValueError):
            wind.tilt(x, cos, ref, np.nan)

    def test_spherical_match(self):
        rng = np.random.default_rng(703)
        x = rng.normal(size=4000)
        v = rng.random(len(x)) > 0.2
        u = stability.matched(x, x + rng.normal(size=len(x)), v)
        np.testing.assert_array_equal(x[~v], u[~v])
        self.assertAlmostEqual(np.linalg.norm(x[v]), np.linalg.norm(u[v]), 11)
        self.assertAlmostEqual(np.linalg.norm(u - x) / np.linalg.norm(x[v]), 0.15, 12)
        for mask, change in [(~np.ones_like(v), x), (v, x), (v, 2 * x)]:
            with self.assertRaises(ValueError):
                stability.matched(x, change, mask)

    def test_physical_lag(self):
        t = np.arange(2 * SR) / SR
        centers = np.arange(2 * SR // 10, 18 * SR // 10, 12 * HOP)
        f = np.full(len(centers), 410.0)
        periodic = np.cos(2 * np.pi * t * 410.0)
        alternate = np.cos(2 * np.pi * t * 205.0)
        for y, expected in [(periodic, 1.0), (alternate, -1.0)]:
            np.testing.assert_allclose(
                stability.correlation(y, centers, f, 1), expected, atol=1e-5
            )
            np.testing.assert_allclose(stability.correlation(y, centers, f, 2), 1.0, atol=1e-5)

    def test_disabled(self):
        n = 13
        c = SimpleNamespace(voiced=np.zeros(n, bool))
        # Identity on disabled corrections without inspecting signal internals.
        z = SimpleNamespace(src=SimpleNamespace(control=c))
        self.assertIs(wind.adjust(z, strength=0), z)

    def test_render(self):
        src = flow.voice(texts.state("first"), "moving")
        z = pulse_form.build(src, "bands")
        a = z.air.copy()
        layout = wind.prepare(src)
        q = wind.adjust(z, layout=layout)
        self.assertIs(z.src, q.src)
        self.assertIs(z.t, q.t)
        np.testing.assert_array_equal(z.air, a)
        np.testing.assert_array_equal(q.air, wind.adjust(z).air)
        inactive = np.repeat(~src.control.voiced, HOP)
        np.testing.assert_array_equal(q.air[inactive], a[inactive])
        self.assertGreater(float(np.std((q.air - a)[~inactive])), 0.0)
        with self.assertRaises(ValueError):
            wind.adjust(z, ratio=2.0)
