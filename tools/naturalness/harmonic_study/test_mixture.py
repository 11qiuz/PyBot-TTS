"""Checks on constructed inputs. No recordings or scores required."""

from __future__ import annotations
from dataclasses import replace
import unittest
import numpy as np
from ..c0_dynamics.excitation import prepare
from ..register_study import ridges as rd
from . import mixture as m, factorial as fa


def fixture(size=69):
    from exp_20_pybot_larynx.larynx.synth import LarynxControl
    from ..c0_dynamics.control import HOP
    from ..c0_dynamics.excitation import HZ

    t = np.arange(size)
    voiced = (t % 31) < 24
    f = np.where(voiced, 95.0 + 16 * np.cos(t / 11.0), 0.0)
    env = -4.0 - np.log(1.0 + (HZ[None, :] / 1280) ** 2)
    env = env + np.cos(t[:, None] / 3.0) * np.cos(HZ[None, :] / 65.0) * 0.29
    bap = np.broadcast_to(np.linspace(0.13, 0.7, 6), (size, 6)).copy()
    c = LarynxControl(f, voiced, env, bap, n_samples=size * HOP)
    return prepare(c, 1078)


class AllocationTest(unittest.TestCase):
    def test_independent_additions(self):
        rng = np.random.default_rng(6731)
        weights = rng.standard_normal((4, 27))
        x = {k: np.array(list(map(int, k))) @ weights for k in fa.ARMS}
        z = fa.split(x)
        for key, w in zip(m.KEYS, weights, strict=True):
            np.testing.assert_allclose(z[key], w, atol=1.0e-12)
        np.testing.assert_allclose(z["tint_diffusion"], 0.0, atol=1.0e-12)

    def test_interaction(self):
        x = {k: 8.0 * int(k[1]) * int(k[2]) for k in fa.ARMS}
        z = fa.split(x)
        self.assertAlmostEqual(z["bap"], 4.0)
        self.assertAlmostEqual(z["tint"], 4.0)
        self.assertAlmostEqual(z["bap_tint"], 8.0)
        self.assertAlmostEqual(z["last_bap"], 8.0)
        del x["0100"]
        with self.assertRaises(ValueError):
            fa.split(x)

    def test_power_and_sign(self):
        a = fixture()
        same = m.redistribute(a, m.ratio(a))
        for key in ("magnitude_h", "magnitude_n"):
            np.testing.assert_allclose(getattr(a, key), getattr(same, key), atol=1.0e-14)
        q = m.redistribute(a, 0.61 * m.ratio(a))
        np.testing.assert_allclose(m.power(q), m.power(a), rtol=1.0e-10)
        d = rd.sites(a.control)
        self.assertLess(fa.band_power(q, d)["power_air"], fa.band_power(a, d)["power_air"])
        with self.assertRaises(ValueError):
            m.redistribute(a, -m.ratio(a))
        with self.assertRaises(ValueError):
            m.verify(a, replace(q, seed=7), m.power(a))


if __name__ == "__main__":
    unittest.main()
