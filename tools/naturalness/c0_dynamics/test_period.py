"""Independent period calculations and adverse controls."""

from __future__ import annotations
from types import SimpleNamespace
import unittest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from .control import HOP, SR
from .octave import ridges, choose, adjust
from .octave_study import cycles, replace_part
from .period_check import SIZE, MAX, difference, estimate, probe, distance
from .test_intervention import artificial


class PeriodChecks(unittest.TestCase):
    def test_difference_matches_direct_lags(self):
        x = np.random.default_rng(813).normal(size=(5, SIZE + MAX + 1))
        z = difference(x)
        for i in (0, 1, 42, 186, MAX, MAX + 1):
            d = x[:, :SIZE] - x[:, i : i + SIZE]
            assert_allclose((d * d).sum(1), z[:, i], atol=1.0e-10)

    def test_known_period(self):
        t = np.arange(SR) / SR
        y = sum(np.sin(2.0 * np.pi * f * t) for f in [150, 300, 450, 900, 1050])
        ix = np.arange(2800, 21000, HOP)
        f, _ = estimate(y, ix)
        assert_allclose(f, 150.0, rtol=0.0002)
        no, _ = estimate(np.zeros_like(y), ix)
        assert_array_equal(no, np.zeros_like(f))
        assert_allclose(distance(no, f), 12.0)
        assert_allclose(distance(f, 2 * f), 12.0)

    def test_pure_even_and_interleaved(self):
        for family in ("low", "high"):
            signal, track = probe(42, family)
            ctrl = SimpleNamespace(
                f0_hz=2.0 * track[::HOP], voiced=np.ones(len(track[::HOP]), bool)
            )
            sel = choose(ctrl, ridges(signal, ctrl))
            self.assertEqual(float(sel[10:-10].mean()), float(family == "low"))

    def test_intervention_scope(self):
        c = artificial()
        sel = (c.f0_hz >= 130) & c.voiced
        e = adjust(c, sel)
        e.log_env[sel] += 1.0
        e.bap[sel] *= 0.6
        q = replace_part(c, e, "FA")
        assert_array_equal(q.log_env, c.log_env)
        assert_array_equal(q.bap, e.bap)
        assert_array_equal(q.f0_hz[sel], 0.5 * c.f0_hz[sel])
        assert_array_equal(q.voiced, c.voiced)
        self.assertEqual(cycles(c), 0)
        with self.assertRaises(ValueError):
            adjust(c, ~c.voiced)
