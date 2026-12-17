"""Signal invariants for timing counterfactuals. All fixtures are procedural."""

from __future__ import annotations

import unittest
from itertools import combinations
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from .control import HOP, level, split, compose
from .intervention import pad, plan, apply, transform, STEPS, undo, windows, components


def artificial(n=184):
    from exp_20_pybot_larynx.larynx.synth import LarynxControl

    i = np.arange(n)
    v = ((i < 66) | (i > 80)) & (i != 124)
    f0 = np.where(v, 180 + 32 * np.sin(i / 10), 0.0)
    hz = np.linspace(0, 12000, 513)
    shape = -np.log1p((hz / 1200) ** 2) + 1.9 * np.exp(
        -(((hz[None, :] - (800 + 220 * np.cos(i * 0.077))[:, None]) / 240) ** 2)
    )
    env = shape + (0.8 * np.sin(i / 7) - 4)[:, None]
    bap = np.clip(0.3 + 0.1 * np.sin(i / 13)[:, None] + 0.04 * np.arange(6)[None, :], 0, 1)
    bap[~v] = 1.0
    return pad(LarynxControl(f0, v, env, bap, n_samples=n * HOP - 43))


class TestInterventions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = artificial()

    def test_parseval(self):
        lev, shape = split(self.c.log_env)
        response = np.fft.irfft(np.exp(self.c.log_env), axis=1)
        assert_allclose(np.exp(2 * lev), (response**2).sum(axis=1), rtol=1e-13)
        assert_allclose(compose(lev, shape), self.c.log_env, atol=1e-14)
        assert_allclose(level(shape), 0.0, atol=1e-14)
        self.assertGreater(np.max(np.abs(components(self.c, dc=True)[0] - lev)), 1.0)

    def test_shift_inverse_and_edges(self):
        c = self.c
        for step in STEPS["shift"]:
            mapping = plan(c, "shift", step)
            for signs in mapping.signs():
                out = apply(c, mapping, signs)
                self.assertEqual(out.n_samples, c.n_samples)
                for x, y in zip(split(c.log_env), split(out.log_env), strict=True):
                    assert_allclose(np.sort(x, axis=0), np.sort(y, axis=0), atol=1e-13)
                rev = undo(out, mapping, signs)
                for k in ("voiced", "bap", "log_env", "f0_hz"):
                    assert_allclose(getattr(rev, k), getattr(c, k), atol=1e-13)

    def test_local_no_spill(self):
        c = self.c
        for step in STEPS["local"]:
            m = plan(c, "local", step)
            for s in "+-":
                self.assertGreaterEqual(np.diff(m.indices(s)).min(), 0.3 - 1e-12)
            self.assertGreater(m.support.sum(), 50)
            for a, b in m.spans:
                self.assertTrue(c.voiced[a - 4 : b + 4].all())
                self.assertEqual((m.offset[a], m.offset[b - 1]), (0.0, 0.0))
            for signs in m.signs():
                out = apply(c, m, signs)
                assert_array_equal(c.voiced, out.voiced)
                for k in ("f0_hz", "bap", "log_env"):
                    assert_array_equal(getattr(c, k)[~m.support], getattr(out, k)[~m.support])

    def test_factorial_balance(self):
        for kind in STEPS:
            m = plan(self.c, kind, 2)
            vals = {}
            for s in m.signs():
                a = apply(self.c, m, s)
                vals[s] = (*split(a.log_env), a.f0_hz, a.bap)
            for i, j in combinations(range(len(m.names)), 2):
                for k in range(4):
                    same = np.stack([v[k] for s, v in vals.items() if s[i] == s[j]])
                    diff = np.stack([v[k] for s, v in vals.items() if s[i] != s[j]])
                    assert_allclose(np.sort(same, axis=0), np.sort(diff, axis=0), atol=1e-13)

    def test_power_lock_and_dc(self):
        m = plan(self.c, "shift", 4)
        p = apply(self.c, m, "+-+")
        d = apply(self.c, m, "+-+", dc=True)
        wanted = level(apply(self.c, m, "+++").log_env)
        assert_allclose(level(p.log_env), wanted, atol=1e-14)
        self.assertGreater(np.max(np.abs(level(d.log_env) - wanted)), 0.01)

    def test_no_automatic_pitch_fill(self):
        c = self.c
        out = c.copy()
        out.voiced[:] = False
        self.assertEqual(list(windows(out)), [])
        with self.assertRaises(ValueError):
            transform(c, {"F": np.arange(len(c.voiced)) + 1})
        with self.assertRaises(ValueError):
            plan(c, "shift", 9)
        with self.assertRaises(ValueError):
            apply(c, plan(c, "shift", 1), "+++?")

    def test_repeatable_synthetic_excitation(self):
        from .render import speech

        original = self.c.copy()
        a = speech(self.c, 101)
        b = speech(self.c, 101)
        z = speech(self.c, 102)
        assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, z))
        self.assertEqual(len(a), self.c.n_samples)
        for k in ("log_env", "voiced", "bap", "f0_hz", "rd"):
            assert_array_equal(getattr(self.c, k), getattr(original, k))
