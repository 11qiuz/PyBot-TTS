"""Check dynamic programming and interpolation against exact small examples."""

from __future__ import annotations
import unittest
from itertools import product
import numpy as np
from . import chain as ch, performance as pf, features as ft, mixture as m
from .test_mixture import fixture


class ChainTest(unittest.TestCase):
    def test_forward_backward(self):
        prior = np.array([0.31, 0.69])
        trans = np.array([[0.92, 0.08], [0.23, 0.77]])
        rng = np.random.default_rng(8874)
        score = rng.normal(size=(7, 2))
        restart = np.array([True, False, False, True, True, False, False])

        def exact(z):
            val = 0.0
            for i, k in enumerate(z):
                val += score[i, k] + np.log(prior[k] if restart[i] else trans[z[i - 1], k])
            return np.exp(val)

        paths = list(product(range(2), repeat=len(score)))
        mass = np.array([exact(z) for z in paths])
        post, pairs, forward, ll = ch.posterior(score, restart, prior, trans)
        expected = np.zeros_like(score)
        links = np.zeros((2, 2))
        for w, z in zip(mass / mass.sum(), paths, strict=True):
            for i, k in enumerate(z):
                expected[i, k] += w
                if not restart[i]:
                    links[z[i - 1], k] += w
        self.assertAlmostEqual(np.exp(ll), mass.sum())
        np.testing.assert_allclose(pairs, links, atol=1.0e-13)
        np.testing.assert_allclose(post, expected, atol=1.0e-13)
        np.testing.assert_array_equal(
            ch.viterbi(score, restart, prior, trans), paths[np.argmax(mass)]
        )
        np.testing.assert_array_equal(
            ch.sample(forward, restart, trans, 10), ch.sample(forward, restart, trans, 10)
        )

    def test_temporal_integration(self):
        rng = np.random.default_rng(488)
        x = rng.normal(size=(25, 14))
        w = rng.random(len(x) - 1)
        d = np.diff(x, axis=0)
        np.testing.assert_allclose(ft.integrate(x, d, w), x, atol=1.0e-10)
        z = ft.integrate(x, d * 0, w, 5.0)
        self.assertLess(np.linalg.norm(np.diff(z, axis=0)), np.linalg.norm(d))

    def test_warp(self):
        src = fixture()
        n = len(src.control.voiced)
        shift = 3.0 * np.cos(np.arange(n) * 0.19)
        other = pf.repitch(src, shift)
        np.testing.assert_allclose(m.power(other), m.power(src), rtol=1.0e-9, atol=1.0e-14)
        t = np.array([[0, 2, 35], [35, 45, n]])
        out = pf.time(other, t, np.linspace(0.65, 1.51, n))
        np.testing.assert_allclose(
            m.power(out.src), np.interp(out.pos, np.arange(n), m.power(src)), atol=1.0e-13
        )
        self.assertTrue((np.diff(out.pos) >= 0.0).all())
