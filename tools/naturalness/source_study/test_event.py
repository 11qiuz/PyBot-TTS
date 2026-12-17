"""No signal input. Validate event addressing, thermal budget and baseline hashes."""

from dataclasses import replace
import unittest
import numpy as np
from ..register_study import pulse_form
from ..c0_dynamics.public import pcm_hash
from . import (
    event_noise as en,
    articulation as ar,
    local_engine as le,
    room,
    timed,
    focus_test as ft,
    repertoire as rep,
)


class Address(unittest.TestCase):
    def test_random_cells(self):
        a = np.array([0, 240, 600, 960])
        b = np.array([0, 240, 840, 1200])
        g = en.Cells(a, b)
        f = en.Cells(a, a)
        for pad in [0, 3, 32]:
            z = f.white(16, 2, pad)
            x = g.white(16, 2, pad)
            np.testing.assert_array_equal(z[: pad + 420], x[: pad + 420])
            np.testing.assert_array_equal(z[pad + 420 :], x[pad + 660 :])
            self.assertFalse(
                np.array_equal(
                    x[pad + 420 : pad + 660], g.white(16, 3, pad)[pad + 420 : pad + 660]
                )
            )
            np.testing.assert_array_equal(x, g.white(16, 2, pad))
            y = en.Cells(a, np.array([0, 240, 360, 720])).white(16, 2, pad)
            np.testing.assert_array_equal(y[: pad + 300], z[: pad + 300])
            np.testing.assert_array_equal(y[pad + 300 :], z[pad + 540 :])

    def test_energy(self):
        for n in [0, 120, 360, 480]:
            x = np.array([0, 240, 480, 1080])
            g = en.Cells(x, x + np.array([0, 0, n, n]))
            p = g.white(810, 3) ** 2
            k = np.exp(g.white(171, 4) * 0.65)
            w = g.conserve(p, k, 240)
            self.assertLess(abs(sum(p * w * w) / sum(p) - 1.0), 1.0e-11)

    def test_controlled(self):
        a, _ = rep.material("welt", "miss")
        p, _ = timed.parse(ft.script("miss"))
        x, _, _ = timed.perform(a, p, accent="protected")
        g = ar.plan(x, ())
        e0 = le.build(x, x, "serial")
        e = le.build(x, x, "both")
        for k in set(vars(e)) - {"src"}:
            np.testing.assert_array_equal(getattr(e, k), getattr(e0, k))
        self.assertEqual(pcm_hash(pulse_form.render(e0)), pcm_hash(room.render(x, x, e, g)))
        with self.assertRaises(ValueError):
            le.build(x, x, "foo")
        with self.assertRaises(ValueError):
            en.Cells.make(x, replace(x, src=replace(x.src, seed=1111)))
        h = ar.plan(x, [ar.Length(4, 6, 94)])
        v = timed.transport(a, x, ar.warp(x, h), h)
        q = le.build(x, v, "both")
        offset = (len(v.pos) - len(x.pos)) * 120
        # Only compare closures after the edited island has ended. The
        # waveform itself may differ due to room tone and gain.
        k = (x.spans[6, 2] + 4) * 120
        before = e0.t[e0.t >= k]
        self.assertGreater(len(before), 3)
        np.testing.assert_allclose(before + offset, q.t[q.t >= k + offset], atol=1.0e-9, rtol=0.0)
        y = room.render(x, v, q, h)
        self.assertEqual(len(y), v.src.control.n_samples)
        self.assertTrue(np.isfinite(y).all())
