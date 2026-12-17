import unittest
import numpy as np
from ..c0_dynamics.control import SR
from . import pause_plan as pp, rests


class Parse(unittest.TestCase):
    def test_labels(self):
        z = pp.compile_script("[提醒，轻声]你**听**，[停顿 0.32秒]雨停了。[微笑]看！")
        self.assertEqual(z.text, "你听，雨停了。看！")
        self.assertEqual(z.explicit, (2,))
        self.assertEqual(z.marks[1].focus, 2)
        self.assertEqual(z.rests, (pp.Rest.ms(2, 320), pp.Rest.ms(5, 460)))
        self.assertEqual(z.inserted, ())

    def test_inline(self):
        for tag in ("[pause 0.325s]", "[停顿 325毫秒]", "【停顿=325ms】", "[停顿：.325秒]"):
            z = pp.compile_script("你听" + tag + "雨停了。")
            self.assertEqual(z.inserted, (2,))
            self.assertEqual(z.text, "你听，雨停了。")
            self.assertEqual(z.rests, (pp.Rest(2, 7800),))

    def test_individual(self):
        z = pp.compile_script("[停顿 5ms]你听，雨停了。[pause 0.5s]", timing="native")
        self.assertEqual(z.rests, (pp.Rest(0, 120), pp.Rest(5, SR // 2)))
        self.assertEqual(pp.compile_script("你[停顿0ms]好").rests, ())
        self.assertEqual(pp.Rest.ms(5, "505.5").samples, 12132)
        self.assertEqual(pp.Rest.ms(5, "1.3").samples, 31)

    def test_malformed(self):
        for q in (
            "",
            "[pause 9s]你。",
            "你[停顿 10ms][停顿 45ms]好。",
            "你[停顿 -1秒]好。",
            "你[没这语气]好。",
        ):
            with self.assertRaises(ValueError):
                pp.compile_script(q)
        for x in (float("inf"), -1.0, 9000.0):
            with self.assertRaises(ValueError):
                pp.Rest.ms(1, x)


class PauseWriter(unittest.TestCase):
    def test_unchanged(self):
        y = np.linspace(-0.5, 0.5, 300, dtype=np.float32)
        s = rests.Slot(1, 65, 60, 125, 75, 100)
        z = rests._write(y, [s], True)
        np.testing.assert_array_equal(y, z.y)
        np.testing.assert_array_equal(y, rests._write(y, [], True).y)

    def test_protection(self):
        y = np.ones(300)
        s = rests.Slot(1, 8, 60, 125, 75, 100)
        self.assertEqual(s.held, 40)
        with self.assertRaises(ValueError):
            rests._write(y, [s], True)
        z = rests._write(y, [s], False)
        self.assertEqual(z.events[0].stop - z.events[0].start, 40)
        self.assertEqual(len(z.y), 275)

    def test_multiple(self):
        y = np.random.default_rng(2).normal(0.0, 0.01, 3000).astype(np.float32)
        s = rests.Slot(1, 3065, 60, 125, 75, 100)
        u = rests.Slot(2, 120, 2560, 2900, 2600, 2840)
        z = rests._write(y, [s, u], True)
        self.assertEqual(len(z.y), 5780)
        self.assertEqual(z.events[1].start, 5560)
        self.assertEqual(z.events[1].stop, 5680)
        self.assertEqual(z.y.dtype, y.dtype)
        np.testing.assert_array_equal(y[100:2600], z.y[3100:5600])
        z.y[-1] += 0.11
        with self.assertRaises(ValueError):
            rests.verify(y, z.y, z.events)
