"""Regression tests for the W74–79 experiments. Only cached text controls and artificial probes."""

from __future__ import annotations
import json
import unittest
import numpy as np
from ..articulation_study import bend
from ..harmonic_study import mixture, examples
from ..c0_dynamics.public import pcm_hash
from . import (
    study as st,
    material as ma,
    exchange as swap,
    account,
    sustain,
    support,
    last,
    travel,
    burst,
    diction as dc,
    edge,
    regions,
    direct,
    speak,
    verify_bundle as vb,
)


class Coordinates(unittest.TestCase):
    def test_permutation_allocation(self):
        weights = np.array([0.5, -0.9, 2.0, -0.2, 0.25, 0.42])
        data = []
        for cell in swap.ALL:
            v = np.array(list(map(int, cell)))
            data.append([v @ weights, v[3] * v[4]])
        q = account.attribution(data)
        np.testing.assert_allclose(q[:, 0], weights)
        np.testing.assert_allclose(q[:, 1], [0, 0, 0, 0.5, 0.5, 0])

    def test_regions(self):
        x = np.array([[int(s[0]), int(s[1]) * int(s[2])] for s in regions.ARMS])
        np.testing.assert_allclose(regions.effects(x), [[1.0, 0.0], [0.0, 0.5], [0.0, 0.5]])
        self.assertTrue(np.all(np.diff(regions.LOW) <= 0))

    def test_envelope_projection(self):
        x = np.array([[1.0, -2.0], [0.4, 0.5]]) @ travel.BASIS.T
        np.testing.assert_allclose(travel.detrend(x), 0.0, atol=1.0e-12)

    def test_edge_locality(self):
        y = np.random.default_rng(29).standard_normal(3200)
        orig = y.copy()
        x = edge.observe(y, [2, 8, 22])
        self.assertTrue(np.array_equal(y, orig))
        q = y * 0.025
        q[:240] = 9.0
        q[2640:] = 4.0
        w = edge.observe(q, [2, 8, 22])
        np.testing.assert_allclose(w[0], x[0], atol=1.0e-10)
        np.testing.assert_allclose(w[1], x[1], atol=1.0e-10)
        with self.assertRaises(ValueError):
            edge.observe(q, [1, 2, 10])


class Voice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.z = ma.load("welt", "t_0_0")
        cls.c = support.cost(cls.z)
        cls.voice = cls.z.current
        cls.item = cls.voice.item
        cls.k = 5

    def render(self, t):
        return pcm_hash(examples.render(t.src))

    def test_old_new(self):
        p = swap.pair(self.z, "welt", 0)
        q = swap.pair(self.z, "welt", 1)
        self.assertIs(p.exchange(swap.OLD), p.old)
        self.assertIs(q.exchange(swap.NEW), q.new)
        with self.assertRaises(ValueError):
            q.exchange(swap.OLD)
        with self.assertRaises(ValueError):
            p.exchange("oops")
        for arm in swap.CROSS:
            pair = (p, q)[int(arm[0])]
            v = pair.exchange(arm)
            np.testing.assert_array_equal(
                v.control.f0_hz, (pair.old, pair.new)[int(arm[1])].control.f0_hz
            )
            np.testing.assert_allclose(
                mixture.power(v), pair.power[int(arm[2])], rtol=1.0e-7, atol=1.0e-16
            )
            swap.check(swap.render(v, int(arm[-1])), arm, ma.info()["welt_t_0_0"])

    def test_control_cost(self):
        t = self.item
        self.assertIs(sustain.protect(t, self.c, [5], level=0.0, air=0.0), t)
        self.assertIs(sustain.protect(t, self.c, []), t)
        for ids in ([-1], [6], [5, 5]):
            with self.assertRaises(ValueError):
                sustain.protect(t, self.c, ids)
        for mode in ("core", "late", "all"):
            new = sustain.protect(t, self.c, [5], window=mode)
            w = sustain.interval(t, [5], mode)
            self.assertIs(new.src.control, t.src.control)
            self.assertFalse(np.any(w[~t.src.control.voiced]))
            self.assertEqual(np.count_nonzero(w[:178]), 0)
            for name in ("magnitude_h", "magnitude_n"):
                np.testing.assert_array_equal(
                    getattr(new.src, name)[w == 0], getattr(t.src, name)[w == 0]
                )

    def test_tone_and_time(self):
        t = self.item
        self.assertIs(last.lift(t, 5, self.voice.hz, 0.0), t)
        with self.assertRaises(ValueError):
            last.voiced(t, 5, 0)
        changes = last.turns(self.z, 5)
        self.assertEqual(tuple(changes["short"].spans[5]), (162, 178, 214))
        self.assertEqual(tuple(changes["return"].spans[5]), (162, 178, 229))
        src = changes["short"].src.control
        self.assertLess(np.count_nonzero(src.f0_hz != t.src.control.f0_hz), 27)
        np.testing.assert_array_equal(src.f0_hz[:178], t.src.control.f0_hz[:178])
        self.assertEqual(
            self.render(changes["return"]),
            self.render(direct.lengthen(changes["short"], [5], 41 / 26)),
        )

    def test_travel(self):
        t = self.item
        p = travel.prepare(t, self.voice.motion[1])
        for domain in ("local", "phrase", "zero", "clock"):
            for turn in (-0.45, 0.45, 0):
                x, evt = travel.field(t, p, [5], origin=domain, travel=turn)
                self.assertEqual(evt[0]["unit"], 6)
                self.assertTrue(np.all(x[:178] == 0))
                if domain == "local":
                    np.testing.assert_allclose(np.sum(x, axis=0), 0.0, atol=1.0e-10)
                new = bend.apply(t, x)
                self.assertIs(new.src.control, t.src.control)
        with self.assertRaises(ValueError):
            travel.field(t, p, [5], travel=1.1)
        with self.assertRaises(ValueError):
            travel.field(t, p, [5, 5])

    def test_closed_loop(self):
        self.assertIs(
            dc.perform(self.item, self.voice.words, [5], dc.Options(), center=0, delta=None)[0],
            self.item,
        )
        self.assertIs(direct.lengthen(self.item, [], 1.1), self.item)
        mark = speak.preset("read", [6])
        self.assertTrue(mark.settings.first)
        plan = ma.cards.Take(self.voice.words, self.item, self.voice.motion, self.voice.hz)
        record = ma.speak.threadclock.Speech(
            plan, self.item, self.item.spans, self.voice.motion, self.voice.hz
        )
        held, info = speak.articulate(record, self.item, mark, self.c, {6})
        self.assertEqual(info["tone_priority"], [6])
        self.assertEqual(info["lift"], [])
        np.testing.assert_array_equal(held.src.control.f0_hz, self.item.src.control.f0_hz)
        after, info = speak.articulate(record, self.item, mark, self.c, set())
        self.assertEqual(info["lift"], [6])
        self.assertNotEqual(self.render(after), self.render(self.item))
        self.assertEqual(self.render(self.item), ma.info()["welt_t_0_0"]["pcm"])


class Stop(unittest.TestCase):
    def test_untouched(self):
        t = ma.load("welt", "t_0_3").current.item
        for args in (dict(), dict(jet=0.0), dict(seal=0.0), dict(seal=0.0, jet=0.0)):
            v, info = burst.articulate(t, [5], **args)
            self.assertIs(v, t)
            self.assertEqual(info, [])

    def test_close_and_release(self):
        v = ma.load("welt", "t_0_2").current
        t = v.item
        a, b, e = t.spans[5]
        src = t.src
        keep = np.ones(len(src.control.voiced), bool)
        keep[a:b] = False
        modes = []
        for seal, jet in ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0)):
            q, info = burst.articulate(t, [5], seal=seal, jet=jet)
            self.assertEqual(info[0]["unit"], 6)
            self.assertIs(q.src.control, src.control)
            for k in ("magnitude_n", "magnitude_h"):
                np.testing.assert_array_equal(getattr(q.src, k)[keep], getattr(src, k)[keep])
            modes.append(mixture.power(q.src))
        p = mixture.power(src)
        np.testing.assert_allclose(modes[0] + modes[1] - p, modes[2], atol=1.0e-16)
        self.assertLess(modes[0][a + 2], p[a + 2])
        self.assertGreater(modes[1][b - 1], p[b - 1])
        self.assertTrue(np.all(modes[1][a : b - 3] == p[a : b - 3]))

    def test_invalid(self):
        t = ma.load("welt", "t_0_2").current.item
        for arg in [
            dict(spectrum=np.zeros(513)),
            dict(jet=1.1),
            dict(seal=np.nan),
            dict(spectrum=[1.0]),
        ]:
            with self.assertRaises(ValueError):
                burst.articulate(t, [5], **arg)
        self.assertIsNone(burst.status(np.ones(8), 0, 2, 8))
        with self.assertRaises(ValueError):
            burst.articulate(t, [5, 5])


class Control(unittest.TestCase):
    def test_explicit(self):
        opts = speak.preset("read", units=(3, 1), motion=0.0)
        self.assertEqual(opts.indices([{}] * 3), [0, 2])
        self.assertEqual(opts.settings.motion, 0.0)
        for args in (
            dict(key="unknown"),
            dict(key="read", units=(0,)),
            dict(key="core", first=-0.3),
            dict(key="off", units=(2, 2)),
            dict(key="read", support=float("inf")),
        ):
            with self.assertRaises(ValueError):
                speak.preset(**args)
        with self.assertRaises(ValueError):
            opts.indices([{}] * 2)
        for val in (0.6, 2.0, float("nan")):
            with self.assertRaises(ValueError):
                direct.lengthen(None, [], val)

    def test_units(self):
        words = [
            dict(onset=a, rime=r)
            for a, r in (("t", "ian"), ("b", "ian"), ("d", "i"), ("d", "ie"))
        ]
        self.assertEqual(speak.preset("read").indices(words), [0, 3])
        self.assertEqual(speak.preset("read", [2]).indices(words), [1])
        p, overrides = speak.compile_line("下一个字是[读音 tian2]天。")
        self.assertEqual((overrides[0].unit, overrides[0].pinyin), (6, "tian2"))
        self.assertNotIn("读音", p.speech.text)

    def test_blindness(self):
        files = json.loads((st.DOCS / "transcribe-audio.json").read_text(encoding="utf8"))[
            "files"
        ]
        keys = [[v["label"] for v in q["takes"]] for q in files[:2]]
        self.assertEqual(sorted(keys[0]), sorted(keys[1]))
        self.assertNotEqual(keys[0], keys[1])
        self.assertEqual(len(set(keys[0])), 7)

    def test_bundle(self):
        h = "ae" * 32
        self.assertEqual(vb.manifest((h + "  a/z\n").encode()), {"a/z": h})
        for key in ("..", "/q", "C:/abs", "b/../a", "foo:bar", "x\\y", "q. "):
            with self.assertRaises(ValueError):
                vb.manifest((h + "  " + key + "\n").encode())


if __name__ == "__main__":
    unittest.main()
