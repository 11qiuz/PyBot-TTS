"""Regression checks for the operator-facing text, articulation and sample clock."""

from __future__ import annotations
import unittest
from dataclasses import replace
import numpy as np
from ..source_study import timed
from . import (
    actor,
    breath,
    breathing,
    comb,
    corpus,
    cues,
    lexical,
    player,
    probe,
    stage,
    timing,
    timeline,
)


class TestScore(unittest.TestCase):
    def test_transparency(self):
        line = "[轻声]雨停了。[停顿 425.5ms][试探]你还会回来吗？"
        for clock in ("shared", "native"):
            p = cues.compile_line(line, timing=clock)
            self.assertEqual((p.speech, p.lengths), timed.parse(line, timing=clock))
            self.assertFalse(p.cues or p.automatic)

    def test_lexical_address(self):
        line = "[轻声]你把[字长 275ms][字调 3]**手**给我。"
        p = cues.compile_line(line)
        self.assertEqual(p.tones, (lexical.Mark(3, 3),))
        self.assertEqual(p.speech.text, "你把手给我。")
        self.assertEqual(p.lengths[0].first, 2)
        self.assertEqual(p.lengths[0].frames, 55)

    def test_position(self):
        p = cues.compile_line(
            "你听，[停顿 235.5ms]【抽气 0.27s 0.8】[停顿 120ms][呼气 285ms][停顿 80ms]雨停了。"
        )
        self.assertEqual(p.speech.rests[0].samples, 10452)
        self.assertEqual(p.cues[0].at, (5652, 8532))
        self.assertEqual(p.cues[0].events[0], breath.Cue("catch", 270, 0.8))
        self.assertFalse(p.automatic)

    def test_insert(self):
        q = cues.compile_line("你[抽气]回来。")
        self.assertEqual(q.speech.text, "你，回来。")
        self.assertEqual(q.automatic, (1,))
        self.assertFalse(q.speech.explicit)
        r = cues.compile_line("你。[吸气]回来。", timing="native")
        self.assertEqual(r.speech.rests[0].milliseconds, 460)

    def test_reject(self):
        for text in [
            "你[抽气 12ms]听。",
            "你[吸气 155ms 2]听。",
            "[字调 2][字调 3]手。",
            "你[字调 2]。",
            "你[吸气 201ms]听。",
            "你[停顿 25ms][停顿 35ms]听。",
            "你[吸气 235ms][停顿 100ms][停顿 100ms]听。",
            "你[抽气 350ms nan]听。",
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                cues.compile_line(text)

    def test_address(self):
        p = breath.address(6391, 3, 1, "gasp")
        self.assertEqual(p, breath.address(6391, 3, 1, "gasp"))
        self.assertEqual(
            len(
                {
                    p,
                    breath.address(6392, 3, 1, "gasp"),
                    breath.address(6391, 3, 0, "gasp"),
                    breath.address(6391, 4, 1, "gasp"),
                    breath.address(6391, 3, 1, "sob"),
                }
            ),
            5,
        )

    def test_invalid_voice(self):
        for params in ({"depth": -1.0}, {"depth": 1.51}, {"core": "x"}, {"source": "full"}):
            with self.assertRaises(ValueError):
                player.Voice(**params)
        with self.assertRaises(ValueError):
            actor.Style(pace="true")


class TestTimeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = corpus.setup("welt", "home")
        cls.p = cues.compile_line(timing.marked("home"))
        cls.v = breathing.load("welt")
        cls.base = actor.speak(
            cls.a, cls.p.speech, cls.p.lengths, identity="welt", text=cls.p.original, strict=True
        )
        cls.q = player.render(
            cls.a,
            cls.p.speech,
            cls.p.lengths,
            identity="welt",
            text=cls.p.original,
            strict=True,
            voice=timing.VOICE,
        )
        cls.fixed = timeline.align(cls.q, cls.base)

    def test_coordinate(self):
        self.assertEqual(len(self.q.audio) - len(self.base.audio), 120)
        self.assertEqual(len(self.base.audio), len(self.fixed.audio))
        self.assertEqual(timing.clock(self.base), timing.clock(self.fixed))
        self.assertEqual(self.fixed.receipt["rests"][0]["clock_adjustment"], -120)
        bad = replace(self.base, receipt=dict(self.base.receipt, seed=5432))
        with self.assertRaises(ValueError):
            timeline.align(self.q, bad)

    def test_local_insertion(self):
        out = timeline.insert(self.fixed, self.p, self.v, strict=True)
        e = out.receipt["events"][0]
        self.assertEqual(e["end"] - e["start"], 235 * 24)
        self.assertEqual(len(out.audio) - len(self.fixed.audio), 235 * 24)
        self.assertTrue(
            np.array_equal(
                np.r_[out.audio[: e["start"]], out.audio[e["end"] :]], self.fixed.audio
            )
        )
        self.assertEqual(out.receipt["rests"][1]["span_ms"], 595.0)
        self.assertFalse(self.fixed.receipt.get("events", []))
        self.assertEqual(
            out.receipt["catches"][1]["center"] - self.fixed.receipt["catches"][1]["center"],
            235 * 24,
        )

    def test_mute_and_order(self):
        p = cues.compile_line("[吸气 220ms 0]" + timing.marked("home") + "[呼气 315ms 0]")
        out = timeline.insert(self.fixed, p, self.v, strict=True)
        self.assertFalse(out.audio[: 220 * 24].any() or out.audio[-315 * 24 :].any())
        original = timeline.insert(self.fixed, self.p, self.v, strict=True)
        self.assertTrue(np.array_equal(out.audio[220 * 24 : -315 * 24], original.audio))

    def test_strict_guard(self):
        p = cues.compile_line(
            timing.SCRIPTS["home"].replace("[停顿 510ms]", "[停顿 510ms][抽气 235ms]")
        )
        with self.assertRaises(ValueError):
            timeline.insert(self.fixed, p, self.v, strict=True)
        r = timeline.insert(self.fixed, p, self.v)
        self.assertTrue(r.receipt["notice"])
        self.assertEqual(r.receipt["rests"][0]["milliseconds"], 510.0)

    def test_steady(self):
        line = timing.SCRIPTS["keep"]
        p = cues.compile_line(line)
        a = corpus.setup("huo", "keep")
        q = stage.from_plan(a, p, identity="huo", strict=True, clock="fixed")
        r = actor.speak(a, p.speech, p.lengths, identity="huo", text=line, strict=True)
        self.assertTrue(np.array_equal(q.audio, r.audio))
        self.assertEqual(q.receipt["effective_depth"], 0.0)

    def test_deposition(self):
        from . import states

        s = actor.prepare(self.a, self.p.speech, self.p.lengths)
        t = actor.stage(self.a, s, actor.Style())
        u, x = states.apply(self.a, s, t, 1.16)
        src = u.item.src
        h, n, w = probe.shares(src)
        g = comb.active(src, u.item.spans, x, 1.16)
        cells = comb.Cells.make(src, g > 0)
        np.testing.assert_allclose(cells.partial.sum(1), h[cells.ids], atol=1.0e-13)
        np.testing.assert_allclose(cells.air.sum(1), n[cells.ids], atol=1.0e-13)
        mod = {}
        for arm in comb.MODES:
            item = comb.adjust(u.item, x, 1.16, arm)
            ph, pn, total = probe.shares(item.src)
            np.testing.assert_allclose(total, w, atol=1.0e-13)
            self.assertTrue(np.array_equal(item.src.magnitude_h[g == 0], src.magnitude_h[g == 0]))
            mod[arm] = ph
        for k in ("flat", "uniform"):
            np.testing.assert_allclose(mod[k], mod["low"], atol=1.0e-13)
        np.testing.assert_allclose(mod["matched_low"], mod["matched_high"], atol=1.0e-13)
        np.testing.assert_allclose(mod["swap"], h, atol=1.0e-13)
