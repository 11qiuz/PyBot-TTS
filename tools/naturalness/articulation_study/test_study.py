"""Regression tests for all-text W69–73. No access to reference audio."""

from __future__ import annotations
from types import SimpleNamespace
import threading
import unittest
import numpy as np
from ..c0_dynamics.control import DB
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..harmonic_study import mixture, examples
from . import (
    arc,
    bend,
    cards,
    reading,
    recital,
    speak,
    study as st,
    spell,
    wordclock,
    verify_bundle as vb,
)


class Geometry(unittest.TestCase):
    def test_reparameterized(self):
        rng = np.random.default_rng(784)
        q = rng.normal(size=(7, 17))
        new = [q[:, 0]]
        for j in range(1, q.shape[1]):
            new.extend(
                [(1 - a) * q[:, j - 1] + a * q[:, j] for a in (0.0, 0.0, 0.07, 0.22, 1.0)]
                if j % 2
                else [q[:, j]]
            )
        z = np.stack(new, axis=1)
        z += rng.normal(size=(1, z.shape[1])) + rng.normal(size=(7, 1))
        np.testing.assert_allclose(arc.sample(q), arc.sample(z), atol=1e-11)
        self.assertGreater(abs(arc.regular(q) - arc.regular(z)).max(), 0.1)

    def test_reverse(self):
        x = np.random.default_rng(660).normal(size=(7, 91))
        a, b = arc.sample(x), arc.sample(x[::-1])
        np.testing.assert_allclose(a[::-1], b, atol=1e-10)
        self.assertGreater(abs(a - b).max(), 0.1)

    def test_static(self):
        x = np.arange(6)[:, None] + np.arange(8)
        self.assertFalse(arc.sample(x).any())
        for bad in ([[np.nan, 1], [0, 1]], np.zeros((1, 4)), [1, 2, 3]):
            with self.assertRaises(ValueError):
                arc.sample(bad)

    def test_bounded_transfer(self):
        x = np.random.default_rng(209).normal(size=(38, 128)) * 100
        w = np.linspace(0, 1, len(x))
        y = bend.transfer(x, w)
        np.testing.assert_allclose(y.sum(0), 0, atol=1e-11)
        self.assertLessEqual(abs(y).max(), 6 * DB + 1e-12)
        self.assertFalse(y[0].any())

    def test_clocks(self):
        t = np.ones(7)
        np.testing.assert_array_equal(bend.project(t, t.astype(bool)), np.arange(7))
        with self.assertRaises(ValueError):
            bend.project(t, t[1:].astype(bool))


class Script(unittest.TestCase):
    def test_override(self):
        text, m = reading.extract("好，[停顿 210ms][读音 HANG2]**行**。")
        self.assertEqual(text, "好，[停顿 210ms]**行**。")
        self.assertEqual(m, (reading.Override(2, "行", "hang2"),))
        self.assertEqual(recital.marked(m)[0].tone, 2)
        self.assertEqual(reading.extract("[读音 lü3]旅")[1][0].pinyin, "lv3")

    def test_invalid(self):
        for text in (
            "[读音 qie1]",
            "[读音 tian1][读音 tian1]天",
            "[读音 qie1][字调 1]切。",
            "[读音 qie1]1",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                speak.compile_line(text)
        with self.assertRaises(ValueError):
            recital.marked([reading.Override(1, "的", "de5")])
        with self.assertRaises(ValueError):
            recital.take(None, "雨停了。", reading_tone=True)

    def test_no_leak(self):
        old = object()
        person = SimpleNamespace(cloner=SimpleNamespace(_planner=old, _lock=threading.RLock()))
        with self.assertRaisesRegex(ValueError, "abort"):
            with reading.override(person, (reading.Override(1, "的", "de5"),)) as pin:
                self.assertIs(person.cloner._planner, pin)
                raise ValueError("abort")
        self.assertIs(person.cloner._planner, old)

    def test_bounds(self):
        for kw in (
            {"motion": "all"},
            {"strength": 3},
            {"scope": "none"},
            {"release": np.nan},
            {"strength": np.inf},
        ):
            with self.assertRaises(ValueError):
                speak.Diction(**kw)
        self.assertFalse(speak.Diction().active)
        marker = object()
        self.assertIs(wordclock.move(marker, None, "native")[0], marker)

    def test_manifest(self):
        for path in (
            "../unsafe",
            "S:/outside",
            "a/b.",
            "a//b",
            "a\\b",
            "/unsafe",
            "a:b",
            "SHA256.txt",
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                vb.manifest(("a" * 64 + "  " + path + "\n").encode())


class Speech(unittest.TestCase):
    def test_pairs(self):
        d = read(st.DOCS / "rimes.json")
        ids = set()
        texts = set()
        sources = set()
        for pairs in d["pairs"].values():
            for a, b in pairs:
                self.assertEqual([a["rime"], b["rime"]], ["ian", "ie"])
                for k in ("tone", "sp", "onset", "released"):
                    self.assertEqual(a[k], b[k])
                for v in (a, b):
                    ids.add(v["uid"])
                    texts.add(v["content"])
                    sources.add(v["source"])
        self.assertEqual([len(v) for v in (ids, texts, sources)], [2388] * 3)

    def test_dental(self):
        for i in range(4):
            u = f"t_0_{i}"
            r = cards.load("welt", u)
            t = r.item
            k = len(r.words) - 1
            x = t.src
            y, changed, air = spell.edit(t, r.words, r.motion, [k], release=1.0)
            self.assertEqual(changed, [k])
            for field in ("f0_hz", "voiced"):
                np.testing.assert_array_equal(
                    getattr(y.src.control, field), getattr(x.control, field)
                )
            idx = np.arange(len(x.control.voiced))
            mask = x.control.voiced | (idx < t.spans[k, 0]) | (idx >= t.spans[k, 2])
            for field in ("log_env", "rd", "bap", "jitter_frac", "shimmer_frac"):
                np.testing.assert_array_equal(
                    getattr(y.src.control, field)[mask], getattr(x.control, field)[mask]
                )
            np.testing.assert_array_equal(t.spans, y.spans)
            if r.words[k]["onset"] == "d":
                self.assertFalse(air)
            quiet = np.arange(len(x.control.voiced)) < t.spans[k, 0]
            for f in ("magnitude_h", "magnitude_n"):
                np.testing.assert_array_equal(getattr(x, f)[quiet], getattr(y.src, f)[quiet])
            self.assertEqual(
                pcm_hash(examples.render(y.src)),
                read(st.DOCS / "contrast.json")["pcm"][st.key("welt", u)]["joint"],
            )

    def test_radius(self):
        r = cards.load("welt", "t_0_1")
        t = r.item
        z, _, _ = spell.edit(t, r.words, r.motion, [len(r.words) - 1])
        np.testing.assert_allclose(
            mixture.power(z.src), mixture.power(t.src), rtol=3e-8, atol=1e-16
        )
        np.testing.assert_allclose(mixture.ratio(z.src), mixture.ratio(t.src), atol=1e-8)
        self.assertIs(spell.edit(t, r.words, r.motion, [], motion="base")[0], t)
        for ids in ([-1], [0, 0], [len(t.spans)]):
            with self.assertRaises(ValueError):
                spell.edit(t, r.words, r.motion, ids)


if __name__ == "__main__":
    unittest.main()
