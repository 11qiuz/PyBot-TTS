"""Acoustic and portable archive safeguards without running a speech synthesizer."""

import unittest
import numpy as np
from . import waveform as w, verify_timing as t


class TestWaveform(unittest.TestCase):
    def test_level_shape_and_parseval(self):
        rng = np.random.default_rng(185)
        for n in (237, 240, 241, 21683):
            x = rng.normal(size=n)
            for width in (480, 960):
                frame = w.windows(x, width)
                bands = w.analyze(frame)
                self.assertEqual(bands.shape, ((n + 119) // 120, 48))
                np.testing.assert_allclose(bands.sum(1) / 960, (frame * frame).sum(1), rtol=1e-12)
                self.assertEqual(w.distance(bands, bands), dict(hellinger=0.0, level_db=0.0))
                z = w.distance(bands, 4 * bands)
                self.assertLess(z["hellinger"], 1e-4)
                self.assertAlmostEqual(z["level_db"], 20 * np.log10(2), places=6)

    def test_band_allocation(self):
        x = np.arange(960)
        y = np.array([np.sin(2 * np.pi * x * f / 24000) for f in (100, 350, 625, 11725, 11975)])
        s = w.analyze(y)
        self.assertListEqual(list(np.argmax(s, axis=1)), [0, 1, 2, 46, 47])
        a = w.distance(s, np.roll(s, 1, axis=1))
        self.assertGreater(a["hellinger"], 0.999)
        self.assertAlmostEqual(a["level_db"], 0.0, places=7)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            w.windows(np.zeros((50, 2)), 480)
        with self.assertRaises(ValueError):
            w.distance(np.zeros((1, 48)), np.ones((1, 48)))
        with self.assertRaises(ValueError):
            w.distance(np.ones((4, 48)), np.zeros((4, 40)))


class TestPortable(unittest.TestCase):
    def test_clean_paths(self):
        for k in (
            "../file.wav",
            "a/../b.wav",
            "foo\\bar.md",
            "//foo",
            "a//b",
            "a/.",
            "C:/a.csv",
            "file.csv ",
            "/file.wav",
            "\x00xx",
        ):
            with self.assertRaises(ValueError):
                t.safe(k)
        self.assertEqual(
            t.safe("Downloads/PyBotTTS-Timing/Blind/试听说明.md"),
            "Downloads/PyBotTTS-Timing/Blind/试听说明.md",
        )

    def test_inventory(self):
        line = "a" * 64 + "  foo.md\n"
        self.assertEqual(t.inventory(line.encode()), {"foo.md": "a" * 64})
        for bad in (
            "fa  a.md\n",
            line + line,
            line + line.replace("foo", "Foo"),
            line.replace("foo", "../foo"),
        ):
            with self.assertRaises(ValueError):
                t.inventory(bad.encode())
