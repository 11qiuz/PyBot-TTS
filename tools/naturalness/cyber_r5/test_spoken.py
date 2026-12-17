"""Offline regression tests with the installed Mandarin TRAIN bank."""

from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import wave

import numpy as np

from pybot_cyber_larynx import SpokenVoice
from pybot_cyber_larynx._casual import _beats, casual_controls
from pybot_cyber_larynx._speech_detail import gestures
from pybot_cyber_larynx.spoken import STYLES
from tools.naturalness.cyber_r3.anchors import FORBIDDEN

from . import say


class SpokenTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules = set(sys.modules)
        cls.reader = SpokenVoice()

    def test_default_does_not_change_when_switching_to_casual(self):
        text = "嗯？你也在这儿。"
        first = self.reader.speak(text)
        second = self.reader.speak(text, style="casual")
        third = self.reader.speak(text, style="soft")
        self.assertEqual(first.meta["engine"], "spoken_r5")
        self.assertEqual(second.meta["engine"], "spoken_r5_1")
        self.assertEqual(second.meta["source"], "bz_train")
        self.assertFalse(second.meta["cloned"])
        self.assertEqual(second.engine_mode, "cycles")
        self.assertFalse(np.array_equal(first.wav, second.wav))
        np.testing.assert_array_equal(first.wav, third.wav)
        extra = set(sys.modules) - self.modules
        self.assertFalse(extra & (FORBIDDEN | {"exp17", "exp18_timbre", "exp30_final", "soundfile"}))

    def test_seed_and_rate(self):
        text = "你先别挂。"
        call = self.reader.speak
        a = call(text, style="casual", seed=0)
        b = call(text, style="casual", seed=1)
        again = call(text, style="casual", seed=np.int64(0))
        np.testing.assert_array_equal(a.wav, again.wav)
        self.assertFalse(np.array_equal(a.wav, b.wav))
        slow = call(text, style="casual", rate=0.7)
        fast = call(text, style="casual", rate=1.45)
        self.assertGreater(len(slow.wav), len(a.wav))
        self.assertGreater(len(a.wav), len(fast.wav))

    def test_short_calls_numeric_text_and_long_utterance(self):
        for text, rate in [
            ("好。", 2.6),
            ("喂？", 0.3),
            ("十二月十五日，上午八点一刻。", 1.15),
            ("下了整整一夜的雨终于在快要天亮的时候停了。我打开窗户，听见了鸟叫。", 1.0),
        ]:
            with self.subTest(text=text):
                result = self.reader.speak(text, style="casual", rate=rate)
                self.assertEqual(result.sr, 24000)
                self.assertTrue(np.isfinite(result.wav).all())
                self.assertGreater(np.max(np.abs(result.wav)), 0.01)
                self.assertLessEqual(np.max(np.abs(result.wav)), 0.951)
                c = result.ctrl
                self.assertFalse(c.f0_hz[~c.voiced].any())
                self.assertTrue((c.f0_hz[c.voiced] > 55).all())
                self.assertTrue(np.isfinite(c.log_env).all())
                self.assertTrue(np.all((c.bap >= 0) & (c.bap <= 1)))

    def test_gestures_keep_the_original_plan(self):
        planner = self.reader.planner
        reading = planner.plan("明天一早，记得把书带过来啊。", 1.11)
        before = reading.control.copy()
        extra = gestures(planner.events, reading, 1.11)
        self.assertEqual(extra.noise.shape, before.bap.shape)
        self.assertEqual(_beats(reading).shape, (5, len(before.voiced)))
        for x in (extra.duration, extra.bend, extra.energy, extra.breath):
            self.assertEqual(x.shape, before.voiced.shape)
            self.assertTrue(np.isfinite(x).all())
        self.assertGreater(np.std(extra.bend[before.voiced]), 0.01)
        self.assertTrue((extra.duration > 0).all())
        casual_controls(planner.events, reading, 1.11, 27)
        for key in ("f0_hz", "voiced", "bap", "log_env", "jitter_frac", "shimmer_frac", "rd"):
            np.testing.assert_array_equal(getattr(before, key), getattr(reading.control, key))

    def test_reject_invalid_arguments(self):
        for kwargs in [
            {"style": "unlisted"},
            {"rate": 2.61},
            {"rate": float("nan")},
            {"seed": -1},
            {"seed": 0.5},
        ]:
            with self.assertRaises(ValueError):
                self.reader.speak("可以。", **kwargs)
        for text in ("", "。？！", None):
            with self.assertRaises(ValueError):
                self.reader.speak(text, style="casual")

    def test_native_cli_exports_the_selected_voice(self):
        with TemporaryDirectory() as temp, patch.object(say, "SpokenVoice", return_value=self.reader):
            path = Path(temp) / "原生.wav"
            say.main(["我在这儿。", "--style", "casual", "--seed", "37", "-o", str(path)])
            with wave.open(str(path)) as f:
                self.assertEqual(f.getparams()[:3], (1, 3, 24000))
                samples = f.readframes(f.getnframes())
            clip = self.reader.speak("我在这儿。", style="casual", seed=37)
            pcm = (
                np.rint(clip.wav.astype(float) * (1 << 23)).clip(-(1 << 23), (1 << 23) - 1).astype("<i4")
            )
            self.assertEqual(samples, pcm.view("u1").reshape(-1, 4)[:, :3].tobytes())
        self.assertEqual(STYLES[0], "soft")
