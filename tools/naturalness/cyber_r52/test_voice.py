"""Per-call planning, ownership, and explicit fallback tests without speaker assets."""

from threading import RLock
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from pybot_cyber_larynx.mandarin import MandarinCloner
from pybot_cyber_larynx.mandarin import _voice as voice
from .test_timbre import vowel


class Cloner(TestCase):
    def setUp(self):
        self.cloner = c = MandarinCloner.__new__(MandarinCloner)
        self.engine = c._engine = Mock()
        c._lock = RLock()
        c._dev = set()
        c._planner = Mock()
        self.original = self.engine._speech_planner = object()
        self.identity = Mock(spec=voice.VoiceIdentity)
        self.identity.name = "local"
        self.engine._cache = {"local": self.identity}
        self.engine._v4_profiles = {"local": SimpleNamespace(connected=object())}

    def test_rejects_reused_name_in_other_engine(self):
        another = Mock(spec=voice.VoiceIdentity)
        another.name = self.identity.name
        with self.assertRaises(ValueError):
            self.cloner.speak("说吧。", voice=another)
        self.engine.speak.assert_not_called()

    def test_local_enrollment_does_not_override_demo(self):
        with self.assertRaises(ValueError):
            self.cloner.enroll_dev("local")
        self.cloner._dev.add("demo")
        with self.assertRaises(ValueError):
            self.cloner.enroll("demo", ["a.wav"])
        with self.assertRaises(ValueError):
            self.cloner.enroll("", [])
        self.engine.enroll_wavs.assert_not_called()

    def test_error_restores_old_planner(self):
        def fail(*args, **kwargs):
            self.assertIsNot(self.original, self.engine._speech_planner)
            raise RuntimeError("planning error")

        self.engine.speak.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, "planning error"):
            self.cloner.speak("你好。", voice=self.identity)
        self.assertIs(self.original, self.engine._speech_planner)

    def test_previous_version_and_fallback(self):
        old = SimpleNamespace(meta={"engine": "cyber_larynx_r4", "fallback": "sparse_enrollment"})
        self.engine.speak.return_value = old
        self.assertIs(
            self.cloner.speak("你好。", voice=self.identity, preset="connected_speech"), old
        )
        self.assertNotIn("requested_preset", old.meta)
        result = self.cloner.speak("你好。", voice=self.identity)
        self.assertEqual(result.meta["engine"], "cyber_larynx_r4")
        self.assertEqual(result.meta["requested_preset"], "calibrated_speech")
        self.assertIs(self.original, self.engine._speech_planner)

    @patch.object(voice, "render_spoken")
    @patch.object(voice, "calibrate")
    def test_reuses_first_render(self, calibrate, render):
        c, wav = vowel()
        initial = SimpleNamespace(ctrl=c, wav=wav, meta={"speaker": "local", "seed": 2029})
        utterance = SimpleNamespace(control=c, units=[dict(onset="")], spans=np.array([[0, 0, 91]]))
        self.cloner._planner.plan.return_value = utterance

        def plan(identity, text, **kwargs):
            self.engine._speech_planner.plan(text)
            return initial

        self.engine.speak.side_effect = plan
        render.return_value = SimpleNamespace(meta={})
        result = self.cloner.speak("  好。 ", voice=self.identity, seed_idx=3)
        self.cloner._planner.plan.assert_called_once_with("好。", 1.0)
        self.assertIs(self.original, self.engine._speech_planner)
        self.assertIs(calibrate.call_args.args[1], wav)
        self.assertEqual(result.meta["seed"], 2029)
        self.assertEqual(result.meta["speaker"], "local")
        self.assertTrue(result.meta["cloned"])
        self.assertEqual(result.meta["preset"], "calibrated_speech")
        self.assertEqual(result.meta["engine"], "cyber_larynx_r5_2")
        render.assert_called_once_with(c, self.engine.larynx.cfg, 2029)

    def test_forbidden_input(self):
        for extra in (dict(preset="unknown"), dict(seed_idx=-2), dict(seed_idx=1.0)):
            with self.assertRaises(ValueError):
                self.cloner.speak("等一下。", voice=self.identity, **extra)
        with self.assertRaises(ValueError):
            self.cloner.speak("等[deng3]一下。", voice=self.identity)
        self.engine.speak.assert_not_called()
