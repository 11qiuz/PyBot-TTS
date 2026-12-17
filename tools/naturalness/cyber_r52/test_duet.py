"""Voice order, audible pauses, and untouched waveforms across two actual voices."""

from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from .duet import Duet, _quiet


class Performer:
    def __init__(self, name):
        self.name = name
        self.takes = []

    def enroll_dev(self, key):
        assert key == self.name
        return self.name

    def speak(self, line, *, seed_idx=None, seed=None, **kwargs):
        if seed_idx is not None:
            seed = 2026 + seed_idx
            assert kwargs["voice"] == self.name
        start = 60 if self.name == "studio" else 35
        sound = np.repeat(np.array([0.0, 0.3, 0.0], np.float32), np.array([start, 240, 50]) * 24)
        self.takes.append(sound)
        return SimpleNamespace(
            wav=sound, sr=24000, meta={"speaker": self.name, "seed": seed, **kwargs}
        )


class TurnTaking(TestCase):
    def setUp(self):
        self.narrator = Performer("studio")
        self.other = Performer("welt")
        self.duet = Duet(reader=self.narrator, cloner=self.other)

    def test_samples_and_pauses(self):
        take = self.duet.perform("来了吗？\n来了。\n\n嗯，进来吧。", seed=2045)
        turns = take.meta["turns"]
        self.assertEqual([t["speaker"] for t in turns], ["studio", "welt", "studio"])
        self.assertEqual([t["seed"] for t in turns], [2045, 2046, 2047])
        self.assertEqual(turns[1]["audible_gap_ms"], 156.0)
        self.assertLess(turns[1]["gap_frames"], round(0.156 * take.sr))
        self.assertGreater(turns[2]["audible_gap_ms"], turns[1]["audible_gap_ms"])
        clips = [self.narrator.takes[0], self.other.takes[0], self.narrator.takes[1]]
        pos = 0
        for row, x in zip(turns, clips, strict=True):
            a = row["offset"]
            self.assertEqual(a, pos + row["gap_frames"])
            self.assertFalse(np.any(take.wav[pos:a]))
            pos = a + row["frames"]
            np.testing.assert_array_equal(take.wav[a:pos], x)
        self.assertEqual(pos, len(take.wav))

    def test_partner_first(self):
        audio = self.duet.perform("好。\n行。", partner_first=True)
        self.assertEqual([t["speaker"] for t in audio.meta["turns"]], ["welt", "studio"])

    def test_fail_before_speaking(self):
        for script in ["嗯。", "\n  \n", "嗯。\n……", "行[xing2]。\n好。"]:
            with self.subTest(script=script), self.assertRaises(ValueError):
                self.duet.perform(script)
        for key in [{"seed": True}, {"seed": 2025}, {"rate": np.nan}, {"partner": "x"}]:
            with self.assertRaises(ValueError):
                self.duet.perform("你好。\n好。", **key)
        self.assertFalse(self.other.takes)
        self.assertFalse(self.narrator.takes)

    def test_quiet_detection(self):
        self.assertEqual(_quiet(np.ones(1609)), (0, 0))
        for x in [np.zeros(4800), np.ones((2, 2)), np.array([np.nan]), np.empty(0)]:
            with self.assertRaises(ValueError):
                _quiet(x)
