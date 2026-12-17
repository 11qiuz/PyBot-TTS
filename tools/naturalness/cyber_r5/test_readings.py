"""A mark selects one lexical reading without altering the ordinary plan or another turn."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import wave

import numpy as np

from pybot_cyber_larynx import SpokenVoice
from pybot_cyber_larynx._reading import spoken_words
from tools.naturalness.cyber_r4.desk import Request

from . import readings, say
from .desk import Session


class MarksTests(TestCase):
    def test_indexing_and_tones(self):
        text, marks = readings.parse("落叶。落[LA4]下的行[xing2]李，女[nü3]孩找到了。")
        self.assertEqual(text, "落叶。落下的行李，女孩找到了。")
        self.assertEqual(
            [(m.character, m.occurrence, m.pinyin) for m in marks],
            [("落", 2, "la4"), ("行", 1, "xing2"), ("女", 1, "nv3")],
        )

    def test_invalid_marks(self):
        for script in ("[la4]落", "落[la]", "落[la6]", "落[]", "落[la4][luo4]", "落[la4"):
            with self.assertRaises(ValueError, msg=script):
                readings.parse(script)

    def test_raw_positions_are_not_used_after_number_expansion(self):
        with self.assertRaisesRegex(ValueError, "定位"):
            readings.apply_marks(
                "8和八", [{"hanzi": "八"}, {"hanzi": "八"}], [readings.Mark("八", 1, "ba1")]
            )

    def test_no_clone_marks(self):
        with self.assertRaises(ValueError):
            Session().synthesize(Request("落[la4]下。", "welt", preset="connected_speech"))
        for args in (
            ["落[la4]下。", "--dev-voice=welt"],
            ["--dev-v", "welt", "落[la]下。"],
            ["--reference", "test.wav", "落[la4下。"],
        ):
            with self.assertRaisesRegex(SystemExit, "拼音标注"):
                say.main([*args, "-o", "unused.wav"])

    def test_filenames_are_not_pronunciation_marks(self):
        with patch.object(say.cli, "main") as shared:
            for args in (
                ["--dev-voice=welt", "下雨了。", "-o", "落[la4].wav"],
                ["--reference", "落[la4].wav", "-o", "雨.wav", "下雨了。"],
            ):
                say.main(args)
                self.assertEqual(shared.call_args.args[0], args)


class DirectedTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = SpokenVoice()

    def test_only_marked_character_changes(self):
        text, marks = readings.parse("落叶。8点，落[la4]在我这儿的东西。")
        words = spoken_words(self.reader.planner.events.p.phrasing.plan(text))
        readings.apply_marks(text, words, marks)
        self.assertEqual([w["pinyin"] for w in words if w["hanzi"] == "落"], ["luo4", "la4"])
        with self.assertRaises(ValueError):
            readings.apply_marks(text, words, [readings.Mark("落", 1, "qwwz4")])

    def test_no_leak_and_exact_cli(self):
        v = self.reader
        original = v.planner
        text = "你落在我这儿的伞。"
        script = text.replace("落", "落[la4]")
        opts = dict(style="casual", seed=87)
        base = v.speak(text, **opts)
        marked = readings.read(v, script, **opts)
        self.assertEqual(marked.meta["readings"][0]["pinyin"], "la4")
        self.assertEqual(marked.meta["syllables"], base.meta["syllables"])
        self.assertIs(v.planner, original)
        self.assertFalse(np.array_equal(marked.wav, base.wav))
        np.testing.assert_array_equal(say.narrate(v, text, **opts).wav, base.wav)
        with TemporaryDirectory() as temp, patch.object(say, "SpokenVoice", return_value=v):
            path = Path(temp) / "输出.wav"
            say.main([script, "--style", "casual", "--seed", "87", "-o", str(path)])
            with wave.open(str(path)) as wav:
                pcm = wav.readframes(wav.getnframes())
            quant = np.rint(marked.wav.astype(float) * 2**23).clip(-(2**23), 2**23 - 1).astype("<i4")
            self.assertEqual(pcm, quant.view("u1").reshape(-1, 4)[:, :3].tobytes())
