"""Exercise command line validation without loading any speaker."""

from contextlib import redirect_stdout, redirect_stderr
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import wave

import numpy as np

from . import say


class CLI(TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.directory = Path(work.name)
        self.dest = self.directory / "音频.wav"
        self.example = SimpleNamespace(
            meta={"engine": "test"}, sr=24000, duration_s=1.0, wav=np.zeros(24000)
        )

    def run_args(self, *args):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            say.main([*args, "-o", str(self.dest)])

    def test_invalid_options(self):
        for args in [
            ["早上好", "--preset", "calibrated_speech"],
            ["你[ni3]好", "--dev-voice", "ssb0005"],
            ["你好", "--dev-voice", "welt", "--seed", "0"],
            ["你好", "--dev-voice", "welt", "--rate", "1"],
            ["你好", "--partner-first"],
            ["早上好", "--duet", "--style", "narration"],
            ["你好", "--rate", "nan"],
            ["……"],
        ]:
            with self.subTest(args=args), self.assertRaises(SystemExit):
                self.run_args(*args)
        self.assertFalse(self.dest.exists())

    def test_protect_input(self):
        self.dest.write_bytes(b"original")
        with self.assertRaises(SystemExit):
            self.run_args("你好", "--reference", str(self.dest))
        self.assertEqual(self.dest.read_bytes(), b"original")

    @patch.object(say, "Duet")
    def test_duet(self, duet):
        duet.return_value.perform.return_value = self.example
        self.run_args("早。\n早呀。", "--duet", "--partner-first", "--style", "hushed")
        opts = duet.return_value.perform.call_args.kwargs
        self.assertTrue(opts["hushed"] and opts["partner_first"])
        with wave.open(str(self.dest), "rb") as stream:
            self.assertEqual(stream.getparams()[:4], (1, 3, 24000, 24000))

    @patch.object(say, "MandarinCloner")
    def test_fallback_does_not_replace_output(self, cloner):
        self.dest.write_bytes(b"previous")
        self.example.meta["fallback"] = "sparse_enrollment"
        cloner.return_value.speak.return_value = self.example
        with self.assertRaises(SystemExit):
            self.run_args("你好", "--dev-voice", "welt")
        self.assertEqual(self.dest.read_bytes(), b"previous")
