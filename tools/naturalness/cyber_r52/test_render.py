"""Interruptions, stale checkpoints and text/seed/order integrity."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from . import corpus, freeze, render


class Recovery(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.voices = Mock()
        self.voices.speak.return_value = SimpleNamespace(sr=24000, wav=np.linspace(-0.4, 0.4, 9600))
        self.args = (self.voices, self.out, "dev10", "Converse")
        self.row = dict(corpus="dev10", uid="sample", text="今天怎么样？", seed=2026, sp="studio")

    def test_resuming_reuses_complete_wav_and_matching_key(self):
        row = render.render_item(*self.args, self.row, "version")
        saved = render.render_item(*self.args, self.row, "version")
        self.assertEqual(saved, row)
        self.voices.speak.assert_called_once()
        for field, value in [("text", "走吧。"), ("seed", 1)]:
            with self.assertRaises(ValueError):
                render.render_item(*self.args, dict(self.row, **{field: value}), "version")
        with self.assertRaises(ValueError):
            render.render_item(*self.args, self.row, "older")
        self.voices.speak.assert_called_once()

    def test_wav_change_detected(self):
        row = render.render_item(*self.args, self.row, "version")
        path = self.out / row["wav"]
        path.write_bytes(path.read_bytes()[:-3])
        with self.assertRaises(ValueError):
            render.render_item(*self.args, self.row, "version")

    def test_save_can_resume_after_failed_synthesis(self):
        self.voices.speak.side_effect = RuntimeError("simulated error")
        with self.assertRaises(RuntimeError):
            render.render_item(*self.args, self.row, "version")
        self.assertFalse((self.out / "partial").exists())
        self.voices.speak.side_effect = None
        row = render.render_item(*self.args, self.row, "version")
        self.assertEqual(row["frames"], 9600)

    def test_freeze_rejects_after_the_fact(self):
        (self.out / "wavs" / (corpus.FRESH + "_Candidate")).mkdir(parents=True)
        with self.assertRaises(ValueError):
            freeze.record(self.out, self.out / "snapshot.json")

    def test_freeze_preserves_first_digest(self):
        snapshot = self.out / "snapshot.json"
        reference = dict(sha256="a", r51_sha256="test", files={"one": "aa"})
        with patch.object(freeze, "fingerprint", return_value=reference):
            self.assertEqual(freeze.record(self.out, snapshot), "a")
            data = snapshot.read_bytes()
            self.assertEqual(freeze.record(self.out, snapshot), "a")
        with patch.object(freeze, "fingerprint", return_value=dict(reference, files={"one": "bb"})):
            with self.assertRaisesRegex(ValueError, "one"):
                freeze.verify(snapshot)
        self.assertEqual(snapshot.read_bytes(), data)

    def test_paired_order(self):
        native = corpus.schedule(corpus.FRESH, "Casual")
        grid = corpus.schedule(corpus.FRESH, "Calibrated")
        self.assertEqual((len(native), len(grid)), (40, 160))
        for k, sp in enumerate(corpus.SPEAKERS):
            self.assertEqual(grid[40 * k : 40 * (k + 1)], [dict(r, sp=sp) for r in native])
        self.assertEqual(len({r["text"] for r in native}), 40)
        self.assertEqual(len({r["uid"] for r in native}), 40)
        with self.assertRaises(ValueError):
            corpus.schedule(corpus.FRESH, corpus.NEURAL)
