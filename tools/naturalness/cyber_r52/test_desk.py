"""Exercise Tk events and generation with a muted playback device."""

from __future__ import annotations

import gc
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import tkinter as tk
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch
import wave

from tools.naturalness.cyber_r4.desk import PERSONAL, Request
from .desk import Duet, LOCAL, MODES, PARTNERS, PRESETS, Session, Window


class Routing(TestCase):
    def test_do_not_load_an_engine_for_invalid_script(self):
        session = Session()
        for script in ("嗯。", "你[ni3]好。\n你好。"):
            with self.assertRaises(ValueError):
                session.synthesize(Request(script, "双人对话", preset="welt"))
        with self.assertRaises(ValueError):
            session.synthesize(Request("嗯。\n好。", "双人轻声", preset="local"))
        self.assertIsNone(session.studio)
        self.assertIsNone(session.native)

    def test_duet_reference_reuse_and_replacement(self):
        session = Session()
        session.native = Mock()
        session.studio = Mock()
        with TemporaryDirectory() as folder, patch.object(Duet, "perform") as duet:
            ref = Path(folder) / "搭档.wav"
            task = Request("早。\n早呀。", "双人轻声", preset="local", refs=(ref,))
            for b in (b"first", b"first", b"changed"):
                ref.write_bytes(b)
                session.synthesize(task)
            self.assertEqual(session.studio.enroll.call_count, 2)
            self.assertTrue(duet.call_args.kwargs["hushed"])


@skipUnless(os.name == "nt", "Windows only")
class WindowTest(TestCase):
    def setUp(self):
        gc.collect()
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.dispose)
        self.device = Mock(SND_ASYNC=1, SND_FILENAME=2, SND_NODEFAULT=4)
        self.win = Window(self.root, self.device, self.path)

    def dispose(self):
        self.root.destroy()
        self.win = self.root = None
        gc.collect()

    def mode(self, name):
        self.win.mode.set(name)
        self.win.select_mode(True)

    def test_choices_are_separate(self):
        w = self.win
        self.assertEqual(w.mode.get(), next(iter(MODES)))
        self.assertEqual(w.preset.get(), next(iter(PRESETS)))
        self.mode("welt")
        w.preset.set("R5.1 连贯语气")
        self.mode("双人轻声")
        self.assertEqual(w.preset.get(), next(iter(PARTNERS)))
        self.assertEqual(str(w.preset["state"]), "readonly")
        self.assertIn("小一点", w.text.get("1.0", "end"))
        w.preset.set("搭档 · ssb0005")
        self.mode("welt")
        self.assertEqual(w.preset.get(), "R5.1 连贯语气")
        self.mode("双人对话")
        self.assertEqual(w.preset.get(), "搭档 · ssb0005")
        self.assertIn("搭档", w.help.cget("text"))

    def test_reference_selection_preserves_script(self):
        w = self.win
        self.mode("双人对话")
        script = "夏天到了。\n又能吃西瓜啦！"
        w._insert(script)
        sample = self.path / "参考.wav"
        sample.write_bytes(b"original")
        with patch("tkinter.filedialog.askopenfilenames", return_value=(str(sample),)):
            w.pick_refs()
        self.assertEqual(w.preset.get(), LOCAL)
        self.assertEqual(w.mode.get(), "双人对话")
        self.assertEqual(w.text.get("1.0", "end").strip(), script)
        self.assertIn(sample, w.reference_paths())
        self.mode(PERSONAL)
        self.assertEqual(w.text.get("1.0", "end").strip(), script)

    def test_take_and_export(self):
        w = self.win
        for style in ("自然旁白", "轻声细语"):
            self.mode(style)
            w._insert("嘘，声音小一点。")
            with patch("tkinter.messagebox.showerror") as error:
                w.go.invoke()
                self.assertTrue(w.busy)
                until = time.monotonic() + 240
                while w.busy and time.monotonic() < until:
                    self.root.update()
                    threading.Event().wait(0.02)
                error.assert_not_called()
            self.assertFalse(w.busy)
            self.assertEqual(w.audio.meta["style"], MODES[style])
        w.compare.invoke()
        self.assertEqual(w.audio.meta["style"], "narration")
        wav = self.path / "试听.wav"
        with patch("tkinter.filedialog.asksaveasfilename", return_value=str(wav)):
            w.export.invoke()
        with wave.open(str(wav), "rb") as src:
            self.assertEqual(src.getparams()[:4], (1, 3, 24000, len(w.audio.wav)))
        self.device.PlaySound.assert_called()
        w.compare.invoke()
        self.assertEqual(w.audio.meta["style"], "hushed")
