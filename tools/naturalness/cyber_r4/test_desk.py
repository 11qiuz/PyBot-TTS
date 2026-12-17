"""Local desktop tests. Use a hidden Tk root and a silent playback double."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import threading
import time
import tkinter as tk
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

from .desk import MODES, PERSONAL, PRESETS, Request, Session, Window


class SessionTests(unittest.TestCase):
    def test_reference_refresh_and_cached_voice(self):
        session = Session()
        studio = session.studio = Mock()
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "ref.wav"
            p.write_bytes(b"a")
            task = Request("晚安。", PERSONAL, refs=(p,))
            session.synthesize(task)
            session.synthesize(task)
            self.assertEqual(studio.enroll.call_count, 1)
            p.write_bytes(b"b")
            session.synthesize(task)
            self.assertEqual(studio.enroll.call_count, 2)
            session.synthesize(Request("你好。", "welt", preset="max_likeness"))
            studio.enroll_dev.assert_called_once_with("welt")
            self.assertEqual(studio.speak.call_args.kwargs["preset"], "max_likeness")

    def test_reject_missing_reference_and_empty_sentence(self):
        for req in (Request("你好。", PERSONAL), Request("", "低声区")):
            with self.assertRaises(ValueError):
                Session().synthesize(req)


@unittest.skipUnless(os.name == "nt", "Windows-only desktop")
class WindowTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix="pybot-desk-test-")
        self.addCleanup(self.folder.cleanup)
        self.dest = Path(self.folder.name)
        root = self.root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        self.sound = Mock(SND_ASYNC=1, SND_FILENAME=2, SND_NODEFAULT=4)
        self.app = Window(root, self.sound, self.dest)

    def test_modes_and_ref_picker(self):
        w = self.app
        self.assertEqual(w.mode.get(), next(iter(MODES)))
        self.assertEqual(str(w.preset.cget("state")), "disabled")
        with patch("tkinter.filedialog.askopenfilenames", return_value=[str(self.dest / "参考.wav")]):
            w.pick_refs()
        self.assertEqual(w.mode.get(), PERSONAL)
        self.assertEqual(str(w.rate.cget("state")), "disabled")
        self.assertEqual(w.preset.get(), next(iter(PRESETS)))
        self.assertIn("参考.wav", w.help.cget("text"))

    def test_exchange_switch_keeps_user_script(self):
        w = self.app
        w.mode.set("轮流对读")
        w.select_mode(event=True)
        self.assertEqual(len(w.text.get("1.0", "end").strip().splitlines()), 4)
        w.text.delete("1.0", "end")
        w.text.insert("1.0", "你吃了吗？\n还没呢。")
        w.select_mode(event=True)
        self.assertEqual(w.text.get("1.0", "end").strip(), "你吃了吗？\n还没呢。")

    def test_real_generation_and_export_with_no_audio_device(self):
        w = self.app
        w.mode.set("低声区")
        w.select_mode()
        w.change_example()
        with patch("tkinter.messagebox.showerror") as error:
            w.generate()
            self.assertTrue(w.busy)
            end = time.monotonic() + 150
            while w.busy and time.monotonic() < end:
                self.root.update()
                threading.Event().wait(0.02)
            error.assert_not_called()
            self.assertFalse(w.busy)
            self.assertEqual(w.audio.meta["style"], "low")
            self.assertTrue(np.isfinite(w.audio.wav).all())
            self.sound.PlaySound.assert_called_with(str(w.meter_path), 7)
            w.again.invoke()
            dest = self.dest / "朗读.wav"
            with patch("tkinter.filedialog.asksaveasfilename", return_value=str(dest)):
                w.export.invoke()
            for file, size in ((w.meter_path, 2), (dest, 3)):
                with wave.open(str(file), "rb") as stream:
                    self.assertEqual(stream.getnframes(), len(w.audio.wav))
                    self.assertEqual(stream.getsampwidth(), size)
                    self.assertEqual(stream.getframerate(), 24000)
            w.stop()
            self.sound.PlaySound.assert_called_with(None, 0)
            w.mode.set("轮流对读")
            w.select_mode(event=True)
            w.go.invoke()
            end = time.monotonic() + 120
            while w.busy and time.monotonic() < end:
                self.root.update()
                threading.Event().wait(0.02)
            error.assert_not_called()
            self.assertFalse(w.busy)
            self.assertEqual([p["style"] for p in w.audio.meta["turns"]], ["conversation", "low"] * 2)

    def test_failed_job_restores_controls(self):
        w = self.app
        w.lock(True)
        w.queue.put((None, 0.0, "test"))
        with patch("tkinter.messagebox.showerror") as box:
            w.receive()
            box.assert_called_once()
        self.assertFalse(w.busy)
        self.assertEqual(str(w.go.cget("state")), "normal")
        self.assertEqual(str(w.export.cget("state")), "disabled")


if __name__ == "__main__":
    unittest.main()
