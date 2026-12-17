"""Exercise the real Tk controls, PCM preview and export without touching the speakers."""

from __future__ import annotations

import gc
import os
from pathlib import Path
import tempfile
import threading
import time
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

from tools.naturalness.cyber_r4.desk import PERSONAL, Request
from .desk import Window, PRESETS


@unittest.skipUnless(os.name == "nt", "Windows-only desktop")
class WindowTests(unittest.TestCase):
    def setUp(self):
        # Release any destroyed Tcl interpreters here, before a worker can run GC.
        gc.collect()
        tmp = tempfile.TemporaryDirectory(prefix="pybot-r5-test-")
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        root = self.root = tk.Tk()
        root.withdraw()
        self.addCleanup(self.dispose)
        self.device = Mock(SND_ASYNC=1, SND_FILENAME=2, SND_NODEFAULT=4)
        self.win = Window(root, self.device, self.folder)

    def dispose(self):
        self.root.destroy()
        self.win = self.root = None
        gc.collect()

    def take(self, text, mode="轻声叙述", refs=(), offset=0.0, preset="natural_speech", **meta):
        w = self.win
        w.pending = Request(text, mode, preset=preset, refs=refs)
        x = np.linspace(-0.3, 0.3, 2880, dtype=np.float32) + offset
        w.accept_result(SimpleNamespace(wav=x, sr=24000, duration_s=len(x) / 24000, meta=meta), 0.12)
        return w.audio

    def export(self, path):
        with patch("tkinter.filedialog.asksaveasfilename", return_value=str(path)):
            self.win.export.invoke()

    def test_both_takes_and_newly_picked_references_are_protected(self):
        w = self.win
        refs = [self.folder / f"参考{i}.wav" for i in range(3)]
        for p in refs:
            p.write_bytes(b"original")
        self.take("一。", PERSONAL, (refs[0],))
        self.take("二。", PERSONAL, (refs[1],))
        with patch("tkinter.filedialog.askopenfilenames", return_value=[str(refs[2])]):
            w.pick_refs()
        self.assertEqual(w.preset.get(), next(iter(PRESETS)))
        self.assertIn(refs[2].name, w.help.cget("text"))
        self.assertEqual(str(w.rate.cget("state")), "disabled")
        for _ in range(2):
            for dest in refs:
                with patch("tkinter.messagebox.showerror") as box:
                    self.export(dest)
                    box.assert_called_once()
                    self.assertIn("参考", box.call_args.args[1])
                self.assertEqual(dest.read_bytes(), b"original")
            w.compare.invoke()

    def test_another_name_for_a_reference_is_protected(self):
        ref = self.folder / "原件.wav"
        alias = self.folder / "同一文件.wav"
        ref.write_bytes(b"original")
        try:
            alias.hardlink_to(ref)
        except OSError as exc:
            self.skipTest(f"Temporary filesystem lacks hard-link support: {exc}")
        self.take("一。", PERSONAL, (ref,))
        self.take("二。")
        with patch("tkinter.messagebox.showerror") as box:
            self.export(alias)
            box.assert_called_once()
            self.assertIn("参考", box.call_args.args[1])
        self.assertTrue(ref.samefile(alias))
        self.assertEqual(ref.read_bytes(), b"original")

    def test_failed_take_keeps_both_comparison_slots(self):
        w = self.win
        self.assertEqual(str(w.compare.cget("state")), "disabled")
        first = self.take("窗外下雨。")
        self.assertEqual(str(w.compare.cget("state")), "disabled")
        second = self.take("带伞了吗？", "明快对话")
        w.lock(True)
        self.assertEqual(str(w.compare.cget("state")), "disabled")
        w.swap()
        self.assertIs(w.audio, second)
        w.queue.put((None, 0.0, "synthetic failure"))
        with patch("tkinter.messagebox.showerror") as box:
            w.receive()
            box.assert_called_once()
        self.assertFalse(w.busy)
        self.assertIs(w.audio, second)
        w.compare.invoke()
        self.assertIs(w.audio, first)
        self.assertIn("窗外下雨", w.status.cget("text"))
        self.assertEqual(w.alternate[1].mode, "明快对话")

    def test_playback_failure_does_not_hide_export_or_fallback(self):
        w = self.win
        self.device.PlaySound.side_effect = RuntimeError("No device")
        self.take("今晚。", "welt", fallback="sparse_enrollment")
        self.assertIn("回退到 R4", w.result_message())
        self.assertIn("设备未能播放", w.status.cget("text"))
        path = self.folder / "静音导出.wav"
        self.export(path)
        self.assertTrue(path.is_file())

    def test_real_two_takes_swap_preview_and_export(self):
        w = self.win

        def generate(text, mode):
            w.mode.set(mode)
            w.select_mode()
            w.text.delete("1.0", "end")
            w.text.insert("1.0", text)
            with patch("tkinter.messagebox.showerror") as error:
                w.go.invoke()
                self.assertTrue(w.busy)
                until = time.monotonic() + 180
                while w.busy and time.monotonic() < until:
                    self.root.update()
                    threading.Event().wait(0.02)
                error.assert_not_called()
            self.assertFalse(w.busy)
            return w.audio

        def check_pcm(path, result, width):
            with wave.open(str(path), "rb") as stream:
                self.assertEqual(stream.getsampwidth(), width)
                self.assertEqual(stream.getnchannels(), 1)
                self.assertEqual(stream.getframerate(), 24000)
                self.assertEqual(stream.getnframes(), len(result.wav))
                actual = stream.readframes(stream.getnframes())
            scale = 1 << (width * 8 - 1)
            pcm = np.rint(result.wav.astype(float) * scale).clip(-scale, scale - 1).astype("<i4")
            self.assertEqual(actual, pcm.view("u1").reshape(-1, 4)[:, :width].tobytes())

        first = generate("外头还下雨吗？", "日常口语")
        script = "快看！\n天晴了。"
        second = generate(script, "轮流对读")
        self.assertEqual(first.meta["style"], "casual")
        self.assertEqual([t["style"] for t in second.meta["turns"]], ["lively", "low"])
        for i, result in enumerate((first, second)):
            w.compare.invoke()
            self.assertIs(w.audio, result)
            self.assertEqual(w.text.get("1.0", "end-1c"), script)
            self.assertEqual(w.mode.get(), "轮流对读")
            self.device.PlaySound.assert_called_with(str(w.meter_path), 7)
            check_pcm(w.meter_path, result, 2)
            dest = self.folder / f"试听{i}.wav"
            self.export(dest)
            check_pcm(dest, result, 3)

    def test_connected_label_is_bound_to_each_take(self):
        w = self.win
        self.assertEqual(PRESETS[w.preset.get()], "natural_speech")
        self.take("等一会儿。", "welt", preset="connected_speech")
        self.assertIn("R5.1 连贯语气", w.result_message())
        self.take("等一会儿。", "welt")
        self.assertIn("R5 自然语气", w.result_message())
        w.compare.invoke()
        self.assertIn("R5.1 连贯语气", w.result_message())
