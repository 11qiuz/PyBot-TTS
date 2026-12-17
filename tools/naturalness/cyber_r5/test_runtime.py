"""Small R5 regression checks. No enrollment, audio device or external judges."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from pybot_cyber_larynx._alignment import articulate
from pybot_cyber_larynx._cycles import render_spoken
from pybot_cyber_larynx._path import trajectory
from pybot_cyber_larynx._reading import _reading
from pybot_cyber_larynx._spoken_clone import convert
from pybot_cyber_larynx.core import RenderConfig
from pybot_cyber_larynx.tests.test_cyber_larynx import _dummy_control
from .desk import Window


class ReaderTests(TestCase):
    def test_readings(self):
        self.assertEqual(_reading("喂", "", "", "？"), "wei2")
        self.assertIsNone(_reading("喂", "我", "小猫", ""))
        self.assertEqual(_reading("调", "把声音", "小", ""), "tiao2")
        self.assertEqual(_reading("只", "一", "猫", ""), "zhi1")
        self.assertEqual(_reading("只", "周一", "上半天", ""), "zhi3")
        self.assertEqual(_reading("儿", "这", "呢", ""), "er5")
        self.assertIsNone(_reading("儿", "女", "", "。"))
        self.assertIsNone(_reading("儿", "这", "童", ""))

    def test_swap_keeps_export_with_playback(self):
        a, b = Mock(duration_s=1.0), Mock(duration_s=2.0)
        w = SimpleNamespace(
            busy=False,
            alternate=(a, "first"),
            audio=b,
            job="second",
            draw=Mock(),
            status=Mock(),
            result_message=Mock(return_value="first"),
            play=Mock(),
        )
        Window.swap(w)
        self.assertEqual((w.audio, w.job), (a, "first"))
        self.assertEqual(w.alternate, (b, "second"))
        w.status.configure.assert_called_once_with(text="first")
        w.play.assert_called_once()
        w.busy = True
        Window.swap(w)
        self.assertIs(w.audio, a)

    def test_gaps_are_independent(self):
        x = np.array([1.0, 1.0, 1.0, -4.0, -4.0, -4.0])
        y = trajectory(x, np.zeros(6), np.array([3, 3, 0, 3, 3]), np.array([1, 0, 0, 1]))
        np.testing.assert_allclose(y, x)

    def test_structural_fallback(self):
        p = SimpleNamespace(m30=SimpleNamespace(ti=np.arange(3)))
        self.assertEqual(convert(None, None, [], 120.0, p, 1.0), (None, "sparse_enrollment"))
        self.assertIsNone(articulate(None, None, [], 140.0, 1.0))

    def test_cycles_are_repeatable(self):
        c = _dummy_control()
        a = render_spoken(c, RenderConfig(), 2026)
        b = render_spoken(c, RenderConfig(), 2026)
        self.assertTrue(np.isfinite(a.wav).all())
        self.assertGreater(float(np.max(abs(a.wav))), 0.01)
        np.testing.assert_array_equal(a.wav, b.wav)
