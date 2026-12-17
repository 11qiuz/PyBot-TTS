"""Independent search and control-level checks for R5.1 connected speech."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from pybot_cyber_larynx import CyberLarynxStudio
from pybot_cyber_larynx._connected import convert
from pybot_cyber_larynx._speaker_motion import reference_motion, restore
from pybot_cyber_larynx._speech_path import _decode
from tools.naturalness.cyber_r3.anchors import FORBIDDEN


def _exhaustive(query, keys, active, penalty):
    """Slow reference implementation which enumerates all pairs of neighbors."""
    cost = ((query[:, None, :] - keys[None, :, :]) ** 2).sum(2) / 32.0
    ids = np.arange(len(keys))
    step = ids[None, :] - ids[:, None]
    change = np.where(step == 1, 0.0, np.where((step == 2) | (step == 0), 0.24, penalty))
    change = np.minimum(change, penalty)
    back = []
    for i in range(1, len(query)):
        matrix = cost[i - 1, :, None] + change * (active[i - 1] and active[i])
        cost[i] += matrix.min(0)
        back.append(matrix.argmin(0))
    answer = [cost[-1].argmin()]
    for trace in reversed(back):
        answer.append(trace[answer[-1]])
    return np.array(answer[::-1])


class PathTests(TestCase):
    def test_all_paths_match_exhaustive_search(self):
        rng = np.random.default_rng(27)
        for states in (1, 2, 9, 37):
            for steps in (1, 2, 31, 200):
                query = rng.normal(size=(steps, 8))
                keys = rng.normal(size=(states, 8))
                active = rng.random(steps) > 0.07
                for penalty in (0.11, 0.8, 3.6):
                    with self.subTest(states=states, steps=steps, penalty=penalty):
                        ref = _exhaustive(query, keys, active, penalty)
                        plain = _decode(query, keys, active, penalty)
                        checkpointed = _decode(query, keys, active, penalty, memory=2)
                        np.testing.assert_array_equal(plain, ref)
                        np.testing.assert_array_equal(checkpointed, ref)

    def test_restart_after_silence(self):
        q = np.array([[0.0], [1.0], [2.0], [3.0], [3.0], [0.0], [1.0]])
        k = np.arange(4.0)[:, None]
        active = np.array([True, True, True, True, False, True, True])
        path = _decode(q, k, active)
        np.testing.assert_array_equal(path, [0, 1, 2, 3, 3, 0, 1])
        q[:4] += 100
        np.testing.assert_array_equal(_decode(q, k, active)[5:], path[5:])

    def test_memory_limit_and_ties(self):
        rng = np.random.default_rng(2026)
        q = rng.normal(size=(845, 17)).astype(np.float32)
        k = rng.normal(size=(201, 17)).astype(np.float32)
        active = np.ones(len(q), dtype=bool)
        np.testing.assert_array_equal(_decode(q, k, active), _decode(q, k, active, memory=128))
        q.fill(0.0)
        k.fill(0.0)
        np.testing.assert_array_equal(_decode(q, k, active), _decode(q, k, active, memory=128))

    def test_empty_search_is_rejected(self):
        x = np.ones((5, 4))
        active = np.ones(len(x), dtype=bool)
        for args in [(x, x[:0], active), (x[:0], x, active[:0]), (x, x, active[:-1])]:
            with self.assertRaises(ValueError):
                _decode(*args)


class MotionTests(TestCase):
    def test_equal_statistics_and_constant_frames(self):
        rng = np.random.default_rng(841)
        times = np.r_[np.arange(65), np.arange(94, 137)]
        for envelope, level in (
            (np.ones((len(times), 513)), np.full(len(times), -18.0)),
            (rng.normal(size=(len(times), 513)), rng.normal(size=len(times)) - 30),
        ):
            stats = reference_motion(envelope, level, times)
            self.assertEqual([x.shape for x in stats], [(65, 65)] * 3)
            delta, pressure = restore(envelope, level, times, stats)
            np.testing.assert_allclose(delta, 0, atol=1e-8)
            np.testing.assert_allclose(pressure, 0, atol=1e-8)

    def test_sparse_and_unvoiced_inputs(self):
        m = SimpleNamespace(ti=np.arange(25))
        p = SimpleNamespace(m30=m)
        r = SimpleNamespace(control=SimpleNamespace(voiced=np.zeros(9, dtype=bool)))
        args = (r, None, [], 147.0, p, 1.0)
        self.assertEqual(convert(*args, sig={}, seed=0), (None, "sparse_enrollment"))
        m.ti = np.arange(26)
        self.assertEqual(convert(*args, sig={}, seed=0), (None, "incompatible_articulation"))


class ConnectedTests(TestCase):
    """One permitted DEV enrollment. Reuse the same studio across presets."""

    @classmethod
    def setUpClass(cls):
        cls.modules = set(sys.modules)
        cls.studio = CyberLarynxStudio()
        cls.voice = cls.studio.enroll_dev("welt")

    def read(self, text="好，等我一下。", **kwargs):
        return self.studio.speak(text, voice=self.voice, **kwargs)

    def test_enrollment_and_seed_are_stable(self):
        opts = dict(preset="connected_speech", seed_idx=7)
        old = self.read(preset="natural_speech")
        result = self.read(**opts)
        context = self.studio.clone_engine._v4_profiles["welt"].connected
        before = context.context.shape.copy()
        new = self.read(preset="connected_speech", seed_idx=8)
        again = self.read(**opts)
        for take in (result, new, again):
            self.assertEqual(take.meta["engine"], "cyber_larynx_r5_1")
            self.assertNotIn("fallback", take.meta)
            self.assertEqual(take.engine_mode, "cycles")
            self.assertEqual(take.sr, 24000)
            self.assertTrue(np.isfinite(take.wav).all())
            self.assertGreater(np.max(abs(take.wav)), 0.02)
        self.assertFalse(np.array_equal(old.wav, result.wav))
        self.assertFalse(np.array_equal(result.wav, new.wav))
        np.testing.assert_array_equal(result.wav, again.wav)
        self.assertIs(self.studio.clone_engine._v4_profiles["welt"].connected, context)
        np.testing.assert_array_equal(before, context.context.shape)
        np.testing.assert_array_equal(old.wav, self.read(preset="natural_speech").wav)
        self.assertFalse((set(sys.modules) - self.modules) & FORBIDDEN)

    def test_explicit_renderer_and_default(self):
        default = self.read("嗯？")
        self.assertEqual(default.meta["preset"], "max_likeness")
        self.assertEqual(default.meta["engine"], "cyber_larynx_v4")
        explicit = self.read("好。", preset="connected_speech", render_mode="harmonic")
        self.assertEqual(explicit.engine_mode, "harmonic")
        self.assertEqual(explicit.meta["engine"], "cyber_larynx_r5_1")

    def test_fallback_is_auditable_and_matches_r4(self):
        with patch("pybot_cyber_larynx._connected.articulate", return_value=None):
            recovered = self.read(preset="connected_speech")
        self.assertEqual(recovered.meta["fallback"], "incompatible_articulation")
        self.assertEqual(recovered.meta["engine"], "cyber_larynx_r4")
        np.testing.assert_array_equal(recovered.wav, self.read(preset="clear_speech").wav)
