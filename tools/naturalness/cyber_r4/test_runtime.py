"""CPU-only runtime regression tests for the Mandarin R4 entry points."""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from exp_20_pybot_larynx import HOP, SR
from pybot_cyber_larynx import CloneEngine, CyberLarynxStudio, DialogueVoice, RenderConfig
from pybot_cyber_larynx._clarity import preserve_formants
from pybot_cyber_larynx._cycles import _closures, _sample, render_cycles
from pybot_cyber_larynx.tests.test_cyber_larynx import _dummy_control
from tools.naturalness.zh_p9_trajectory_match import FREQ, rms_db
from tools.naturalness.zh_p9_trajectory_voice import Enrollment
from tools.naturalness.cyber_r3.anchors import FORBIDDEN

from .say import main, write_wave
from .listening import concatenate, inspect_audio
from .evaluate import manifest
from .corpus import lines
from tools.naturalness.cyber_r3.common import save, sha


class MotionTests(unittest.TestCase):
    def test_voiced_only_with_fixed_level(self):
        target = _dummy_control()
        x = np.arange(len(target.voiced))[:, None]
        target.log_env += 0.06 * np.cos(FREQ[None, :] / 410 + x / 8)
        source = target.copy()
        source.log_env += 0.51 * np.sin(FREQ[None, :] / 170 + x / 4)
        source.voiced[19] = False
        target.log_env[21] -= 6.0
        before = target.copy()
        other = source.copy()
        after = preserve_formants(source, target, FREQ, target.log_env[12:68])
        self.assertGreater(np.abs(before.log_env - after.log_env).max(), 0.05)
        skip = ~(target.voiced & source.voiced)
        skip[21] = True
        np.testing.assert_array_equal(before.log_env[skip], after.log_env[skip])
        np.testing.assert_allclose(rms_db(before.log_env), rms_db(after.log_env), atol=1e-7)
        for key in ("bap", "f0_hz", "voiced", "rd", "jitter_frac", "shimmer_frac"):
            np.testing.assert_array_equal(getattr(before, key), getattr(after, key))
        np.testing.assert_array_equal(target.log_env, before.log_env)
        np.testing.assert_array_equal(source.log_env, other.log_env)

    def test_inactive_and_short_utterances_are_safe(self):
        for n in (1, 10, 80):
            c = _dummy_control(n)
            c.voiced[:] = False
            result = preserve_formants(c, c, FREQ, c.log_env)
            np.testing.assert_array_equal(result.log_env, c.log_env)
            self.assertFalse(np.shares_memory(c.log_env, result.log_env))

    def test_unaligned_controls_rejected(self):
        c = _dummy_control()
        with self.assertRaises(ValueError):
            preserve_formants(_dummy_control(45), c, FREQ, c.log_env)

    def test_constant_spectrum_has_regularized_solution(self):
        c = _dummy_control()
        after = preserve_formants(c, c, FREQ, c.log_env[10:55])
        self.assertTrue(np.isfinite(after.log_env).all())
        np.testing.assert_allclose(after.log_env, c.log_env, atol=2.0e-6)


class CycleTests(unittest.TestCase):
    def test_interpolation_clamps_both_ends(self):
        frames = np.array([1.0, 3.0, 5.0])
        pos = np.array([-1.0, 0.5, 2.0, 30.0])
        np.testing.assert_array_equal(_sample(frames, pos), [1.0, 2.0, 5.0, 5.0])
        self.assertEqual(_sample(frames[:, None], pos).shape, (4, 1))

    def test_closures_respect_voiced_islands(self):
        c = _dummy_control(f0=125.0)
        c.voiced[30:45] = False
        c.f0_hz[30:45] = 0
        gate = np.ones(len(c.voiced) * HOP)
        groups = list(_closures(c, np.random.default_rng(0), gate))
        self.assertEqual(len(groups), 2)
        for (a, b), (times, positions, pitches, peaks) in zip(((10, 30), (45, 70)), groups, strict=True):
            self.assertTrue((np.diff(times) > 0).all())
            self.assertLess(abs(len(times) - (b - a) * HOP * 125 / SR), 1.1)
            self.assertTrue(((positions >= a) & (positions <= b - 1)).all())
            np.testing.assert_allclose(pitches, 125.0)
            self.assertTrue((peaks > 0).all())
        np.testing.assert_array_equal(gate[30 * HOP : 45 * HOP], 1.0)

    def test_repeatability_length_peak_and_seed(self):
        c = _dummy_control()
        c.n_samples = len(c.voiced) * HOP - 31
        before = c.copy()
        cfg = RenderConfig(peak_limit=0.33)
        a, b, z = [render_cycles(c, cfg, k) for k in (7, 7, 8)]
        self.assertEqual((a.sr, a.engine_mode, len(a.wav)), (SR, "cycles", c.n_samples))
        self.assertEqual(a.wav.dtype, np.float32)
        self.assertTrue(0.01 < max(abs(a.wav)) <= 0.330001)
        np.testing.assert_array_equal(a.wav, b.wav)
        self.assertFalse(np.array_equal(a.wav, z.wav))
        np.testing.assert_array_equal(before.log_env, c.log_env)
        np.testing.assert_array_equal(before.f0_hz, c.f0_hz)

    def test_unvoiced_and_subcycle(self):
        for n in (1, 32):
            for hz in (0.0, 85.0):
                c = _dummy_control(n)
                c.voiced[:] = hz > 0
                c.f0_hz[:] = hz
                y = render_cycles(c, RenderConfig(), 33).wav
                self.assertEqual(len(y), n * HOP)
                self.assertTrue(np.isfinite(y).all())

    def test_invalid_pitch_and_lengths(self):
        for k, value in (("n_samples", 0), ("n_samples", 999999), ("hop", 100)):
            c = _dummy_control()
            setattr(c, k, value)
            with self.assertRaises(ValueError):
                render_cycles(c, RenderConfig(), 33)
        c = _dummy_control()
        c.f0_hz[15] = np.nan
        with self.assertRaises(ValueError):
            render_cycles(c, RenderConfig(), 33)


class EntryTests(unittest.TestCase):
    def test_enroll_passes_numeric_profile_and_all_paths(self):
        engine = CloneEngine.__new__(CloneEngine)
        refs = [Path("a.wav"), Path("b.wav")]
        resolved = [p.resolve() for p in refs]
        with (
            patch.object(Enrollment, "from_files") as loader,
            patch.object(engine, "enroll_profile") as accept,
        ):
            self.assertIs(engine.enroll_wavs("local", refs), accept.return_value)
            loader.assert_called_once_with(resolved)
            accept.assert_called_once_with("local", loader.return_value, wav_paths=resolved)

    def test_empty_enrollment(self):
        with self.assertRaises(ValueError):
            CloneEngine.__new__(CloneEngine).enroll_wavs("empty", [])

    def test_rejects_input_before_creating_a_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "test.wav"
            for x in ([], [np.inf], [np.nan], [[1.0]]):
                with self.assertRaises(ValueError):
                    write_wave(dst, np.array(x), SR)
            self.assertFalse(dst.exists())
            for opts in (
                ["--seed", "-1"],
                ["--reference", str(dst)],
                ["--dev-voice", "welt", "--style", "neutral"],
                ["--preset", "clear_speech"],
            ):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    main(["早上好", "-o", str(dst), *opts])
            self.assertFalse(dst.exists())

    def test_pcm24_and_exact_reel(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "test.wav", Path(tmp) / "reel.wav"
            x = np.tile([-0.5, 0.0, 0.5], 256)
            write_wave(a, x, SR)
            data, peaks = inspect_audio(a.read_bytes(), len(x))
            self.assertEqual(len(peaks), 144)
            self.assertEqual(data[:9], bytes.fromhex("0000c0 000000 000040"))
            concatenate(b, [data, data], 100)
            with wave.open(str(b), "rb") as f:
                self.assertEqual(f.readframes(f.getnframes()), data + bytes(2400 * 3) + data)

    def test_detects_changed_audio_before_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            path = out / "wavs" / "Sample" / "studio_line.wav"
            write_wave(path, np.full(240, 0.1), SR)
            row = dict(sp="studio", uid="line", wav=path.relative_to(out).as_posix(), sha256=sha(path))
            save(out / "mf" / "Sample.json", [row])
            self.assertEqual(manifest(out, ["Sample"]), {"Sample": [row]})
            write_wave(path, np.full(240, 0.11), SR)
            with self.assertRaises(ValueError):
                manifest(out, ["Sample"])

    def test_sets_have_disjoint_text(self):
        a, b, c = ({r["text"] for r in lines(n)} for n in ("room24", "new24", "scenes"))
        self.assertEqual(len(a | b | c), 56)


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pre = set(sys.modules)
        cls.voice = DialogueVoice()

    def test_pure_and_repeatable(self):
        x = "你听，雨停了。"
        a = self.voice.speak(x)
        b = self.voice.speak(x)
        np.testing.assert_array_equal(a.wav, b.wav)
        self.assertEqual(a.meta["engine"], "dialogue_r4")
        self.assertFalse(a.meta["cloned"])
        self.assertEqual(a.meta["syllables"], 5)
        self.assertEqual(a.sr, 24000)
        extra = set(sys.modules) - self.pre
        self.assertFalse(extra & (FORBIDDEN | {"exp17", "exp18_timbre", "exp30_final", "soundfile"}))

    def test_rate_and_style(self):
        text = "今天过得怎么样？"
        fast = self.voice.speak(text, rate=1.2)
        slow = self.voice.speak(text, rate=0.82)
        neutral = self.voice.speak(text, rate=0.82, style="neutral")
        self.assertGreater(len(slow.wav), len(fast.wav))
        self.assertFalse(np.array_equal(slow.wav, neutral.wav))
        self.assertEqual(neutral.meta["style"], "neutral")

    def test_low_register_preserves_duration_with_lower_pitch(self):
        text = "今天过得怎么样？"
        native = self.voice.speak(text)
        low = self.voice.speak(text, style="low")
        self.assertFalse(low.meta["cloned"])
        self.assertEqual(len(native.wav), len(low.wav))
        self.assertEqual(low.meta["style"], "low")
        for ctrl in (native.ctrl, low.ctrl):
            self.assertTrue(np.isfinite(ctrl.log_env).all())
        v = native.ctrl.voiced
        np.testing.assert_array_equal(v, low.ctrl.voiced)
        self.assertLess(np.median(low.ctrl.f0_hz[v]), 0.7 * np.median(native.ctrl.f0_hz[v]))
        self.assertFalse(np.array_equal(low.ctrl.log_env, native.ctrl.log_env))

    def test_invalid_inputs(self):
        for args in (
            dict(text=""),
            dict(text=" 。？"),
            dict(text="啊", rate=0.0),
            dict(text="啊", style="none"),
            dict(text="啊", seed=-1),
        ):
            with self.assertRaises(ValueError):
                self.voice.speak(**args)

    def test_turns_are_unmodified_and_nonoverlapping(self):
        from pybot_cyber_larynx.exchange import read_exchange

        gap = 170
        r = read_exchange(self.voice, "你好。\n\n早上好。", gap_ms=gap)
        a, b = r.meta["turns"]
        self.assertEqual((a["style"], b["style"]), ("conversation", "low"))
        self.assertEqual(b["offset"], a["frames"] + SR * gap // 1000)
        self.assertFalse(r.wav[a["frames"] : b["offset"]].any())
        for part in r.meta["turns"]:
            y = self.voice.speak(part["text"], style=part["style"], rate=part["rate"], seed=part["seed"])
            start = part["offset"]
            np.testing.assert_array_equal(y.wav, r.wav[start : start + part["frames"]])
        with self.assertRaises(ValueError):
            read_exchange(self.voice, "只有一行。")

    def test_short_and_numeric_utterances(self):
        for text in ("好。", "今天是2026年12月14日。", "八点一刻，出发！"):
            output = self.voice.speak(text)
            self.assertTrue(np.isfinite(output.wav).all())
            self.assertGreater(len(output.wav), SR // 5)
            self.assertLessEqual(float(np.max(np.abs(output.wav))), 0.951)


class CloneTests(unittest.TestCase):
    def test_default_is_unchanged_and_overrides_work(self):
        with contextlib.chdir(Path.cwd()):
            studio = CyberLarynxStudio()
            speaker = studio.enroll_dev("ssb0005")
            text = "这世上还有什么不可能呢。"
            old = studio.speak(text, voice=speaker)
            clear = studio.speak(text, voice=speaker, preset="clear_speech")
            again = studio.speak(text, voice=speaker, preset="max_likeness")
            harmonic = studio.speak(text, voice=speaker, preset="clear_speech", render_mode="harmonic")
            np.testing.assert_array_equal(old.wav, again.wav)
            self.assertEqual(clear.engine_mode, "cycles")
            self.assertEqual(clear.meta["engine"], "cyber_larynx_r4")
            self.assertEqual(harmonic.engine_mode, "harmonic")
            self.assertFalse(np.array_equal(old.wav, clear.wav))
            self.assertEqual(old.meta["engine"], "cyber_larynx_v4")


if __name__ == "__main__":
    unittest.main()
