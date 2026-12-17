"""Comprehensive integration & zero-NN runtime audit tests for `pybot_cyber_larynx` (CyberLarynx v4)."""
from __future__ import annotations

import math
import sys
import unittest
import numpy as np

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from pybot_cyber_larynx import (
    CyberLarynx,
    CyberLarynxStudio,
    CyberV4SpeakConfig,
    ExcitationState,
    NaturalV3Config,
    NaturalV4Config,
    RenderConfig,
    analyze_coherence_d4c_bap6,
    apply_f0_adaptive_hpf,
    built_in_score,
    synthesize_cyber_larynx,
)


def _dummy_control(n_frames: int = 80, f0: float = 180.0) -> LarynxControl:
    v = np.zeros(n_frames, dtype=bool)
    v[10:70] = True
    f0_arr = np.where(v, f0, 0.0)
    freqs = np.fft.rfftfreq(N_FFT, d=1.0 / SR)
    base_env = (
        -2.0
        - 0.0004 * freqs
        + 1.8 * np.exp(-0.5 * ((freqs - 650.0) / 140.0) ** 2)
        + 1.4 * np.exp(-0.5 * ((freqs - 1500.0) / 220.0) ** 2)
    )
    env = np.tile(base_env[None, :], (n_frames, 1))
    env[~v] -= 4.5
    bap = np.full((n_frames, N_BAP), 0.18, dtype=np.float64)
    bap[~v] = 0.95
    return LarynxControl(f0_hz=f0_arr, voiced=v, log_env=env, bap=bap, rd=np.ones(n_frames))


class TestCyberLarynxCore(unittest.TestCase):
    def test_all_four_modes_render_cleanly(self):
        ctrl = _dummy_control(80, 185.0)
        for mode in ("auto", "harmonic", "pulse", "lf"):
            larynx = CyberLarynx(RenderConfig(mode=mode, seed=123))
            res = larynx.render(ctrl)
            self.assertEqual(res.sr, SR)
            self.assertEqual(res.wav.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(res.wav)))
            self.assertGreater(float(np.sqrt(np.mean(res.wav ** 2))), 0.01)
            self.assertLessEqual(float(np.max(np.abs(res.wav))), 0.96)
            if mode == "auto":
                self.assertEqual(res.engine_mode, "harmonic")
                self.assertTrue(res.meta.get("natural_v3"))
                self.assertTrue(res.meta.get("natural_v4"))
            else:
                self.assertEqual(res.engine_mode, mode)
                if mode == "harmonic":
                    self.assertTrue(res.meta.get("natural_v3"))
                    self.assertTrue(res.meta.get("natural_v4"))
                else:
                    self.assertFalse(res.meta.get("natural_v3"))
                    self.assertFalse(res.meta.get("natural_v4"))

    def test_auto_routes_nonmodal_to_pulse(self):
        ctrl = _dummy_control(80, 210.0)
        exc = ExcitationState.neutral(80, ctrl.rd, ctrl.voiced)
        exc.constrict[25:45] = 0.40
        exc.irregular[25:45] = 0.35
        larynx = CyberLarynx(RenderConfig(mode="auto", seed=77))
        res = larynx.render(ctrl, excitation=exc)
        self.assertEqual(res.engine_mode, "pulse")
        self.assertFalse(res.meta.get("natural_v3"))
        self.assertFalse(res.meta.get("natural_v4"))
        self.assertTrue(np.all(np.isfinite(res.wav)))

    def test_natural_v4_f0_adaptive_hpf_attenuates_sub_f0_rumble(self):
        from scipy.signal import welch

        ctrl = _dummy_control(100, 220.0)
        r_v4 = synthesize_cyber_larynx(
            ctrl,
            RenderConfig(mode="harmonic", natural_v3=True, natural_v4=True, nat_v4_cfg=NaturalV4Config.for_speech(), seed=42),
        )
        r_v3 = synthesize_cyber_larynx(
            ctrl,
            RenderConfig(mode="harmonic", natural_v3=True, natural_v4=False, nat_cfg=NaturalV3Config(), seed=42),
        )
        self.assertTrue(r_v4.meta.get("natural_v4"))
        self.assertFalse(r_v3.meta.get("natural_v4"))

        # Inject synthetic 40 Hz sub-F0 rumble and verify apply_f0_adaptive_hpf attenuates it cleanly
        t = np.arange(SR, dtype=np.float64) / SR
        test_sig = 0.25 * np.sin(math.tau * 220.0 * t) + 0.15 * np.sin(math.tau * 40.0 * t)
        cleaned = apply_f0_adaptive_hpf(test_sig, f0_hz=np.full(200, 220.0), voiced=np.ones(200, dtype=bool), factor=0.74)
        freqs, p_raw = welch(test_sig, fs=SR, nperseg=2048)
        _, p_cln = welch(cleaned.astype(np.float64), fs=SR, nperseg=2048)
        sub_m = (freqs >= 15.0) & (freqs <= 70.0)
        f0_m = (freqs >= 195.0) & (freqs <= 245.0)
        ratio_raw = float(np.sum(p_raw[sub_m]) / (np.sum(p_raw[f0_m]) + 1e-18))
        ratio_cln = float(np.sum(p_cln[sub_m]) / (np.sum(p_cln[f0_m]) + 1e-18))
        self.assertLess(ratio_cln, ratio_raw * 0.02, "F0-adaptive HPF must suppress sub-F0 rumble by >17 dB relative to H1")

    def test_pure_numpy_coherence_d4c_valid_physical_range(self):
        from scipy.signal import butter, sosfiltfilt

        n_frames = 60
        n_samp = n_frames * HOP
        t = np.arange(n_samp, dtype=np.float64) / SR
        f0 = 150.0
        harm = sum((1.0 / k) * np.sin(math.tau * k * f0 * t) for k in range(1, 10))
        rng = np.random.default_rng(42)
        sos_hp = butter(4, 4500.0, btype="high", fs=SR, output="sos")
        hf_noise = sosfiltfilt(sos_hp, rng.standard_normal(n_samp)) * 0.25
        sig = harm + hf_noise
        voiced = np.ones(n_frames, dtype=bool)
        voiced[:4] = False
        voiced[-4:] = False
        f0_arr = np.where(voiced, f0, 0.0)

        bap = analyze_coherence_d4c_bap6(sig, f0_arr, voiced)
        self.assertEqual(bap.shape, (n_frames, 6))
        self.assertTrue(np.all(np.isfinite(bap)))
        self.assertGreaterEqual(float(np.min(bap)), 0.004)
        self.assertLessEqual(float(np.max(bap)), 1.0)
        v_core = slice(10, n_frames - 10)
        self.assertLess(float(np.median(bap[v_core, 0])), 0.12)
        self.assertGreater(float(np.median(bap[v_core, 4:6])), 0.35)
        self.assertNotIn("pyworld", sys.modules)


class TestCyberLarynxStudioEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.studio = CyberLarynxStudio()
        cls.v_welt = cls.studio.enroll_dev("welt")
        cls.v_sparkle = cls.studio.enroll_dev("sparkle")

    def test_v4_immutable_enrollment_detail513_and_cov32_assets(self):
        ce = self.studio.clone_engine
        self.assertIs(self.studio.acting_engine.clone_engine, ce)
        self.assertIs(self.studio.singing_engine.clone_engine, ce)
        for v in (self.v_welt, self.v_sparkle):
            self.assertIn(v.name, ce._v4_assets)
            assets = ce._v4_assets[v.name]
            m30 = v.handle["m30"]
            # tgt_detail513 must be set immutably at enrollment (identical reference before & after speak)
            detail_ref_before = m30.vd.tgt_detail513
            self.assertIs(detail_ref_before, assets.tgt_detail513_raw)
            self.assertEqual(assets.tgt_m32_full.shape[1], 32)
            self.assertEqual(assets.p2_keys_5tap.shape[1], 168)
            _ = self.studio.speak("测试线程安全。", voice=v, preset="max_likeness")
            self.assertIs(m30.vd.tgt_detail513, detail_ref_before)

    def test_speak_balanced_and_max_likeness(self):
        for voice in (self.v_welt, self.v_sparkle):
            for preset in ("balanced", "max_likeness"):
                r = self.studio.speak("今天天气不错，我们出去走走吧。", voice=voice, preset=preset, seed_idx=0)
                self.assertEqual(r.engine_mode, "harmonic")
                self.assertTrue(r.meta.get("natural_v3"))
                self.assertTrue(r.meta.get("natural_v4"))
                self.assertEqual(r.meta.get("engine"), "cyber_larynx_v4")
                self.assertGreater(r.duration_s, 1.0)
                self.assertTrue(np.all(np.isfinite(r.wav)))
                self.assertGreater(float(np.sqrt(np.mean(r.wav ** 2))), 0.02)

    def test_act_native_and_cloned(self):
        script = "[委屈]你真的不打算告诉我吗？[叹气]好吧，那算了。"
        r_nat, perf_nat = self.studio.act(script, voice=None)
        self.assertTrue(np.all(np.isfinite(r_nat.wav)))
        self.assertGreater(r_nat.duration_s, 1.5)
        self.assertIn("sigh", [e.kind for e in perf_nat.events])

        r_cl, perf_cl = self.studio.act(script, voice=self.v_welt)
        self.assertTrue(np.all(np.isfinite(r_cl.wav)))
        self.assertTrue(r_cl.meta.get("natural_v3"))
        self.assertEqual(r_cl.meta.get("engine"), "cyber_larynx_v4")
        self.assertGreater(r_cl.duration_s, 1.5)
        v_mask = r_cl.ctrl.voiced & (r_cl.ctrl.f0_hz > 55.0)
        med_f0 = float(np.median(r_cl.ctrl.f0_hz[v_mask]))
        self.assertLess(med_f0, 155.0, f"Expected welt acting register <155 Hz, got {med_f0:.1f} Hz")

    def test_sing_native_and_cloned_preserves_musical_pitch(self):
        score_m = built_in_score("river")
        r_nat, ren_nat = self.studio.sing(score_m, voice=None, persona_id="shion_male")
        self.assertEqual(r_nat.engine_mode, "harmonic")
        self.assertTrue(r_nat.meta.get("natural_v4_singing"))
        self.assertEqual(r_nat.meta.get("engine"), "cyber_larynx_v4")
        self.assertTrue(np.all(np.isfinite(r_nat.wav)))
        self.assertGreater(r_nat.duration_s, 4.0)
        np.testing.assert_allclose(r_nat.ctrl.f0_hz, ren_nat.control.f0_hz, rtol=0.0, atol=1e-9)

        r_cl, ren_orig = self.studio.sing(score_m, voice=self.v_welt)
        self.assertEqual(r_cl.engine_mode, "harmonic")
        # Singing-Safe Natural-v4 dual-carrier MUST keep bit-exact musical pitch (max|dF0| == 0.0)
        self.assertTrue(r_cl.meta.get("natural_v4_singing"))
        self.assertEqual(r_cl.meta.get("engine"), "cyber_larynx_v4")
        self.assertTrue(np.all(np.isfinite(r_cl.wav)))
        np.testing.assert_allclose(r_cl.ctrl.f0_hz, ren_orig.control.f0_hz, rtol=0.0, atol=1e-9)

    def test_crossmodal_v4_kwargs_wired(self):
        script = "[轻笑]真的吗？我可不信。"
        r_a0, _ = self.studio.act(script, voice=self.v_welt)
        r_a1, _ = self.studio.act(script, voice=self.v_welt, timbre_strength=0.60, edge_viterbi_mix=0.55)
        self.assertGreater(float(np.max(np.abs(r_a0.ctrl.log_env - r_a1.ctrl.log_env))), 1e-3)

        score_m = built_in_score("river")
        r_s0, _ = self.studio.sing(score_m, voice=self.v_welt)
        r_s1, ren_s1 = self.studio.sing(score_m, voice=self.v_welt, timbre_strength=0.60, edge_viterbi_mix=0.55)
        self.assertGreater(float(np.max(np.abs(r_s0.ctrl.log_env - r_s1.ctrl.log_env))), 1e-3)
        np.testing.assert_allclose(r_s1.ctrl.f0_hz, ren_s1.control.f0_hz, rtol=0.0, atol=1e-9)

    def test_anti_buzz_auto_poles_reduces_hf_kurtosis(self):
        from scipy.signal import butter, sosfiltfilt

        r_on = self.studio.speak("今晚的风很舒服，我们慢慢走回去吧。", voice=self.v_welt, preset="max_likeness")
        r_off = synthesize_cyber_larynx(
            r_on.ctrl,
            RenderConfig(
                mode="harmonic",
                wide_glottal=True,
                natural_v3=False,
                natural_v4=False,
                auto_poles=False,
                anti_overpress=False,
                seed=2026,
            ),
        )
        sos = butter(4, [2500, 7500], btype="band", fs=SR, output="sos")
        hf_on = sosfiltfilt(sos, r_on.wav.astype(np.float64))
        hf_off = sosfiltfilt(sos, r_off.wav.astype(np.float64))
        v = r_on.ctrl.voiced & (r_on.ctrl.f0_hz > 55.0)
        k_on, k_off = [], []
        for i in np.where(v)[0]:
            s0, s1 = i * HOP, min(len(hf_on), i * HOP + 480)
            if s1 - s0 < 240:
                continue
            a, b = hf_on[s0:s1], hf_off[s0:s1]
            ra, rb = float(np.sqrt(np.mean(a * a)) + 1e-12), float(np.sqrt(np.mean(b * b)) + 1e-12)
            if rb > 0.25 * float(np.sqrt(np.mean(hf_off * hf_off)) + 1e-12):
                k_on.append(float(np.mean((a / ra) ** 4)))
                k_off.append(float(np.mean((b / rb) ** 4)))
        self.assertLess(float(np.median(k_on)), float(np.median(k_off)) * 0.65)
        self.assertLess(float(np.median(k_on)), 5.8)

    def test_zero_neural_network_imports_at_runtime(self):
        forbidden = (
            "torch",
            "torchaudio",
            "onnxruntime",
            "transformers",
            "faster_whisper",
            "funasr",
            "modelscope",
            "speechbrain",
            "pyworld",
            "distillmos",
            "utmosv2",
        )
        loaded = [m for m in forbidden if m in sys.modules]
        self.assertEqual(loaded, [], f"Forbidden neural/eval modules loaded during synthesis: {loaded}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
