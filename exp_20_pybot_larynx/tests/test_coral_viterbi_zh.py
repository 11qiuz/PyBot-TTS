"""Unit & integration tests for pure-DSP full-pool CORAL-Viterbi Chinese voice cloning."""
from __future__ import annotations

from dataclasses import replace as dc_replace
import io
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.clone import adapter as ad
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    build_voiced_pool_from_clip_frames,
    extract_clone_profile,
    load_base_male_speaker_profile,
    load_voiced_pool,
    save_voiced_pool,
    voiced_pool_path_for,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from pybot_webui.engine import LarynxStudioEngine


def _make_voiced_wav_bytes(f0_hz: float = 115.0, dur_s: float = 1.8) -> bytes:
    t = np.arange(int(dur_s * SR), dtype=np.float64) / float(SR)
    sig = np.zeros_like(t)
    for k in range(1, 14):
        amp = 0.25 / (k ** 1.1)
        sig += amp * np.sin(2.0 * np.pi * (k * f0_hz) * t)
    # Envelope modulation for formant/energy motion
    sig *= 0.65 + 0.35 * np.sin(2.0 * np.pi * 2.5 * t)
    sig = np.clip(sig / max(1e-6, float(np.max(np.abs(sig)))) * 0.6, -0.9, 0.9)
    pcm = np.clip(np.round(sig * 32767.0), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _synthetic_voiced_wave(f0_hz: float = 112.0, dur_s: float = 2.4) -> np.ndarray:
    t = np.arange(int(dur_s * SR), dtype=np.float64) / float(SR)
    sig = np.zeros_like(t)
    # Slowly varying F1..F4 trajectories across time so true_f14_hz extracts all 4 formants
    f1_t = 480.0 + 110.0 * np.sin(2.0 * np.pi * 1.1 * t)
    f2_t = 1480.0 + 260.0 * np.cos(2.0 * np.pi * 0.9 * t)
    for k in range(1, 38):
        fk = k * f0_hz
        g1 = np.exp(-0.5 * ((fk - f1_t) / 95.0) ** 2)
        g2 = np.exp(-0.5 * ((fk - f2_t) / 130.0) ** 2)
        g3 = np.exp(-0.5 * ((fk - 2680.0) / 170.0) ** 2)
        g4 = np.exp(-0.5 * ((fk - 3650.0) / 210.0) ** 2)
        amp = (0.04 + 0.55 * g1 + 0.45 * g2 + 0.30 * g3 + 0.22 * g4) / (k ** 0.75)
        sig += amp * np.sin(2.0 * np.pi * fk * t)
    sig *= 0.55 + 0.40 * np.sin(2.0 * np.pi * 2.2 * t)
    return (sig / max(1e-6, float(np.max(np.abs(sig)))) * 0.45).astype(np.float64)


class TestCoralViterbiZh(unittest.TestCase):
    def test_voiced_pool_contiguity_roundtrip_and_json_budget(self) -> None:
        freqs = np.linspace(0.0, 1.0, N_BINS)
        env1 = np.repeat((-3.5 - 2.0 * freqs)[None, :], 24, axis=0) + 0.1 * np.sin(np.arange(24)[:, None] * 0.2)
        env2 = np.repeat((-4.0 - 1.5 * freqs)[None, :], 18, axis=0) + 0.1 * np.cos(np.arange(18)[:, None] * 0.3)
        bap1 = np.full((24, N_BAP), 0.14, dtype=np.float64)
        bap2 = np.full((18, N_BAP), 0.22, dtype=np.float64)
        idx1 = np.arange(5, 29, dtype=np.int32)
        idx2 = np.concatenate([np.arange(2, 10, dtype=np.int32), np.arange(15, 25, dtype=np.int32)])

        pool = build_voiced_pool_from_clip_frames([env1, env2], [bap1, bap2], [idx1, idx2], max_frames=32)
        self.assertIsNotNone(pool)
        assert pool is not None
        self.assertLessEqual(len(pool["next_idx"]), 32)
        nxt = pool["next_idx"]
        for i, ni in enumerate(nxt):
            self.assertIn(int(ni), (-1, i + 1))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "demo_pool.npz"
            save_voiced_pool(p, pool)
            loaded = load_voiced_pool(p)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded["pool_hash"], pool["pool_hash"])
            np.testing.assert_array_equal(loaded["next_idx"], pool["next_idx"])
            np.testing.assert_array_equal(loaded["mel48_q"], pool["mel48_q"])
            np.testing.assert_array_equal(loaded["bap6_q"], pool["bap6_q"])

        # JSON size budget (< 8192 bytes) must not be affected by voiced_pool on single clip
        w = _synthetic_voiced_wave()
        prof = extract_clone_profile([w], name="TestMale", profile_id="test_male_1")
        self.assertIsNotNone(prof.voiced_pool)
        self.assertLess(prof.serialized_size_bytes(), 8192)
        d = prof.to_dict()
        self.assertNotIn("voiced_pool", d)

    def test_apply_clone_uses_coral_viterbi_and_preserves_bap0(self) -> None:
        src = load_base_male_speaker_profile()
        self.assertIsNotNone(src, "Male base profile must exist")
        assert src is not None

        w_tgt = _synthetic_voiced_wave(f0_hz=118.0, dur_s=2.4)
        w_tgt2 = _synthetic_voiced_wave(f0_hz=124.0, dur_s=2.4)
        tgt = extract_clone_profile([w_tgt, w_tgt2], name="TgtMale", profile_id="tgt_male_pool")
        self.assertIsNotNone(tgt.voiced_pool)
        assert tgt.voiced_pool is not None
        self.assertGreaterEqual(len(tgt.voiced_pool["next_idx"]), 160)

        n_fr = 90
        freqs = np.linspace(0.0, 1.0, N_BINS)
        f0 = np.full(n_fr, 95.0, dtype=np.float64)
        voi = np.ones(n_fr, dtype=bool)
        voi[:8] = False
        f0[:8] = 0.0
        voi[45:52] = False
        f0[45:52] = 0.0
        log_env = np.repeat((-3.8 - 2.2 * freqs)[None, :], n_fr, axis=0)
        log_env += 0.25 * np.sin(np.arange(n_fr)[:, None] * 0.12) * np.cos(freqs[None, :] * 4.0)
        bap = np.full((n_fr, N_BAP), 0.18, dtype=np.float64)
        bap[:, 0] = 0.031
        ctrl = LarynxControl(f0_hz=f0, voiced=voi, log_env=log_env, bap=bap, n_samples=n_fr * HOP)

        out, ph, diag = ad.apply_clone_to_control(ctrl, src, tgt, strength=0.95, clone_f0=True)
        self.assertEqual(diag["manifold_mode"], "v9_coral_viterbi")
        self.assertTrue(np.all(np.isfinite(out.log_env)))
        self.assertTrue(np.all(np.isfinite(out.bap)))
        vm = voi & (f0 > 40.0)
        self.assertTrue(np.all(out.bap[vm, 0] <= 0.10))
        self.assertIsNotNone(ph)

        # Verify CORAL-Viterbi itself preserves Band 0 BAP bit-exact when global Band-0 shift is neutral
        tgt_eq_bap = dc_replace(tgt, bap6_voiced_median=list(src.bap6_voiced_median), voiced_anchor_bap6=[])
        out_eq, _, diag_eq = ad.apply_clone_to_control(ctrl, src, tgt_eq_bap, strength=0.95, clone_f0=True)
        self.assertEqual(diag_eq["manifold_mode"], "v9_coral_viterbi")
        np.testing.assert_allclose(out_eq.bap[vm, 0], ctrl.bap[vm, 0], atol=1e-12)

        # Graceful fallback when voiced_pool is missing
        tgt_no_pool = dc_replace(tgt, voiced_pool=None)
        out_fb, _, diag_fb = ad.apply_clone_to_control(ctrl, src, tgt_no_pool, strength=0.95, clone_f0=True)
        self.assertEqual(diag_fb["manifold_mode"], "v5_lsf_medoid")
        self.assertTrue(np.all(np.isfinite(out_fb.log_env)))

    def test_engine_sidecar_lifecycle_and_sparkle_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = LarynxStudioEngine(clone_dir=Path(td))
            eng.ensure_ready()

            wav_blob = _make_voiced_wav_bytes(115.0, 2.2)
            prof = eng.extract_and_save_clone_profile(
                "SidecarTestMale", [wav_blob, wav_blob], save_to_disk=True, profile_id="unit_sidecar_m",
            )
            json_p = Path(td) / "unit_sidecar_m.json"
            pool_p = voiced_pool_path_for(json_p)
            self.assertTrue(json_p.exists())
            self.assertTrue(pool_p.exists())
            self.assertIsNotNone(prof.voiced_pool)

            # Reload in fresh engine pointing at same clone_dir
            eng2 = LarynxStudioEngine(clone_dir=Path(td))
            eng2._clone_profiles.clear()
            eng2._load_saved_clone_profiles()
            reloaded = eng2.get_clone_profile("unit_sidecar_m")
            self.assertIsNotNone(reloaded)
            assert reloaded is not None
            self.assertIsNotNone(reloaded.voiced_pool)

            # Delete removes both JSON and pool sidecar
            self.assertTrue(eng2.delete_clone_profile("unit_sidecar_m"))
            self.assertFalse(json_p.exists())
            self.assertFalse(pool_p.exists())

        # Sparkle (high-F0 female clone on female base) stays unaffected on standard path
        eng_prod = LarynxStudioEngine()
        eng_prod.ensure_ready()
        sp = eng_prod.get_clone_profile("hsr_sparkle_zh")
        if sp is not None:
            rec = eng_prod.synthesize_segment(
                "你好，欢迎来到星穹列车。",
                {"clone_profile_id": "hsr_sparkle_zh", "imitation_strength": 0.90, "seed": 42},
                clip_id="sparkle_guard",
            )
            self.assertGreater(rec.f0_median_hz, 200.0)


if __name__ == "__main__":
    unittest.main()
