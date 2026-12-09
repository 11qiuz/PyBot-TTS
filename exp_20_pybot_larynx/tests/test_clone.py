"""Unit tests for Stage 6 zero-ML reference sample imitation (`exp_20_pybot_larynx.clone`)."""
from __future__ import annotations

import io
from pathlib import Path
import time
import unittest
import wave

import numpy as np
from scipy.io import wavfile

from exp_20_pybot_larynx import HOP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.acoustics.knowledge_stage5 import AcousticKnowledgeStage5, build_stage5_control
from exp_20_pybot_larynx.arbiter import Arbiter, SyllableSpan, build_utterance_context
from exp_20_pybot_larynx.clone import (
    BASE_SPEAKER_PROFILE_PATH,
    VoiceCloneProfile,
    apply_clone_to_control,
    build_base_speaker_profile,
    decode_wav_bytes_to_24k_mono,
    extract_clone_profile_from_wavs,
    load_base_speaker_profile,
)
from exp_20_pybot_larynx.frontend.prosody_stage5 import predict_prosody_stage5
from exp_20_pybot_larynx.larynx.synth import LarynxControl, synthesize_larynx
from exp_20_pybot_larynx.rules import default_stage5_rules
from exp_v5_eval.metrics import check_wav_sanity, compute_f0_hnr_metrics

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SSB0073_WAV1 = REPO_ROOT / "legacy" / "exp_v8_data" / "corpus" / "zh" / "SSB0073" / "SSB00730001.wav"


def _make_pcm16_wav_bytes(x: np.ndarray, sr: int, channels: int = 1) -> bytes:
    arr = np.asarray(x, dtype=np.float64)
    if channels > 1:
        arr = np.repeat(arr[:, None], channels, axis=1)
    pcm = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class TestVoiceCloneCore(unittest.TestCase):
    def test_audio_io_resample_and_guards(self) -> None:
        sr_in = 16000
        t = np.arange(int(1.8 * sr_in), dtype=np.float64) / float(sr_in)
        sig = 0.25 * np.sin(2.0 * np.pi * 160.0 * t) + 0.12 * np.sin(2.0 * np.pi * 320.0 * t)
        # Pad 250 ms silence at start and end
        pad = np.zeros(int(0.25 * sr_in), dtype=np.float64)
        padded = np.concatenate([pad, sig, pad])

        wav16_stereo = _make_pcm16_wav_bytes(padded, sr=sr_in, channels=2)
        y24, info = decode_wav_bytes_to_24k_mono(wav16_stereo)
        self.assertEqual(info["orig_sr"], 16000)
        self.assertEqual(info["orig_channels"], 2)
        self.assertTrue(info["was_resampled"])
        self.assertGreater(len(y24), int(1.4 * SR))
        self.assertLess(len(y24), int(2.2 * SR))
        self.assertTrue(np.all(np.isfinite(y24)))

        # IEEE float32 24 kHz WAV support
        t24 = np.arange(int(1.8 * SR), dtype=np.float64) / float(SR)
        sig24 = 0.25 * np.sin(2.0 * np.pi * 160.0 * t24) + 0.12 * np.sin(2.0 * np.pi * 320.0 * t24)
        buf = io.BytesIO()
        wavfile.write(buf, SR, sig24.astype(np.float32))
        y_f32, info_f = decode_wav_bytes_to_24k_mono(buf.getvalue())
        self.assertFalse(info_f["was_resampled"])
        self.assertGreater(len(y_f32), int(1.5 * SR))

        # Too-short and near-silent guards
        short_bytes = _make_pcm16_wav_bytes(sig[: int(0.3 * sr_in)], sr=sr_in)
        with self.assertRaises(ValueError):
            decode_wav_bytes_to_24k_mono(short_bytes)
        silent_bytes = _make_pcm16_wav_bytes(np.zeros(24000, dtype=np.float64), sr=24000)
        with self.assertRaises(ValueError):
            decode_wav_bytes_to_24k_mono(silent_bytes)

    @unittest.skipUnless(SSB0073_WAV1.exists(), "SSB0073 sample WAV missing")
    def test_profile_extract_json_roundtrip_and_size(self) -> None:
        t0 = time.perf_counter()
        prof = extract_clone_profile_from_wavs([SSB0073_WAV1], name="SSB0073_test", profile_id="ssb73_t")
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 8.0, f"Profile extraction took too long: {elapsed:.2f}s")

        raw_json = prof.to_json()
        self.assertLess(prof.serialized_size_bytes(), 8192)
        restored = VoiceCloneProfile.from_json(raw_json)
        self.assertEqual(restored.profile_id, "ssb73_t")
        self.assertEqual(restored.name, "SSB0073_test")
        self.assertAlmostEqual(restored.f0_median_hz, prof.f0_median_hz, places=2)
        self.assertLess(restored.f0_median_hz, 160.0)

        ph = restored.reconstruct_coherent_phasor()
        self.assertEqual(ph.shape, (N_BINS,))
        np.testing.assert_allclose(np.abs(ph), np.ones(N_BINS), atol=1e-6)

    def test_self_clone_identity(self) -> None:
        base = load_base_speaker_profile()
        n_fr = 80
        bins = np.linspace(0.0, 1.0, N_BINS)
        f0 = np.full(n_fr, base.f0_median_hz, dtype=np.float64)
        voi = np.ones(n_fr, dtype=bool)
        voi[:6] = False
        f0[:6] = 0.0
        log_env = np.repeat((-4.0 - 2.5 * bins)[None, :], n_fr, axis=0)
        bap = np.full((n_fr, 6), 0.20, dtype=np.float64)
        ctrl = LarynxControl(f0_hz=f0, voiced=voi, log_env=log_env, bap=bap, n_samples=n_fr * HOP)

        # strength=0.0 must be exact copy
        c0, _, info0 = apply_clone_to_control(ctrl, base, base, strength=0.0)
        np.testing.assert_array_equal(c0.f0_hz, ctrl.f0_hz)
        np.testing.assert_array_equal(c0.log_env, ctrl.log_env)
        self.assertEqual(info0["alpha"], 1.0)

        # self-clone at strength=1.0 must preserve F0 & envelope
        c1, _, info1 = apply_clone_to_control(ctrl, base, base, strength=1.0)
        self.assertEqual(info1["vtln_info"]["alpha"], 1.0)
        v_mask = voi & (f0 > 40.0)
        f0_diff_st = float(np.max(np.abs(12.0 * np.log2(c1.f0_hz[v_mask] / f0[v_mask]))))
        env_diff = float(np.max(np.abs(c1.log_env - ctrl.log_env)))
        self.assertLess(f0_diff_st, 0.1)
        self.assertLess(env_diff, 0.05)

    @unittest.skipUnless(SSB0073_WAV1.exists(), "SSB0073 sample WAV missing")
    def test_cross_gender_male_clone_synthesis(self) -> None:
        base = load_base_speaker_profile()
        male_prof = extract_clone_profile_from_wavs([SSB0073_WAV1], name="SSB0073_M", profile_id="ssb73_m")
        kb5 = AcousticKnowledgeStage5.load()
        arbiter = Arbiter()
        rules5 = default_stage5_rules()

        pro = predict_prosody_stage5("今天测试零权重样本模仿男声。", kb5)
        units = pro["units"]
        cur = 0
        spans: list[SyllableSpan] = []
        f0_l, voi_l = [], []
        for idx, u in enumerate(units):
            n_syl = max(4, int(round(float(u["duration_ms"]) / 5.0)))
            n_on = max(1, min(n_syl - 2, int(round(float(u.get("onset_ms", 45.0)) / 5.0)))) if u.get("onset") else 0
            spans.append(SyllableSpan(idx, str(u.get("hanzi", "")), str(u.get("onset", "")), str(u.get("final", "")), int(u.get("tone", 1)), cur, cur + n_on, cur + n_syl, 0.0, 0))
            f0_s = np.full(n_syl, 240.0, dtype=np.float64)
            v_s = np.ones(n_syl, dtype=bool)
            if n_on > 0:
                f0_s[:n_on] = 0.0
                v_s[:n_on] = False
            f0_l.append(f0_s)
            voi_l.append(v_s)
            cur += n_syl

        ctx = build_utterance_context("test_male_clone", cur, spans, speaker_f0_med_hz=kb5.speaker_f0_med_hz)
        c5, _ = build_stage5_control(ctx, np.concatenate(f0_l), np.concatenate(voi_l), kb5)
        c5, _ = arbiter.apply(ctx, c5, rules5)

        cloned, eff_ph, info = apply_clone_to_control(c5, base, male_prof, strength=0.90)
        self.assertLess(info["alpha_eff"], 0.96)
        wav = synthesize_larynx(cloned, glottal_mode="speaker_coherent", coherent_phasor=eff_ph, seed=123)
        san = check_wav_sanity(wav, SR, expected_sr=SR)
        self.assertTrue(san["ok"], san)

        fh = compute_f0_hnr_metrics(wav, sr=SR)
        self.assertIsNotNone(fh)
        assert fh is not None and fh["f0_median_hz"] is not None
        self.assertLess(float(fh["f0_median_hz"]), 155.0)

    def test_3formant_piecewise_preserves_f2_and_asymmetric_f0_quantiles(self) -> None:
        from dataclasses import replace as dc_replace
        import json as _json
        from scipy.fft import rfftfreq

        base = load_base_speaker_profile()
        # Verify optional fields load cleanly even from legacy JSON missing them
        legacy_doc = base.to_dict()
        for k in ("f0_p10_hz", "f0_p90_hz", "q8_24_median"):
            legacy_doc.pop(k, None)
        restored_legacy = VoiceCloneProfile.from_json(_json.dumps(legacy_doc))
        self.assertEqual(restored_legacy.f0_p10_hz, 0.0)
        self.assertEqual(restored_legacy.q8_24_median, 0.0)
        self.assertLess(base.serialized_size_bytes(), 8192)

        # Synthetic target with high F1/F3 (634/3937 Hz), unchanged F2 (1977 Hz), and asymmetric high-peaked F0
        tgt = dc_replace(
            base,
            profile_id="sparkle_synth_test",
            f0_median_hz=280.0,
            f0_log_std=0.23,
            f0_p10_hz=214.0,
            f0_p90_hz=381.0,
            f1_median_hz=634.0,
            f2_median_hz=1977.0,
            f3_median_hz=3937.0,
            n_formant_frames=2000,
            q8_24_median=11.2,
        )
        src = dc_replace(base, f0_p10_hz=184.0, f0_p90_hz=307.0)

        freqs = rfftfreq(1024, 1.0 / SR)
        n_fr = 60
        f0 = np.linspace(185.0, 310.0, n_fr, dtype=np.float64)
        voi = np.ones(n_fr, dtype=bool)
        # Place a clean spectral formant peak right around ~1980 Hz
        formant_env = -4.0 - 0.15 * (freqs / 1000.0) + 1.4 * np.exp(-0.5 * ((freqs - 1980.0) / 140.0) ** 2)
        log_env = np.repeat(formant_env[None, :], n_fr, axis=0)
        bap = np.full((n_fr, 6), 0.25, dtype=np.float64)
        ctrl = LarynxControl(f0_hz=f0, voiced=voi, log_env=log_env, bap=bap, n_samples=n_fr * HOP)

        cloned, _, diag = apply_clone_to_control(ctrl, src, tgt, strength=0.95, clone_f0=True)
        self.assertEqual(diag["vtln_mode"], "3formant_pchip")
        # Peak around F2 should stay near 1980 Hz (unlike uniform 1.12x VTLN which would push it > 2200 Hz)
        f2_band = (freqs >= 1650.0) & (freqs <= 2350.0)
        peak_f2_hz = float(freqs[f2_band][int(np.argmax(cloned.log_env[n_fr // 2, f2_band]))])
        self.assertLess(abs(peak_f2_hz - 1980.0), 140.0, f"F2 shifted too far: {peak_f2_hz} Hz")
        # High F0 should scale asymmetrically up toward 381 Hz
        self.assertGreater(float(np.percentile(cloned.f0_hz, 90)), 335.0)

    @unittest.skipUnless(SSB0073_WAV1.exists(), "SSB0073 sample WAV missing")
    def test_v3_universal_manifold_unvoiced_and_creak(self) -> None:
        from dataclasses import replace as dc_replace
        from scipy.fft import rfftfreq
        from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2

        base = load_base_speaker_profile()
        male_prof = extract_clone_profile_from_wavs([SSB0073_WAV1], name="SSB0073_V3", profile_id="ssb73_v3")
        self.assertLess(male_prof.serialized_size_bytes(), 8192)
        self.assertEqual(len(male_prof.voiced_anchor_ceps_q18), 12)
        self.assertEqual(len(male_prof.voiced_anchor_bap6), 12)
        self.assertEqual(len(male_prof.chest_band_rel_np_8), 8)
        self.assertEqual(len(male_prof.uv_strata_ceps_q16), 6)
        self.assertEqual(len(male_prof.uv_strata_centroids_hz), 6)
        self.assertGreater(male_prof.f0_agility_st, 0.0)

        # Build mixed voiced + active unvoiced consonant control
        freqs = rfftfreq(1024, 1.0 / SR)
        n_fr = 80
        f0 = np.full(n_fr, base.f0_median_hz, dtype=np.float64)
        voi = np.ones(n_fr, dtype=bool)
        voi[:20] = False
        f0[:20] = 0.0
        v_env = -4.2 - 0.12 * (freqs / 1000.0) + 1.2 * np.exp(-0.5 * ((freqs - 520.0) / 110.0) ** 2)
        u_env = -6.5 + 1.6 * np.exp(-0.5 * ((freqs - 4800.0) / 1100.0) ** 2)
        log_env = np.repeat(v_env[None, :], n_fr, axis=0)
        log_env[:20] = u_env[None, :]
        bap = np.full((n_fr, 6), 0.25, dtype=np.float64)
        ctrl = LarynxControl(f0_hz=f0, voiced=voi, log_env=log_env, bap=bap, n_samples=n_fr * HOP)

        # Self-clone must remain identity even with V3 manifold active
        c_self, _, diag_self = apply_clone_to_control(ctrl, base, base, strength=1.0, clone_f0=True)
        self.assertEqual(diag_self["recommended_subharm_strength"], 0.0)
        self.assertLess(float(np.max(np.abs(c_self.log_env - ctrl.log_env))), 0.05)

        # Construct a deep husky male target (with V4 codebook cleared to test V3 fallback layer explicitly)
        dark_male = dc_replace(
            male_prof,
            f0_median_hz=110.0,
            uv_strata_ceps_q16=[
                [0.0, 0.75, 0.30] + [0.0] * 14 for _ in range(6)
            ],
            uv_strata_count=120,
            creak_subharm_score=0.10,
            manifold_codebook_b64="",
        )
        c_male, eff_ph, diag_m = apply_clone_to_control(ctrl, base, dark_male, strength=0.90, clone_f0=True)
        self.assertEqual(diag_m["manifold_mode"], "v3_12anchor")
        self.assertEqual(diag_m["uv_mode"], "v3_6stratum")
        self.assertGreater(diag_m["recommended_subharm_strength"], 0.04)

        # Unvoiced consonant spectral centroid must shift downward toward male dark fricatives
        m_c = (freqs >= 400.0) & (freqs <= 10000.0)
        p_orig = np.exp(ctrl.log_env[:20, m_c])
        p_clone = np.exp(c_male.log_env[:20, m_c])
        cent_orig = float(np.mean((p_orig @ freqs[m_c]) / np.sum(p_orig, axis=1)))
        cent_clone = float(np.mean((p_clone @ freqs[m_c]) / np.sum(p_clone, axis=1)))
        self.assertLess(cent_clone, cent_orig - 350.0)

        wav = synthesize_larynx_v2(
            c_male,
            glottal_mode="dynamic_coherent",
            coherent_phasor=eff_ph,
            subharm_strength=diag_m["recommended_subharm_strength"],
            seed=42,
        )
        san = check_wav_sanity(wav, SR, expected_sr=SR)
        self.assertTrue(san["ok"], san)

    @unittest.skipUnless(SSB0073_WAV1.exists(), "SSB0073 sample WAV missing")
    def test_v4_medoid_codebook_roundtrip_and_projection(self) -> None:
        from dataclasses import replace as dc_replace
        from exp_20_pybot_larynx.clone.profile import decode_manifold_codebook_b64
        from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2

        base = load_base_speaker_profile()
        male_prof = extract_clone_profile_from_wavs([SSB0073_WAV1], name="SSB0073_V4", profile_id="ssb73_v4")
        self.assertTrue(bool(male_prof.manifold_codebook_b64))
        self.assertLess(male_prof.serialized_size_bytes(), 8192)
        cb_v, cb_b, cb_u, tv_std = decode_manifold_codebook_b64(male_prof.manifold_codebook_b64)
        self.assertGreaterEqual(len(cb_v), 12)
        self.assertEqual(cb_v.shape[1], 48)
        self.assertEqual(cb_b.shape, (len(cb_v), 6))
        self.assertEqual(len(tv_std), 12)
        self.assertTrue(np.all(np.isfinite(cb_v)))
        self.assertTrue(np.all(np.isfinite(cb_u)))

        freqs = rfftfreq(1024, 1.0 / SR) if False else np.linspace(0.0, SR * 0.5, N_BINS)
        n_fr = 80
        f0 = np.full(n_fr, base.f0_median_hz, dtype=np.float64)
        voi = np.ones(n_fr, dtype=bool)
        voi[:18] = False
        f0[:18] = 0.0
        v_env = -4.2 - 0.12 * (freqs / 1000.0) + 1.2 * np.exp(-0.5 * ((freqs - 520.0) / 110.0) ** 2)
        u_env = -6.5 + 1.6 * np.exp(-0.5 * ((freqs - 4800.0) / 1100.0) ** 2)
        log_env = np.repeat(v_env[None, :], n_fr, axis=0)
        log_env[:18] = u_env[None, :]
        bap = np.full((n_fr, 6), 0.25, dtype=np.float64)
        ctrl = LarynxControl(f0_hz=f0, voiced=voi, log_env=log_env, bap=bap, n_samples=n_fr * HOP)

        # clone_f0=False must stay completely isolated from V4 codebook projection
        _, _, diag_legacy = apply_clone_to_control(ctrl, base, male_prof, strength=0.90, clone_f0=False)
        self.assertEqual(diag_legacy["manifold_mode"], "legacy_3manner")
        self.assertEqual(diag_legacy["codebook_kv"], 0)

        # Self-clone even with codebook populated must remain identity
        self_with_cb = dc_replace(base, manifold_codebook_b64=male_prof.manifold_codebook_b64)
        c_self, _, _ = apply_clone_to_control(ctrl, self_with_cb, self_with_cb, strength=1.0, clone_f0=True)
        self.assertLess(float(np.max(np.abs(c_self.log_env - ctrl.log_env))), 0.05)

        # Cross-gender baseline activates v4_medoid_codebook; default release activates v5_lsf_medoid
        _, _, diag_v4 = apply_clone_to_control(ctrl, base, male_prof, strength=0.90, clone_f0=True, ceiling="baseline")
        self.assertEqual(diag_v4["manifold_mode"], "v4_medoid_codebook")

        c_v5, eff_ph, diag_v5 = apply_clone_to_control(ctrl, base, male_prof, strength=0.90, clone_f0=True)
        self.assertIn(diag_v5["manifold_mode"], ("v4_medoid_codebook", "v5_lsf_medoid"))
        self.assertEqual(diag_v5["manifold_mode"], "v5_lsf_medoid")
        self.assertGreaterEqual(diag_v5["codebook_kv"], 12)
        if len(cb_u) >= 4:
            self.assertEqual(diag_v5["uv_mode"], "v4_medoid_uv")
        wav = synthesize_larynx_v2(
            c_v5,
            glottal_mode="dynamic_coherent",
            coherent_phasor=eff_ph,
            subharm_strength=diag_v5["recommended_subharm_strength"],
            seed=77,
        )
        san = check_wav_sanity(wav, SR, expected_sr=SR)
        self.assertTrue(san["ok"], san)

    def test_v5_lsf_roundtrip_and_zero_splitting_projection(self) -> None:
        from exp_20_pybot_larynx.clone.lsf_ops import (
            enforce_lsf_spacing,
            env_to_lpc,
            lpc_to_log_env,
            lpc_to_lsf_fast,
            lsf_to_lpc_batch,
        )

        freqs = np.linspace(0.0, SR * 0.5, N_BINS)
        env_lo = -4.0 - 0.15 * (freqs / 1000.0) + 1.8 * np.exp(-0.5 * ((freqs - 500.0) / 90.0) ** 2)
        env_hi = -4.0 - 0.15 * (freqs / 1000.0) + 1.8 * np.exp(-0.5 * ((freqs - 900.0) / 90.0) ** 2)
        envs = np.stack([env_lo, env_hi], axis=0)

        a, g = env_to_lpc(envs, order=24)
        lsf = lpc_to_lsf_fast(a)
        self.assertEqual(lsf.shape, (2, 24))
        self.assertTrue(np.all(np.diff(lsf, axis=1) > 0.0))

        a_rec = lsf_to_lpc_batch(lsf)
        env_lpc_ref = lpc_to_log_env(a, g)
        env_rec = lpc_to_log_env(a_rec, g)
        roundtrip_mae_db = float(np.mean(np.abs(env_lpc_ref - env_rec)) * (20.0 / np.log(10.0)))
        approx_mae_db = float(np.mean(np.abs(envs - env_rec)) * (20.0 / np.log(10.0)))
        self.assertLess(roundtrip_mae_db, 0.08)
        self.assertLess(approx_mae_db, 0.45)

        # 50/50 LSF interpolation between F=500 Hz and F=900 Hz MUST produce 1 moved peak inside [620, 780] Hz (no split dip)
        lsf_mid = enforce_lsf_spacing(0.5 * (lsf[0:1] + lsf[1:2]), min_sep=0.012)
        env_mid = lpc_to_log_env(lsf_to_lpc_batch(lsf_mid), g[0:1])[0]
        band = (freqs >= 350.0) & (freqs <= 1150.0)
        f_b = freqs[band]
        e_b = env_mid[band]
        peak_hz = float(f_b[int(np.argmax(e_b))])
        self.assertGreaterEqual(peak_hz, 620.0)
        self.assertLessEqual(peak_hz, 780.0)
        # Ensure single-peakedness (monotonic up before peak, down after peak across coarse grid)
        local_peaks = [j for j in range(1, len(e_b) - 1) if e_b[j] > e_b[j - 1] and e_b[j] > e_b[j + 1] and e_b[j] > float(np.min(e_b)) + 0.35]
        self.assertEqual(len(local_peaks), 1, f"Expected 1 unsplit peak, got {local_peaks}")

    def test_stage14c_ceiling_presets_and_v5_ab(self) -> None:
        from dataclasses import replace as dc_replace

        base = load_base_speaker_profile()
        freqs = np.linspace(0.0, SR * 0.5, N_BINS)
        n_fr = 90
        f0 = np.full(n_fr, base.f0_median_hz, dtype=np.float64)
        voi = np.ones(n_fr, dtype=bool)
        v_env = -4.2 - 0.12 * (freqs / 1000.0) + 1.2 * np.exp(-0.5 * ((freqs - 620.0) / 130.0) ** 2)
        log_env = np.repeat(v_env[None, :], n_fr, axis=0)
        bap = np.full((n_fr, 6), 0.25, dtype=np.float64)
        ctrl = LarynxControl(f0_hz=f0, voiced=voi, log_env=log_env, bap=bap, n_samples=n_fr * HOP)

        # V5/V6 disables Stage 14c's regressive HNR logit push while keeping baseline vs release A/B presets
        tgt_m = dc_replace(base, profile_id="v5_preset_test", hnr_median_db=10.5, f0_median_hz=125.0)
        tgt_clean = dc_replace(base, profile_id="v6_clean_test", hnr_median_db=15.0, f0_median_hz=240.0)
        _, _, d_rel = apply_clone_to_control(ctrl, base, tgt_m, strength=0.9, clone_f0=True, ceiling="release")
        _, _, d_clean = apply_clone_to_control(ctrl, base, tgt_clean, strength=0.9, clone_f0=True, ceiling="release")
        _, _, d_base = apply_clone_to_control(ctrl, base, tgt_m, strength=0.9, clone_f0=True, ceiling="baseline")
        self.assertEqual(d_rel["ceiling"], "release")
        self.assertEqual(d_base["ceiling"], "baseline")
        self.assertEqual(d_rel["hnr_w"], 0.0)
        self.assertEqual(d_base["hnr_w"], 0.0)
        self.assertGreater(d_rel["lsf_xfer"], 0.0)
        self.assertEqual(d_base["lsf_xfer"], 0.0)
        self.assertGreater(d_rel["husky_wt"], 0.2)
        self.assertEqual(d_clean["husky_wt"], 0.0)

        c_self, _, _ = apply_clone_to_control(ctrl, base, base, strength=1.0, clone_f0=True, ceiling="release")
        self.assertLess(float(np.max(np.abs(c_self.log_env - ctrl.log_env))), 0.05)
        self.assertLess(float(np.max(np.abs(c_self.bap - ctrl.bap))), 0.05)

    def test_v7_lsf_gap_sharpening_and_male_f0_rd_guards(self) -> None:
        from dataclasses import replace as dc_replace
        from exp_20_pybot_larynx.clone.lsf_ops import (
            env_to_lpc,
            lpc_to_log_env,
            lpc_to_lsf_fast,
            lsf_to_lpc_batch,
            sharpen_lsf_formant_gaps,
        )

        freqs = np.linspace(0.0, SR * 0.5, N_BINS)
        def _synth_env(bw_scale: float) -> np.ndarray:
            e = -4.2 - 0.12 * (freqs / 1000.0)
            for fc, bw, gain in ((420.0, 70.0, 1.4), (1350.0, 85.0 * bw_scale, 1.5), (2600.0, 110.0 * bw_scale, 1.3), (3500.0, 120.0 * bw_scale, 1.1)):
                e = e + gain * np.exp(-0.5 * ((freqs - fc) / bw) ** 2)
            return np.repeat(e[None, :], 24, axis=0)

        a_sharp, g_s = env_to_lpc(_synth_env(1.0), order=24)
        a_blur, g_b = env_to_lpc(_synth_env(2.1), order=24)
        lsf_sharp = lpc_to_lsf_fast(a_sharp)
        lsf_blur = lpc_to_lsf_fast(a_blur)

        lsf_out = sharpen_lsf_formant_gaps(lsf_blur, lsf_sharp, sr=SR, f_lo=800.0, f_hi=5200.0, strength=1.0, min_sep=0.014)
        self.assertTrue(np.all(np.diff(lsf_out, axis=1) > 0.01))
        # F1 band (<800 Hz -> first 3 dims) must stay untouched
        self.assertTrue(np.allclose(lsf_out[:, :3], lsf_blur[:, :3], atol=0.02))
        # F2-F4 pairs sharpen without moving peaks > 15 Hz
        env_b = lpc_to_log_env(lsf_to_lpc_batch(lsf_blur), g_b)
        env_o = lpc_to_log_env(lsf_to_lpc_batch(lsf_out), g_b)
        m_f2 = (freqs >= 1000.0) & (freqs <= 1750.0)
        f2_b = float(freqs[m_f2][int(np.argmax(env_b[0, m_f2]))])
        f2_o = float(freqs[m_f2][int(np.argmax(env_o[0, m_f2]))])
        self.assertLess(abs(f2_o - f2_b), 25.0)
        self.assertGreater(float(np.max(env_o[0, m_f2]) - np.min(env_o[0, m_f2])), float(np.max(env_b[0, m_f2]) - np.min(env_b[0, m_f2])))
        # Already sharp LSF is a no-op
        self.assertTrue(np.allclose(sharpen_lsf_formant_gaps(lsf_sharp, lsf_sharp), lsf_sharp, atol=1e-9))

        base = load_base_speaker_profile()
        n_fr = 120
        f0 = np.linspace(190.0, 318.0, n_fr, dtype=np.float64)
        voi = np.ones(n_fr, dtype=bool)
        v_env = -4.2 - 0.12 * (freqs / 1000.0) + 1.2 * np.exp(-0.5 * ((freqs - 620.0) / 130.0) ** 2)
        ctrl = LarynxControl(
            f0_hz=f0,
            voiced=voi,
            log_env=np.repeat(v_env[None, :], n_fr, axis=0),
            bap=np.full((n_fr, 6), 0.22, dtype=np.float64),
            rd=np.full(n_fr, 0.85, dtype=np.float64),
            n_samples=n_fr * HOP,
        )
        tgt_baritone = dc_replace(
            base,
            profile_id="v7_baritone_test",
            f0_median_hz=110.0,
            f0_p10_hz=88.0,
            f0_p90_hz=135.0,
            hnr_median_db=7.5,
            bap6_voiced_median=[0.28, 0.85, 0.93, 0.985, 0.985, 0.985],
        )
        c_m, _, _ = apply_clone_to_control(ctrl, base, tgt_baritone, strength=0.92, clone_f0=True, ceiling="release")
        self.assertLessEqual(float(np.percentile(c_m.f0_hz, 90)), 135.0 * 1.05)
        self.assertGreaterEqual(float(np.median(c_m.rd)), 1.0)
        c_self, _, _ = apply_clone_to_control(ctrl, base, base, strength=1.0, clone_f0=True, ceiling="release")
        self.assertLess(float(np.max(np.abs(c_self.log_env - ctrl.log_env))), 0.05)

    @unittest.skipUnless(SSB0073_WAV1.exists(), "SSB0073 sample WAV missing")
    def test_v8_2band_lsf_sharpening_and_cep_contrast(self) -> None:
        from exp_20_pybot_larynx.clone.lsf_ops import (
            _lsf_local_min_stats,
            compute_lsf_formant_gap_med_2band,
            env_to_lpc,
            lpc_to_log_env,
            lpc_to_lsf_fast,
            lsf_to_lpc_batch,
            sharpen_lsf_formant_gaps_2band,
        )

        freqs = np.linspace(0.0, SR * 0.5, N_BINS)
        e = -4.2 - 0.12 * (freqs / 1000.0)
        for fc, bw, gain in (
            (410.0, 62.0, 1.4),
            (1420.0, 72.0, 1.5),
            (2680.0, 78.0, 1.4),
            (3620.0, 88.0, 1.2),
            (4750.0, 95.0, 1.0),
        ):
            e = e + gain * np.exp(-0.5 * ((freqs - fc) / bw) ** 2)
        a_sharp, g_s = env_to_lpc(np.repeat(e[None, :], 24, axis=0), order=24)
        lsf_sharp = lpc_to_lsf_fast(a_sharp)

        # Spread only F2-F4 prominent LSF pairs (720-5200 Hz) to simulate K-frame bandwidth blur
        _, is_m, _ = _lsf_local_min_stats(lsf_sharp, sr=SR, f_lo=720.0, f_hi=5200.0)
        lsf_blur = lsf_sharp.copy()
        spread = 0.25 * np.diff(lsf_sharp, axis=1) * is_m
        lsf_blur[:, :-1] -= spread
        lsf_blur[:, 1:] += spread

        g2_s, g34_s = compute_lsf_formant_gap_med_2band(lsf_sharp, sr=SR)
        self.assertGreater(g2_s, 0.0)
        self.assertGreater(g34_s, 0.0)

        lsf_out = sharpen_lsf_formant_gaps_2band(
            lsf_blur, lsf_sharp, sr=SR, strength=1.05, min_sep=0.013, ref_gap_meds=(g2_s, g34_s)
        )
        self.assertTrue(np.all(np.diff(lsf_out, axis=1) >= 0.012))
        self.assertTrue(np.allclose(lsf_out[:, :2], lsf_blur[:, :2], atol=1e-6))
        env_b = lpc_to_log_env(lsf_to_lpc_batch(lsf_blur), g_s)
        env_o = lpc_to_log_env(lsf_to_lpc_batch(lsf_out), g_s)
        for lo, hi in ((1050.0, 1800.0), (2350.0, 3100.0)):
            mb = (freqs >= lo) & (freqs <= hi)
            pk_b = float(freqs[mb][int(np.argmax(env_b[0, mb]))])
            pk_o = float(freqs[mb][int(np.argmax(env_o[0, mb]))])
            self.assertLess(abs(pk_o - pk_b), 25.0)
            self.assertGreater(
                float(np.max(env_o[0, mb]) - np.min(env_o[0, mb])),
                float(np.max(env_b[0, mb]) - np.min(env_b[0, mb])),
            )

        base = load_base_speaker_profile()
        male_prof = extract_clone_profile_from_wavs([SSB0073_WAV1], name="SSB0073_V8", profile_id="ssb73_v8")
        self.assertEqual(len(male_prof.chest_band_rel_np_8), 8)
        self.assertLess(male_prof.serialized_size_bytes(), 8192)

        n_fr = 80
        f0 = np.full(n_fr, base.f0_median_hz, dtype=np.float64)
        voi = np.ones(n_fr, dtype=bool)
        v_env = -4.2 - 0.12 * (freqs / 1000.0) + 1.2 * np.exp(-0.5 * ((freqs - 520.0) / 110.0) ** 2)
        ctrl = LarynxControl(f0_hz=f0, voiced=voi, log_env=np.repeat(v_env[None, :], n_fr, axis=0), bap=np.full((n_fr, 6), 0.25, dtype=np.float64), n_samples=n_fr * HOP)

        c_self, _, _ = apply_clone_to_control(ctrl, base, base, strength=1.0, clone_f0=True, ceiling="release")
        self.assertLess(float(np.max(np.abs(c_self.log_env - ctrl.log_env))), 0.05)
        _, _, diag_legacy = apply_clone_to_control(ctrl, base, male_prof, strength=0.90, clone_f0=False, ceiling="release")
        self.assertEqual(diag_legacy["manifold_mode"], "legacy_3manner")

    @unittest.skipUnless(SSB0073_WAV1.exists(), "SSB0073 sample WAV missing")
    def test_v9_mel600_codebook_vtln_and_source_profiles(self) -> None:
        from dataclasses import replace as dc_replace
        from exp_20_pybot_larynx.clone import (
            decode_manifold_codebook_with_format_b64,
            encode_manifold_codebook_b64,
            load_en_source_profile,
            log_env_to_mel_dct,
            mel_dct_to_log_env,
        )
        from exp_20_pybot_larynx.clone.adapter import _build_3formant_knots, _build_4formant_knots
        from exp_20_pybot_larynx.clone.audio_io import load_wav_file_to_24k_mono
        from exp_20_pybot_larynx.clone.profile import _compute_true_harmonic_voiced_env, analyze_v9
        from exp_v9_timbre_v3.eq_decoupler import DB_PER_NP, normalize_env_shared_band

        base = load_base_speaker_profile()
        en_src = load_en_source_profile()
        self.assertIsNotNone(en_src)
        assert en_src is not None
        for prof in (base, en_src):
            self.assertLess(prof.serialized_size_bytes(), 8192)
            self.assertEqual(len(prof.true_f14_hz), 4)
            self.assertEqual(len(prof.true_env_mel_q32), 32)
            self.assertTrue(bool(prof.source_codebook_b64))
            self.assertEqual(prof.manifold_codebook_b64, "")

        # PBM5 Mel-600 vs PBM4 legacy format roundtrip + low-band precision
        male_prof = extract_clone_profile_from_wavs([SSB0073_WAV1], name="SSB0073_V9", profile_id="ssb73_v9")
        self.assertLess(male_prof.serialized_size_bytes(), 8192)
        self.assertEqual(len(male_prof.true_f14_hz), 4)
        self.assertEqual(len(male_prof.true_env_mel_q32), 32)
        cb_v, cb_b, cb_u, tv_sd, is_mel = decode_manifold_codebook_with_format_b64(male_prof.manifold_codebook_b64)
        self.assertTrue(is_mel)
        legacy_b64 = encode_manifold_codebook_b64(cb_v, cb_b, cb_u, tv_sd, magic=b"PBM4")
        _, _, _, _, is_mel_leg = decode_manifold_codebook_with_format_b64(legacy_b64)
        self.assertFalse(is_mel_leg)

        wav24, _ = load_wav_file_to_24k_mono(SSB0073_WAV1)
        feats, _ = analyze_v9(wav24, sr=SR, hop_ms=5.0, n_fft=N_FFT)
        vm = feats.voiced & (feats.f0_hz > 40.0)
        freqs = np.linspace(0.0, SR * 0.5, N_BINS)
        vte = normalize_env_shared_band(_compute_true_harmonic_voiced_env(wav24, feats.f0_hz, vm, sr=SR, hop=HOP, n_fft=N_FFT)[vm], freqs)
        rec_mel = mel_dct_to_log_env(log_env_to_mel_dct(vte, n_dim=48, sr=SR), n_bins=N_BINS, sr=SR)
        lo_m = (freqs >= 80.0) & (freqs <= 350.0)
        lo_rms_db = float(np.sqrt(np.mean(((vte - rec_mel)[:, lo_m]) ** 2)) * DB_PER_NP)
        self.assertLess(lo_rms_db, 0.60)

        # Upper-tube VTLN knot must compress (out_k[-2] < src_k[-2]) for male targets
        knots4 = _build_4formant_knots(base, male_prof, 0.90, sr=SR)
        self.assertIsNotNone(knots4)
        assert knots4 is not None
        self.assertLess(knots4[0][-2], knots4[1][-2])
        same_gender_f0 = dc_replace(
            base,
            f0_median_hz=base.f0_median_hz * 0.96,
            true_f14_hz=[355.0, 1690.0, 2970.0, 4340.0],
        )
        knots4_same = _build_4formant_knots(base, same_gender_f0, 0.90, sr=SR)
        self.assertIsNotNone(knots4_same)
        assert knots4_same is not None
        self.assertTrue(np.allclose(knots4_same[0], knots4_same[1]))
        tgt_3f = dc_replace(base, f1_median_hz=350.0, f2_median_hz=1350.0, f3_median_hz=2500.0, n_formant_frames=400)
        knots3 = _build_3formant_knots(base, tgt_3f, 0.90, 0.90, sr=SR)
        self.assertIsNotNone(knots3)
        assert knots3 is not None
        self.assertLess(knots3[0][-2], knots3[1][-2])

        # Preset gating: release activates V9, v8 disables V9, baseline uses v4_medoid_codebook
        n_fr = 80
        f0 = np.full(n_fr, base.f0_median_hz, dtype=np.float64)
        voi = np.ones(n_fr, dtype=bool)
        v_env = -4.2 - 0.12 * (freqs / 1000.0) + 1.2 * np.exp(-0.5 * ((freqs - 520.0) / 110.0) ** 2)
        ctrl = LarynxControl(f0_hz=f0, voiced=voi, log_env=np.repeat(v_env[None, :], n_fr, axis=0), bap=np.full((n_fr, 6), 0.25, dtype=np.float64), n_samples=n_fr * HOP)

        _, _, d_v9 = apply_clone_to_control(ctrl, base, male_prof, strength=0.90, clone_f0=True, ceiling="release")
        _, _, d_v8 = apply_clone_to_control(ctrl, base, male_prof, strength=0.90, clone_f0=True, ceiling="v8")
        _, _, d_base = apply_clone_to_control(ctrl, base, male_prof, strength=0.90, clone_f0=True, ceiling="baseline")
        self.assertTrue(d_v9.get("trueharm_v9", False))
        self.assertEqual(d_v9["manifold_mode"], "v5_lsf_medoid")
        self.assertFalse(d_v8.get("trueharm_v9", False))
        self.assertEqual(d_v8["manifold_mode"], "v5_lsf_medoid")
        self.assertEqual(d_base["manifold_mode"], "v4_medoid_codebook")

        c_self, _, _ = apply_clone_to_control(ctrl, base, base, strength=1.0, clone_f0=True, ceiling="release")
        self.assertLess(float(np.max(np.abs(c_self.log_env - ctrl.log_env))), 0.05)

    def test_v10_en_donor_eigenvoice_basis_and_routing(self) -> None:
        from dataclasses import replace as dc_replace
        from exp_20_pybot_larynx.crossling.en_donor_eigenvoice import (
            EN_DONOR_BASIS_PATH,
            FORBIDDEN_DONOR_SPEAKERS,
            get_en_donor_basis,
            select_donor_weights,
        )
        from pybot_webui.crossling import build_utterance_control
        from pybot_webui.engine import LarynxStudioEngine

        self.assertTrue(EN_DONOR_BASIS_PATH.is_file(), f"Missing {EN_DONOR_BASIS_PATH}")
        size_mb = EN_DONOR_BASIS_PATH.stat().st_size / (1024.0 * 1024.0)
        self.assertLess(size_mb, 3.0)

        basis = get_en_donor_basis()
        self.assertIsNotNone(basis)
        assert basis is not None
        self.assertFalse(set(basis.donor_names) & FORBIDDEN_DONOR_SPEAKERS)
        self.assertGreaterEqual(len(basis.donor_names), 6)

        eng = LarynxStudioEngine()
        eng.ensure_ready()
        assert eng._kb is not None and eng._arbiter is not None

        base = load_base_speaker_profile()
        if SSB0073_WAV1.is_file():
            male_prof = extract_clone_profile_from_wavs([SSB0073_WAV1], name="M115", profile_id="v10_m115")
        else:
            ref_rec = eng.synthesize_segment(
                "今天天气真不错，我们去公园散步吧，测试男声参考样本。",
                {"preset_id": "male_mature", "seed": 42},
            )
            male_prof = eng.extract_and_save_clone_profile(
                "M115", [ref_rec.wav_bytes], save_to_disk=False, profile_id="v10_m115"
            )
        male_low = dc_replace(male_prof, f0_median_hz=115.0, true_f14_hz=[390.0, 1400.0, 2550.0, 3500.0])
        fem_hi = dc_replace(base, f0_median_hz=210.0, true_f14_hz=[400.0, 1750.0, 2900.0, 4050.0])

        w_m = select_donor_weights(male_low, basis)
        w_f = select_donor_weights(fem_hi, basis)
        is_male_don = basis.donor_f0_hz < 155.0
        self.assertAlmostEqual(float(np.sum(w_m)), 1.0, places=4)
        self.assertAlmostEqual(float(np.sum(w_f)), 1.0, places=4)
        self.assertGreater(float(np.sum(w_m[is_male_don])), 0.85)
        self.assertGreater(float(np.sum(w_f[~is_male_don])), 0.85)
        if "rxr" in basis.donor_names:
            rxr_idx = basis.donor_names.index("rxr")
            self.assertEqual(float(w_m[rxr_idx]), 0.0)
            self.assertEqual(float(w_f[rxr_idx]), 0.0)
        exp_delta_shape = (len(basis.donor_names), len(basis.phone_keys), 5, 48)
        self.assertEqual(basis.phone_vtln_env_delta_mel48.shape, exp_delta_shape)
        self.assertEqual(basis.phone_wb_res_delta_mel48.shape, exp_delta_shape)
        self.assertTrue(np.all(np.isfinite(basis.phone_vtln_env_delta_mel48)))
        self.assertTrue(np.all(np.isfinite(basis.phone_wb_res_delta_mel48)))

        with eng._clone_lock:
            eng._clone_profiles[male_prof.profile_id] = male_prof

        txt = "One by one the boys were captured."
        from pybot_webui.presets import VoiceParams

        vp = VoiceParams.from_dict({"clone_profile_id": male_prof.profile_id, "seed": 42, "imitation_strength": 0.90})
        _, meta_v10 = build_utterance_control(
            txt, "t_v10", eng._kb, eng._arbiter, [], vp, project_pure_en_to_zh=False, clone_target_profile=male_prof
        )
        self.assertTrue(meta_v10["en_native_source"])
        self.assertIsNotNone(meta_v10["en_donor_source_profile"])
        self.assertTrue(meta_v10["en_donor_diag"]["donor_active"])

        _, meta_v8 = build_utterance_control(
            txt, "t_v8", eng._kb, eng._arbiter, [], vp, project_pure_en_to_zh=True, clone_target_profile=None
        )
        self.assertFalse(meta_v8["en_native_source"])
        self.assertIsNone(meta_v8["en_donor_source_profile"])

        for ceil in ("release", "v8", "baseline"):
            clip = eng.synthesize_segment(txt, vp, clip_id=f"c_{ceil}", clone_ceiling=ceil)
            san = check_wav_sanity(clip.samples, SR, expected_sr=SR)
            self.assertTrue(san["ok"], f"{ceil}: {san}")

    def test_phase1_unit_selection_en_zh_roundtrip_and_viterbi(self) -> None:
        import tempfile
        from exp_20_pybot_larynx.acoustics.knowledge_stage7 import DEFAULT_UV_LEVEL_BOOST_DB_S7
        from exp_20_pybot_larynx.clone.unit_selection import (
            UnitSelectionVoiceBank,
            apply_unit_selection_to_control,
            build_en_unit_bank,
            build_zh_unit_bank,
            en_plans_to_query_spans,
            plan_en_spans_and_control,
            plan_zh_spans_and_control,
            zh_spans_to_query_spans,
        )
        from exp_20_pybot_larynx.clone.profile import extract_clone_profile
        from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _read_wav, _rms_norm
        from exp_20_pybot_larynx.clone.verify_studio_pairs import evaluation_sets
        from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
        from exp_v9_eval.v9_metrics import compute_v9_extended_metrics

        sets = {(lang, spk): (pr, tg) for lang, spk, pr, tg in evaluation_sets(False)}
        self.assertIn(("en", "bdl"), sets)
        self.assertIn(("zh", "SSB0502"), sets)

        en_pr, en_tg = sets[("en", "bdl")]
        en_items = [(r.uid, _active_slice(_read_wav(r.path), r.start, r.stop), r.text) for r in en_pr[:3]]
        en_prof = extract_clone_profile([_rms_norm(w, -20.0) for _, w, _ in en_items], name="bdl", profile_id="t_bdl", orig_sr_hint=16000)
        en_bank = build_en_unit_bank("bdl", en_items, clone_profile=en_prof)
        self.assertGreater(len(en_bank.records), 20)
        self.assertEqual(en_bank.summary()["ml_weights_mb"], 0.0)

        zh_pr, zh_tg = sets[("zh", "SSB0502")]
        zh_items = [(r.uid, _active_slice(_read_wav(r.path), r.start, r.stop), r.text) for r in zh_pr[:3]]
        zh_prof = extract_clone_profile([_rms_norm(w, -20.0) for _, w, _ in zh_items], name="SSB0502", profile_id="t_ssb", orig_sr_hint=SR)
        zh_bank = build_zh_unit_bank("SSB0502", zh_items, clone_profile=zh_prof)
        self.assertGreater(len(zh_bank.records), 20)

        with tempfile.TemporaryDirectory() as td:
            en_path = Path(td) / "bdl_en_bank.npz"
            zh_path = Path(td) / "ssb0502_zh_bank.npz"
            en_bank.save_npz(en_path)
            zh_bank.save_npz(zh_path)
            with np.load(en_path, allow_pickle=False) as z:
                self.assertIn("env_pool", z)
            en_loaded = UnitSelectionVoiceBank.load_npz(en_path)
            zh_loaded = UnitSelectionVoiceBank.load_npz(zh_path)

        self.assertEqual(len(en_loaded.records), len(en_bank.records))
        self.assertEqual(len(zh_loaded.records), len(zh_bank.records))
        self.assertTrue(np.allclose(en_loaded.env_pool, en_bank.env_pool))

        en_cd: dict[str, object] = {}
        en_ctrl, en_ph, en_plans = plan_en_spans_and_control(en_tg[0].text, clone_profile=en_prof, clone_diag_out=en_cd)
        en_subh = float(np.clip(float(en_cd.get("recommended_subharm_strength", 0.0) or 0.0), 0.0, 0.30))
        en_q = en_plans_to_query_spans(en_plans, en_ctrl.f0_hz)
        for k_soft in (1, 3):
            out_ctrl, diag = apply_unit_selection_to_control(en_ctrl, en_q, en_loaded, k_soft=k_soft)
            self.assertGreater(diag["coverage_ratio"], 0.5)
            wav = synthesize_larynx_v2(
                out_ctrl, glottal_mode="dynamic_coherent", coherent_phasor=en_ph,
                subharm_strength=en_subh, uv_level_boost_db=DEFAULT_UV_LEVEL_BOOST_DB_S7, seed=17 + k_soft,
            )
            san = check_wav_sanity(wav, SR, expected_sr=SR)
            self.assertTrue(san["ok"], f"en k={k_soft}: {san}")
            if k_soft == 3:
                ck8 = compute_v9_extended_metrics(wav, sr=SR, fmin=75.0, fmax=450.0)["click_outlier_rate_gt8"]
                self.assertLessEqual(ck8, 0.00005, f"en k=3 ck8={ck8}")

        zh_cd: dict[str, object] = {}
        zh_ctrl, zh_ph, zh_spans = plan_zh_spans_and_control(zh_tg[0].text, utt_id="test_zh", clone_profile=zh_prof, clone_diag_out=zh_cd)
        zh_subh = float(np.clip(float(zh_cd.get("recommended_subharm_strength", 0.0) or 0.0), 0.0, 0.30))
        zh_q = zh_spans_to_query_spans(zh_spans, zh_ctrl.f0_hz)
        for k_soft in (1, 3):
            out_ctrl, diag = apply_unit_selection_to_control(zh_ctrl, zh_q, zh_loaded, k_soft=k_soft)
            self.assertGreater(diag["coverage_ratio"], 0.5)
            wav = synthesize_larynx_v2(
                out_ctrl,
                glottal_mode="dynamic_coherent",
                coherent_phasor=zh_ph,
                subharm_strength=zh_subh,
                uv_level_boost_db=DEFAULT_UV_LEVEL_BOOST_DB_S7,
                seed=29 + k_soft,
            )
            san = check_wav_sanity(wav, SR, expected_sr=SR)
            self.assertTrue(san["ok"], f"zh k={k_soft}: {san}")
            if k_soft == 3:
                ck8 = compute_v9_extended_metrics(wav, sr=SR, fmin=75.0, fmax=450.0)["click_outlier_rate_gt8"]
                self.assertLessEqual(ck8, 0.00005, f"zh k=3 ck8={ck8}")

    def test_zh_unit_lookup_purity_filter_and_sparkle_bank(self) -> None:
        import zlib
        from exp_20_pybot_larynx.acoustics.knowledge_stage7 import DEFAULT_UV_LEVEL_BOOST_DB_S7
        from exp_20_pybot_larynx.clone.unit_selection import (
            _extract_aligned_records,
            _target_costs_for_pool,
            apply_unit_selection_to_control,
            build_bank_from_manifest,
            plan_zh_spans_and_control,
            zh_spans_to_query_spans,
            QuerySpan,
            UnitRecord,
        )
        from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _read_wav
        from exp_20_pybot_larynx.clone.verify_studio_pairs import evaluation_sets
        from exp_20_pybot_larynx.larynx.synth import log_env_to_cep
        from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
        from exp_v9_clarity_pro.hnm_v9 import analyze_v9
        from pybot_webui.presets import VoiceParams

        # 1. Verify zh_spans_to_query_spans uses zh:fi:{final} primary bucket and ~0.20 tone preference
        ctrl, _, spans = plan_zh_spans_and_control("我把灯打开。", utt_id="t_zh_keys")
        qspans = zh_spans_to_query_spans(spans, ctrl.f0_hz)
        fi_qs = [q for q in qspans if q.unit_key.startswith("zh:fi:")]
        self.assertGreater(len(fi_qs), 0)
        for q in fi_qs:
            self.assertNotIn("|t", q.unit_key)
            self.assertEqual(q.resolved_keys(), (q.unit_key,))

        z16 = np.zeros(16, dtype=np.float32)
        z24 = np.zeros(24, dtype=np.float32)
        rec_same = UnitRecord("zh:fi:a", 0, 0, 3, 1, 5, False, 0, 20, 100.0, 250.0, 1.0, 0.0, z16, z24, z24, ("zh:fi:a",))
        rec_diff = UnitRecord("zh:fi:a", 0, 1, 4, 1, 5, False, 20, 20, 100.0, 250.0, 1.0, 0.0, z16, z24, z24, ("zh:fi:a",))
        q_a3 = QuerySpan("zh:fi:a", 0, 20, False, 3, 1, 5, lookup_keys=("zh:fi:a",))
        costs = _target_costs_for_pool(q_a3, 20, np.zeros(16, dtype=np.float64), [0, 1], [rec_same, rec_diff])
        self.assertAlmostEqual(float(costs[1] - costs[0]), 0.20, places=5)

        # 2. Verify [0.65, 1.65] enrollment duration ratio gate rejects extreme-speed clips
        sets = {(lang, spk): (pr, tg) for lang, spk, pr, tg in evaluation_sets(False)}
        zh_pr, _ = sets[("zh", "SSB0502")]
        r0 = zh_pr[0]
        w_ok = _active_slice(_read_wav(r0.path), r0.start, r0.stop)
        w_short = w_ok[: max(int(0.20 * SR), len(w_ok) // 6)]
        def _plan_simple(uid: str, txt: str):
            c, _, s = plan_zh_spans_and_control(txt, utt_id=uid)
            return c, zh_spans_to_query_spans(s, c.f0_hz)
        recs_bad, _, _, _, _ = _extract_aligned_records([(r0.uid, w_short, r0.text)], plan_fn=_plan_simple)
        self.assertEqual(len(recs_bad), 0)

        # 3. Verify Sparkle manifest + bank purity (no s6_d '哪->nei' in zh:fi:a under either profile, clean crisp synthesis)
        sparkle_dir = REPO_ROOT / "exp_20_pybot_larynx" / "samples_stage13_multilingual" / "sparkle_demo"
        manifest_path = sparkle_dir / "sparkle_manifest.json"
        profile_path = sparkle_dir / "sparkle_profile.json"
        webui_profile_path = REPO_ROOT / "pybot_webui" / "clone_profiles" / "hsr_sparkle_zh.json"
        if manifest_path.exists() and profile_path.exists():
            prof_paths = [profile_path]
            if webui_profile_path.exists():
                prof_paths.append(webui_profile_path)
            bank = None
            prof = None
            for pp in prof_paths:
                prof = VoiceCloneProfile.from_json(pp.read_text(encoding="utf-8"))
                bank = build_bank_from_manifest(manifest_path, clone_profile=prof)
                self.assertEqual(bank.summary()["ml_weights_mb"], 0.0)
                self.assertFalse(any("|t" in k for k in bank._by_key))
                fi_a_utts = {bank.utt_ids[bank.records[i].utt_idx] for i in bank._by_key.get("zh:fi:a", [])}
                self.assertGreaterEqual(len(fi_a_utts), 2)
                self.assertNotIn("s6_d", fi_a_utts)
                self.assertNotIn("s10_d", bank.utt_ids)
                self.assertNotIn("s10_f", bank.utt_ids)
                self.assertNotIn("s3_c", bank.utt_ids)
            assert bank is not None and prof is not None

            txt = "我把浴室的灯打开，把热水打开。"
            cd: dict[str, object] = {}
            vp = VoiceParams(seed=zlib.crc32(txt.encode("utf-8")) % 1000000, imitation_strength=0.90)
            c_base, ph, sp_s = plan_zh_spans_and_control(txt, utt_id="sp_t", params=vp, clone_profile=prof, ceiling="release", clone_diag_out=cd)
            subh = float(np.clip(float(cd.get("recommended_subharm_strength", 0.0) or 0.0), 0.0, 0.30))
            q_s = zh_spans_to_query_spans(sp_s, c_base.f0_hz)
            c_us, dg = apply_unit_selection_to_control(c_base, q_s, bank, k_soft=3)
            c_no_uv, _ = apply_unit_selection_to_control(c_base, q_s, bank, k_soft=3, uv_transfer_blend=0.0)
            # ZH unvoiced 8-order cepstral brightness transfer modifies unvoiced spans cleanly
            uv_mask = ~c_base.voiced
            if np.any(uv_mask):
                self.assertGreater(float(np.max(np.abs(c_us.log_env[uv_mask] - c_no_uv.log_env[uv_mask]))), 0.01)
            self.assertGreaterEqual(dg["coverage_ratio"], 0.90)
            wav = synthesize_larynx_v2(
                c_us, glottal_mode="dynamic_coherent", coherent_phasor=ph,
                subharm_strength=subh, uv_level_boost_db=DEFAULT_UV_LEVEL_BOOST_DB_S7, seed=vp.seed,
            )
            san = check_wav_sanity(wav, SR, expected_sr=SR)
            self.assertTrue(san["ok"], san)
            fv9, _ = analyze_v9(wav, sr=SR, hop_ms=5.0, n_fft=N_FFT)
            vm = fv9.voiced & (fv9.f0_hz > 40.0)
            q8_med = float(np.median(np.linalg.norm(log_env_to_cep(fv9.log_env[vm], n_cep=28)[:, 8:24], axis=1)))
            self.assertGreater(q8_med, 7.8)


if __name__ == "__main__":
    unittest.main()
