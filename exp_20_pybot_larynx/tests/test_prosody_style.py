"""Unit & Sparkle LOO tests for zero-ML speaker prosody style (`exp_20_pybot_larynx.clone.prosody_style`)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.acoustics.knowledge_stage7 import (
    DEFAULT_UV_LEVEL_BOOST_DB_S7,
    STAGE7_KNOWLEDGE_PATH,
    AcousticKnowledgeStage7,
)
from exp_20_pybot_larynx.arbiter import Arbiter, SyllableSpan
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile
from exp_20_pybot_larynx.clone.prosody_style import (
    SpeakerProsodyStyle,
    apply_prosody_style_to_control,
    extract_prosody_style,
    extract_prosody_style_from_manifest,
)
from exp_20_pybot_larynx.clone.unit_selection import (
    dtw_align_real_to_tts,
    plan_zh_spans_and_control,
)
from exp_20_pybot_larynx.clone.verify_clone_melcd import _read_wav, _rms_norm
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import (
    analyze_true_harmonic_env,
    synthesize_larynx_v2,
)
from exp_20_pybot_larynx.rules import default_stage5_rules
from exp_v5_eval.metrics import check_wav_sanity
from exp_v9_eval.v9_metrics import compute_v9_extended_metrics

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SPARKLE_MANIFEST = (
    REPO_ROOT
    / "exp_20_pybot_larynx"
    / "samples_stage13_multilingual"
    / "sparkle_demo"
    / "sparkle_manifest.json"
)
SPARKLE_PROFILE = REPO_ROOT / "pybot_webui" / "clone_profiles" / "hsr_sparkle_zh.json"


def _synthetic_control_and_spans() -> tuple[LarynxControl, list[SyllableSpan]]:
    n_fr = 90
    f0 = np.linspace(230.0, 290.0, n_fr, dtype=np.float64)
    voi = np.ones(n_fr, dtype=bool)
    voi[:6] = False
    f0[:6] = 0.0
    voi[40:45] = False
    f0[40:45] = 0.0

    bins = np.linspace(0.0, 1.0, N_BINS)
    base_env = -4.2 - 1.8 * bins
    log_env = np.repeat(base_env[None, :], n_fr, axis=0)
    log_env[:30] += 0.35
    log_env[30:60] -= 0.25
    log_env[60:] += 0.10
    bap = np.full((n_fr, N_BAP), 0.18, dtype=np.float64)
    ctrl = LarynxControl(f0_hz=f0, voiced=voi, log_env=log_env, bap=bap, n_samples=n_fr * HOP)
    spans = [
        SyllableSpan(0, "你", "n", "i", 3, 0, 6, 30, 0.0, 1),
        SyllableSpan(1, "好", "h", "ao", 3, 30, 45, 60, 0.0, 3),
        SyllableSpan(2, "吗", "m", "a", 5, 60, 66, 90, 0.0, 4),
    ]
    return ctrl, spans


class TestProsodyStyle(unittest.TestCase):
    def test_zero_ml_serialization_json_and_npz_roundtrip(self) -> None:
        style = SpeakerProsodyStyle(
            speaker_id="synth_spk",
            lang="zh",
            n_utterances=12,
            n_syllables=84,
            f0_median_hz=276.5,
            f0_p05_hz=201.7,
            f0_p10_hz=213.5,
            f0_p25_hz=233.2,
            f0_p75_hz=340.9,
            f0_p90_hz=380.1,
            f0_p95_hz=395.7,
            f0_iqr_st=6.58,
            base_f0_iqr_st=5.02,
            f0_iqr_ratio=1.31,
            tone_f0_5pt_st={
                1: [1.3, 0.6, 0.9, 1.2, 0.6],
                2: [-0.7, -0.9, -0.7, -0.1, -0.1],
                3: [-0.2, -0.7, -1.1, -1.5, -1.9],
                4: [0.9, 0.8, 0.6, 0.5, 0.0],
                5: [0.2, 0.0, 0.7, 0.1, 0.0],
            },
            tone_counts={1: 18, 2: 22, 3: 15, 4: 21, 5: 8},
            tone_f0_iqr_ratio={1: 1.50, 2: 0.57, 3: 0.50, 4: 0.59, 5: 0.72},
            initial_lift_st=0.11,
            base_initial_lift_st=2.06,
            declination_st_per_s=-0.37,
            base_declination_st_per_s=-2.31,
            final_excursion_st={".": -1.01, "?": -0.93, "!": 1.42, ",": -2.79},
            base_final_excursion_st={".": -2.80, "?": -3.26, "!": -1.66, ",": -3.56},
            syl_energy_std_db=3.35,
            base_syl_energy_std_db=2.86,
            syl_energy_range_db=8.18,
            base_syl_energy_range_db=7.06,
            stressed_unstressed_contrast_db=0.31,
            base_stressed_unstressed_contrast_db=0.06,
            dur_ratio_median=0.89,
            dur_ratio_by_tone={1: 0.94, 2: 0.90, 3: 0.88, 4: 0.83, 5: 0.83},
            dur_ratio_final_stretch=1.08,
        )
        self.assertEqual(style.ml_weights_mb, 0.0)
        self.assertEqual(style.summary()["ml_weights_mb"], 0.0)

        with tempfile.TemporaryDirectory() as td:
            j_path = Path(td) / "style.json"
            n_path = Path(td) / "style.npz"
            style.save_json(j_path)
            style.save_npz(n_path)

            loaded_j = SpeakerProsodyStyle.load_json(j_path)
            with np.load(n_path, allow_pickle=False) as z:
                self.assertIn("tone_f0_5pt_st", z)
                self.assertIn("f0_quantiles_hz", z)
                self.assertEqual(z["tone_f0_5pt_st"].shape, (5, 5))
            loaded_n = SpeakerProsodyStyle.load_npz(n_path)

        for restored in (loaded_j, loaded_n):
            self.assertEqual(restored.speaker_id, "synth_spk")
            self.assertEqual(restored.n_utterances, 12)
            self.assertEqual(restored.tone_counts[4], 21)
            self.assertAlmostEqual(restored.f0_p95_hz, 395.7, places=2)
            self.assertAlmostEqual(restored.final_excursion_st["!"], 1.42, places=3)
            self.assertAlmostEqual(restored.syl_energy_std_db, 3.35, places=3)
            self.assertEqual(restored.ml_weights_mb, 0.0)

    def test_strength_zero_identity_bounds_smoothness_and_energy_expansion(self) -> None:
        ctrl, spans = _synthetic_control_and_spans()
        style = SpeakerProsodyStyle(
            speaker_id="bounded_spk",
            f0_median_hz=260.0,
            f0_p05_hz=210.0,
            f0_p95_hz=320.0,
            tone_counts={t: 20 for t in range(1, 6)},
            tone_f0_5pt_st={
                1: [1.0, 1.0, 1.0, 1.0, 1.0],
                2: [-0.8, -1.0, -0.7, -0.1, 0.4],
                3: [-0.2, -0.8, -1.2, -1.6, -1.8],
                4: [1.1, 0.9, 0.6, 0.3, -0.1],
                5: [0.2, 0.1, 0.4, 0.1, 0.0],
            },
            tone_f0_iqr_ratio={1: 1.1, 2: 0.6, 3: 0.55, 4: 0.65, 5: 0.75},
            syl_energy_std_db=3.6,
            base_syl_energy_std_db=2.4,
            stressed_unstressed_contrast_db=0.6,
            base_stressed_unstressed_contrast_db=0.1,
        )

        # strength=0.0 must be an exact identity copy
        c0, d0 = apply_prosody_style_to_control(ctrl, spans, style, strength=0.0)
        np.testing.assert_array_equal(c0.f0_hz, ctrl.f0_hz)
        np.testing.assert_array_equal(c0.log_env, ctrl.log_env)
        np.testing.assert_array_equal(c0.voiced, ctrl.voiced)
        self.assertEqual(d0["syllables_styled"], 0)

        # Active styling: stays strictly within [f0_p05, f0_p95], smooth, energy expanded
        c1, d1 = apply_prosody_style_to_control(ctrl, spans, style, strength=0.80)
        vm = c1.voiced & (c1.f0_hz > 40.0)
        np.testing.assert_array_equal(c1.voiced, ctrl.voiced)
        self.assertGreaterEqual(float(np.min(c1.f0_hz[vm])), 210.0 - 1e-6)
        self.assertLessEqual(float(np.max(c1.f0_hz[vm])), 320.0 + 1e-6)
        self.assertGreater(d1["energy_scale"], 1.15)
        self.assertLessEqual(float(np.max(c1.log_env)), 4.5 + 1e-6)

        # Custom f0_bounds_hz respected strictly
        c2, _ = apply_prosody_style_to_control(ctrl, spans, style, strength=0.80, f0_bounds_hz=(225.0, 275.0))
        self.assertGreaterEqual(float(np.min(c2.f0_hz[vm])), 225.0 - 1e-6)
        self.assertLessEqual(float(np.max(c2.f0_hz[vm])), 275.0 + 1e-6)

        # Frame-to-frame F0 continuity inside contiguous voiced segments
        dv = np.diff(np.pad(vm.astype(np.int8), (1, 1)))
        for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
            if e_i - s_i >= 3:
                step_st = np.abs(12.0 * np.log2(c1.f0_hz[s_i + 1 : e_i] / c1.f0_hz[s_i : e_i - 1]))
                self.assertLess(float(np.max(step_st)), 2.0)

        # Synthesizes cleanly without clipping or clicks
        wav = synthesize_larynx_v2(c1, glottal_mode="parametric_lf", seed=7)
        san = check_wav_sanity(wav, SR, expected_sr=SR)
        self.assertTrue(san["ok"], san)
        self.assertLess(float(np.max(np.abs(wav))), 0.98)

    @unittest.skipUnless(SPARKLE_MANIFEST.exists() and SPARKLE_PROFILE.exists(), "Sparkle demo assets missing")
    def test_sparkle_leave_one_out_f0_and_dynamics_improvement(self) -> None:
        kb7 = AcousticKnowledgeStage7.load(STAGE7_KNOWLEDGE_PATH)
        arbiter = Arbiter()
        rules5 = default_stage5_rules()
        prof = VoiceCloneProfile.from_json(SPARKLE_PROFILE.read_text(encoding="utf-8"))
        manifest = json.loads(SPARKLE_MANIFEST.read_text(encoding="utf-8"))
        rows_by_id = {str(r["id"]): r for r in manifest["utterances"]}

        # Strict leave-one-out: hold out both s1_a and s4_f from style extraction
        heldout_ids = ("s1_a", "s4_f")
        loo_style = extract_prosody_style_from_manifest(
            SPARKLE_MANIFEST,
            exclude_ids=heldout_ids,
            kb7=kb7,
            arbiter=arbiter,
            rules5=rules5,
        )
        self.assertGreaterEqual(loo_style.n_utterances, 25)
        self.assertGreaterEqual(loo_style.n_syllables, 180)
        self.assertEqual(loo_style.ml_weights_mb, 0.0)
        for t in range(1, 6):
            self.assertGreater(loo_style.tone_counts[t], 0)
            self.assertEqual(len(loo_style.tone_f0_5pt_st[t]), 5)

        # Verify Sparkle's characteristic flatter declination and richer syllable energy contrast
        self.assertGreater(loo_style.declination_st_per_s, loo_style.base_declination_st_per_s)
        self.assertGreater(loo_style.syl_energy_std_db, loo_style.base_syl_energy_std_db)

        for uid in heldout_ids:
            row = rows_by_id[uid]
            wp = SPARKLE_MANIFEST.parent / str(row["wav_path"])
            wav_full = _read_wav(wp)
            s0 = int(round(float(row["start_s"]) * SR))
            s1 = int(round(float(row["end_s"]) * SR))
            ref_wav = _rms_norm(wav_full[s0:s1], target_dbfs=-20.0)
            ref_env, ref_f0, ref_voi, _ = analyze_true_harmonic_env(ref_wav, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=0.50)
            r_vm = ref_voi & (ref_f0 > 40.0)

            ctrl_v10, coh, spans = plan_zh_spans_and_control(
                str(row["text"]),
                kb7=kb7,
                arbiter=arbiter,
                rules5=rules5,
                utt_id=uid,
                clone_profile=prof,
            )
            ctrl_sty, diag = apply_prosody_style_to_control(
                ctrl_v10,
                spans,
                loo_style,
                strength=0.75,
                utterance_punct=str(row["text"]),
            )
            self.assertGreater(diag["syllables_styled"], 0)
            v_s = ctrl_sty.voiced & (ctrl_sty.f0_hz > 40.0)
            self.assertGreaterEqual(float(np.min(ctrl_sty.f0_hz[v_s])), loo_style.f0_p05_hz - 1e-6)
            self.assertLessEqual(float(np.max(ctrl_sty.f0_hz[v_s])), loo_style.f0_p95_hz + 1e-6)

            # Evaluate F0-MAE and F0-correlation against real Sparkle via voicing-gated TrueHarmEnv DTW
            v_0 = ctrl_v10.voiced & (ctrl_v10.f0_hz > 40.0)
            ir0, it0 = dtw_align_real_to_tts(ref_env, r_vm, ctrl_v10.log_env, v_0)
            b0 = r_vm[ir0] & v_0[it0]
            mae_v10 = float(np.mean(np.abs(12.0 * np.log2(ctrl_v10.f0_hz[it0][b0] / ref_f0[ir0][b0]))))
            corr_v10 = float(np.corrcoef(np.log2(ctrl_v10.f0_hz[it0][b0]), np.log2(ref_f0[ir0][b0]))[0, 1])

            ir1, it1 = dtw_align_real_to_tts(ref_env, r_vm, ctrl_sty.log_env, v_s)
            b1 = r_vm[ir1] & v_s[it1]
            mae_sty = float(np.mean(np.abs(12.0 * np.log2(ctrl_sty.f0_hz[it1][b1] / ref_f0[ir1][b1]))))
            corr_sty = float(np.corrcoef(np.log2(ctrl_sty.f0_hz[it1][b1]), np.log2(ref_f0[ir1][b1]))[0, 1])

            self.assertLess(mae_sty, mae_v10 - 0.30, f"{uid}: mae {mae_sty:.3f} vs v10 {mae_v10:.3f}")
            self.assertGreater(corr_sty, corr_v10 + 0.02, f"{uid}: corr {corr_sty:.3f} vs v10 {corr_v10:.3f}")

            # Verify clean audio synthesis without clicks/clipping regression vs V10
            syn_v10 = synthesize_larynx_v2(
                ctrl_v10,
                glottal_mode="dynamic_coherent",
                coherent_phasor=coh,
                uv_level_boost_db=DEFAULT_UV_LEVEL_BOOST_DB_S7,
                seed=77,
            )
            syn = synthesize_larynx_v2(
                ctrl_sty,
                glottal_mode="dynamic_coherent",
                coherent_phasor=coh,
                uv_level_boost_db=DEFAULT_UV_LEVEL_BOOST_DB_S7,
                seed=77,
            )
            san = check_wav_sanity(syn, SR, expected_sr=SR)
            self.assertTrue(san["ok"], f"{uid}: {san}")
            self.assertLess(float(np.max(np.abs(syn))), 0.98, f"{uid}: peak too high")
            ck8_v10 = compute_v9_extended_metrics(syn_v10, sr=SR, fmin=75.0, fmax=450.0)["click_outlier_rate_gt8"]
            ck8_sty = compute_v9_extended_metrics(syn, sr=SR, fmin=75.0, fmax=450.0)["click_outlier_rate_gt8"]
            self.assertLessEqual(ck8_sty, max(0.00005, ck8_v10 + 0.00005), f"{uid}: ck8_sty={ck8_sty} vs v10={ck8_v10}")


if __name__ == "__main__":
    unittest.main()
