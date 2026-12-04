"""Unit & integration tests for M8 Target-Aware Viterbi Beam DP (`0.0 MB` ML weights)."""
from __future__ import annotations

import ast
from dataclasses import replace as dc_replace
from pathlib import Path
import time
import unittest

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.profile import (
    load_base_male_speaker_profile,
    load_base_speaker_profile,
    log_env_to_mel_dct,
)
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import (
    build_multilingual_native_control,
    extract_target_timbre_prior,
    get_default_multilingual_kb,
)
from exp_20_pybot_larynx.multilingual.renderer import build_multilingual_native_utterance
from exp_v5_eval.metrics import check_wav_sanity
from exp_v15_bznsyp_tts.index_bznsyp_v15 import load_speaker_assets_v15

_FORBIDDEN_NEURAL = {
    "torch",
    "torchaudio",
    "speechbrain",
    "faster_whisper",
    "whisper",
    "ctranslate2",
    "transformers",
    "onnxruntime",
    "tensorflow",
    "tools",
}


class TestM8HqBeamDp(unittest.TestCase):
    def test_zero_neural_imports_ast(self) -> None:
        mod_path = Path(__file__).resolve().parents[1] / "multilingual" / "knowledge_ipa_native.py"
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        bad = sorted(imported & _FORBIDDEN_NEURAL)
        self.assertEqual(bad, [], f"Forbidden imports in knowledge_ipa_native.py: {bad}")

    def test_extract_target_timbre_prior_branches(self) -> None:
        self.assertIsNone(extract_target_timbre_prior(None))
        self.assertIsNone(extract_target_timbre_prior(np.zeros((2, 10))))

        p23 = np.linspace(-0.5, 0.5, 23, dtype=np.float64)
        n23 = extract_target_timbre_prior(p23)
        self.assertIsNotNone(n23)
        assert n23 is not None
        self.assertEqual(n23.shape, (1, 24))
        self.assertEqual(float(n23[0, 0]), 0.0)

        male_prof = load_base_male_speaker_profile()
        self.assertIsNotNone(male_prof)
        assert male_prof is not None

        prior_pool = extract_target_timbre_prior(male_prof)
        self.assertIsNotNone(prior_pool)
        assert prior_pool is not None
        self.assertEqual(prior_pool.shape, (12, 24))
        self.assertTrue(np.all(np.isfinite(prior_pool)))

        # Manifold codebook fallback when voiced_pool is absent
        prof_cb = dc_replace(male_prof, voiced_pool=None)
        prior_cb = extract_target_timbre_prior(prof_cb)
        self.assertIsNotNone(prior_cb)
        assert prior_cb is not None
        self.assertEqual(prior_cb.shape, (12, 24))
        self.assertTrue(np.all(np.isfinite(prior_cb)))

        # Anchor-cep fallback
        prof_anc = dc_replace(prof_cb, manifold_codebook_b64="")
        prior_anc = extract_target_timbre_prior(prof_anc)
        self.assertIsNotNone(prior_anc)
        assert prior_anc is not None
        self.assertEqual(prior_anc.shape[1], 24)

        # TrueHarm Mel fallback
        prof_tm = dc_replace(prof_anc, voiced_anchor_ceps_q18=[], true_env_mel_q32=[0.1] * 32)
        prior_tm = extract_target_timbre_prior(prof_tm)
        self.assertIsNotNone(prior_tm)
        assert prior_tm is not None
        self.assertEqual(prior_tm.shape, (12, 24))

        # Voiced ceps fallback & totally empty object
        prof_vc = dc_replace(prof_tm, true_env_mel_q32=[])
        prior_vc = extract_target_timbre_prior(prof_vc)
        self.assertIsNotNone(prior_vc)
        prof_empty = dc_replace(prof_vc, voiced_ceps_q32=[])
        self.assertIsNone(extract_target_timbre_prior(prof_empty))

    def test_realtime_tier_bit_identical_invariance(self) -> None:
        kb = get_default_multilingual_kb()
        self.assertIsNotNone(kb)
        assert kb is not None
        male_prof = load_base_male_speaker_profile()
        prior = extract_target_timbre_prior(male_prof)
        self.assertIsNotNone(prior)

        ctrl_plan, info_plan = build_multilingual_native_utterance(
            "今天天气不错，The weather is great today.",
            knowledge=kb,
            return_events=True,
            seed=2026,
        )
        events = info_plan["events"]

        c_def, i_def = build_multilingual_native_control(
            events, ctrl_plan.f0_hz, ctrl_plan.voiced, kb
        )
        c_rt, i_rt = build_multilingual_native_control(
            events,
            ctrl_plan.f0_hz,
            ctrl_plan.voiced,
            kb,
            quality_tier="realtime",
            target_timbre_prior=prior,
        )
        c_hq_none, i_hq_none = build_multilingual_native_control(
            events,
            ctrl_plan.f0_hz,
            ctrl_plan.voiced,
            kb,
            quality_tier="hq",
            target_timbre_prior=None,
        )
        c_hq_zero, i_hq_zero = build_multilingual_native_control(
            events,
            ctrl_plan.f0_hz,
            ctrl_plan.voiced,
            kb,
            quality_tier="hq",
            target_timbre_prior=prior,
            prior_weight=0.0,
        )

        for alt_ctrl, alt_info in (
            (c_rt, i_rt),
            (c_hq_none, i_hq_none),
            (c_hq_zero, i_hq_zero),
        ):
            self.assertEqual(float(np.max(np.abs(c_def.log_env - alt_ctrl.log_env))), 0.0)
            self.assertEqual(float(np.max(np.abs(c_def.bap - alt_ctrl.bap))), 0.0)
            self.assertEqual(float(np.max(np.abs(c_def.f0_hz - alt_ctrl.f0_hz))), 0.0)
            self.assertTrue(np.array_equal(c_def.voiced, alt_ctrl.voiced))
            self.assertEqual(i_def, alt_info)

    def test_hq_beam_dp_lowers_mel_mid_distance_finite_and_fast(self) -> None:
        kb = get_default_multilingual_kb()
        self.assertIsNotNone(kb)
        assert kb is not None
        tgt_prof = load_base_male_speaker_profile() or load_base_speaker_profile()
        prior = extract_target_timbre_prior(tgt_prof)
        self.assertIsNotNone(prior)
        assert prior is not None

        coh = np.asarray(load_speaker_assets_v15()["glottal_bank"].coherent_phasor, dtype=np.complex128)
        ctrl_plan, info_plan = build_multilingual_native_utterance(
            "今天天气不错，Clear morning air along the river. 今日はいい天気ですね。",
            knowledge=kb,
            return_events=True,
            seed=307,
        )
        events = info_plan["events"]

        c_rt, _ = build_multilingual_native_control(
            events, ctrl_plan.f0_hz, ctrl_plan.voiced, kb, quality_tier="realtime"
        )
        t0 = time.perf_counter()
        c_hq, i_hq = build_multilingual_native_control(
            events,
            ctrl_plan.f0_hz,
            ctrl_plan.voiced,
            kb,
            quality_tier="hq",
            target_timbre_prior=prior,
        )
        wav_hq = synthesize_larynx_v2(
            c_hq, glottal_mode="dynamic_coherent", coherent_phasor=coh, seed=307
        )
        elapsed_s = time.perf_counter() - t0
        dur_s = float(len(wav_hq)) / float(SR)
        rtf = elapsed_s / max(1e-6, dur_s)

        self.assertTrue(i_hq.get("hq_beam_dp"))
        self.assertEqual(i_hq.get("quality_tier"), "hq")
        self.assertGreater(int(i_hq.get("hq_expanded_segments", 0)), 0)
        self.assertTrue(np.all(np.isfinite(wav_hq)))
        self.assertTrue(check_wav_sanity(wav_hq, SR, expected_sr=SR)["ok"])
        self.assertLess(rtf, 0.35, f"HQ Beam DP + synth RTF too high: {rtf:.4f}")

        vm = c_rt.voiced & (c_rt.f0_hz > 40.0)
        m_rt = log_env_to_mel_dct(c_rt.log_env[vm], n_dim=24, sr=SR)[:, 8:24]
        m_hq = log_env_to_mel_dct(c_hq.log_env[vm], n_dim=24, sr=SR)[:, 8:24]
        p_mid = prior[:, 8:24]
        d_rt = float(np.mean(np.min(np.sqrt(np.mean((m_rt[:, None, :] - p_mid[None, :, :]) ** 2, axis=2)), axis=1)))
        d_hq = float(np.mean(np.min(np.sqrt(np.mean((m_hq[:, None, :] - p_mid[None, :, :]) ** 2, axis=2)), axis=1)))
        self.assertLess(d_hq, d_rt, f"Expected HQ pre-clone Mel-DCT[8..23] distance < RT ({d_hq:.4f} vs {d_rt:.4f})")

        # Verify 1D prior vector also cleanly shifts selection toward that vector
        p_1d = np.zeros(24, dtype=np.float64)
        p_1d[8:24] = np.mean(p_mid, axis=0) - 1.2
        c_1d, i_1d = build_multilingual_native_control(
            events,
            ctrl_plan.f0_hz,
            ctrl_plan.voiced,
            kb,
            quality_tier="hq",
            target_timbre_prior=p_1d,
            prior_weight=0.65,
        )
        m_1d = log_env_to_mel_dct(c_1d.log_env[vm], n_dim=24, sr=SR)[:, 8:24]
        d1_rt = float(np.mean(np.sqrt(np.mean((m_rt - p_1d[None, 8:24]) ** 2, axis=1))))
        d1_hq = float(np.mean(np.sqrt(np.mean((m_1d - p_1d[None, 8:24]) ** 2, axis=1))))
        self.assertTrue(i_1d.get("hq_beam_dp"))
        self.assertLess(d1_hq, d1_rt)


if __name__ == "__main__":
    unittest.main()
