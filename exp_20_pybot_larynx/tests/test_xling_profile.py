"""Unit tests for Stage 13 cross-lingual source profiles and cloning adapter (P1b)."""
from __future__ import annotations

import unittest

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import extract_clone_profile, load_base_speaker_profile
from exp_20_pybot_larynx.clone.xling_profile import (
    DEFAULT_XLING_CLONE_CONFIG,
    XlingCloneConfig,
    build_xling_adapted_target,
    load_sf_s13_source_profile,
)
from exp_20_pybot_larynx.multilingual import DEFAULT_SEAM_PARAMS, synthesize_multilingual_native
from exp_v5_eval.metrics import check_wav_sanity


class TestXlingProfile(unittest.TestCase):
    def test_sf_s13_source_profiles_full_v9_schema(self) -> None:
        for lang in ("zh", "en"):
            prof = load_sf_s13_source_profile(lang)
            self.assertEqual(len(prof.true_f14_hz), 4)
            self.assertEqual(len(prof.true_env_mel_q32), 32)
            self.assertTrue(len(prof.source_codebook_b64) > 32)
            self.assertEqual(len(prof.voiced_anchor_ceps_q18), 12)
            self.assertEqual(len(prof.chest_band_rel_np_8), 8)
            self.assertEqual(len(prof.uv_strata_ceps_q16), 6)
            self.assertGreater(prof.f0_median_hz, 150.0)

    def test_build_xling_adapted_target_preserves_identity_invariants(self) -> None:
        src_en = load_sf_s13_source_profile("en")
        tgt = load_base_speaker_profile()
        same = build_xling_adapted_target(src_en, tgt, is_cross_lingual=False)
        self.assertIs(same, tgt)

        cfg = XlingCloneConfig(uv_blend=0.5, env_mel_blend=0.2)
        adapted = build_xling_adapted_target(src_en, tgt, is_cross_lingual=True, cfg=cfg)
        self.assertEqual(adapted.f0_median_hz, tgt.f0_median_hz)
        self.assertEqual(adapted.true_f14_hz, tgt.true_f14_hz)
        self.assertEqual(adapted.tilt_db_per_oct, tgt.tilt_db_per_oct)
        self.assertEqual(adapted.chest_band_rel_np_8, tgt.chest_band_rel_np_8)
        self.assertEqual(adapted.glottal_phase_frames, tgt.glottal_phase_frames)
        for r_t, r_s, r_a in zip(
            tgt.uv_strata_ceps_q16, src_en.uv_strata_ceps_q16, adapted.uv_strata_ceps_q16
        ):
            for vt, vs, va in zip(r_t, r_s, r_a):
                lo, hi = min(vt, vs) - 1e-4, max(vt, vs) + 1e-4
                self.assertGreaterEqual(va, lo)
                self.assertLessEqual(va, hi)

    def test_xling_clone_modes_and_sanity(self) -> None:
        ref_waves = [
            synthesize_multilingual_native(s, seed=50 + i)[0]
            for i, s in enumerate(
                [
                    "今天天气真好，我们一起去散步吧。",
                    "这个系统可以在本地稳定流畅地工作。",
                    "声带激励与共鸣腔体共同决定音色特征。",
                ]
            )
        ]
        tgt = extract_clone_profile(ref_waves, name="test_tgt", profile_id="test_tgt", orig_sr_hint=SR)

        # Legacy xling_clone=False remains unaffected
        w_leg, _, m_leg = synthesize_multilingual_native(
            "今天天气不错。",
            target_profile=tgt,
            xling_clone=False,
            seed=401,
        )
        self.assertEqual(m_leg["projections"], 1)
        self.assertTrue(check_wav_sanity(w_leg, SR, expected_sr=SR)["ok"])

        # Same-language zh -> full-schema sf_s13_zh + trueharm_v9
        w_zh, _, m_zh = synthesize_multilingual_native(
            "今天天气很适合出门散步。",
            seam_params=DEFAULT_SEAM_PARAMS,
            target_profile=tgt,
            xling_clone=True,
            target_enroll_lang="zh",
            seed=402,
        )
        self.assertEqual(m_zh["clone"]["xling_mode"], "single_lang_matched")
        self.assertEqual(m_zh["clone"]["src_profile_id"], "sf_s13_zh")
        self.assertFalse(m_zh["clone"]["is_cross_lingual"])
        self.assertTrue(m_zh["clone"]["trueharm_v9"])
        self.assertTrue(check_wav_sanity(w_zh, SR, expected_sr=SR)["ok"])

        # Cross-lingual en -> split-band V5 LSF + Mel-36 LTAS
        w_en, _, m_en = synthesize_multilingual_native(
            "Please open the config file.",
            seam_params=DEFAULT_SEAM_PARAMS,
            target_profile=tgt,
            xling_clone=True,
            target_enroll_lang="zh",
            xling_cfg=DEFAULT_XLING_CLONE_CONFIG,
            seed=403,
        )
        self.assertEqual(m_en["clone"]["xling_mode"], "single_lang_matched")
        self.assertTrue(m_en["clone"]["is_cross_lingual"])
        self.assertTrue(m_en["clone"]["xling_split_lsf"])
        self.assertTrue(check_wav_sanity(w_en, SR, expected_sr=SR)["ok"])

        # Mixed zh+en -> multi_run_matched with per-run same/cross-lingual modes
        w_mix, _, m_mix = synthesize_multilingual_native(
            "这个 API 的 latency 明显降低了。",
            seam_params=DEFAULT_SEAM_PARAMS,
            target_profile=tgt,
            xling_clone=True,
            target_enroll_lang="zh",
            seed=404,
        )
        self.assertEqual(m_mix["clone"]["xling_mode"], "multi_run_matched")
        self.assertGreaterEqual(len(m_mix["clone"]["runs"]), 2)
        self.assertFalse(m_mix["clone"]["runs"][0]["is_cross_lingual"])
        self.assertTrue(any(r["xling_split_lsf"] for r in m_mix["clone"]["runs"]))
        self.assertTrue(check_wav_sanity(w_mix, SR, expected_sr=SR)["ok"])
        self.assertTrue(np.all(np.isfinite(w_mix)))


if __name__ == "__main__":
    unittest.main()
