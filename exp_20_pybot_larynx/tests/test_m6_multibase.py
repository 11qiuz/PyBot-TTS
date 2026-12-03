"""M6 tests: Native male 4-language KB, zero-leakage, 0% fallback, router accuracy, and zero-ML."""
from __future__ import annotations

import ast
from dataclasses import replace as dc_replace
import json
import os
from pathlib import Path
import unittest

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    load_base_male_speaker_profile,
    load_base_speaker_profile,
    load_voiced_pool,
)
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_20_pybot_larynx.multilingual.base_selector import (
    MALE_BASE_ID,
    MALE_NATIVE_KB_PATH,
    MALE_NATIVE_SUMMARY_PATH,
    MULTILINGUAL_DIR,
    SF_FEMALE_BASE_ID,
    BaseSpeakerSpec,
    MultilingualBaseRouter,
    build_default_base_router,
    compute_base_acoustic_distance,
)
from exp_20_pybot_larynx.multilingual.build_male_multilingual_kb import (
    ARCTIC_MALE_SPEAKERS,
    assert_zero_speaker_overlap,
    collect_locked_exclusions,
    normalize_en_text,
)
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import (
    MultilingualIPAKnowledge,
    get_multilingual_kb,
)
from exp_20_pybot_larynx.multilingual.renderer import (
    build_multilingual_native_utterance,
    synthesize_multilingual_native,
)
from exp_v5_eval.metrics import check_wav_sanity

FORBIDDEN_TOP_LEVEL = frozenset({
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
})


def _make_synthetic_profile(
    *,
    profile_id: str,
    f0_hz: float,
    f1_hz: float,
    f2_hz: float,
    f3_hz: float,
    chest_8: list[float],
    mel_32: list[float],
) -> VoiceCloneProfile:
    """Create a minimal deterministic VoiceCloneProfile for router unit tests."""
    return VoiceCloneProfile(
        profile_id=profile_id,
        name=profile_id,
        created_at="2026-12-03 00:00:00",
        n_clips=4,
        total_voiced_s=10.0,
        effective_bw_hz=11000.0,
        f0_median_hz=float(f0_hz),
        f0_log_std=0.12,
        f0_iqr_st=2.8,
        syllable_rate_hz=4.8,
        f1_median_hz=float(f1_hz),
        f2_median_hz=float(f2_hz),
        f3_median_hz=float(f3_hz),
        n_formant_frames=500,
        tilt_db_per_oct=-4.0,
        hnr_median_db=14.0,
        ope_h1_h2_db=0.0,
        bri_formant_sharp_db=4.5,
        bap6_voiced_median=[0.04, 0.35, 0.65, 0.90, 0.98, 0.98],
        voiced_ceps_q32=[-0.9, 1.1] + [0.0] * 31,
        manner_deltas_q14={},
        manner_counts={},
        unvoiced_tilt_slope=-0.3,
        unvoiced_rel_level_np=-0.8,
        glottal_phase_re=[1.0] * 32,
        glottal_phase_im=[0.0] * 32,
        glottal_phase_frames=0,
        chest_band_rel_np_8=list(chest_8),
        true_f14_hz=[f1_hz, f2_hz, f3_hz, f3_hz + 1000.0],
        true_env_mel_q32=list(mel_32),
    )


class TestM6Multibase(unittest.TestCase):
    def test_ast_zero_ml_imports_in_new_modules(self) -> None:
        for py_path in (
            MULTILINGUAL_DIR / "base_selector.py",
            MULTILINGUAL_DIR / "build_male_multilingual_kb.py",
        ):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            found: list[str] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split(".", 1)[0] in FORBIDDEN_TOP_LEVEL:
                            found.append(alias.name)
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    if node.module.split(".", 1)[0] in FORBIDDEN_TOP_LEVEL:
                        found.append(node.module)
            self.assertEqual(found, [], f"Forbidden imports in {py_path.name}: {found}")

    def test_zero_leakage_exclusions_and_summary(self) -> None:
        excl = collect_locked_exclusions()
        for locked in ("ascend_17", "ascend_2", "bdl", "rms", "sparkle", "f1", "f2", "m1", "m2", "121", "147", "104", "118"):
            self.assertIn(locked, excl.locked_speakers)
        self.assertGreaterEqual(len(excl.locked_ja_ids), 100)
        self.assertIn("BASIC5000_4901", excl.locked_ja_ids)
        self.assertIn("BASIC5000_5000", excl.locked_ja_ids)
        self.assertGreaterEqual(len(excl.locked_ko_ids), 100)
        self.assertGreaterEqual(len(excl.locked_en_texts_norm), 100)

        assert_zero_speaker_overlap(ARCTIC_MALE_SPEAKERS, excl)
        with self.assertRaises(AssertionError):
            assert_zero_speaker_overlap(["aew", "bdl"], excl)
        with self.assertRaises(AssertionError):
            assert_zero_speaker_overlap(["SSB1863", "ascend_2"], excl)

        self.assertTrue(MALE_NATIVE_SUMMARY_PATH.is_file(), f"Missing {MALE_NATIVE_SUMMARY_PATH}")
        summary = json.loads(MALE_NATIVE_SUMMARY_PATH.read_text(encoding="utf-8"))
        self.assertEqual(float(summary.get("ml_weights_mb", -1.0)), 0.0)
        self.assertFalse(bool(summary.get("allow_pickle", True)))
        self.assertTrue(bool(summary.get("zero_leakage_verified", False)))
        assert_zero_speaker_overlap(summary["zh_speakers"], excl)
        assert_zero_speaker_overlap(summary["en_speakers"], excl)
        self.assertNotIn("bdl", summary["en_speakers"])
        self.assertNotIn("rms", summary["en_speakers"])

        # Double-check paired_timbre_arctic_v1 & xling_v1 texts would be rejected if ever queried
        pt_p = EXP_DIR / "samples" / "paired_timbre" / "data" / "split.json"
        if pt_p.is_file():
            pt = json.loads(pt_p.read_text(encoding="utf-8"))
            for txt in list(pt.get("texts", {}).values())[:20]:
                self.assertIn(normalize_en_text(txt), excl.locked_en_texts_norm)

    def test_male_stage16_kb_and_profiles_integrity(self) -> None:
        self.assertTrue(MALE_NATIVE_KB_PATH.is_file(), f"Missing {MALE_NATIVE_KB_PATH}")
        size_mb = os.path.getsize(MALE_NATIVE_KB_PATH) / (1024.0 * 1024.0)
        self.assertLessEqual(size_mb, 65.0, f"Male KB size {size_mb:.2f} MB exceeded 65 MB cap")
        self.assertGreaterEqual(size_mb, 30.0, f"Male KB size {size_mb:.2f} MB suspiciously small")

        with np.load(MALE_NATIVE_KB_PATH, allow_pickle=False) as d:
            for req in ("ctx_pns_cep", "ctx_pn_cep", "ctx_ps_cep", "ctx_p_cep", "ctx_base_cep", "ipa_shared_cep", "speaker_f0_med_hz"):
                self.assertIn(req, d)

        kb = MultilingualIPAKnowledge.load(MALE_NATIVE_KB_PATH)
        self.assertGreaterEqual(kb.speaker_f0_med_hz, 135.0)
        self.assertLessEqual(kb.speaker_f0_med_hz, 145.0)
        for lang in ("zh", "en", "ja", "ko"):
            self.assertTrue(any(k.startswith(f"{lang}:") for k in kb.ctx_base), f"Missing {lang}: in ctx_base")
            self.assertTrue(any(k.startswith(f"{lang}:") for k in kb.ctx_ps), f"Missing {lang}: in ctx_ps")
            self.assertTrue(any(f"|{lang}:" in k for k in kb.ctx_pns), f"Missing {lang}: in ctx_pns")

        for lang in ("zh", "en", "ja", "ko"):
            prof_p = MULTILINGUAL_DIR / f"male_s16_{lang}_profile.json"
            pool_p = MULTILINGUAL_DIR / f"male_s16_{lang}_pool.npz"
            self.assertTrue(prof_p.is_file(), f"Missing {prof_p}")
            self.assertTrue(pool_p.is_file(), f"Missing {pool_p}")
            prof = VoiceCloneProfile.from_json(prof_p.read_text(encoding="utf-8"))
            self.assertEqual(prof.profile_id, f"male_s16_{lang}")
            self.assertGreaterEqual(prof.f0_median_hz, 130.0)
            self.assertLessEqual(prof.f0_median_hz, 155.0)
            self.assertGreater(prof.glottal_phase_frames, 50)
            self.assertEqual(len(prof.chest_band_rel_np_8), 8)
            self.assertEqual(len(prof.true_env_mel_q32), 32)
            self.assertEqual(len(prof.true_f14_hz), 4)
            pool = load_voiced_pool(pool_p)
            self.assertIsNotNone(pool)
            assert pool is not None
            self.assertGreater(len(pool["next_idx"]), 100)

    def test_zero_fallback_and_finite_male_audio_across_four_languages(self) -> None:
        kb = MultilingualIPAKnowledge.load(MALE_NATIVE_KB_PATH)
        prof_zh = VoiceCloneProfile.from_json((MULTILINGUAL_DIR / "male_s16_zh_profile.json").read_text(encoding="utf-8"))
        coh_male = prof_zh.reconstruct_coherent_phasor()

        probes = [
            ("zh", "今天天气真好，我们去公园散步吧。"),
            ("zh", "地铁刚过江的时候，手机信号突然变弱了。"),
            ("en", "The morning train arrived right on time at the central station."),
            ("en", "She left her notebook on the wooden desk beside the open window."),
            ("ja", "[ja]東京から大阪まで新幹線で行きます。[/ja]"),
            ("ja", "[ja]明日の会議は何時からですか？[/ja]"),
            ("ko", "[ko]오늘 날씨가 정말 좋네요. 내일은 도서관에 가요.[/ko]"),
            ("ko", "[ko]서울에서 부산까지 기차로 가요.[/ko]"),
            ("mixed", "今天用 Python 测试 this smooth voice，然后去[ja]東京[/ja]和[ko]서울[/ko]。"),
        ]

        for lang, txt in probes:
            ctrl, meta = build_multilingual_native_utterance(txt, knowledge=kb, seed=2026)
            y = synthesize_larynx_v2(
                ctrl,
                glottal_mode="dynamic_coherent",
                coherent_phasor=coh_male,
                uv_level_boost_db=0.35,
                seed=2026,
            )
            self.assertTrue(np.all(np.isfinite(y)), f"Non-finite audio for {lang}: {txt}")
            self.assertTrue(check_wav_sanity(y, SR, expected_sr=SR)["ok"], f"Sanity failed for {lang}: {txt}")

            vm = np.asarray(ctrl.voiced, dtype=bool) & (np.asarray(ctrl.f0_hz, dtype=np.float64) > 40.0)
            self.assertTrue(np.any(vm), txt)
            med_f0 = float(np.median(ctrl.f0_hz[vm]))
            self.assertGreaterEqual(med_f0, 110.0, f"F0 too low for {lang}: {med_f0}")
            self.assertLessEqual(med_f0, 175.0, f"F0 too high for male base ({lang}): {med_f0}")
            self.assertLessEqual(float(np.max(ctrl.bap[vm, 0])), 0.28)
            self.assertLessEqual(float(np.max(ctrl.bap[vm, 1])), 0.52)

            for dp in meta.get("dp_stats", []):
                hits = dp.get("hits", {})
                self.assertEqual(int(hits.get("fallback", 0)), 0, f"Fallback hit for {lang}: {hits}")
                self.assertEqual(int(hits.get("ipa_art_fallback", 0)), 0, f"Art fallback hit for {lang}: {hits}")
                self.assertEqual(int(hits.get("ipa_shared", 0)), 0, f"Shared fallback hit for {lang}: {hits}")
                if "ja_fallback_rate" in dp:
                    self.assertEqual(float(dp["ja_fallback_rate"]), 0.0, f"JA fallback > 0: {dp}")
                if "ko_fallback_rate" in dp:
                    self.assertEqual(float(dp["ko_fallback_rate"]), 0.0, f"KO fallback > 0: {dp}")

    def test_base_router_policies_female_vs_male_and_n_base_extensibility(self) -> None:
        router = build_default_base_router()
        self.assertEqual(router.list_bases(), [SF_FEMALE_BASE_ID, MALE_BASE_ID])

        # Explicit policies & default fallback
        self.assertEqual(router.select(base_policy="sf").base_id, SF_FEMALE_BASE_ID)
        self.assertEqual(router.select(base_policy="male").base_id, MALE_BASE_ID)
        self.assertEqual(router.select(target_profile=None, base_policy="auto").base_id, SF_FEMALE_BASE_ID)
        with self.assertRaises(ValueError):
            router.select(base_policy="nonexistent_policy")

        # Real female profiles -> sf_female_s15; real male profiles -> male_s16
        for lang in ("zh", "en", "ja", "ko"):
            sf_prof = router.load_base_source_profile(SF_FEMALE_BASE_ID, lang=lang)
            male_prof = router.load_base_source_profile(MALE_BASE_ID, lang=lang)
            self.assertIsNotNone(sf_prof)
            self.assertIsNotNone(male_prof)
            assert sf_prof is not None and male_prof is not None

            d_sf = router.select(sf_prof, base_policy="auto", lang=lang)
            self.assertEqual(d_sf.base_id, SF_FEMALE_BASE_ID, f"Misrouted sf {lang}: {d_sf}")
            self.assertLess(d_sf.distances[SF_FEMALE_BASE_ID], d_sf.distances[MALE_BASE_ID])

            d_m = router.select(male_prof, base_policy="auto", lang=lang)
            self.assertEqual(d_m.base_id, MALE_BASE_ID, f"Misrouted male {lang}: {d_m}")
            self.assertLess(d_m.distances[MALE_BASE_ID], d_m.distances[SF_FEMALE_BASE_ID])

        bz_prof = load_base_speaker_profile()
        self.assertEqual(router.select(bz_prof, base_policy="auto").base_id, SF_FEMALE_BASE_ID)
        s7_male = load_base_male_speaker_profile()
        if s7_male is not None:
            self.assertEqual(router.select(s7_male, base_policy="auto").base_id, MALE_BASE_ID)

        # Synthetic edge speakers: low-pitched female (190 Hz) vs deep male (112 Hz) + partial legacy profile
        synth_female = _make_synthetic_profile(
            profile_id="syn_f",
            f0_hz=192.0,
            f1_hz=495.0,
            f2_hz=1940.0,
            f3_hz=3350.0,
            chest_8=[1.3, 1.8, 2.2, 2.2, 1.8, 1.1, 0.6, -0.2],
            mel_32=[10.0, 32.3, -1.1, 5.1, -3.9, 0.1, -3.6, 0.3, -4.5, 1.7, -3.5, -0.5, -0.3] + [0.0] * 19,
        )
        synth_male = _make_synthetic_profile(
            profile_id="syn_m",
            f0_hz=112.0,
            f1_hz=370.0,
            f2_hz=1520.0,
            f3_hz=2680.0,
            chest_8=[1.7, 2.3, 2.6, 2.7, 2.2, 1.3, 0.3, -0.1],
            mel_32=[10.0, 32.0, -0.3, 4.0, 0.1, -2.5, -4.4, -0.3, -3.3, -2.1, 1.0, -1.2, 0.6] + [0.0] * 19,
        )
        self.assertEqual(router.select(synth_female, base_policy="auto").base_id, SF_FEMALE_BASE_ID)
        self.assertEqual(router.select(synth_male, base_policy="auto").base_id, MALE_BASE_ID)

        legacy_male = dc_replace(synth_male, chest_band_rel_np_8=[], true_f14_hz=[], true_env_mel_q32=[])
        self.assertEqual(router.select(legacy_male, base_policy="auto").base_id, MALE_BASE_ID)

        # N-base extensibility: register a 3rd tenor base
        tenor_prof = _make_synthetic_profile(
            profile_id="tenor_s99",
            f0_hz=174.0,
            f1_hz=435.0,
            f2_hz=1690.0,
            f3_hz=2880.0,
            chest_8=[1.5, 2.05, 2.4, 2.45, 2.0, 1.2, 0.4, -0.15],
            mel_32=[10.0, 32.15, -0.7, 4.5, -1.8, -1.2, -4.0, 0.0, -3.9, -0.2, -1.3, -0.9, 0.1] + [0.0] * 19,
        )
        ext_router = MultilingualBaseRouter(default_base_id=SF_FEMALE_BASE_ID)
        for bid in (SF_FEMALE_BASE_ID, MALE_BASE_ID):
            ext_router.register_base(router.get_spec(bid))
        ext_router.register_base(
            BaseSpeakerSpec(
                base_id="tenor_s99",
                kb_path=Path(MALE_NATIVE_KB_PATH),
                anchor_profile=tenor_prof,
                label="Custom Tenor Base",
            )
        )
        self.assertEqual(len(ext_router.list_bases()), 3)
        d_ten = ext_router.select(dc_replace(tenor_prof, f0_median_hz=172.0), base_policy="auto")
        self.assertEqual(d_ten.base_id, "tenor_s99")
        d_val, g_val = compute_base_acoustic_distance(tenor_prof, tenor_prof)
        self.assertAlmostEqual(d_val, 0.0, places=6)
        self.assertTrue(all(v == 0.0 for v in g_val.values()))

    def test_renderer_multibase_integration_invariance_and_auto_routing(self) -> None:
        # 1. Default uncloned SF path remains 0.0 dB bit-identical when base_policy="sf"
        y_def, ctrl_def, meta_def = synthesize_multilingual_native(
            "今天天气真不错。",
            seed=2026,
        )
        y_sf, ctrl_sf, meta_sf = synthesize_multilingual_native(
            "今天天气真不错。",
            base_policy="sf",
            seed=2026,
        )
        self.assertEqual(meta_def["base_id"], "sf")
        self.assertEqual(meta_sf["base_id"], "sf")
        self.assertEqual(meta_sf["base_spec_id"], SF_FEMALE_BASE_ID)
        self.assertTrue(np.array_equal(y_def, y_sf))
        self.assertTrue(np.array_equal(ctrl_def.f0_hz, ctrl_sf.f0_hz))

        # 2. target_profile=None with base_policy="auto" safely falls back to sf
        y_none, _, meta_none = synthesize_multilingual_native(
            "Hello world.",
            base_policy="auto",
            target_profile=None,
            seed=2026,
        )
        self.assertEqual(meta_none["base_id"], "sf")
        self.assertEqual(meta_none["base_route_reason"], "fallback_default_no_target")
        self.assertTrue(np.all(np.isfinite(y_none)))

        # 3. Explicit base_policy="male" loads Stage 16 male KB across all 4 languages
        kb_m = get_multilingual_kb("male")
        self.assertIsNotNone(kb_m)
        for lg, txt in (
            ("zh", "今天天气真好。"),
            ("en", "Good morning everyone."),
            ("ja", "[ja]おはようございます。[/ja]"),
            ("ko", "[ko]안녕하세요.[/ko]"),
        ):
            y_m, ctrl_m, meta_m = synthesize_multilingual_native(txt, base_policy="male", seed=2026)
            self.assertEqual(meta_m["base_id"], "male")
            self.assertEqual(meta_m["base_spec_id"], MALE_BASE_ID)
            self.assertTrue(np.all(np.isfinite(y_m)))
            self.assertTrue(check_wav_sanity(y_m, SR, expected_sr=SR)["ok"], f"male {lg} sanity fail")
            for dp in meta_m.get("dp_stats", []):
                self.assertEqual(int(dp.get("hits", {}).get("fallback", 0)), 0)

        # 4. base_policy="auto" cloning: male profile routes to male_s16, female profile routes to sf_female_s15
        male_prof = VoiceCloneProfile.from_json((MULTILINGUAL_DIR / "male_s16_zh_profile.json").read_text(encoding="utf-8"))
        sf_prof = VoiceCloneProfile.from_json((MULTILINGUAL_DIR / "sf_s13_zh_profile.json").read_text(encoding="utf-8"))
        router = build_default_base_router()
        male_prof.voiced_pool = load_voiced_pool(MULTILINGUAL_DIR / "male_s16_zh_pool.npz")
        sf_prof.voiced_pool = load_voiced_pool(MULTILINGUAL_DIR / "sf_s13_zh_pool.npz")

        for txt, enroll_l in (("Good morning, let us begin.", "zh"), ("你好世界，测试[ja]東京[/ja]。", "zh")):
            y_am, c_am, m_am = synthesize_multilingual_native(
                txt,
                target_profile=male_prof,
                xling_clone=True,
                target_enroll_lang=enroll_l,
                base_policy="auto",
                seed=2026,
            )
            self.assertEqual(m_am["base_id"], "male")
            self.assertEqual(m_am["base_spec_id"], MALE_BASE_ID)
            self.assertIn(MALE_BASE_ID, m_am["base_distances"])
            self.assertIn(SF_FEMALE_BASE_ID, m_am["base_distances"])
            self.assertTrue(np.all(np.isfinite(y_am)))
            vm = c_am.voiced & (c_am.f0_hz > 40.0)
            self.assertTrue(95.0 <= float(np.median(c_am.f0_hz[vm])) <= 185.0)
            clone_info = m_am["clone"]
            if "runs" in clone_info:
                self.assertTrue(all(str(r["src_profile_id"]).startswith("male_s16_") for r in clone_info["runs"]))
            else:
                self.assertTrue(str(clone_info["src_profile_id"]).startswith("male_s16_"))

        y_af, _, m_af = synthesize_multilingual_native(
            "Good morning, let us begin.",
            target_profile=sf_prof,
            xling_clone=True,
            target_enroll_lang="zh",
            base_policy="auto",
            seed=2026,
        )
        self.assertEqual(m_af["base_id"], "sf")
        self.assertEqual(m_af["base_spec_id"], SF_FEMALE_BASE_ID)
        self.assertTrue(np.all(np.isfinite(y_af)))
        self.assertTrue(str(m_af["clone"]["src_profile_id"]).startswith("sf_"))

        y_af_same, _, m_af_same = synthesize_multilingual_native(
            "今天天气真不错。",
            target_profile=sf_prof,
            xling_clone=True,
            target_enroll_lang="zh",
            base_policy="auto",
            seed=2026,
        )
        self.assertEqual(m_af_same["base_id"], "sf")
        self.assertTrue(np.all(np.isfinite(y_af_same)))
        self.assertEqual(m_af_same["clone"]["src_profile_id"], "sf_s13_zh")
        _ = router


if __name__ == "__main__":
    unittest.main()
