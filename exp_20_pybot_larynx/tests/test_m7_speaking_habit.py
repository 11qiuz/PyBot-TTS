"""Unit tests for M7 zero-ML zero-shot speaking habit extraction and imitation."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import unittest

import numpy as np

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    compute_uv_norm_and_centroids,
    extract_clone_profile,
)
from exp_20_pybot_larynx.clone.speaking_habit import (
    SpeakingHabitProfile,
    apply_habit_to_control,
    apply_habit_to_plan,
    extract_speaking_habit,
    habit_from_voice_profile,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_20_pybot_larynx.multilingual.ja_frontend import JapaneseFrontend, is_ja_frontend_ready
from exp_20_pybot_larynx.multilingual.ko_frontend import KoreanFrontend, is_ko_frontend_ready
from exp_20_pybot_larynx.multilingual.renderer import (
    DEFAULT_SEAM_PARAMS,
    MandarinFrontend,
    build_multilingual_native_utterance,
    get_sf_coherent_phasor,
    synthesize_multilingual_native,
)
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent
from exp_v5_eval.metrics import check_wav_sanity

FORBIDDEN_TOP_LEVEL = frozenset(
    {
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
)

_TEST_SENTENCES_12: tuple[str, ...] = (
    "今天天气真好，我们一起去河边散步吧。",
    "这个系统可以在本地稳定流畅地工作。",
    "声带激励与共鸣腔体共同决定音色特征。",
    "清晨的阳光穿过树叶洒在安静的小路上。",
    "请把桌面上的配置文件保存好再离开。",
    "他们在实验室里认真记录每一组测试数据。",
    "风吹过宽阔的湖面，泛起一圈圈细小的波纹。",
    "明天的会议安排在上午九点半准时开始。",
    "轻柔的音乐让整个房间变得温暖而安静。",
    "我们需要在有限时间内完成全部模块验证。",
    "雨后的空气格外清新，远处的山峰清晰可见。",
    "声音的节奏和停顿会显著影响表达的自然度。",
)


def _assert_profile_finite(tc: unittest.TestCase, prof: SpeakingHabitProfile) -> None:
    d = prof.to_dict()
    tc.assertEqual(d["ml_weights_mb"], 0.0)
    for k, v in d.items():
        if isinstance(v, (int, float)):
            tc.assertTrue(np.isfinite(float(v)), f"Non-finite scalar {k}={v}")
        elif isinstance(v, list):
            for idx, item in enumerate(v):
                tc.assertTrue(np.isfinite(float(item)), f"Non-finite list item {k}[{idx}]={item}")


class TestM7SpeakingHabit(unittest.TestCase):
    def test_zero_neural_imports_ast(self) -> None:
        mod_path = Path(__file__).resolve().parents[1] / "clone" / "speaking_habit.py"
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        bad: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".", 1)[0] in FORBIDDEN_TOP_LEVEL:
                        bad.append(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module.split(".", 1)[0] in FORBIDDEN_TOP_LEVEL:
                    bad.append(node.module)
        self.assertEqual(bad, [], f"Forbidden imports in speaking_habit.py: {bad}")

    def test_backward_compat_empty_and_partial_legacy_dict(self) -> None:
        for raw in ({}, None, {"f0_median_hz": 148.5}):
            p = SpeakingHabitProfile.from_dict(raw)
            _assert_profile_finite(self, p)
            self.assertEqual(len(p.bap6_f0_slope), N_BAP)
            self.assertEqual(p.ml_weights_mb, 0.0)
            if raw and "f0_median_hz" in raw:
                self.assertAlmostEqual(p.f0_median_hz, 148.5, places=3)

        corrupt = SpeakingHabitProfile.from_dict(
            {
                "syllables_per_sec": None,
                "f0_iqr_st": float("nan"),
                "phrase_declin_st_per_s": float("inf"),
                "bap6_f0_slope": [0.15, float("nan")],
            }
        )
        _assert_profile_finite(self, corrupt)
        self.assertEqual(len(corrupt.bap6_f0_slope), N_BAP)
        self.assertAlmostEqual(corrupt.bap6_f0_slope[0], 0.15, places=4)
        self.assertEqual(corrupt.bap6_f0_slope[1], 0.0)

    def test_3_clip_vs_12_clip_stability_and_json_roundtrip(self) -> None:
        from exp_20_pybot_larynx.multilingual.renderer import synthesize_multilingual_native

        clips_12 = [
            synthesize_multilingual_native(txt, seed=100 + idx)[0]
            for idx, txt in enumerate(_TEST_SENTENCES_12)
        ]
        h3 = extract_speaking_habit(clips_12[:3], sr=SR)
        h12 = extract_speaking_habit(clips_12, sr=SR)

        _assert_profile_finite(self, h3)
        _assert_profile_finite(self, h12)
        self.assertEqual(h3.n_clips, 3)
        self.assertEqual(h12.n_clips, 12)
        self.assertGreater(h3.total_voiced_s, 1.5)
        self.assertGreater(h12.total_voiced_s, h3.total_voiced_s * 2.5)

        # Stability across 3 vs 12 clips from the same speaker
        self.assertLess(abs(h3.syllables_per_sec - h12.syllables_per_sec), 1.0)
        self.assertLess(abs(12.0 * np.log2(h3.f0_median_hz / h12.f0_median_hz)), 1.5)
        self.assertLess(abs(h3.f0_iqr_st - h12.f0_iqr_st), 2.0)
        self.assertLess(abs(h3.unvoiced_fricative_centroid_hz - h12.unvoiced_fricative_centroid_hz), 1200.0)
        self.assertLessEqual(h12.voiced_run_ms_p25, h12.voiced_run_ms_p50)
        self.assertLessEqual(h12.voiced_run_ms_p50, h12.voiced_run_ms_p75)
        self.assertLessEqual(h12.df0_dt_p50_st_per_s, h12.df0_dt_p90_st_per_s)

        # JSON roundtrip (both verbose and compact formats)
        raw_json = h12.to_json()
        parsed = json.loads(raw_json)
        self.assertEqual(parsed["ml_weights_mb"], 0.0)
        reloaded = SpeakingHabitProfile.from_json(raw_json)
        self.assertEqual(reloaded.to_dict(), h12.to_dict())

        compact = h12.to_compact_dict()
        compact_json = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
        self.assertLess(len(compact_json.encode("utf-8")), 250)
        reloaded_compact = SpeakingHabitProfile.from_dict(compact)
        for k, v in h12.to_dict().items():
            rv = reloaded_compact.to_dict()[k]
            if isinstance(v, list):
                for a, b in zip(v, rv):
                    self.assertAlmostEqual(a, b, places=3)
            elif isinstance(v, float):
                self.assertAlmostEqual(v, rv, delta=0.11 if abs(v) > 15.0 else 2e-3)
            else:
                self.assertEqual(v, rv)
        overridden = SpeakingHabitProfile.from_dict({**compact, "syllables_per_sec": 3.5})
        self.assertAlmostEqual(overridden.syllables_per_sec, 3.5, places=4)

    def test_language_elasticity_guardrails_zh_ja_ko(self) -> None:
        src = SpeakingHabitProfile(
            syllables_per_sec=4.2,
            pause_ms_p50=180.0,
            pause_ratio=0.08,
            f0_iqr_st=4.0,
            phrase_declin_st_per_s=-1.0,
            onset_lift_st=0.4,
            final_offset_st=-1.0,
        )
        extreme_tgt = SpeakingHabitProfile(
            syllables_per_sec=8.8,
            pause_ms_p50=45.0,
            pause_ratio=0.01,
            f0_iqr_st=13.0,
            phrase_declin_st_per_s=-7.5,
            onset_lift_st=5.5,
            final_offset_st=-5.5,
        )

        # Mandarin (zh): tone 2 rise & tone 4 fall must never invert
        zh_fe = MandarinFrontend()
        zh_evs, zh_f0, zh_voi = zh_fe.plan_run("明天必须出发，大家准备好了吗？", base_f0_hz=210.0, seed=71)
        zh_plan = apply_habit_to_plan(
            src, extreme_tgt, lang="zh", strength=1.0, f0_hz=zh_f0, voiced=zh_voi, events=zh_evs
        )
        self.assertTrue(zh_plan["guardrail_clamped"])
        self.assertLessEqual(zh_plan["speed_scale"], 1.20)
        self.assertGreaterEqual(zh_plan["pause_scale"], 0.65)
        self.assertLessEqual(zh_plan["f0_range_ratio"], 1.38)
        zh_out_f0 = zh_plan["f0_hz"]
        self.assertIsNotNone(zh_out_f0)
        self.assertTrue(np.all(np.isfinite(zh_out_f0)))
        for ev in zh_evs:
            if ev.is_pause or not ev.is_vowel:
                continue
            vm = zh_voi[ev.start_fr : ev.end_fr] & (zh_f0[ev.start_fr : ev.end_fr] > 40.0)
            idx = ev.start_fr + np.flatnonzero(vm)
            if idx.size >= 4:
                k = max(2, idx.size // 3)
                d_in = float(np.median(zh_f0[idx[-k:]]) - np.median(zh_f0[idx[:k]]))
                d_out = float(np.median(zh_out_f0[idx[-k:]]) - np.median(zh_out_f0[idx[:k]]))
                if abs(d_in) > 8.0:
                    self.assertGreater(d_in * d_out, 0.0, f"zh tone inverted on {ev.ipa}: {d_in} -> {d_out}")

        # Japanese (ja): pitch-accent H->L drop must never invert
        if is_ja_frontend_ready():
            ja_fe = JapaneseFrontend()
            ja_evs, ja_f0, ja_voi = ja_fe.plan_run("あめがふっています。", base_f0_hz=200.0, seed=72)
        else:
            ja_f0 = np.concatenate([np.full(24, 240.0), np.full(24, 175.0), np.full(24, 165.0)])
            ja_voi = np.ones(72, dtype=bool)
            ja_evs = [
                PhoneEvent(ipa="a", allophone="a", lang="ja", phone_key="ja:a", prosody_tag=2, start_fr=0, end_fr=24, is_vowel=True),
                PhoneEvent(ipa="m", allophone="m", lang="ja", phone_key="ja:m", prosody_tag=0, start_fr=24, end_fr=36, is_vowel=False),
                PhoneEvent(ipa="e", allophone="e", lang="ja", phone_key="ja:e", prosody_tag=0, start_fr=36, end_fr=72, is_vowel=True),
            ]
        ja_plan = apply_habit_to_plan(
            src, extreme_tgt, lang="ja", strength=1.0, f0_hz=ja_f0, voiced=ja_voi, events=ja_evs
        )
        self.assertTrue(ja_plan["guardrail_clamped"])
        self.assertLessEqual(ja_plan["speed_scale"], 1.18)
        ja_out_f0 = ja_plan["f0_hz"]
        self.assertTrue(np.all(np.isfinite(ja_out_f0)))
        for e0, e1 in zip(ja_evs, ja_evs[1:]):
            if e0.is_pause or e1.is_pause:
                continue
            m0_in = ja_f0[e0.start_fr : e0.end_fr][ja_voi[e0.start_fr : e0.end_fr]]
            m1_in = ja_f0[e1.start_fr : e1.end_fr][ja_voi[e1.start_fr : e1.end_fr]]
            m0_out = ja_out_f0[e0.start_fr : e0.end_fr][ja_voi[e0.start_fr : e0.end_fr]]
            m1_out = ja_out_f0[e1.start_fr : e1.end_fr][ja_voi[e1.start_fr : e1.end_fr]]
            if m0_in.size >= 2 and m1_in.size >= 2 and e0.prosody_tag >= 1 and e1.prosody_tag == 0:
                if float(np.median(m0_in) - np.median(m1_in)) > 10.0:
                    self.assertGreater(float(np.median(m0_out)), float(np.median(m1_out)))

        # Korean (ko): K-ToBI onset H vs L contrast must never invert
        if is_ko_frontend_ready():
            ko_fe = KoreanFrontend()
            ko_evs, ko_f0, ko_voi = ko_fe.plan_run("오늘은 날씨가 참 좋습니다.", base_f0_hz=200.0, seed=73)
            ko_plan = apply_habit_to_plan(
                src, extreme_tgt, lang="ko", strength=1.0, f0_hz=ko_f0, voiced=ko_voi, events=ko_evs
            )
            self.assertTrue(ko_plan["guardrail_clamped"])
            self.assertLessEqual(abs(ko_plan["onset_lift_delta_st"]), 0.80)
            ko_out_f0 = ko_plan["f0_hz"]
            vow_evs = [e for e in ko_evs if (not e.is_pause) and e.is_vowel]
            for e0, e1 in zip(vow_evs, vow_evs[1:]):
                a_in = ko_f0[e0.start_fr : e0.end_fr][ko_voi[e0.start_fr : e0.end_fr]]
                b_in = ko_f0[e1.start_fr : e1.end_fr][ko_voi[e1.start_fr : e1.end_fr]]
                a_out = ko_out_f0[e0.start_fr : e0.end_fr][ko_voi[e0.start_fr : e0.end_fr]]
                b_out = ko_out_f0[e1.start_fr : e1.end_fr][ko_voi[e1.start_fr : e1.end_fr]]
                if a_in.size >= 2 and b_in.size >= 2:
                    d_in = float(12.0 * np.log2(np.median(a_in) / np.median(b_in)))
                    d_out = float(12.0 * np.log2(np.median(a_out) / np.median(b_out)))
                    if abs(d_in) >= 0.7:
                        self.assertGreater(d_in * d_out, 0.0, f"ko K-ToBI contrast inverted: {d_in} -> {d_out}")

    def test_apply_habit_to_control_physical_modulation_and_synth(self) -> None:
        ctrl, meta = build_multilingual_native_utterance(
            "今天天气不错，我们下午去测试吧。",
            return_events=True,
            seed=301,
        )
        events = meta["events"]
        src_h = SpeakingHabitProfile(
            syllable_loudness_range_db=6.0,
            voiced_unvoiced_contrast_db=10.0,
            bap6_f0_slope=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            glottal_tilt_f0_slope_db_per_oct=0.0,
            phrase_final_creak_incidence=0.0,
            phrase_final_subharm_strength=0.0,
            unvoiced_fricative_centroid_hz=3600.0,
        )
        tgt_h = SpeakingHabitProfile(
            syllable_loudness_range_db=11.0,
            voiced_unvoiced_contrast_db=12.0,
            bap6_f0_slope=[-0.08, -0.15, -0.20, -0.22, -0.18, -0.15],
            glottal_tilt_f0_slope_db_per_oct=3.5,
            phrase_final_creak_incidence=0.75,
            phrase_final_subharm_strength=0.11,
            unvoiced_fricative_centroid_hz=5600.0,
        )

        out_ctrl, h_meta = apply_habit_to_control(ctrl, events, src_h, tgt_h, strength=0.80)
        self.assertTrue(h_meta["applied"])
        self.assertTrue(h_meta["bap6_f0_coupled"])
        self.assertTrue(h_meta["tilt_f0_coupled"])
        self.assertGreater(h_meta["loudness_range_scale"], 1.0)
        self.assertGreater(h_meta["recommended_subharm_strength"], 0.04)
        self.assertGreater(h_meta["uv_centroid_warp"], 1.05)

        # Verify F0-conditioned tilt & BAP direction on high vs low F0 frames
        vm = out_ctrl.voiced & (out_ctrl.f0_hz > 40.0)
        hi = vm & (out_ctrl.f0_hz > np.percentile(out_ctrl.f0_hz[vm], 75))
        lo = vm & (out_ctrl.f0_hz < np.percentile(out_ctrl.f0_hz[vm], 25))
        tilt_diff = (out_ctrl.glottal_tilt_db_per_oct[hi].mean() - ctrl.glottal_tilt_db_per_oct[hi].mean()) - (
            out_ctrl.glottal_tilt_db_per_oct[lo].mean() - ctrl.glottal_tilt_db_per_oct[lo].mean()
        )
        self.assertGreater(tilt_diff, 0.2)
        bap_diff = (out_ctrl.bap[hi, 2].mean() - ctrl.bap[hi, 2].mean()) - (
            out_ctrl.bap[lo, 2].mean() - ctrl.bap[lo, 2].mean()
        )
        self.assertLess(bap_diff, -0.005)

        # Verify unvoiced fricative centroid shifted upward
        freqs = np.fft.rfftfreq(N_FFT, 1.0 / SR)
        u_act = (~vm) & (np.max(ctrl.log_env, axis=1) > -12.5)
        if np.any(u_act):
            _, c_before = compute_uv_norm_and_centroids(ctrl.log_env[u_act], freqs)
            _, c_after = compute_uv_norm_and_centroids(out_ctrl.log_env[u_act], freqs)
            self.assertGreater(float(np.median(c_after)), float(np.median(c_before)))

        wav = synthesize_larynx_v2(
            out_ctrl,
            glottal_mode="dynamic_coherent",
            coherent_phasor=get_sf_coherent_phasor(),
            uv_level_boost_db=0.35,
            subharm_strength=float(h_meta["recommended_subharm_strength"]),
            seed=301,
        )
        san = check_wav_sanity(wav, SR, expected_sr=SR)
        self.assertTrue(san["ok"], f"Unexpected wav sanity issue: {san}")

    def test_edge_cases_zero_nan_inf(self) -> None:
        rng = np.random.default_rng(2026)

        # 1. Empty sequence
        _assert_profile_finite(self, extract_speaking_habit([], sr=SR))

        # 2. Silent clips
        _assert_profile_finite(self, extract_speaking_habit([np.zeros(SR), np.zeros(2400)], sr=SR))

        # 3. Very short clips (5 ms, 25 ms, 50 ms) with NaN/Inf contamination
        short_dirty = np.full(1200, 0.05, dtype=np.float64)
        short_dirty[10] = float("nan")
        short_dirty[20] = float("inf")
        _assert_profile_finite(
            self,
            extract_speaking_habit([np.zeros(120), rng.normal(0.0, 0.02, 600), short_dirty], sr=SR),
        )

        # 4. Unvoiced-only noise clips + non-24k sample rate resampling
        uv_noise = rng.normal(0.0, 0.08, int(1.2 * 16000))
        uv_prof = extract_speaking_habit([uv_noise], sr=16000)
        _assert_profile_finite(self, uv_prof)
        self.assertEqual(uv_prof.total_voiced_s, 0.0)

        # 5. Degenerate controls in apply_habit_to_plan / apply_habit_to_control
        src = SpeakingHabitProfile()
        tgt = SpeakingHabitProfile(syllables_per_sec=5.2, f0_iqr_st=6.0, unvoiced_fricative_centroid_hz=5200.0)

        empty_ctrl = LarynxControl(
            f0_hz=np.zeros(0),
            voiced=np.zeros(0, dtype=bool),
            log_env=np.zeros((0, N_BINS)),
            bap=np.zeros((0, N_BAP)),
        )
        c_emp, _ = apply_habit_to_control(empty_ctrl, [], src, tgt)
        self.assertEqual(len(c_emp.f0_hz), 0)

        uv_ctrl = LarynxControl(
            f0_hz=np.zeros(40),
            voiced=np.zeros(40, dtype=bool),
            log_env=np.full((40, N_BINS), -4.0),
            bap=np.full((40, N_BAP), 0.98),
        )
        uv_ctrl.log_env[0, 0] = float("nan")
        uv_ctrl.log_env[1, 1] = 500.0
        c_uv, m_uv = apply_habit_to_control(uv_ctrl, None, src, tgt, strength=0.65)
        self.assertTrue(np.all(np.isfinite(c_uv.log_env)))
        self.assertTrue(np.all(np.isfinite(c_uv.bap)))
        self.assertTrue(np.all(np.isfinite(c_uv.f0_hz)))
        self.assertEqual(m_uv["creak_frames"], 0)

        p_empty = apply_habit_to_plan(src, tgt, lang="zh", f0_hz=np.zeros(0), voiced=np.zeros(0, dtype=bool))
        self.assertEqual(len(p_empty["f0_hz"]), 0)

    def test_profile_and_renderer_integration_invariance_and_multilang(self) -> None:
        clips = [synthesize_multilingual_native(s, seed=210 + i)[0] for i, s in enumerate(_TEST_SENTENCES_12[:3])]
        prof = extract_clone_profile(clips, name="m7_int", profile_id="m7_int", orig_sr_hint=SR)
        self.assertIsInstance(prof.speaking_habit, dict)
        self.assertTrue(len(prof.speaking_habit) > 0)

        # Legacy JSON missing speaking_habit deserializes cleanly & falls back safely
        raw_doc = prof.to_dict()
        self.assertIn("s", raw_doc["speaking_habit"])
        self.assertIn("b", raw_doc["speaking_habit"])
        reloaded_prof = VoiceCloneProfile.from_json(prof.to_json())
        self.assertLess(
            len(json.dumps(raw_doc["speaking_habit"], ensure_ascii=False, separators=(",", ":")).encode("utf-8")),
            250,
        )
        self.assertEqual(prof.serialized_size_bytes(), reloaded_prof.serialized_size_bytes())
        h_orig = SpeakingHabitProfile.from_dict(prof.speaking_habit).to_dict()
        h_reloaded = SpeakingHabitProfile.from_dict(reloaded_prof.speaking_habit).to_dict()
        for k, v in h_orig.items():
            rv = h_reloaded[k]
            if isinstance(v, list):
                for a, b in zip(v, rv):
                    self.assertAlmostEqual(a, b, places=3)
            elif isinstance(v, float):
                self.assertAlmostEqual(v, rv, delta=0.11 if abs(v) > 15.0 else 2e-3)
            else:
                self.assertEqual(v, rv)
        raw_doc.pop("speaking_habit", None)
        legacy_prof = VoiceCloneProfile.from_json(json.dumps(raw_doc))
        self.assertEqual(legacy_prof.speaking_habit, {})
        legacy_habit = habit_from_voice_profile(legacy_prof)
        _assert_profile_finite(self, legacy_habit)
        self.assertAlmostEqual(legacy_habit.f0_median_hz, prof.f0_median_hz, places=1)

        # Give profile a distinct speaking habit to verify habit_strength=0.0 vs 0.65
        from dataclasses import replace as dc_replace

        distinct_habit = SpeakingHabitProfile.from_dict(
            {
                **prof.speaking_habit,
                "syllables_per_sec": 3.5,
                "pause_ms_p50": 260.0,
                "f0_iqr_st": 6.4,
                "phrase_declin_st_per_s": -2.2,
                "bap6_f0_slope": [-0.06, -0.14, -0.18, -0.18, -0.15, -0.12],
                "glottal_tilt_f0_slope_db_per_oct": 2.8,
                "phrase_final_creak_incidence": 0.45,
                "phrase_final_subharm_strength": 0.08,
                "unvoiced_fricative_centroid_hz": 5200.0,
            }
        )
        tgt_prof = dc_replace(prof, speaking_habit=distinct_habit.to_dict())

        # Uncloned invariance & habit_strength=0.0 bit-exact invariance
        w_def, _, _ = synthesize_multilingual_native(
            "今天天气不错，Hello world.",
            seam_params=DEFAULT_SEAM_PARAMS,
            target_profile=tgt_prof,
            xling_clone=True,
            base_policy="auto",
            seed=501,
        )
        w_h0, _, m_h0 = synthesize_multilingual_native(
            "今天天气不错，Hello world.",
            seam_params=DEFAULT_SEAM_PARAMS,
            target_profile=tgt_prof,
            xling_clone=True,
            base_policy="auto",
            habit_strength=0.0,
            seed=501,
        )
        self.assertEqual(m_h0.get("habit_strength", 0.0), 0.0)
        self.assertEqual(float(np.max(np.abs(w_def - w_h0))), 0.0)

        # habit_strength=0.65 across zh, en, ja, ko
        prompts = [
            ("zh", "今天天气不错，我们出发吧。", "zh"),
            ("en", "Please check the acoustic configuration file.", "en"),
        ]
        if is_ja_frontend_ready():
            prompts.append(("ja", "[ja]今日はとてもいい天気ですね。[/ja]", "ja"))
        if is_ko_frontend_ready():
            prompts.append(("ko", "오늘은 날씨가 참 좋습니다.", "ko"))

        for idx_p, (lg, txt, enroll_lg) in enumerate(prompts):
            w_h, _, m_h = synthesize_multilingual_native(
                txt,
                seam_params=DEFAULT_SEAM_PARAMS,
                target_profile=tgt_prof,
                xling_clone=True,
                target_enroll_lang=enroll_lg,
                base_policy="auto",
                habit_strength=0.65,
                seed=600 + idx_p,
            )
            self.assertEqual(m_h["habit_strength"], 0.65)
            self.assertTrue(len(m_h["habit_plan"]) >= 1)
            san = check_wav_sanity(w_h, SR, expected_sr=SR)
            self.assertTrue(san["ok"], f"{lg} habit_strength=0.65 sanity failed: {san}")


if __name__ == "__main__":
    unittest.main()
