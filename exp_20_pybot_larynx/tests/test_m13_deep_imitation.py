"""Unit & integration tests for M13 deep ZH+EN prosody, duration elasticity, 10-quantile F0 CDF & glottal imitation (`0.0 MB` ML)."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import unittest

import numpy as np

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.clone.profile import extract_clone_profile
from exp_20_pybot_larynx.clone.speaking_habit import (
    SpeakingHabitProfile,
    apply_deep_habit_to_durations,
    apply_habit_to_control,
    apply_quantile_f0_cdf,
    extract_speaking_habit,
    habit_from_voice_profile,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_20_pybot_larynx.multilingual.renderer import synthesize_multilingual_native
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent
from exp_v5_eval.metrics import check_wav_sanity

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


def _make_ev(
    lang: str,
    ipa: str,
    start_fr: int,
    end_fr: int,
    *,
    is_pause: bool = False,
    is_vowel: bool = False,
    prosody_tag: int = 1,
    is_func_word: bool = False,
    is_phrase_final: bool = False,
) -> PhoneEvent:
    return PhoneEvent(
        lang=lang,
        ipa=ipa,
        allophone=ipa,
        phone_key=f"{lang}:{ipa}",
        start_fr=start_fr,
        end_fr=end_fr,
        prosody_tag=prosody_tag,
        is_pause=is_pause,
        is_vowel=is_vowel,
        is_func_word=is_func_word,
        is_phrase_final=is_phrase_final,
    )


class TestM13DeepImitation(unittest.TestCase):
    def test_zero_neural_imports_ast(self) -> None:
        mod_path = Path(__file__).resolve().parents[1] / "clone" / "speaking_habit.py"
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        bad = sorted(imported & _FORBIDDEN_NEURAL)
        self.assertEqual(bad, [], f"Forbidden imports in speaking_habit.py: {bad}")

    def test_v1_v2_backward_compat_and_json_budget(self) -> None:
        # Legacy v1 compact format (list "s") decodes seamlessly with monotone CDF & M13 fallbacks
        v1_compact = {
            "v": 1,
            "s": [
                3, 6.2, 7.5, 4.8, 120.0, 220.0, 380.0, 40.0, 80.0, 130.0,
                190.0, 340.0, 0.09, 2.1, 165.0, 5.1, 9.5, 29.0, -1.4, 0.7,
                -1.3, 0.2, -0.1, 8.1, 11.2, 210.0, 0.8, 0.2, 0.03, 4400.0,
            ],
            "b": [-0.02, -0.05, -0.06, -0.05, -0.04, -0.02],
        }
        p_v1 = SpeakingHabitProfile.from_dict(v1_compact)
        self.assertEqual(p_v1.n_clips, 3)
        self.assertAlmostEqual(p_v1.f0_median_hz, 165.0, places=2)
        self.assertEqual(len(p_v1.f0_cdf_q10_st), 10)
        for a, b in zip(p_v1.f0_cdf_q10_st[:-1], p_v1.f0_cdf_q10_st[1:]):
            self.assertLessEqual(a, b)
        self.assertAlmostEqual(p_v1.sonorant_obstruent_dur_ratio, 220.0 / 80.0, places=3)
        self.assertAlmostEqual(p_v1.unvoiced_aspiration_rel_db, -11.2, places=3)

        # v2 compact JSON stays well below 250 B (and < 320 B) and roundtrips M13 fields accurately
        p_v2 = SpeakingHabitProfile(
            version=2,
            n_clips=6,
            total_voiced_s=14.25,
            total_active_s=18.5,
            f0_median_hz=142.3,
            f0_iqr_st=5.8,
            sonorant_obstruent_dur_ratio=3.15,
            phrase_final_lengthening_ratio=1.42,
            syllable_npvi=58.4,
            f0_cdf_q10_st=[-5.1, -3.4, -2.2, -1.1, -0.2, 0.5, 1.4, 2.5, 3.9, 5.8],
            onset_f0_slope_st_per_s=4.5,
            final_f0_slope_st_per_s=-6.2,
            bap6_energy_slope=[-0.04, -0.09, -0.11, -0.08, -0.05, -0.03],
            glottal_openness_rd_proxy=0.78,
            unvoiced_aspiration_rel_db=-12.4,
        )
        c2 = p_v2.to_compact_dict()
        c2_json = json.dumps(c2, ensure_ascii=False, separators=(",", ":"))
        self.assertLess(len(c2_json.encode("utf-8")), 250)
        reloaded = SpeakingHabitProfile.from_dict(c2)
        self.assertEqual(reloaded.version, 2)
        self.assertAlmostEqual(reloaded.sonorant_obstruent_dur_ratio, 3.15, places=3)
        self.assertAlmostEqual(reloaded.phrase_final_lengthening_ratio, 1.42, places=3)
        self.assertAlmostEqual(reloaded.syllable_npvi, 58.4, places=1)
        self.assertAlmostEqual(reloaded.onset_f0_slope_st_per_s, 4.5, places=2)
        self.assertAlmostEqual(reloaded.final_f0_slope_st_per_s, -6.2, places=2)
        self.assertAlmostEqual(reloaded.glottal_openness_rd_proxy, 0.78, places=3)
        self.assertAlmostEqual(reloaded.unvoiced_aspiration_rel_db, -12.4, places=2)
        for q_a, q_b in zip(p_v2.f0_cdf_q10_st, reloaded.f0_cdf_q10_st):
            self.assertAlmostEqual(q_a, q_b, places=2)
        for be_a, be_b in zip(p_v2.bap6_energy_slope, reloaded.bap6_energy_slope):
            self.assertAlmostEqual(be_a, be_b, places=3)

        # Single-clip VoiceCloneProfile stays under 8192 B JSON budget
        t = np.arange(int(2.2 * SR), dtype=np.float64) / float(SR)
        sig = 0.35 * np.sin(2.0 * np.pi * 120.0 * t) * (0.6 + 0.35 * np.sin(2.0 * np.pi * 2.5 * t))
        prof = extract_clone_profile([sig], name="BudgetTest", profile_id="budget_m13")
        self.assertLess(prof.serialized_size_bytes(), 8192)
        h_resolved = habit_from_voice_profile(prof)
        self.assertEqual(len(h_resolved.f0_cdf_q10_st), 10)

    def test_extraction_m13_rhythm_cdf_glottal_fields(self) -> None:
        sentences = [
            "今天天气不错，我们去公园散步吧。",
            "Please double check the output configuration carefully.",
            "机器学习模型通常需要很大计算开销。",
            "Morning sunlight drifted across the quiet river.",
        ]
        clips = [synthesize_multilingual_native(s, seed=400 + i)[0] for i, s in enumerate(sentences)]
        h = extract_speaking_habit(clips, sr=SR)
        self.assertEqual(h.version, 2)
        self.assertEqual(h.n_clips, 4)
        self.assertTrue(0.8 <= h.sonorant_obstruent_dur_ratio <= 7.0)
        self.assertTrue(0.85 <= h.phrase_final_lengthening_ratio <= 2.20)
        self.assertTrue(10.0 <= h.syllable_npvi <= 95.0)
        self.assertEqual(len(h.f0_cdf_q10_st), 10)
        self.assertLess(h.f0_cdf_q10_st[0], 0.0)
        self.assertGreater(h.f0_cdf_q10_st[-1], 0.0)
        for a, b in zip(h.f0_cdf_q10_st[:-1], h.f0_cdf_q10_st[1:]):
            self.assertLess(a, b)
        self.assertTrue(0.55 <= h.glottal_openness_rd_proxy <= 1.85)
        self.assertTrue(-28.0 <= h.unvoiced_aspiration_rel_db <= 0.0)
        self.assertEqual(len(h.bap6_energy_slope), N_BAP)
        self.assertTrue(np.all(np.isfinite(h.bap6_energy_slope)))

    def test_deep_habit_durations_elasticity_and_phrase_final_lengthening(self) -> None:
        events = [
            _make_ev("en", "p", 0, 12, is_vowel=False, prosody_tag=2),
            _make_ev("en", "ɑ", 12, 34, is_vowel=True, prosody_tag=2),
            _make_ev("en", "ð", 34, 46, is_vowel=False, prosody_tag=0, is_func_word=True),
            _make_ev("en", "ə", 46, 62, is_vowel=True, prosody_tag=0, is_func_word=True),
            _make_ev("en", "t", 62, 74, is_vowel=False, prosody_tag=1),
            _make_ev("en", "i", 74, 96, is_vowel=True, prosody_tag=1, is_phrase_final=True),
            _make_ev("en", "sil", 96, 136, is_pause=True),
        ]
        src = SpeakingHabitProfile(
            syllables_per_sec=4.2,
            sonorant_obstruent_dur_ratio=2.0,
            phrase_final_lengthening_ratio=1.10,
            syllable_npvi=35.0,
        )
        tgt = SpeakingHabitProfile(
            syllables_per_sec=4.2,
            sonorant_obstruent_dur_ratio=3.8,
            phrase_final_lengthening_ratio=1.65,
            syllable_npvi=70.0,
        )

        # strength=0.0 is an exact no-op
        ev_0, m_0 = apply_deep_habit_to_durations(events, src, tgt, lang="en", strength=0.0)
        self.assertFalse(m_0["applied"])
        self.assertEqual([e.end_fr - e.start_fr for e in ev_0], [e.end_fr - e.start_fr for e in events])

        ev_new, m_new = apply_deep_habit_to_durations(events, src, tgt, lang="en", strength=0.80)
        self.assertTrue(m_new["applied"])
        self.assertGreater(m_new["sonorant_obstruent_scale"], 1.05)
        self.assertGreater(m_new["phrase_final_lengthening_scale"], 1.15)
        # Contiguous frame consistency & minimum non-collapse bounds
        cursor = 0
        for e in ev_new:
            self.assertEqual(e.start_fr, cursor)
            self.assertGreaterEqual(e.end_fr - e.start_fr, 2)
            cursor = e.end_fr
        # Stressed/final vowels lengthen relative to initial obstruent
        v_stressed_ratio = (ev_new[1].end_fr - ev_new[1].start_fr) / (events[1].end_fr - events[1].start_fr)
        obs_ratio = (ev_new[0].end_fr - ev_new[0].start_fr) / (events[0].end_fr - events[0].start_fr)
        self.assertGreater(v_stressed_ratio, obs_ratio)
        v_fin_ratio = (ev_new[5].end_fr - ev_new[5].start_fr) / (events[5].end_fr - events[5].start_fr)
        v_unstr_ratio = (ev_new[3].end_fr - ev_new[3].start_fr) / (events[3].end_fr - events[3].start_fr)
        self.assertGreater(v_fin_ratio, v_unstr_ratio)

    def test_quantile_f0_cdf_monotonic_and_zh_en_tone_stress_safety(self) -> None:
        src = SpeakingHabitProfile(
            f0_iqr_st=3.0,
            f0_cdf_q10_st=[-2.8, -2.0, -1.4, -0.8, -0.3, 0.2, 0.8, 1.5, 2.2, 3.0],
            onset_f0_slope_st_per_s=0.0,
            final_f0_slope_st_per_s=-1.0,
        )
        # Target speaker with skewed, wider distribution & falling tail
        tgt = SpeakingHabitProfile(
            f0_iqr_st=6.2,
            f0_cdf_q10_st=[-5.8, -4.2, -3.0, -1.8, -0.5, 0.4, 1.5, 2.9, 4.4, 6.2],
            onset_f0_slope_st_per_s=6.0,
            final_f0_slope_st_per_s=-8.0,
        )

        # 1. Pure monotonic contour expansion
        n_fr = 80
        ramp_st = np.linspace(-3.0, 3.0, n_fr)
        f0_ramp = 200.0 * np.exp2(ramp_st / 12.0)
        voi_ramp = np.ones(n_fr, dtype=bool)
        f0_cdf, meta_cdf = apply_quantile_f0_cdf(
            f0_ramp,
            voi_ramp,
            src,
            SpeakingHabitProfile(**{**tgt.to_dict(), "onset_f0_slope_st_per_s": 0.0, "final_f0_slope_st_per_s": -1.0}),
            lang="en",
            strength=0.80,
            preserve_median=True,
        )
        self.assertTrue(meta_cdf["applied"])
        self.assertTrue(np.all(np.diff(f0_cdf) > 0.0))
        iqr_in = float(np.percentile(12.0 * np.log2(f0_ramp / 200.0), 75) - np.percentile(12.0 * np.log2(f0_ramp / 200.0), 25))
        iqr_out = float(np.percentile(12.0 * np.log2(f0_cdf / 200.0), 75) - np.percentile(12.0 * np.log2(f0_cdf / 200.0), 25))
        self.assertGreater(iqr_out, iqr_in + 0.8)

        # 2. ZH 4-tone safety (rising Tone 2 & falling Tone 4 must NEVER invert)
        zh_events = [
            _make_ev("zh", "m", 0, 12, is_vowel=False, prosody_tag=2),
            _make_ev("zh", "a", 12, 42, is_vowel=True, prosody_tag=2),  # T2 rising
            _make_ev("zh", "l", 42, 54, is_vowel=False, prosody_tag=4),
            _make_ev("zh", "u", 54, 84, is_vowel=True, prosody_tag=4),  # T4 falling
        ]
        f0_zh = np.full(84, 200.0, dtype=np.float64)
        f0_zh[12:42] = 185.0 * np.exp2(np.linspace(-1.5, 2.8, 30) / 12.0)
        f0_zh[54:84] = 215.0 * np.exp2(np.linspace(2.6, -2.6, 30) / 12.0)
        voi_zh = np.ones(84, dtype=bool)
        extreme_slope_tgt = SpeakingHabitProfile(
            f0_cdf_q10_st=[-6.5, -4.8, -3.4, -2.0, -0.6, 0.5, 1.8, 3.2, 4.8, 6.8],
            onset_f0_slope_st_per_s=-20.0,
            final_f0_slope_st_per_s=15.0,
        )
        f0_zh_new, _ = apply_quantile_f0_cdf(f0_zh, voi_zh, src, extreme_slope_tgt, lang="zh", strength=1.0, events=zh_events)
        self.assertGreater(float(np.median(f0_zh_new[32:42])), float(np.median(f0_zh_new[12:22])))
        self.assertLess(float(np.median(f0_zh_new[74:84])), float(np.median(f0_zh_new[54:64])))

        # 3. EN lexical stress prominence (primary stress prosody_tag=2 stays above unstressed prosody_tag=0)
        en_events = [
            _make_ev("en", "k", 0, 10, is_vowel=False, prosody_tag=2),
            _make_ev("en", "ɑ", 10, 36, is_vowel=True, prosody_tag=2),  # stressed
            _make_ev("en", "n", 36, 46, is_vowel=False, prosody_tag=0),
            _make_ev("en", "ə", 46, 68, is_vowel=True, prosody_tag=0, is_func_word=True),  # unstressed
        ]
        f0_en = np.full(68, 180.0, dtype=np.float64)
        f0_en[10:36] = 210.0
        f0_en[46:68] = 165.0
        voi_en = np.ones(68, dtype=bool)
        f0_en_new, _ = apply_quantile_f0_cdf(f0_en, voi_en, src, extreme_slope_tgt, lang="en", strength=1.0, events=en_events)
        self.assertGreater(float(np.median(f0_en_new[10:36])), float(np.median(f0_en_new[46:68])))

    def test_apply_habit_to_control_deep_mode_invariance_and_physics(self) -> None:
        n_fr = 90
        f0 = np.linspace(170.0, 220.0, n_fr)
        f0[:12] = 0.0
        f0[42:52] = 0.0
        voi = f0 > 40.0
        freqs = np.linspace(0.0, 1.0, N_BINS)
        env = np.repeat((-2.8 - 2.2 * freqs)[None, :], n_fr, axis=0)
        env[voi] += 0.28 * np.sin(np.linspace(0.0, 4.0 * np.pi, np.sum(voi)))[:, None]
        env[~voi] = -5.2
        ctrl = LarynxControl(
            f0_hz=f0,
            voiced=voi,
            log_env=env,
            bap=np.full((n_fr, N_BAP), 0.14),
            glottal_tilt_db_per_oct=np.zeros(n_fr),
            jitter_frac=np.full(n_fr, 0.006),
            shimmer_frac=np.full(n_fr, 0.035),
            n_samples=n_fr * HOP,
            rd=np.ones(n_fr),
        )
        src = SpeakingHabitProfile()
        tgt = SpeakingHabitProfile(
            f0_cdf_q10_st=[-5.2, -3.8, -2.5, -1.4, -0.4, 0.4, 1.4, 2.6, 4.0, 5.6],
            bap6_f0_slope=[-0.05, -0.10, -0.12, -0.10, -0.08, -0.05],
            bap6_energy_slope=[-0.04, -0.08, -0.10, -0.08, -0.05, -0.03],
            glottal_openness_rd_proxy=0.72,
            unvoiced_aspiration_rel_db=-14.0,
        )

        # Bit-exact M7 invariance when deep_mode=False
        c_m7_a, m_m7_a = apply_habit_to_control(ctrl, None, src, tgt, strength=0.65)
        c_m7_b, m_m7_b = apply_habit_to_control(ctrl, None, src, tgt, strength=0.65, deep_mode=False)
        self.assertEqual(float(np.max(np.abs(c_m7_a.log_env - c_m7_b.log_env))), 0.0)
        self.assertEqual(float(np.max(np.abs(c_m7_a.bap - c_m7_b.bap))), 0.0)
        self.assertEqual(float(np.max(np.abs(c_m7_a.f0_hz - c_m7_b.f0_hz))), 0.0)
        self.assertEqual(m_m7_a, m_m7_b)
        self.assertNotIn("deep_mode", m_m7_a)

        # M13 deep_mode=True modulates F0 CDF, energy-coupled BAP, Rd openness, UV aspiration, and stays finite
        c_deep, m_deep = apply_habit_to_control(ctrl, None, src, tgt, strength=0.65, deep_mode=True, lang="en")
        self.assertTrue(m_deep.get("deep_mode"))
        self.assertTrue(m_deep.get("f0_cdf_applied"))
        self.assertTrue(m_deep.get("bap6_energy_coupled"))
        self.assertLess(float(np.mean(c_deep.rd[voi])), float(np.mean(c_m7_a.rd[voi])))
        self.assertLess(float(np.mean(c_deep.log_env[~voi])), float(np.mean(c_m7_a.log_env[~voi])))

        wav = synthesize_larynx_v2(c_deep, glottal_mode="dynamic_coherent", seed=123)
        self.assertTrue(np.all(np.isfinite(wav)))
        self.assertTrue(check_wav_sanity(wav, SR, expected_sr=SR)["ok"])

    def test_renderer_deep_habit_e2e_zh_en_and_ja_ko_isolation(self) -> None:
        from dataclasses import replace as dc_replace
        from exp_20_pybot_larynx.clone.profile import load_base_male_speaker_profile, load_base_speaker_profile

        base_prof = load_base_male_speaker_profile() or load_base_speaker_profile()
        distinct_h = SpeakingHabitProfile(
            version=2,
            syllables_per_sec=3.6,
            f0_median_hz=float(base_prof.f0_median_hz),
            f0_iqr_st=6.2,
            sonorant_obstruent_dur_ratio=3.5,
            phrase_final_lengthening_ratio=1.55,
            syllable_npvi=65.0,
            f0_cdf_q10_st=[-5.6, -4.0, -2.8, -1.6, -0.5, 0.4, 1.5, 2.8, 4.2, 6.0],
            onset_f0_slope_st_per_s=5.0,
            final_f0_slope_st_per_s=-7.5,
            bap6_f0_slope=[-0.04, -0.09, -0.12, -0.11, -0.08, -0.05],
            bap6_energy_slope=[-0.04, -0.08, -0.10, -0.07, -0.05, -0.03],
            glottal_openness_rd_proxy=0.75,
            unvoiced_aspiration_rel_db=-13.5,
        )
        tgt_prof = dc_replace(base_prof, speaking_habit=distinct_h.to_dict())

        cases = [
            ("zh", "今天天气不错，我们去公园散步吧。"),
            ("en", "Please open the configuration file."),
            ("zh_en", "这个 API 的 latency 明显降低了。"),
            ("ja", "[lang:ja]今日はいい天気ですね。[/lang]"),
            ("ko", "[lang:ko]오늘 날씨가 정말 좋네요.[/lang]"),
        ]
        for label, prompt in cases:
            w_def, _, _ = synthesize_multilingual_native(
                prompt,
                target_profile=tgt_prof,
                xling_clone=True,
                base_policy="auto",
                habit_strength=0.35,
                seed=612,
            )
            w_off, _, m_off = synthesize_multilingual_native(
                prompt,
                target_profile=tgt_prof,
                xling_clone=True,
                base_policy="auto",
                habit_strength=0.35,
                deep_habit=False,
                seed=612,
            )
            self.assertFalse(m_off.get("deep_habit", False))
            self.assertEqual(float(np.max(np.abs(w_def - w_off))), 0.0)

            w_on, _, m_on = synthesize_multilingual_native(
                prompt,
                target_profile=tgt_prof,
                xling_clone=True,
                base_policy="auto",
                habit_strength=0.35,
                deep_habit=True,
                seed=612,
            )
            self.assertTrue(np.all(np.isfinite(w_on)))
            self.assertTrue(check_wav_sanity(w_on, SR, expected_sr=SR)["ok"])

            if label in ("ja", "ko"):
                self.assertEqual(len(w_on), len(w_off), f"{label} duration perturbed by deep_habit!")
                self.assertEqual(float(np.max(np.abs(w_on - w_off))), 0.0, f"{label} perturbed by deep_habit!")
            else:
                self.assertTrue(m_on.get("deep_habit"))
                changed = (len(w_on) != len(w_off)) or (float(np.max(np.abs(w_on - w_off))) > 1e-4)
                self.assertTrue(changed, f"{label} did not activate deep_habit")


if __name__ == "__main__":
    unittest.main()
