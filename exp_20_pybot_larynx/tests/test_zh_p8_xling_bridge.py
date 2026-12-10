"""Track X1 Bilingual ZH+EN Stage P8 Bridge integration, isolation, and invariant tests."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import REPO_ROOT, SR
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile, extract_clone_profile_from_wavs
from exp_20_pybot_larynx.clone.xling_profile import apply_xling_clone_to_control
from exp_20_pybot_larynx.clone.zh_p7_runtime import ZH_P7_BANKS, _AW2, enroll_zh_p7_speaker
from exp_20_pybot_larynx.clone.zh_p8_xling_bridge import (
    apply_xling_zh_en_p8_bridge,
    get_bilingual_base_src_stats,
    is_zh_en_codeswitch,
)
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_20_pybot_larynx.multilingual.renderer import (
    build_multilingual_native_utterance,
    synthesize_multilingual_native,
)
from exp_20_pybot_larynx.multilingual.schema import get_language_frontend
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine


def _voiced_f0_median(wav: np.ndarray) -> float:
    _, f0, v, _ = analyze_true_harmonic_env(np.asarray(wav, dtype=np.float64), sr=SR)
    vm = np.asarray(v, dtype=bool) & (np.asarray(f0, dtype=np.float64) > 40.0)
    return float(np.median(f0[vm])) if np.any(vm) else 0.0


def _load_or_synth_ref_wav_bytes(eng: LarynxStudioEngine) -> bytes:
    """Use `SSB00730001.wav` when present; otherwise synthesize a deterministic ~2s `male_mature` reference."""
    sample_p = REPO_ROOT / "legacy" / "exp_v8_data" / "corpus" / "zh" / "SSB0073" / "SSB00730001.wav"
    if sample_p.is_file():
        return sample_p.read_bytes()
    rec = eng.synthesize_segment(
        "今天天气真不错，欢迎使用赛博声带测试零权重语音克隆系统。",
        {
            "engine_mode": "multilingual_s13",
            "quality_tier": "realtime",
            "base_voice_policy": "male_mature",
            "speed": 0.90,
            "seed": 2026,
        },
    )
    return rec.wav_bytes


def _load_or_synth_ref_profile(eng: LarynxStudioEngine, tmp_path: Path) -> VoiceCloneProfile:
    wav_bytes = _load_or_synth_ref_wav_bytes(eng)
    wav_p = tmp_path / "x1_ref.wav"
    wav_p.write_bytes(wav_bytes)
    wav, _ = sf.read(wav_p, dtype="float64")
    prof = extract_clone_profile_from_wavs([wav_p], name="X1Ref", profile_id="x1_ref_prof")
    prof.p7_data = enroll_zh_p7_speaker([wav], prof)
    return prof


class TestZhP8XlingBridge(unittest.TestCase):
    def test_trigger_and_isolation_matrix(self) -> None:
        self.assertTrue(is_zh_en_codeswitch("今天用 PyBot 测试 welcome to Beijing。"))
        self.assertTrue(is_zh_en_codeswitch("[sad]我们去 review 这个 pull request。"))
        self.assertFalse(is_zh_en_codeswitch("今天天气真不错。"))
        self.assertFalse(is_zh_en_codeswitch("Good morning everyone."))
        self.assertFalse(is_zh_en_codeswitch("[ja]こんにちは[/ja] PyBot"))
        self.assertFalse(is_zh_en_codeswitch("[lang:ko]안녕하세요 PyBot"))
        self.assertFalse(is_zh_en_codeswitch("こんにちは PyBot"))
        self.assertFalse(is_zh_en_codeswitch("안녕하세요 PyBot"))
        self.assertTrue(is_zh_en_codeswitch("", runs_override=[("zh", "今天"), ("en", "PyBot")]))
        self.assertFalse(is_zh_en_codeswitch("", runs_override=[("zh", "今天"), ("ja", "テスト")]))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            eng = LarynxStudioEngine(default_save_dir=tmp_path / "out", clone_dir=tmp_path / "clones")
            eng.ensure_ready()
            prof = _load_or_synth_ref_profile(eng, tmp_path)

            mix_txt = "今天用 PyBot 测试 welcome to Beijing。"

            # 1) Bilingual ZH+EN under p8_full -> bridge activates while keeping kb_variant & zh_p7_bank contract
            y_on, ctrl_on, m_on = synthesize_multilingual_native(
                mix_txt,
                base_policy="auto",
                target_profile=prof,
                xling_clone=True,
                quality_tier="realtime",
                zh_p7_preset="p8_full",
                seed=2026,
            )
            self.assertTrue(check_wav_sanity(y_on, SR, expected_sr=SR)["ok"])
            self.assertTrue(m_on.get("zh_p8_xling_bridge"))
            self.assertEqual(m_on["kb_variant"], "default")
            self.assertIsNone(m_on.get("zh_p7_bank"))
            self.assertEqual(m_on.get("zh_p7_preset"), "p8_full")
            self.assertIsNotNone(ctrl_on)

            # 2) Preset off / clean_traj -> bridge inactive
            for preset in ("off", "clean_traj"):
                y_p, _, m_p = synthesize_multilingual_native(
                    mix_txt,
                    base_policy="auto",
                    target_profile=prof,
                    xling_clone=True,
                    quality_tier="realtime",
                    zh_p7_preset=preset,
                    seed=2026,
                )
                self.assertTrue(check_wav_sanity(y_p, SR, expected_sr=SR)["ok"])
                self.assertFalse(m_p.get("zh_p8_xling_bridge", False), msg=preset)

            # 3) Pure ZH -> routed through P7/P8 ZH, NOT X1 bridge
            y_zh, _, m_zh = synthesize_multilingual_native(
                "今天天气真不错，测试中文克隆。",
                base_policy="auto",
                target_profile=prof,
                xling_clone=True,
                quality_tier="realtime",
                zh_p7_preset="p8_full",
                seed=2026,
            )
            self.assertTrue(check_wav_sanity(y_zh, SR, expected_sr=SR)["ok"])
            self.assertIn(m_zh.get("zh_p7_bank"), set(ZH_P7_BANKS))
            self.assertFalse(m_zh.get("zh_p8_xling_bridge", False))

            # 4) Pure EN -> male_en_p4/sf_en_p4 untouched
            y_en, _, m_en = synthesize_multilingual_native(
                "Good morning everyone, please proceed with the test.",
                base_policy="auto",
                target_profile=prof,
                xling_clone=True,
                quality_tier="hq",
                zh_p7_preset="p8_full",
                seed=2026,
            )
            self.assertTrue(check_wav_sanity(y_en, SR, expected_sr=SR)["ok"])
            self.assertIn(m_en["kb_variant"], {"male_en_p4", "sf_en_p4"})
            self.assertIsNone(m_en.get("zh_p7_bank"))
            self.assertFalse(m_en.get("zh_p8_xling_bridge", False))

            # 5) JA / KO -> bridge inactive (JA synthesis runs when optional pyopenjtalk frontend is installed)
            self.assertFalse(is_zh_en_codeswitch("こんにちは PyBot。"))
            self.assertFalse(is_zh_en_codeswitch("안녕하세요 PyBot."))
            jk_cases: list[str] = ["안녕하세요 PyBot."]
            if get_language_frontend("ja") is not None:
                jk_cases.insert(0, "こんにちは PyBot。")
            for jk_txt in jk_cases:
                y_jk, _, m_jk = synthesize_multilingual_native(
                    jk_txt,
                    base_policy="auto",
                    target_profile=prof,
                    xling_clone=True,
                    quality_tier="realtime",
                    zh_p7_preset="p8_full",
                    seed=2026,
                )
                self.assertTrue(check_wav_sanity(y_jk, SR, expected_sr=SR)["ok"])
                self.assertFalse(m_jk.get("zh_p8_xling_bridge", False), msg=jk_txt)

            # 6) Uncloned & multiregister policies -> bridge inactive
            _, _, m_un = synthesize_multilingual_native(
                mix_txt,
                base_policy="sf",
                target_profile=None,
                zh_p7_preset="p8_full",
                seed=2026,
            )
            self.assertFalse(m_un.get("zh_p8_xling_bridge", False))

            for mr_pol in ("auto_multiregister", "zhen_male_baritone"):
                y_mr, _, m_mr = synthesize_multilingual_native(
                    mix_txt,
                    base_policy=mr_pol,
                    target_profile=prof,
                    xling_clone=True,
                    zh_p7_preset="p8_full",
                    seed=2026,
                )
                self.assertTrue(check_wav_sanity(y_mr, SR, expected_sr=SR)["ok"])
                self.assertFalse(m_mr.get("zh_p8_xling_bridge", False), msg=mr_pol)

    def test_cross_lingual_continuity_and_stage_b_controls(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            eng = LarynxStudioEngine(default_save_dir=tmp_path / "out", clone_dir=tmp_path / "clones")
            eng.ensure_ready()
            prof = _load_or_synth_ref_profile(eng, tmp_path)
            with eng._clone_lock:
                eng._clone_profiles[prof.profile_id] = prof

            mix_txt = "我今天用 PyBot 测试 welcome to Shanghai，整体效果很自然。"
            wav_on, ctrl_on, m_on = synthesize_multilingual_native(
                mix_txt,
                base_policy="auto",
                target_profile=prof,
                xling_clone=True,
                quality_tier="realtime",
                zh_p7_preset="p8_full",
                return_events=True,
                seed=2026,
            )
            self.assertTrue(check_wav_sanity(wav_on, SR, expected_sr=SR)["ok"])
            self.assertTrue(m_on.get("zh_p8_xling_bridge"))

            n_fr = len(ctrl_on.f0_hz)
            zh_m = np.zeros(n_fr, dtype=bool)
            en_m = np.zeros(n_fr, dtype=bool)
            for ev in m_on["events"]:
                if getattr(ev, "is_pause", False):
                    continue
                a = max(0, int(ev.start_fr))
                b = min(n_fr, int(ev.end_fr))
                lg = str(getattr(ev, "lang", "")).strip().lower()
                if lg == "zh":
                    zh_m[a:b] = True
                elif lg == "en":
                    en_m[a:b] = True

            voi = np.asarray(ctrl_on.voiced, dtype=bool) & (np.asarray(ctrl_on.f0_hz, dtype=np.float64) > 40.0)
            zh_vf = zh_m & voi
            en_vf = en_m & voi
            self.assertTrue(np.any(zh_vf) and np.any(en_vf))

            f0_zh = float(np.median(ctrl_on.f0_hz[zh_vf]))
            f0_en = float(np.median(ctrl_on.f0_hz[en_vf]))
            f0_diff_st = abs(12.0 * np.log2(max(f0_zh, 40.0) / max(f0_en, 40.0)))
            self.assertLessEqual(f0_diff_st, 1.2, msg=f"f0_zh={f0_zh:.2f}, f0_en={f0_en:.2f}")

            aw_zh = np.sum(np.exp(2.0 * np.clip(ctrl_on.log_env[zh_vf], -16.0, 5.0)) * _AW2[None, :], axis=1)
            aw_en = np.sum(np.exp(2.0 * np.clip(ctrl_on.log_env[en_vf], -16.0, 5.0)) * _AW2[None, :], axis=1)
            aw_diff_db = abs(10.0 * np.log10(max(float(np.mean(aw_zh)), 1e-18) / max(float(np.mean(aw_en)), 1e-18)))
            self.assertLessEqual(aw_diff_db, 2.0, msg=f"aw_diff_db={aw_diff_db:.3f}")

            # Stage B controls via unpatched WebUI engine
            base_p = {
                "engine_mode": "multilingual_s13",
                "quality_tier": "realtime",
                "clone_profile_id": prof.profile_id,
                "imitation_strength": 0.90,
                "clone_f0": True,
                "clone_rate": False,
                "zh_p7_preset": "p8_full",
                "seed": 2026,
            }
            r_mid = eng.synthesize_segment(mix_txt, base_p)
            r_up = eng.synthesize_segment(mix_txt, {**base_p, "pitch_shift_st": 3.0})
            r_fast = eng.synthesize_segment(mix_txt, {**base_p, "speed": 1.25})
            r_slow = eng.synthesize_segment(mix_txt, {**base_p, "speed": 0.80})
            r_nof0 = eng.synthesize_segment(mix_txt, {**base_p, "clone_f0": False})
            r_zero = eng.synthesize_segment(mix_txt, {**base_p, "imitation_strength": 0.0})

            for r in (r_mid, r_up, r_fast, r_slow, r_nof0, r_zero):
                self.assertTrue(check_wav_sanity(r.samples, SR, expected_sr=SR)["ok"])

            shift_st = 12.0 * np.log2(max(_voiced_f0_median(r_up.samples), 40.0) / max(_voiced_f0_median(r_mid.samples), 40.0))
            self.assertGreater(shift_st, 2.2)
            self.assertLess(r_fast.duration_s, r_slow.duration_s * 0.80)
            self.assertNotEqual(r_nof0.wav_bytes, r_mid.wav_bytes)
            self.assertNotEqual(r_zero.wav_bytes, r_mid.wav_bytes)

    def test_direct_xling_bridge_invariants(self) -> None:
        src_stats_sf = get_bilingual_base_src_stats("sf")
        src_stats_m = get_bilingual_base_src_stats("male")
        self.assertEqual(len(src_stats_sf["h_voc"]), 513)
        self.assertEqual(len(src_stats_m["h_voc"]), 513)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            eng = LarynxStudioEngine(default_save_dir=tmp_path / "out", clone_dir=tmp_path / "clones")
            eng.ensure_ready()
            prof = _load_or_synth_ref_profile(eng, tmp_path)
            assert prof.p7_data is not None

            txt = "今天用 PyBot 测试 welcome to Beijing。"
            raw_ctrl, meta = build_multilingual_native_utterance(
                txt,
                base_policy="sf",
                seed=2026,
                return_events=True,
            )
            xling_ctrl, eff_c_ph, _ = apply_xling_clone_to_control(
                raw_ctrl,
                meta["events"],
                prof,
                strength=0.90,
                base_id="sf",
                quality_tier="realtime",
                clone_f0=True,
            )

            # 1) Exact identity at strength=0.0
            c0, ph0, m0, kw0 = apply_xling_zh_en_p8_bridge(
                raw_ctrl,
                xling_ctrl,
                meta["events"],
                prof.p7_data,
                prof,
                eff_c_ph,
                strength=0.0,
                clone_f0=True,
                base_id="sf",
            )
            self.assertFalse(m0["p8_xling_bridge"])
            np.testing.assert_allclose(c0.f0_hz, xling_ctrl.f0_hz)
            np.testing.assert_array_equal(c0.voiced, xling_ctrl.voiced)
            np.testing.assert_allclose(c0.log_env, xling_ctrl.log_env)
            np.testing.assert_allclose(c0.bap, xling_ctrl.bap)
            self.assertIs(ph0, eff_c_ph)
            self.assertIn("subharm_strength", kw0)

            # 2) Strict clone_f0=False F0/voiced invariance + finite outputs
            cnof0, ph_nf0, mnf0, kwnf0 = apply_xling_zh_en_p8_bridge(
                raw_ctrl,
                xling_ctrl,
                meta["events"],
                prof.p7_data,
                prof,
                eff_c_ph,
                strength=0.90,
                clone_f0=False,
                base_id="sf",
            )
            self.assertTrue(mnf0["p8_xling_bridge"])
            np.testing.assert_array_equal(cnof0.f0_hz, xling_ctrl.f0_hz)
            np.testing.assert_array_equal(cnof0.voiced, xling_ctrl.voiced)
            self.assertTrue(np.all(np.isfinite(cnof0.log_env)))
            self.assertTrue(np.all(np.isfinite(cnof0.bap)))
            self.assertGreater(float(np.max(np.abs(cnof0.log_env - xling_ctrl.log_env))), 1e-3)
            self.assertAlmostEqual(float(kwnf0["subharm_strength"]), 0.0, places=5)
            if ph_nf0 is not None:
                np.testing.assert_allclose(np.abs(ph_nf0), 1.0, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
