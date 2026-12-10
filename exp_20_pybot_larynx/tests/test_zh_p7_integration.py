"""Integration, Stage B controllability, and Phase 3.8 parity tests for production Stage P7."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile, extract_clone_profile_from_wavs
from exp_20_pybot_larynx.clone.zh_p7_runtime import (
    ZH_P7_BANKS,
    ZH_P7_DIR,
    enroll_zh_p7_speaker,
    is_zh_p7_ready,
    load_zh_p7_sidecar,
    p7_sidecar_path_for,
    save_zh_p7_sidecar,
    select_zh_p7_base,
)
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_20_pybot_larynx.multilingual.renderer import _is_pure_zh_utterance, synthesize_multilingual_native
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine


def _voiced_f0_median(wav: np.ndarray) -> float:
    _, f0, v, _ = analyze_true_harmonic_env(np.asarray(wav, dtype=np.float64), sr=SR)
    vm = np.asarray(v, dtype=bool) & (np.asarray(f0, dtype=np.float64) > 40.0)
    return float(np.median(f0[vm])) if np.any(vm) else 0.0


def _load_or_synth_ref_wav_bytes(eng: LarynxStudioEngine) -> bytes:
    """Use `SSB00730001.wav` when present; otherwise synthesize a deterministic male Studio ref."""
    sample_p = REPO_ROOT / "legacy" / "exp_v8_data" / "corpus" / "zh" / "SSB0073" / "SSB00730001.wav"
    if sample_p.is_file():
        return sample_p.read_bytes()
    rec = eng.synthesize_segment(
        "今天天气真不错，欢迎使用赛博声带测试零权重语音克隆系统。",
        {"preset_id": "male_mature", "speed": 0.92, "seed": 2026},
    )
    return rec.wav_bytes


class TestZhP7ProductionIntegration(unittest.TestCase):
    def test_zh_p7_assets_zero_pickle_and_ready(self) -> None:
        self.assertTrue(is_zh_p7_ready(), f"Stage P7 production assets missing under {ZH_P7_DIR}")
        npz_files = sorted(ZH_P7_DIR.glob("*.npz"))
        self.assertGreaterEqual(len(npz_files), 10)
        for p in npz_files:
            with np.load(p, allow_pickle=False) as d:
                bad = [k for k in d.files if str(d[k].dtype) == "object"]
                self.assertEqual(bad, [], f"Object dtype found in {p}: {bad}")

    def test_zh_p7_multiprototype_routing_and_policy_overrides(self) -> None:
        low_male = VoiceCloneProfile.from_json(
            (ZH_P7_DIR / "studio_zh_male_500_zh_profile.json").read_text(encoding="utf-8")
        )
        mid_male = VoiceCloneProfile.from_json(
            (ZH_P7_DIR / "f5_zh_male_v2_500_zh_profile.json").read_text(encoding="utf-8")
        )
        fem = VoiceCloneProfile.from_json(
            (ZH_P7_DIR / "f5_zh_female_500_zh_profile.json").read_text(encoding="utf-8")
        )

        self.assertEqual(select_zh_p7_base(low_male, base_policy="auto")["bank_name"], "studio_zh_male_500")
        self.assertEqual(select_zh_p7_base(mid_male, base_policy="auto")["bank_name"], "f5_zh_male_v2_500")
        self.assertEqual(select_zh_p7_base(fem, base_policy="auto")["bank_name"], "f5_zh_female_500")

        self.assertEqual(select_zh_p7_base(low_male, base_policy="female_sf")["bank_name"], "f5_zh_female_500")
        self.assertEqual(select_zh_p7_base(fem, base_policy="male_s16")["canon_base"], "male")
        self.assertIn(select_zh_p7_base(fem, base_policy="male_s16")["bank_name"], set(ZH_P7_BANKS))

    def test_is_pure_zh_utterance_module_helper(self) -> None:
        self.assertTrue(_is_pure_zh_utterance("今天天气真不错。"))
        self.assertTrue(_is_pure_zh_utterance("[warm]今天天气真不错。[sigh]"))
        self.assertFalse(_is_pure_zh_utterance("今天用 PyBot 测试。"))
        self.assertFalse(_is_pure_zh_utterance("Good morning."))
        self.assertFalse(_is_pure_zh_utterance("こんにちは。"))
        self.assertFalse(_is_pure_zh_utterance("안녕하세요。"))
        self.assertTrue(_is_pure_zh_utterance("ignored", [("zh", [("你", "n", "i3", "n", 10.0, 30.0)])]))
        self.assertFalse(
            _is_pure_zh_utterance(
                "ignored",
                [("zh", [("你", "n", "i3", "n", 10.0, 30.0)]), ("en", [("Hi", "HH AY1", False, 1.0, 1.0)])],
            )
        )

    def test_zh_p7_sidecar_roundtrip_and_webui_presets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            clone_dir = tmp_path / "clones"
            eng1 = LarynxStudioEngine(default_save_dir=tmp_path / "out", clone_dir=clone_dir)
            eng1.ensure_ready()
            ref_bytes = _load_or_synth_ref_wav_bytes(eng1)
            prof = eng1.extract_and_save_clone_profile(
                "SSB0073_P7",
                [ref_bytes],
                save_to_disk=True,
                profile_id="p7_test_ssb0073",
            )
            self.assertIsNotNone(prof.p7_data)
            sidecar_p = p7_sidecar_path_for(clone_dir / "p7_test_ssb0073.json")
            self.assertTrue(sidecar_p.is_file())
            with np.load(sidecar_p, allow_pickle=False) as d:
                bad = [k for k in d.files if str(d[k].dtype) == "object"]
                self.assertEqual(bad, [])

            eng2 = LarynxStudioEngine(default_save_dir=tmp_path / "out2", clone_dir=clone_dir)
            eng2.ensure_ready()
            st = eng2.status_dict()
            self.assertTrue(st["zh_p7_ready"])
            self.assertIn("clean_traj", st["zh_p7_presets"])
            prof_reloaded = eng2.get_clone_profile("p7_test_ssb0073")
            self.assertIsNotNone(prof_reloaded)
            assert prof_reloaded is not None
            self.assertIsNotNone(prof_reloaded.p7_data)
            self.assertTrue(prof_reloaded.summary_dict()["p7_ready"])

            recs = {}
            for preset in ("clean_traj", "natural_smooth_aw", "manifold_traj", "off"):
                rec = eng2.synthesize_segment(
                    "今天天气真不错，测试零权重语音克隆。",
                    {
                        "engine_mode": "multilingual_s13",
                        "quality_tier": "realtime",
                        "clone_profile_id": "p7_test_ssb0073",
                        "imitation_strength": 0.90,
                        "clone_f0": True,
                        "clone_rate": False,
                        "zh_p7_preset": preset,
                        "seed": 2026,
                    },
                )
                self.assertTrue(check_wav_sanity(rec.samples, SR, expected_sr=SR)["ok"], msg=preset)
                if preset != "off":
                    self.assertIn(rec.zh_p7_bank, set(ZH_P7_BANKS))
                    self.assertEqual(rec.zh_p7_preset, preset)
                else:
                    self.assertIsNone(rec.zh_p7_bank)
                recs[preset] = rec

            self.assertNotEqual(recs["clean_traj"].wav_bytes, recs["off"].wav_bytes)
            self.assertNotEqual(recs["clean_traj"].wav_bytes, recs["manifold_traj"].wav_bytes)

            self.assertTrue(eng2.delete_clone_profile("p7_test_ssb0073"))
            self.assertFalse(sidecar_p.exists())

    def test_zh_p7_unpatched_parity_with_phase38(self) -> None:
        prior_p = EXP_DIR / "samples" / "zh_nat_p7" / "p7_eigenvtract_prior.npz"
        p6_sparkle = EXP_DIR / "samples" / "zh_nat_p6" / "baseline_refs" / "sparkle"
        welt_studio = EXP_DIR / "crossling_data" / "zh_welt_studio" / "wav24k"
        if not (prior_p.is_file() and p6_sparkle.is_dir() and welt_studio.is_dir()):
            self.skipTest("Phase 3.8 reference dirs or offline prior artifact not present")

        from tools.naturalness.zh_p7_eigenvtract_prior import (
            _P73AEigenPatch,
            enroll_speaker_eigenvtract,
            load_eigenvtract_prior,
        )
        from tools.naturalness.zh_p7_glottal_rules import (
            _P73CGlottalPatch,
            extract_glottal_dynamics,
        )
        from tools.naturalness.zh_p7_highorder_clone import _materialize_p7_refs
        from tools.naturalness.zh_p7_multiprototype_router import get_routed_base_patches

        ref_map = _materialize_p7_refs()
        prior_tools = load_eigenvtract_prior(prior_p)
        eng_prod = LarynxStudioEngine()
        eng_prod.ensure_ready()

        for sp in ("welt", "sparkle"):
            ref_paths = list(ref_map[sp])
            self.assertGreater(len(ref_paths), 0, msg=sp)
            wavs = [sf.read(p, dtype="float64")[0] for p in ref_paths]
            prof_ref = extract_clone_profile_from_wavs(ref_paths, name=f"parity_{sp}", profile_id=f"parity_{sp}")

            # 1) Reference Phase 3.8 patched harness
            eng_ref = LarynxStudioEngine()
            eng_ref.ensure_ready()
            with eng_ref._clone_lock:
                eng_ref._clone_profiles[prof_ref.profile_id] = prof_ref

            rt_info, r_patches, src_stats = get_routed_base_patches(prof_ref)
            eig_ref = enroll_speaker_eigenvtract(wavs, prof_ref, prior_tools)
            glot_ref = extract_glottal_dynamics(wavs, prof_ref)
            glot_nosub = {**glot_ref, "subharm_strength": 0.0, "creak_prob": 0.0}
            patches = [
                *r_patches,
                _P73AEigenPatch(src_stats, eig_ref, strength_override=0.90, preset="clean_traj"),
                _P73CGlottalPatch(
                    tgt_glottal=glot_nosub,
                    strength_scale=0.85 / 0.90,
                    stabilize_loudness=True,
                    limit_crest=True,
                ),
            ]
            txt = "你好，欢迎来到赛博声带工作台，今天进行音色一致性对比测试。"
            with ExitStack() as stack:
                for cm in patches:
                    stack.enter_context(cm)
                rec_ref = eng_ref.synthesize_segment(
                    txt,
                    {
                        "engine_mode": "multilingual_s13",
                        "quality_tier": "realtime",
                        "base_voice_policy": str(rt_info["base_policy"]),
                        "clone_profile_id": prof_ref.profile_id,
                        "imitation_strength": 0.90,
                        "clone_f0": True,
                        "clone_rate": False,
                        "seed": 2026,
                    },
                )

            # 2) Unpatched production engine + persisted sidecar roundtrip
            with tempfile.TemporaryDirectory() as tmpdir:
                prof_prod = VoiceCloneProfile.from_json(prof_ref.to_json())
                prof_prod.voiced_pool = prof_ref.voiced_pool
                p7_state = enroll_zh_p7_speaker(wavs, prof_prod)
                sp_p = Path(tmpdir) / f"{prof_prod.profile_id}_p7.npz"
                save_zh_p7_sidecar(sp_p, p7_state)
                prof_prod.p7_data = load_zh_p7_sidecar(sp_p, prof_prod)
                self.assertIsNotNone(prof_prod.p7_data)
                with eng_prod._clone_lock:
                    eng_prod._clone_profiles[prof_prod.profile_id] = prof_prod

                rec_prod = eng_prod.synthesize_segment(
                    txt,
                    {
                        "engine_mode": "multilingual_s13",
                        "quality_tier": "realtime",
                        "base_voice_policy": str(rt_info["base_policy"]),
                        "clone_profile_id": prof_prod.profile_id,
                        "imitation_strength": 0.90,
                        "clone_f0": True,
                        "clone_rate": False,
                        "zh_p7_preset": "clean_traj",
                        "seed": 2026,
                    },
                )

            self.assertEqual(rec_prod.zh_p7_bank, rt_info["bank_name"])
            self.assertEqual(len(rec_prod.samples), len(rec_ref.samples), msg=sp)
            corr = float(np.corrcoef(rec_prod.samples.astype(np.float64), rec_ref.samples.astype(np.float64))[0, 1])
            self.assertGreater(corr, 0.999, msg=f"{sp} unpatched parity corr={corr:.6f}")

    def test_zh_p7_stage_b_controls_unpatched(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            eng = LarynxStudioEngine(default_save_dir=Path(tmpdir) / "out", clone_dir=Path(tmpdir) / "clones")
            eng.ensure_ready()
            ref_bytes = _load_or_synth_ref_wav_bytes(eng)
            prof = eng.extract_and_save_clone_profile("B_Ctrl", [ref_bytes], save_to_disk=False)

            base_p = {
                "engine_mode": "multilingual_s13",
                "quality_tier": "realtime",
                "clone_profile_id": prof.profile_id,
                "imitation_strength": 0.90,
                "clone_f0": True,
                "clone_rate": False,
                "zh_p7_preset": "clean_traj",
                "seed": 2026,
            }
            txt = "春风吹过湖面，空气格外清新。"
            r_mid = eng.synthesize_segment(txt, base_p)
            r_up = eng.synthesize_segment(txt, {**base_p, "pitch_shift_st": 3.0})
            r_fast = eng.synthesize_segment(txt, {**base_p, "speed": 1.25})
            r_slow = eng.synthesize_segment(txt, {**base_p, "speed": 0.80})
            r_nof0 = eng.synthesize_segment(txt, {**base_p, "clone_f0": False})
            r_zero = eng.synthesize_segment(txt, {**base_p, "imitation_strength": 0.0})

            for r in (r_mid, r_up, r_fast, r_slow, r_nof0, r_zero):
                self.assertTrue(check_wav_sanity(r.samples, SR, expected_sr=SR)["ok"])

            f_mid = _voiced_f0_median(r_mid.samples)
            f_up = _voiced_f0_median(r_up.samples)
            shift_st = 12.0 * np.log2(max(f_up, 40.0) / max(f_mid, 40.0))
            self.assertGreater(shift_st, 2.2)
            self.assertLess(r_fast.duration_s, r_slow.duration_s * 0.80)

    def test_zh_p7_isolation_no_regression_on_en_codeswitch_uncloned(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            eng = LarynxStudioEngine(default_save_dir=tmp_path / "out", clone_dir=tmp_path / "clones")
            eng.ensure_ready()
            ref_p = tmp_path / "iso_ref.wav"
            ref_p.write_bytes(_load_or_synth_ref_wav_bytes(eng))
            wav, _ = sf.read(ref_p, dtype="float64")
            prof = extract_clone_profile_from_wavs([ref_p], name="IsoTest", profile_id="iso_p7")
            prof.p7_data = enroll_zh_p7_speaker([wav], prof)

        _, _, m_uncloned = synthesize_multilingual_native("你好世界。", base_policy="sf", target_profile=None, seed=2026)
        self.assertEqual(m_uncloned["kb_variant"], "default")
        self.assertIsNone(m_uncloned.get("zh_p7_bank"))

        y_en, _, m_en = synthesize_multilingual_native(
            "Good morning everyone, please proceed with the test.",
            base_policy="auto",
            target_profile=prof,
            xling_clone=True,
            quality_tier="hq",
            seed=2026,
        )
        self.assertTrue(check_wav_sanity(y_en, SR, expected_sr=SR)["ok"])
        self.assertEqual(m_en["kb_variant"], "male_en_p4")
        self.assertIsNone(m_en.get("zh_p7_bank"))

        y_mix, _, m_mix = synthesize_multilingual_native(
            "今天用 PyBot 测试 welcome to Beijing。",
            base_policy="auto",
            target_profile=prof,
            xling_clone=True,
            quality_tier="realtime",
            seed=2026,
        )
        self.assertTrue(check_wav_sanity(y_mix, SR, expected_sr=SR)["ok"])
        self.assertEqual(m_mix["kb_variant"], "default")
        self.assertIsNone(m_mix.get("zh_p7_bank"))


if __name__ == "__main__":
    unittest.main()
