"""Integration, sidecar, Stage B controllability, isolation, and Phase 3 v3 parity tests for Stage P8 (`p8_full`)."""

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
    CLONE_DEFAULT_PRESET,
    CLONE_PRESET_CHOICES,
    ZH_P7_BANKS,
    ZH_P7_DEFAULT_PRESET,
    ZH_P7_DIR,
    ZH_P7_PRESET_CHOICES,
    enroll_zh_p7_speaker,
    is_zh_p7_ready,
    load_zh_p7_base_assets,
    load_zh_p7_sidecar,
    p7_sidecar_path_for,
)
from exp_20_pybot_larynx.clone.zh_p8_runtime import (
    ZH_P8_PRESET_NAME,
    _resolve_adaptive_var_w,
    apply_zh_p8_full_pipeline,
    apply_zh_p8_spectral_to_control,
    zh_p8_prosody_from_profile,
)
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_20_pybot_larynx.multilingual.renderer import build_multilingual_native_utterance, synthesize_multilingual_native
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine
from pybot_webui.presets import VoiceParams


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


def _load_or_synth_ref_profile(eng: LarynxStudioEngine, tmp_path: Path, *, name: str = "RefP8") -> tuple[VoiceCloneProfile, np.ndarray]:
    wav_bytes = _load_or_synth_ref_wav_bytes(eng)
    wav_p = tmp_path / f"{name}_ref.wav"
    wav_p.write_bytes(wav_bytes)
    wav, _ = sf.read(wav_p, dtype="float64")
    prof = extract_clone_profile_from_wavs([wav_p], name=name, profile_id=f"prof_{name.lower()}")
    prof.p7_data = enroll_zh_p7_speaker([wav], prof)
    return prof, np.asarray(wav, dtype=np.float64)


class TestZhP8ProductionIntegration(unittest.TestCase):
    def test_zh_p8_assets_zero_pickle_and_presets(self) -> None:
        self.assertTrue(is_zh_p7_ready(), f"Stage P7/P8 production assets missing under {ZH_P7_DIR}")
        self.assertEqual(ZH_P8_PRESET_NAME, "p8_full")
        self.assertEqual(CLONE_DEFAULT_PRESET, "clean_traj")
        self.assertEqual(ZH_P7_DEFAULT_PRESET, "clean_traj")
        self.assertIn("p8_full", CLONE_PRESET_CHOICES)
        self.assertEqual(CLONE_PRESET_CHOICES[0], "clean_traj")
        self.assertEqual(VoiceParams().clone_preset, "clean_traj")
        self.assertEqual(VoiceParams().zh_p7_preset, "clean_traj")
        self.assertEqual(VoiceParams.from_dict({"clone_preset": "p8_full"}).clone_preset, "p8_full")
        self.assertEqual(VoiceParams.from_dict({"zh_p7_preset": "p8_full"}).clone_preset, "p8_full")

        npz_files = sorted(ZH_P7_DIR.glob("*.npz"))
        self.assertGreaterEqual(len(npz_files), 10)
        for p in npz_files:
            with np.load(p, allow_pickle=False) as d:
                bad = [k for k in d.files if str(d[k].dtype) == "object"]
                self.assertEqual(bad, [], f"Object dtype found in {p}: {bad}")

    def test_zh_p8_default_sidecar_roundtrip_and_legacy_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            clone_dir = tmp_path / "clones"
            ref_bytes = None

            eng1 = LarynxStudioEngine(default_save_dir=tmp_path / "out1", clone_dir=clone_dir)
            eng1.ensure_ready()
            st = eng1.status_dict()
            self.assertTrue(st["clone_ready"])
            self.assertTrue(st["zh_p7_ready"])
            self.assertEqual(st["clone_default_preset"], "clean_traj")
            self.assertIn("p8_full", st["clone_presets"])
            self.assertEqual(st["clone_presets"][0], "clean_traj")
            self.assertIsNone(st["clone_last_error"])

            ref_bytes = _load_or_synth_ref_wav_bytes(eng1)
            prof = eng1.extract_and_save_clone_profile(
                "P8_Roundtrip",
                [ref_bytes],
                save_to_disk=True,
                profile_id="p8_test_sp",
            )
            self.assertIsNotNone(prof.p7_data)
            assert prof.p7_data is not None
            self.assertIn("p8_prosody", prof.p7_data)

            sidecar_p = p7_sidecar_path_for(clone_dir / "p8_test_sp.json")
            self.assertTrue(sidecar_p.is_file())
            with np.load(sidecar_p, allow_pickle=False) as d:
                bad = [k for k in d.files if str(d[k].dtype) == "object"]
                self.assertEqual(bad, [])
                self.assertIn("p8_prosody_json_utf8", d.files)
                self.assertEqual(d["p8_prosody_json_utf8"].dtype, np.uint8)
                stripped_payload = {k: d[k] for k in d.files if k != "p8_prosody_json_utf8"}

            eng2 = LarynxStudioEngine(default_save_dir=tmp_path / "out2", clone_dir=clone_dir)
            eng2.ensure_ready()
            prof_reloaded = eng2.get_clone_profile("p8_test_sp")
            self.assertIsNotNone(prof_reloaded)
            assert prof_reloaded is not None
            self.assertIsNotNone(prof_reloaded.p7_data)
            assert prof_reloaded.p7_data is not None
            self.assertIn("p8_prosody", prof_reloaded.p7_data)
            np.testing.assert_allclose(
                np.asarray(prof_reloaded.p7_data["p8_prosody"]["f0_cdf_q10_st"], dtype=np.float64),
                np.asarray(prof.p7_data["p8_prosody"]["f0_cdf_q10_st"], dtype=np.float64),
                atol=1e-4,
            )

            txt = "今天天气真不错，测试全新第八阶段零权重语音克隆。"
            rec_default = eng2.synthesize_segment(
                txt,
                {
                    "engine_mode": "multilingual_s13",
                    "quality_tier": "realtime",
                    "clone_profile_id": "p8_test_sp",
                    "imitation_strength": 0.90,
                    "clone_f0": True,
                    "clone_rate": False,
                    "seed": 2026,
                },
            )
            rec_p8 = eng2.synthesize_segment(
                txt,
                {
                    "engine_mode": "multilingual_s13",
                    "quality_tier": "realtime",
                    "clone_profile_id": "p8_test_sp",
                    "imitation_strength": 0.90,
                    "clone_f0": True,
                    "clone_rate": False,
                    "zh_p7_preset": "p8_full",
                    "seed": 2026,
                },
            )
            rec_clean = eng2.synthesize_segment(
                txt,
                {
                    "engine_mode": "multilingual_s13",
                    "quality_tier": "realtime",
                    "clone_profile_id": "p8_test_sp",
                    "imitation_strength": 0.90,
                    "clone_f0": True,
                    "clone_rate": False,
                    "zh_p7_preset": "clean_traj",
                    "seed": 2026,
                },
            )
            rec_off = eng2.synthesize_segment(
                txt,
                {
                    "engine_mode": "multilingual_s13",
                    "quality_tier": "realtime",
                    "clone_profile_id": "p8_test_sp",
                    "imitation_strength": 0.90,
                    "clone_f0": True,
                    "clone_rate": False,
                    "zh_p7_preset": "off",
                    "seed": 2026,
                },
            )

            for rec in (rec_default, rec_p8, rec_clean, rec_off):
                self.assertTrue(check_wav_sanity(rec.samples, SR, expected_sr=SR)["ok"])

            self.assertEqual(rec_default.clone_preset, "clean_traj")
            self.assertEqual(rec_default.clone_stage, "p7")
            self.assertEqual(rec_default.wav_bytes, rec_clean.wav_bytes)
            self.assertEqual(rec_p8.clone_preset, "p8_full")
            self.assertEqual(rec_p8.clone_stage, "p8")
            self.assertIn(rec_p8.clone_bank, set(ZH_P7_BANKS))
            self.assertEqual(rec_p8.zh_p7_bank, rec_p8.clone_bank)
            self.assertNotEqual(rec_p8.wav_bytes, rec_clean.wav_bytes)
            self.assertNotEqual(rec_p8.wav_bytes, rec_off.wav_bytes)
            self.assertIsNone(rec_off.clone_bank)
            self.assertEqual(rec_off.clone_stage, "legacy")

            # Backward-compatibility: load legacy P7 sidecar stripped of `p8_prosody_json_utf8`.
            legacy_sp = tmp_path / "legacy_p7.npz"
            np.savez_compressed(legacy_sp, **stripped_payload)
            prof_legacy = VoiceCloneProfile.from_json(prof_reloaded.to_json())
            prof_legacy.profile_id = "p8_legacy_sp"
            prof_legacy.voiced_pool = prof_reloaded.voiced_pool
            loaded_legacy = load_zh_p7_sidecar(legacy_sp, prof_legacy)
            self.assertIsNotNone(loaded_legacy)
            assert loaded_legacy is not None
            self.assertIn("p8_prosody", loaded_legacy)
            expected_fb = zh_p8_prosody_from_profile(prof_legacy)
            self.assertAlmostEqual(
                float(loaded_legacy["p8_prosody"]["f0_iqr_st"]),
                float(expected_fb["f0_iqr_st"]),
                places=4,
            )
            prof_legacy.p7_data = loaded_legacy
            with eng2._clone_lock:
                eng2._clone_profiles[prof_legacy.profile_id] = prof_legacy
            rec_legacy = eng2.synthesize_segment(
                txt,
                {
                    "engine_mode": "multilingual_s13",
                    "quality_tier": "realtime",
                    "clone_profile_id": "p8_legacy_sp",
                    "imitation_strength": 0.90,
                    "zh_p7_preset": "p8_full",
                    "seed": 2026,
                },
            )
            self.assertTrue(check_wav_sanity(rec_legacy.samples, SR, expected_sr=SR)["ok"])
            self.assertEqual(rec_legacy.zh_p7_preset, "p8_full")

            self.assertTrue(eng2.delete_clone_profile("p8_test_sp"))
            self.assertFalse(sidecar_p.exists())

    def test_zh_p8_stage_b_controls_unpatched(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            eng = LarynxStudioEngine(default_save_dir=Path(tmpdir) / "out", clone_dir=Path(tmpdir) / "clones")
            eng.ensure_ready()
            ref_bytes = _load_or_synth_ref_wav_bytes(eng)
            prof = eng.extract_and_save_clone_profile("P8_Ctrl", [ref_bytes], save_to_disk=False)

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
            txt = "春风吹过湖面，空气格外清新。"
            r_mid = eng.synthesize_segment(txt, base_p)
            r_up = eng.synthesize_segment(txt, {**base_p, "pitch_shift_st": 3.0})
            r_fast = eng.synthesize_segment(txt, {**base_p, "speed": 1.25})
            r_slow = eng.synthesize_segment(txt, {**base_p, "speed": 0.80})
            r_nof0 = eng.synthesize_segment(txt, {**base_p, "clone_f0": False})
            r_zero = eng.synthesize_segment(txt, {**base_p, "imitation_strength": 0.0})
            r_off = eng.synthesize_segment(txt, {**base_p, "zh_p7_preset": "off"})

            for r in (r_mid, r_up, r_fast, r_slow, r_nof0, r_zero, r_off):
                self.assertTrue(check_wav_sanity(r.samples, SR, expected_sr=SR)["ok"])

            f_mid = _voiced_f0_median(r_mid.samples)
            f_up = _voiced_f0_median(r_up.samples)
            shift_st = 12.0 * np.log2(max(f_up, 40.0) / max(f_mid, 40.0))
            self.assertGreater(shift_st, 2.2)
            self.assertLess(r_fast.duration_s, r_slow.duration_s * 0.80)
            self.assertNotEqual(r_nof0.wav_bytes, r_mid.wav_bytes)
            self.assertNotEqual(r_zero.wav_bytes, r_mid.wav_bytes)
            self.assertNotEqual(r_off.wav_bytes, r_mid.wav_bytes)
            self.assertIsNone(r_off.zh_p7_bank)

            # Direct control invariants for `apply_zh_p8_full_pipeline` (`strength=0.0`, `clone_f0=False`)
            raw_ctrl, meta = build_multilingual_native_utterance(
                txt,
                base_policy="male_s16",
                seed=2026,
                return_events=True,
            )
            src_stats = {"bank_name": "f5_zh_male_v2_500", "f0_med_hz": 135.0, "h_voc": np.zeros(raw_ctrl.log_env.shape[1])}
            p7_data = prof.p7_data or {}
            ctrl_id, ph_id, _, _ = apply_zh_p8_full_pipeline(
                raw_ctrl,
                raw_ctrl,
                meta["events"],
                src_stats,
                p7_data,
                prof,
                None,
                strength=0.0,
                clone_f0=True,
                base_id="male_s16",
            )
            np.testing.assert_allclose(ctrl_id.f0_hz, raw_ctrl.f0_hz)
            np.testing.assert_allclose(ctrl_id.log_env, raw_ctrl.log_env)
            self.assertIsNone(ph_id)

            ctrl_nof0, _, _, _ = apply_zh_p8_full_pipeline(
                raw_ctrl,
                raw_ctrl,
                meta["events"],
                src_stats,
                p7_data,
                prof,
                None,
                strength=0.90,
                clone_f0=False,
                base_id="male_s16",
            )
            np.testing.assert_array_equal(ctrl_nof0.f0_hz, raw_ctrl.f0_hz)
            np.testing.assert_array_equal(ctrl_nof0.voiced, raw_ctrl.voiced)

    def test_zh_p8_adaptive_var_w_and_isolation(self) -> None:
        self.assertAlmostEqual(_resolve_adaptive_var_w({}, "male_s16", 0.55), 0.55)
        self.assertAlmostEqual(_resolve_adaptive_var_w({}, "studio_zh_male_500", 0.55), 0.55)
        self.assertAlmostEqual(_resolve_adaptive_var_w({}, "f5_zh_male_v2_500", 0.55), 0.55)
        self.assertAlmostEqual(_resolve_adaptive_var_w({}, "female_sf", 0.55), 0.25)
        self.assertAlmostEqual(_resolve_adaptive_var_w({}, "sf", 0.55), 0.25)
        self.assertAlmostEqual(_resolve_adaptive_var_w({}, "f5_zh_female_500", 0.55), 0.25)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            eng = LarynxStudioEngine(default_save_dir=tmp_path / "out", clone_dir=tmp_path / "clones")
            eng.ensure_ready()
            prof, _ = _load_or_synth_ref_profile(eng, tmp_path, name="IsoP8")
            with eng._clone_lock:
                eng._clone_profiles[prof.profile_id] = prof

            # Direct spectral check: male base uses var_w=0.55 while female base uses var_w=0.25
            raw_ctrl, meta = build_multilingual_native_utterance(
                "测试自适应方差恢复。",
                base_policy="male_s16",
                seed=2026,
                return_events=True,
            )
            m_src_stats = load_zh_p7_base_assets("studio_zh_male_500")["src_stats"]
            f_src_stats = load_zh_p7_base_assets("f5_zh_female_500")["src_stats"]
            assert prof.p7_data is not None
            _, m_meta = apply_zh_p8_spectral_to_control(
                raw_ctrl,
                raw_ctrl,
                meta["events"],
                m_src_stats,
                prof.p7_data,
                strength=0.90,
                clone_f0=True,
                base_id="male_s16",
            )
            _, f_meta = apply_zh_p8_spectral_to_control(
                raw_ctrl,
                raw_ctrl,
                meta["events"],
                f_src_stats,
                prof.p7_data,
                strength=0.90,
                clone_f0=True,
                base_id="female_sf",
            )
            self.assertAlmostEqual(float(m_meta["p8a_var_w"]), 0.55, places=4)
            self.assertAlmostEqual(float(f_meta["p8a_var_w"]), 0.25, places=4)

            # Policy override routing under unpatched p8_full
            rec_fem = eng.synthesize_segment(
                "今天用默认女声基座测试。",
                {
                    "engine_mode": "multilingual_s13",
                    "quality_tier": "realtime",
                    "base_voice_policy": "female_sf",
                    "clone_profile_id": prof.profile_id,
                    "imitation_strength": 0.90,
                    "zh_p7_preset": "p8_full",
                    "seed": 2026,
                },
            )
            rec_male = eng.synthesize_segment(
                "今天用默认女声基座测试。",
                {
                    "engine_mode": "multilingual_s13",
                    "quality_tier": "realtime",
                    "base_voice_policy": "male_s16",
                    "clone_profile_id": prof.profile_id,
                    "imitation_strength": 0.90,
                    "zh_p7_preset": "p8_full",
                    "seed": 2026,
                },
            )
            self.assertTrue(check_wav_sanity(rec_fem.samples, SR, expected_sr=SR)["ok"])
            self.assertTrue(check_wav_sanity(rec_male.samples, SR, expected_sr=SR)["ok"])
            self.assertEqual(rec_fem.zh_p7_bank, "f5_zh_female_500")
            self.assertIn(rec_male.zh_p7_bank, {"studio_zh_male_500", "f5_zh_male_v2_500"})
            self.assertNotEqual(rec_fem.wav_bytes, rec_male.wav_bytes)

            # Isolation checks: uncloned, pure EN (`hq`), code-switch
            _, _, m_uncloned = synthesize_multilingual_native("你好世界。", base_policy="sf", target_profile=None, seed=2026)
            self.assertEqual(m_uncloned["kb_variant"], "default")
            self.assertIsNone(m_uncloned.get("zh_p7_bank"))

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

            y_mix, _, m_mix = synthesize_multilingual_native(
                "今天用 PyBot 测试 welcome to Beijing。",
                base_policy="auto",
                target_profile=prof,
                xling_clone=True,
                quality_tier="realtime",
                zh_p7_preset="p8_full",
                seed=2026,
            )
            self.assertTrue(check_wav_sanity(y_mix, SR, expected_sr=SR)["ok"])
            self.assertEqual(m_mix["kb_variant"], "default")
            self.assertIsNone(m_mix.get("zh_p7_bank"))

    def test_zh_p8_unpatched_parity_with_phase3_v3(self) -> None:
        prior_p = EXP_DIR / "samples" / "zh_nat_p7" / "p7_eigenvtract_prior.npz"
        p6_sparkle = EXP_DIR / "samples" / "zh_nat_p6" / "baseline_refs" / "sparkle"
        welt_studio = EXP_DIR / "crossling_data" / "zh_welt_studio" / "wav24k"
        if not (prior_p.is_file() and p6_sparkle.is_dir() and welt_studio.is_dir()):
            self.skipTest("Phase 3 v3 reference dirs or offline prior artifact not present")

        from tools.naturalness.zh_p7_highorder_clone import _materialize_p7_refs
        from tools.naturalness import zh_p8_glottal as m8c
        from tools.naturalness import zh_p8_prosody as m8b
        from tools.naturalness import zh_p8_spectral as m8a

        ref_map = _materialize_p7_refs()
        eng = LarynxStudioEngine()
        eng.ensure_ready()
        txt = "你好，欢迎来到赛博声带工作台，今天进行音色一致性对比测试。"

        for sp in ("welt", "sparkle"):
            ref_paths = list(ref_map[sp])
            self.assertGreater(len(ref_paths), 0, msg=sp)
            wavs = [sf.read(p, dtype="float64")[0] for p in ref_paths]
            prof = extract_clone_profile_from_wavs(ref_paths, name=f"p8_parity_{sp}", profile_id=f"p8_parity_{sp}")
            prof.p7_data = enroll_zh_p7_speaker(wavs, prof)
            with eng._clone_lock:
                eng._clone_profiles[prof.profile_id] = prof

            rec_prod = eng.synthesize_segment(
                txt,
                {
                    "engine_mode": "multilingual_s13",
                    "quality_tier": "realtime",
                    "base_voice_policy": "auto",
                    "clone_profile_id": prof.profile_id,
                    "imitation_strength": 0.90,
                    "clone_f0": True,
                    "clone_rate": False,
                    "zh_p7_preset": "p8_full",
                    "seed": 2026,
                },
            )
            patches = [
                m8a._P8ASpectralPatch(preset=m8a.P8_DEFAULT_PRESET),
                m8b._P8BProsodyPatch(m8b.extract_zh_p8_prosody(wavs, prof), strength=0.75),
                m8c._P8CGlottalPatch(),
            ]
            with ExitStack() as stack:
                for cm in patches:
                    stack.enter_context(cm)
                rec_patched = eng.synthesize_segment(
                    txt,
                    {
                        "engine_mode": "multilingual_s13",
                        "quality_tier": "realtime",
                        "base_voice_policy": "auto",
                        "clone_profile_id": prof.profile_id,
                        "imitation_strength": 0.90,
                        "clone_f0": True,
                        "clone_rate": False,
                        "zh_p7_preset": "clean_traj",
                        "seed": 2026,
                    },
                )

            self.assertEqual(len(rec_prod.samples), len(rec_patched.samples), msg=sp)
            corr = float(
                np.corrcoef(
                    rec_prod.samples.astype(np.float64),
                    rec_patched.samples.astype(np.float64),
                )[0, 1]
            )
            self.assertGreater(corr, 0.99, msg=f"{sp} unpatched p8_full vs Phase 3 v3 corr={corr:.6f}")


if __name__ == "__main__":
    unittest.main()
