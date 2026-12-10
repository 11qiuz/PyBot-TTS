"""M11 Tests: 4-Register ZH+EN Native Bases, LibriTTS-R Fetcher & Router Isolation."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    _compute_chest_band_rel_np_8,
    log_env_to_mel_dct,
)
from exp_20_pybot_larynx.clone.xling_profile import load_base_source_profile
from exp_20_pybot_larynx.multilingual.base_selector import (
    HQ_PACKS_DIR,
    MALE_BASE_ID,
    SF_FEMALE_BASE_ID,
    ZHEN_REGISTER_BASE_IDS,
    build_default_base_router,
    get_default_base_router,
)
from exp_20_pybot_larynx.multilingual.build_zhen_multiregister_bases import (
    ZHEN_REGISTER_SPECS,
    _measure_donors,
    build_zhen_multiregister_bases,
)
from exp_20_pybot_larynx.multilingual.fetch_multispk_scaling_corpora import (
    ALL_SCALING_CORPUS_SPECS,
    AdmittedSpeaker,
    SCALING_CORPUS_SPECS,
    assert_zero_leakage_admitted,
    discover_corpus_dir_speakers,
    is_locked_speaker,
    load_locked_exclusions,
)
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import (
    MultilingualIPAKnowledge,
    get_multilingual_kb,
)
from exp_20_pybot_larynx.multilingual.renderer import (
    build_multilingual_native_utterance,
    synthesize_multilingual_native,
)
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2

REPO_ROOT = Path(__file__).resolve().parents[2]
M11_FILES = (
    REPO_ROOT / "exp_20_pybot_larynx" / "multilingual" / "fetch_multispk_scaling_corpora.py",
    REPO_ROOT / "exp_20_pybot_larynx" / "multilingual" / "build_zhen_multiregister_bases.py",
    REPO_ROOT / "exp_20_pybot_larynx" / "multilingual" / "base_selector.py",
    REPO_ROOT / "exp_20_pybot_larynx" / "multilingual" / "knowledge_ipa_native.py",
    REPO_ROOT / "exp_20_pybot_larynx" / "multilingual" / "renderer.py",
    REPO_ROOT / "exp_20_pybot_larynx" / "clone" / "xling_profile.py",
    REPO_ROOT / "tools" / "cloud" / "pack_m11_m12_repo.py",
    REPO_ROOT / "tools" / "cloud" / "kaggle_m11_m12_zhen_scaling" / "run_m11_m12_kaggle.py",
)
FORBIDDEN_IMPORTS = frozenset(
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
        "datasets",
        "huggingface_hub",
    }
)


def _make_synthetic_profile(
    profile_id: str,
    *,
    f0_hz: float,
    f123_hz: tuple[float, float, float],
    tilt_slope: float,
    chest_boost: float,
) -> VoiceCloneProfile:
    """Create a synthetic pure-DSP VoiceCloneProfile without audio decode."""
    from scipy.fft import rfftfreq

    freqs = rfftfreq(1024, 1.0 / 24000)
    # Construct spectral envelope with chest vs bright tilt and gentle formant bumps
    env = -4.0 + tilt_slope * (freqs / 4000.0)
    chest_mask = (freqs >= 80.0) & (freqs <= 420.0)
    env[chest_mask] += chest_boost
    for fc, bw in zip(f123_hz, (120.0, 220.0, 320.0)):
        env += 0.9 * np.exp(-0.5 * ((freqs - fc) / bw) ** 2)
    f4_hz = max(f123_hz[2] + 650.0, 3400.0)
    chest8 = _compute_chest_band_rel_np_8(env[None, :], freqs)
    mel32 = log_env_to_mel_dct(env, n_dim=32, sr=24000)
    return VoiceCloneProfile.from_dict(
        {
            "name": profile_id,
            "profile_id": profile_id,
            "created_at": "2026-12-04T00:00:00Z",
            "n_clips": 4,
            "total_voiced_s": 8.0,
            "f0_median_hz": float(f0_hz),
            "f0_log_std": 0.12,
            "f0_iqr_st": 2.5,
            "f1_median_hz": float(f123_hz[0]),
            "f2_median_hz": float(f123_hz[1]),
            "f3_median_hz": float(f123_hz[2]),
            "n_formant_frames": 200,
            "tilt_db_per_oct": float(tilt_slope),
            "hnr_median_db": 18.0,
            "ope_h1_h2_db": 4.0,
            "bri_formant_sharp_db": 6.0,
            "bap6_voiced_median": [0.12] * 6,
            "voiced_ceps_q32": [0.0] * 32,
            "manner_deltas_q14": {},
            "manner_counts": {},
            "unvoiced_tilt_slope": -0.2,
            "unvoiced_rel_level_np": -2.5,
            "glottal_phase_re": [],
            "glottal_phase_im": [],
            "glottal_phase_frames": 0,
            "true_f14_hz": [float(f123_hz[0]), float(f123_hz[1]), float(f123_hz[2]), float(f4_hz)],
            "chest_band_rel_np_8": [float(x) for x in chest8],
            "true_env_mel_q32": [float(x) for x in mel32],
        }
    )


class TestM11Multiregister(unittest.TestCase):
    """Verify M11 LibriTTS-R fetcher, 4-register ZH+EN KBs, router, and zero-ML rules."""

    def test_m11_modules_have_no_neural_imports(self) -> None:
        for py in M11_FILES:
            self.assertTrue(py.is_file(), f"Missing M11 file: {py}")
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        self.assertNotIn(top, FORBIDDEN_IMPORTS, f"Forbidden import {alias.name} in {py}")
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module:
                        top = node.module.split(".", 1)[0]
                        self.assertNotIn(top, FORBIDDEN_IMPORTS, f"Forbidden from-import {node.module} in {py}")

    def test_libritts_r_discovery_and_zero_leakage(self) -> None:
        self.assertEqual(set(SCALING_CORPUS_SPECS.keys()), {"vctk", "aishell3", "jvs", "zeroth_korean"})
        self.assertIn("libritts_r", ALL_SCALING_CORPUS_SPECS)

        excl = load_locked_exclusions()
        self.assertTrue(is_locked_speaker("104", excl, corpus="zeroth_korean"))
        # Numeric speaker ID "104" in LibriTTS-R is distinct from Zeroth-Korean test speaker "104"
        self.assertFalse(is_locked_speaker("104", excl, corpus="libritts_r"))
        self.assertTrue(is_locked_speaker("bdl", excl, corpus="libritts_r"))

        locked_en = next(iter(excl.texts_en))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tc = root / "LibriTTS_R" / "train-clean-100"
            dc = root / "LibriTTS_R" / "dev-clean"
            sr = np.zeros(4800, dtype=np.float32)

            # Valid speaker 104 with one clean utterance and one locked eval sentence
            c104 = tc / "104" / "121"
            c104.mkdir(parents=True)
            sf.write(c104 / "104_121_000001.wav", sr, 24000)
            (c104 / "104_121_000001.normalized.txt").write_text("Quiet autumn morning near the bridge.", encoding="utf-8")
            sf.write(c104 / "104_121_000002.wav", sr, 24000)
            (c104 / "104_121_000002.normalized.txt").write_text(locked_en, encoding="utf-8")

            # Forbidden dev-clean split should never be admitted
            d_bad = dc / "999" / "10"
            d_bad.mkdir(parents=True)
            sf.write(d_bad / "999_10_000001.wav", sr, 24000)
            (d_bad / "999_10_000001.normalized.txt").write_text("Dev split utterance.", encoding="utf-8")

            admitted = discover_corpus_dir_speakers("libritts_r", root, excl)
            self.assertEqual(len(admitted), 1)
            self.assertEqual(admitted[0].canonical_id, "libritts_104")
            self.assertEqual(len(admitted[0].wav_paths), 1)
            self.assertEqual(admitted[0].wav_paths[0].stem, "104_121_000001")
            assert_zero_leakage_admitted(admitted, excl)

    def test_absent_hq_packs_keeps_two_base_router_invariant(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            router = build_default_base_router(hq_packs_dir=Path(td))
            self.assertEqual(router.list_bases(), [SF_FEMALE_BASE_ID, MALE_BASE_ID])
            for pol, expected_base in (
                ("baritone", MALE_BASE_ID),
                ("bass", MALE_BASE_ID),
                ("alto", SF_FEMALE_BASE_ID),
                ("bright", SF_FEMALE_BASE_ID),
            ):
                dec = router.select(None, base_policy=pol)
                self.assertEqual(dec.base_id, expected_base)
                self.assertEqual(dec.reason, "policy_register_fallback")
                self.assertIsNotNone(dec.fallback_reason)
                self.assertIn(pol, str(dec.fallback_reason))
            with self.assertRaises(ValueError):
                router.select(None, base_policy="nonexistent_policy")

    def test_router_4_register_zhen_and_jako_isolation(self) -> None:
        reg_profiles = {
            "zhen_male_bass": _make_synthetic_profile(
                "zhen_male_bass_zh", f0_hz=108.0, f123_hz=(440.0, 1220.0, 2320.0), tilt_slope=-0.85, chest_boost=1.4
            ),
            "zhen_male_baritone": _make_synthetic_profile(
                "zhen_male_baritone_zh", f0_hz=142.0, f123_hz=(490.0, 1340.0, 2480.0), tilt_slope=-0.55, chest_boost=0.9
            ),
            "zhen_female_alto": _make_synthetic_profile(
                "zhen_female_alto_zh", f0_hz=185.0, f123_hz=(545.0, 1480.0, 2680.0), tilt_slope=-0.20, chest_boost=0.35
            ),
            "zhen_female_bright": _make_synthetic_profile(
                "zhen_female_bright_zh", f0_hz=238.0, f123_hz=(610.0, 1620.0, 2860.0), tilt_slope=0.10, chest_boost=-0.10
            ),
        }
        with tempfile.TemporaryDirectory() as td:
            hq_dir = Path(td)
            for reg_id, prof in reg_profiles.items():
                kb_p = hq_dir / f"knowledge_{reg_id}_stage17.npz"
                np.savez(kb_p, speaker_f0_med_hz=np.array([prof.f0_median_hz], dtype=np.float32))
                for lg in ("zh", "en"):
                    (hq_dir / f"{reg_id}_{lg}_profile.json").write_text(
                        json.dumps(prof.to_dict(), indent=2), encoding="utf-8"
                    )

            # Default router without opt-in keeps the primary 2-base studio cohort
            default_router = build_default_base_router()
            self.assertEqual(default_router.list_bases(), [SF_FEMALE_BASE_ID, MALE_BASE_ID])

            router = build_default_base_router(hq_packs_dir=hq_dir)
            self.assertEqual(
                router.list_bases(),
                [SF_FEMALE_BASE_ID, MALE_BASE_ID, *ZHEN_REGISTER_BASE_IDS],
            )

            probes = [
                ("zhen_male_bass", 104.0, (435.0, 1210.0, 2300.0), -0.85, 1.35),
                ("zhen_male_baritone", 140.0, (485.0, 1330.0, 2470.0), -0.55, 0.85),
                ("zhen_female_alto", 186.0, (550.0, 1490.0, 2690.0), -0.20, 0.30),
                ("zhen_female_bright", 242.0, (615.0, 1630.0, 2870.0), 0.12, -0.10),
            ]
            for expected_id, f0, f123, slope, chest in probes:
                tgt = _make_synthetic_profile(
                    f"probe_{expected_id}", f0_hz=f0, f123_hz=f123, tilt_slope=slope, chest_boost=chest
                )
                for lg in ("zh", "en"):
                    # Default auto stays on primary studio cohort (sf / male)
                    dec_auto = router.select(tgt, base_policy="auto", lang=lg, require_available=True)
                    self.assertIn(dec_auto.base_id, (SF_FEMALE_BASE_ID, MALE_BASE_ID))
                    # Opt-in auto_multiregister selects the 4 zhen_* registers
                    dec = router.select(tgt, base_policy="auto_multiregister", lang=lg, require_available=True)
                    self.assertEqual(dec.base_id, expected_id, f"Misrouted {lg} probe {f0} Hz -> {dec}")

                # JA and KO MUST route strictly back to 4-lang KBs (never zhen_*)
                for frozen_lg in ("ja", "ko"):
                    dec_jk = router.select(tgt, base_policy="auto_multiregister", lang=frozen_lg, require_available=True)
                    self.assertIn(dec_jk.base_id, (SF_FEMALE_BASE_ID, MALE_BASE_ID))

            self.assertEqual(router.select(None, base_policy="bass").base_id, "zhen_male_bass")
            self.assertEqual(router.select(None, base_policy="bright").base_id, "zhen_female_bright")
            self.assertEqual(router.select(None, base_policy="auto_multiregister").base_id, SF_FEMALE_BASE_ID)

    def test_local_smoke_builds_four_valid_kbs_and_profiles(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "hq_packs"
            summary = build_zhen_multiregister_bases(
                out_dir=out_dir,
                include_local=True,
                local_smoke=True,
            )
            self.assertEqual(summary["ml_weights_mb"], 0.0)
            self.assertFalse(summary["allow_pickle"])
            self.assertTrue(summary["zero_leakage_verified"])
            self.assertTrue((out_dir / "zhen_multiregister_summary.json").is_file())

            f0s: list[float] = []
            for reg in ZHEN_REGISTER_SPECS:
                kb_p = out_dir / f"knowledge_{reg.base_id}_stage17.npz"
                self.assertTrue(kb_p.is_file(), f"Missing KB: {kb_p}")
                with np.load(kb_p, allow_pickle=False) as arc:
                    self.assertIn("speaker_f0_med_hz", arc.files)

                kb = MultilingualIPAKnowledge.load(kb_p)
                self.assertTrue(any(k.startswith("zh:") for k in kb.ctx_base))
                self.assertTrue(any(k.startswith("en:") for k in kb.ctx_base))

                for lg in ("zh", "en"):
                    prof_p = out_dir / f"{reg.base_id}_{lg}_profile.json"
                    pool_p = out_dir / f"{reg.base_id}_{lg}_pool.npz"
                    self.assertTrue(prof_p.is_file())
                    self.assertTrue(pool_p.is_file())
                    with np.load(pool_p, allow_pickle=False) as pool_arc:
                        self.assertIn("next_idx", pool_arc.files)

                f0s.append(float(summary["registers"][reg.base_id]["speaker_f0_med_hz"]))

                # Verify finite audio rendering on both ZH and EN from built KB
                for text in ("清晨的风很轻。", "Clear audio quality matters."):
                    ctrl, _ = build_multilingual_native_utterance(text, knowledge=kb, seed=42)
                    wav = synthesize_larynx_v2(ctrl, seed=42)
                    self.assertGreater(len(wav), 2000)
                    self.assertTrue(np.all(np.isfinite(wav)))

            self.assertEqual(f0s, sorted(f0s), f"Register F0 centers not monotonically ordered: {f0s}")
            self.assertLess(f0s[0], f0s[-1])

            # Built smoke packs must route & synthesize end-to-end through runtime APIs
            router = build_default_base_router(hq_packs_dir=out_dir)
            self.assertEqual(
                router.list_bases(available_only=True),
                [SF_FEMALE_BASE_ID, MALE_BASE_ID, *ZHEN_REGISTER_BASE_IDS],
            )
            for reg in ZHEN_REGISTER_SPECS:
                self.assertIsNotNone(get_multilingual_kb(reg.base_id, hq_packs_dir=out_dir))
                prof_zh = VoiceCloneProfile.from_json(
                    (out_dir / f"{reg.base_id}_zh_profile.json").read_text(encoding="utf-8")
                )
                src_en = load_base_source_profile(reg.base_id, "en", hq_packs_dir=out_dir)
                self.assertIsNotNone(src_en.voiced_pool)
                dec_zh = router.select(prof_zh, base_policy="auto_multiregister", lang="zh", require_available=True)
                self.assertEqual(dec_zh.base_id, reg.base_id)
                dec_ko = router.select(prof_zh, base_policy="auto_multiregister", lang="ko", require_available=True)
                self.assertIn(dec_ko.base_id, (SF_FEMALE_BASE_ID, MALE_BASE_ID))

            # Full renderer runtime integration: opt-in auto_multiregister ZH+EN routing vs JA/KO isolation
            prof_bass = VoiceCloneProfile.from_json(
                (out_dir / "zhen_male_bass_en_profile.json").read_text(encoding="utf-8")
            )
            prof_bright = VoiceCloneProfile.from_json(
                (out_dir / "zhen_female_bright_zh_profile.json").read_text(encoding="utf-8")
            )
            wav_zh, _, meta_zh = synthesize_multilingual_native(
                "今天天气很舒服。",
                target_profile=prof_bright,
                base_policy="auto_multiregister",
                xling_clone=True,
                hq_packs_dir=out_dir,
                seed=2026,
            )
            self.assertEqual(meta_zh["base_id"], "zhen_female_bright")
            self.assertTrue(np.all(np.isfinite(wav_zh)) and len(wav_zh) > 2000)

            wav_en, _, meta_en = synthesize_multilingual_native(
                "Clear audio quality matters.",
                target_profile=prof_bass,
                base_policy="auto_multiregister",
                xling_clone=True,
                hq_packs_dir=out_dir,
                seed=2026,
            )
            self.assertEqual(meta_en["base_id"], "zhen_male_bass")
            self.assertTrue(np.all(np.isfinite(wav_en)) and len(wav_en) > 2000)

            wav_ja, _, meta_ja = synthesize_multilingual_native(
                "[ja]こんにちは。[/ja]",
                target_profile=prof_bass,
                base_policy="auto_multiregister",
                xling_clone=True,
                hq_packs_dir=out_dir,
                seed=2026,
            )
            self.assertIn(meta_ja["base_id"], ("sf", "male"))
            self.assertTrue(np.all(np.isfinite(wav_ja)) and len(wav_ja) > 2000)

            # Absent hq_packs_dir preserves 0.0 dB bit-exact M9 invariance vs explicit 2-base policies
            empty_hq = Path(td) / "empty_hq"
            empty_hq.mkdir()
            wav_m9_emp, _, meta_m9_emp = synthesize_multilingual_native(
                "测试语音。",
                target_profile=prof_bass,
                base_policy="auto",
                xling_clone=True,
                hq_packs_dir=empty_hq,
                seed=2026,
            )
            wav_m9_male, _, meta_m9_male = synthesize_multilingual_native(
                "测试语音。",
                target_profile=prof_bass,
                base_policy="male",
                xling_clone=True,
                hq_packs_dir=empty_hq,
                seed=2026,
            )
            self.assertEqual(meta_m9_emp["base_id"], "male")
            self.assertEqual(meta_m9_male["base_id"], "male")
            self.assertEqual(float(np.max(np.abs(wav_m9_emp - wav_m9_male))), 0.0)

            wav_sf_hq, _, meta_sf_hq = synthesize_multilingual_native(
                "测试语音。",
                target_profile=prof_bright,
                base_policy="sf",
                xling_clone=True,
                hq_packs_dir=out_dir,
                seed=2026,
            )
            wav_sf_emp, _, meta_sf_emp = synthesize_multilingual_native(
                "测试语音。",
                target_profile=prof_bright,
                base_policy="sf",
                xling_clone=True,
                hq_packs_dir=empty_hq,
                seed=2026,
            )
            self.assertEqual(meta_sf_hq["base_id"], "sf")
            self.assertEqual(float(np.max(np.abs(wav_sf_hq - wav_sf_emp))), 0.0)

    def test_kaggle_m11_m12_runner_metadata_and_zip(self) -> None:
        from tools.cloud.kaggle_m11_m12_zhen_scaling.run_m11_m12_kaggle import (
            _ensure_pure_dsp_deps,
            _locate_repo_root,
            _setup_repo_sys_path,
            _verify_npz_no_pickle,
            _zip_directory,
            run_pipeline,
        )
        from tools.cloud.pack_m11_m12_repo import pack_repo_dataset

        meta_p = REPO_ROOT / "tools" / "cloud" / "kaggle_m11_m12_zhen_scaling" / "kernel-metadata.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        self.assertEqual(meta["id"], "qiuz11/pybot-m11-m12-zhen-scaling")
        self.assertEqual(meta["code_file"], "run_m11_m12_kaggle.py")
        self.assertEqual(
            meta["dataset_sources"],
            [
                "qiuz11/pybot-tts-repo",
                "yousirui1/aishell3",
                "kynthesis/vctk-corpus",
                "pratt3000/libritts",
            ],
        )
        self.assertTrue(meta["is_private"])
        self.assertTrue(meta["enable_internet"])
        self.assertFalse(meta["enable_gpu"])

        # Guard shallow __file__ depths (e.g. /kaggle/src/script.py has only 3 parents)
        old_env = os.environ.get("PYBOT_REPO_ROOT")
        try:
            os.environ["PYBOT_REPO_ROOT"] = str(REPO_ROOT)
            shallow_res = _locate_repo_root(file_override=Path("/kaggle/src/script.py"))
            self.assertEqual(shallow_res, REPO_ROOT.resolve())
            _setup_repo_sys_path(shallow_res)
            self.assertIn(str(REPO_ROOT.resolve() / "legacy"), sys.path)
        finally:
            if old_env is None:
                os.environ.pop("PYBOT_REPO_ROOT", None)
            else:
                os.environ["PYBOT_REPO_ROOT"] = old_env

        _ = _ensure_pure_dsp_deps
        dry = run_pipeline(dry_run=True)
        self.assertTrue(dry["dry_run"])
        self.assertEqual(dry["ml_weights_mb"], 0.0)
        self.assertFalse(dry["allow_pickle"])
        self.assertTrue(dry["legacy_on_sys_path"])
        self.assertEqual(set(dry["corpora"].keys()), {"aishell3", "vctk", "libritts_r"})
        self.assertEqual(dry["m12_expert_config"]["n_experts"], 24)
        self.assertTrue(dry["clean_archives"])

        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "out"
            d.mkdir()
            np.savez(d / "sample.npz", x=np.array([1.0, 2.0], dtype=np.float32))
            checks = _verify_npz_no_pickle(d)
            self.assertEqual(len(checks), 1)
            self.assertFalse(checks[0]["allow_pickle"])
            zinfo = _zip_directory(d, Path(td) / "hq_packs.zip")
            self.assertEqual(zinfo["n_files"], 1)
            self.assertTrue((Path(td) / "hq_packs.zip").is_file())

            # Validate staged repo dataset metadata & clean exclusions without copying full KBs twice
            self.assertIsNotNone(pack_repo_dataset)
            staged_meta_p = REPO_ROOT.parent / ".cache" / "kaggle_upload" / "pybot-tts-repo" / "dataset-metadata.json"
            if staged_meta_p.is_file():
                staged_meta = json.loads(staged_meta_p.read_text(encoding="utf-8"))
                self.assertEqual(staged_meta["id"], "qiuz11/pybot-tts-repo")
                self.assertTrue(staged_meta["isPrivate"])

    def test_measure_donors_skips_short_clips_without_aborting(self) -> None:
        excl = load_locked_exclusions()
        sr = 24000
        # 1) Too-short donor (0.45s < 1.0s) triggers extract_clone_profile ValueError -> skipped cleanly
        t_short = np.arange(int(0.45 * sr), dtype=np.float64) / sr
        w_short = 0.2 * sum(np.sin(2.0 * np.pi * 150.0 * k * t_short) / k for k in range(1, 9))
        # 2) Valid donor (2.0s harmonic voiced) survives cleanly
        t_ok = np.arange(int(2.0 * sr), dtype=np.float64) / sr
        w_ok = 0.2 * sum(np.sin(2.0 * np.pi * 145.0 * k * t_ok) / k for k in range(1, 9))

        with tempfile.TemporaryDirectory() as td:
            p_short = Path(td) / "short_01.wav"
            p_ok = Path(td) / "ok_01.wav"
            sf.write(p_short, w_short.astype(np.float32), sr)
            sf.write(p_ok, w_ok.astype(np.float32), sr)
            admitted = [
                AdmittedSpeaker(
                    speaker_id="short_spk",
                    canonical_id="short_spk",
                    lang="en",
                    corpus="synthetic",
                    gender_hint="male",
                    wav_paths=[p_short],
                    texts=["Short clip."],
                ),
                AdmittedSpeaker(
                    speaker_id="ok_spk",
                    canonical_id="ok_spk",
                    lang="en",
                    corpus="synthetic",
                    gender_hint="male",
                    wav_paths=[p_ok],
                    texts=["Clear speech lasts at least two seconds."],
                ),
            ]
            measured = _measure_donors(admitted, excl, max_utts_per_spk=2, probe_clips=2)
            self.assertEqual([d.spec.canonical_id for d in measured], ["ok_spk"])

    def test_libritts_and_vctk_layouts_and_zero_leakage(self) -> None:
        excl = load_locked_exclusions()
        locked_en = next(iter(excl.texts_en))
        wav = np.zeros(4800, dtype=np.float32)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) pratt3000/libritts layout: LibriTTS/train-clean-100/<spk>/<chap>/<utt>.wav + .original.txt
            lib_root = root / "libritts"
            tc = lib_root / "LibriTTS" / "train-clean-100" / "201" / "10"
            tc.mkdir(parents=True)
            sf.write(tc / "201_10_0001.wav", wav, 24000)
            (tc / "201_10_0001.original.txt").write_text("Morning breeze along the coast.", encoding="utf-8")
            sf.write(tc / "201_10_0002.wav", wav, 24000)
            (tc / "201_10_0002.normalized.txt").write_text(locked_en, encoding="utf-8")
            bad_tc = lib_root / "LibriTTS" / "test-clean" / "202" / "11"
            bad_tc.mkdir(parents=True)
            sf.write(bad_tc / "202_11_0001.wav", wav, 24000)
            (bad_tc / "202_11_0001.normalized.txt").write_text("Test clean heldout.", encoding="utf-8")

            lib_admitted = discover_corpus_dir_speakers("libritts_r", lib_root, excl)
            self.assertEqual([s.canonical_id for s in lib_admitted], ["libritts_201"])
            self.assertEqual(lib_admitted[0].texts, ["Morning breeze along the coast."])
            assert_zero_leakage_admitted(lib_admitted, excl)

            # 2) kynthesis/vctk-corpus layout: VCTK-Corpus/wav48/p225/p225_001.wav + VCTK-Corpus/txt/p225/p225_001.txt
            vctk_root = root / "vctk"
            vw = vctk_root / "VCTK-Corpus" / "wav48" / "p225"
            vt = vctk_root / "VCTK-Corpus" / "txt" / "p225"
            vw.mkdir(parents=True)
            vt.mkdir(parents=True)
            sf.write(vw / "p225_001.wav", wav, 24000)
            (vt / "p225_001.txt").write_text("Please call Stella.", encoding="utf-8")

            vctk_admitted = discover_corpus_dir_speakers("vctk", vctk_root, excl)
            self.assertEqual([s.canonical_id for s in vctk_admitted], ["p225"])
            self.assertEqual(vctk_admitted[0].texts, ["Please call Stella."])
            assert_zero_leakage_admitted(vctk_admitted, excl)

    def test_link_premounted_kaggle_corpora_and_symlink_safety(self) -> None:
        from tools.cloud.kaggle_m11_m12_zhen_scaling.run_m11_m12_kaggle import (
            _cleanup_downloaded_archives,
            _link_premounted_kaggle_corpora,
        )

        excl = load_locked_exclusions()
        wav = np.zeros(4800, dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mock_in = base / "kaggle_input"
            ds = mock_in / "datasets"
            # Mock /kaggle/input/datasets/<owner>/<slug> layout
            ai_wav = ds / "yousirui1" / "aishell3" / "data_aishell3" / "train" / "wav" / "SSB0005"
            ai_wav.mkdir(parents=True)
            sf.write(ai_wav / "SSB00050001.wav", wav, 24000)
            fake_arch = ds / "yousirui1" / "aishell3" / "data_aishell3.tgz"
            fake_arch.write_bytes(b"keep-mounted-archive")

            vk_wav = ds / "kynthesis" / "vctk-corpus" / "VCTK-Corpus" / "wav48" / "p226"
            vk_wav.mkdir(parents=True)
            sf.write(vk_wav / "p226_001.wav", wav, 24000)

            lb_wav = ds / "pratt3000" / "libritts" / "LibriTTS" / "train-clean-100" / "301" / "1"
            lb_wav.mkdir(parents=True)
            sf.write(lb_wav / "301_1_0001.wav", wav, 24000)
            (lb_wav / "301_1_0001.normalized.txt").write_text("Sunlight filtered through the trees.", encoding="utf-8")

            cache_root = base / "scaling_cache"
            linked = _link_premounted_kaggle_corpora(cache_root, input_root=mock_in)
            self.assertEqual(set(linked.keys()), {"aishell3", "vctk", "libritts_r"})

            self.assertEqual(
                [s.canonical_id for s in discover_corpus_dir_speakers("aishell3", cache_root / "aishell3", excl)],
                ["ssb0005"],
            )
            self.assertEqual(
                [s.canonical_id for s in discover_corpus_dir_speakers("vctk", cache_root / "vctk", excl)],
                ["p226"],
            )
            self.assertEqual(
                [s.canonical_id for s in discover_corpus_dir_speakers("libritts_r", cache_root / "libritts_r", excl)],
                ["libritts_301"],
            )

            # Cleanup MUST never touch files inside symlinked/junctioned mounted input directories
            removed = _cleanup_downloaded_archives(cache_root / "aishell3", "data_aishell3.tgz")
            self.assertEqual(removed, [])
            self.assertTrue(fake_arch.is_file())

    def test_real_staged_hq_packs_if_present(self) -> None:
        if not (HQ_PACKS_DIR / "zhen_multiregister_summary.json").is_file():
            self.skipTest("hq_packs/ not staged in local multilingual dir")

        # (a) Default router & default base_policy="auto" keep strict M6/M9 invariance even with hq_packs/ on disk
        default_router = get_default_base_router()
        self.assertEqual(default_router.list_bases(available_only=True), [SF_FEMALE_BASE_ID, MALE_BASE_ID])
        self.assertEqual(default_router.select(None, base_policy="auto", lang="en").base_id, SF_FEMALE_BASE_ID)

        # (b) Opt-in router discovers all 6 bases and auto_multiregister routes each zhen_* register
        router = get_default_base_router(include_hq_packs=True)
        self.assertEqual(
            router.list_bases(available_only=True),
            [SF_FEMALE_BASE_ID, MALE_BASE_ID, *ZHEN_REGISTER_BASE_IDS],
        )
        self.assertEqual(router.select(None, base_policy="auto_multiregister", lang="en").base_id, SF_FEMALE_BASE_ID)

        f0s: list[float] = []
        for reg_id in ZHEN_REGISTER_BASE_IDS:
            kb_p = HQ_PACKS_DIR / f"knowledge_{reg_id}_stage17.npz"
            self.assertTrue(kb_p.is_file())
            with np.load(kb_p, allow_pickle=False) as arc:
                f0s.append(float(arc["speaker_f0_med_hz"][0]))
            prof = VoiceCloneProfile.from_json(
                (HQ_PACKS_DIR / f"{reg_id}_zh_profile.json").read_text(encoding="utf-8")
            )
            dec_auto = router.select(prof, base_policy="auto", lang="zh", require_available=True)
            self.assertIn(dec_auto.base_id, (SF_FEMALE_BASE_ID, MALE_BASE_ID))
            dec = router.select(prof, base_policy="auto_multiregister", lang="zh", require_available=True)
            self.assertEqual(dec.base_id, reg_id)
        self.assertEqual(f0s, sorted(f0s))

        prof_bass = VoiceCloneProfile.from_json(
            (HQ_PACKS_DIR / "zhen_male_bass_en_profile.json").read_text(encoding="utf-8")
        )
        with tempfile.TemporaryDirectory() as td:
            emp = Path(td)
            for tier in ("realtime", "hq"):
                for txt in ("清晨的风很轻。", "Good morning, clear audio check.", "[ja]こんにちは。[/ja]", "[ko]안녕하세요.[/ko]"):
                    w_def, _, m_def = synthesize_multilingual_native(
                        txt, target_profile=prof_bass, base_policy="auto", xling_clone=True, quality_tier=tier, seed=2026
                    )
                    w_emp, _, m_emp = synthesize_multilingual_native(
                        txt, target_profile=prof_bass, base_policy="auto", xling_clone=True, quality_tier=tier, hq_packs_dir=emp, seed=2026
                    )
                    self.assertIn(m_def["base_id"], ("sf", "male"))
                    self.assertEqual(m_def["base_id"], m_emp["base_id"])
                    self.assertEqual(float(np.max(np.abs(w_def - w_emp))), 0.0)

            for alias, exp_base in (
                ("bass", "zhen_male_bass"),
                ("baritone", "zhen_male_baritone"),
                ("alto", "zhen_female_alto"),
                ("bright", "zhen_female_bright"),
            ):
                w_reg, _, m_reg = synthesize_multilingual_native(
                    "Clear audio check.", target_profile=prof_bass, base_policy=alias, xling_clone=True, seed=2026
                )
                self.assertEqual(m_reg["base_id"], exp_base)
                self.assertTrue(np.all(np.isfinite(w_reg)) and len(w_reg) > 2000)

        wav_en, _, meta_en = synthesize_multilingual_native(
            "Good morning, clear audio check.",
            target_profile=prof_bass,
            base_policy="auto_multiregister",
            xling_clone=True,
            seed=2026,
        )
        self.assertEqual(meta_en["base_id"], "zhen_male_bass")
        self.assertTrue(np.all(np.isfinite(wav_en)) and len(wav_en) > 2000)

        for jk_txt in ("[ja]こんにちは。[/ja]", "[ko]안녕하세요.[/ko]"):
            wav_jk, _, meta_jk = synthesize_multilingual_native(
                jk_txt,
                target_profile=prof_bass,
                base_policy="auto_multiregister",
                xling_clone=True,
                seed=2026,
            )
            wav_jk_auto, _, _ = synthesize_multilingual_native(
                jk_txt,
                target_profile=prof_bass,
                base_policy="auto",
                xling_clone=True,
                seed=2026,
            )
            self.assertIn(meta_jk["base_id"], ("sf", "male"))
            self.assertEqual(float(np.max(np.abs(wav_jk - wav_jk_auto))), 0.0)
            self.assertTrue(np.all(np.isfinite(wav_jk)) and len(wav_jk) > 2000)


if __name__ == "__main__":
    unittest.main()
