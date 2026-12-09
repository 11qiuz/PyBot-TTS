"""Unit tests for P3 timbre ceiling kernel (Mel-CORAL OT, source pools, safety guards)."""
from __future__ import annotations

from dataclasses import replace as dc_replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import extract_clone_profile
from exp_20_pybot_larynx.clone.profile import encode_manifold_codebook_b64
from exp_20_pybot_larynx.clone.xling_profile import (
    DEFAULT_XLING_CLONE_CONFIG,
    SF_S13_EN_POOL_PATH,
    SF_S13_JA_POOL_PATH,
    SF_S13_ZH_POOL_PATH,
    XlingCloneConfig,
    _coral_transform_rel,
    apply_xling_clone_to_control,
    load_sf_s13_source_profile,
)
from exp_20_pybot_larynx.multilingual import (
    DEFAULT_SEAM_PARAMS,
    register_default_frontends,
    synthesize_multilingual_native,
)
from exp_v5_eval.metrics import check_wav_sanity
from exp_v6_vocoder import vocoder as v6_voc
from pybot_webui.engine import LarynxStudioEngine

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_SSB_WAV = REPO_ROOT / "legacy" / "exp_v8_data" / "corpus" / "zh" / "SSB0073" / "SSB00730001.wav"
SAMPLE_SSB_WAV2 = REPO_ROOT / "legacy" / "exp_v8_data" / "corpus" / "zh" / "SSB0073" / "SSB00730002.wav"
_SSB_PAIR_CACHE: tuple[np.ndarray, np.ndarray, bytes] | None = None


def _get_ssb_pair_wavs() -> tuple[np.ndarray, np.ndarray, bytes]:
    global _SSB_PAIR_CACHE
    if SAMPLE_SSB_WAV.is_file() and SAMPLE_SSB_WAV2.is_file():
        w1, sr1 = v6_voc.read_wav_mono(SAMPLE_SSB_WAV)
        w2, sr2 = v6_voc.read_wav_mono(SAMPLE_SSB_WAV2)
        if sr1 != SR or sr2 != SR:
            raise AssertionError(f"Expected {SR} Hz samples, got {sr1}, {sr2}")
        return w1, w2, SAMPLE_SSB_WAV.read_bytes()
    if _SSB_PAIR_CACHE is None:
        eng = LarynxStudioEngine()
        eng.ensure_ready()
        r1 = eng.synthesize_segment(
            "今天天气真不错，我们去公园散步吧，测试男声参考样本。",
            {"preset_id": "male_mature", "seed": 42},
        )
        r2 = eng.synthesize_segment(
            "春风吹过湖面，空气格外清新，微风拂过树梢。",
            {"preset_id": "male_mature", "seed": 43},
        )
        _SSB_PAIR_CACHE = (
            np.asarray(r1.samples, dtype=np.float64),
            np.asarray(r2.samples, dtype=np.float64),
            r1.wav_bytes,
        )
    return _SSB_PAIR_CACHE


def _adjacent_df0_st(ctrl) -> np.ndarray:
    vm = np.asarray(ctrl.voiced, dtype=bool) & (np.asarray(ctrl.f0_hz, dtype=np.float64) > 40.0)
    idx_v = np.flatnonzero(vm)
    if len(idx_v) < 2:
        return np.zeros(0, dtype=np.float64)
    adj = idx_v[1:] == (idx_v[:-1] + 1)
    if not np.any(adj):
        return np.zeros(0, dtype=np.float64)
    return np.abs(12.0 * np.log2(ctrl.f0_hz[idx_v[1:][adj]] / ctrl.f0_hz[idx_v[:-1][adj]]))


class TestP3TimbreCeiling(unittest.TestCase):
    def setUp(self) -> None:
        register_default_frontends()

    def tearDown(self) -> None:
        register_default_frontends()

    def test_sf_s13_source_profiles_and_pools_allow_pickle_false(self) -> None:
        for lang, pool_path in (
            ("zh", SF_S13_ZH_POOL_PATH),
            ("en", SF_S13_EN_POOL_PATH),
            ("ja", SF_S13_JA_POOL_PATH),
        ):
            self.assertTrue(pool_path.is_file(), f"Missing pool {pool_path}")
            with np.load(pool_path, allow_pickle=False) as d:
                self.assertIn("mel48_q", d)
                self.assertGreater(len(d["mel48_q"]), 1000)

            prof = load_sf_s13_source_profile(lang)
            self.assertEqual(prof.profile_id, f"sf_s13_{lang}")
            self.assertIsNotNone(prof.voiced_pool)
            self.assertIn("mel48_q", prof.voiced_pool)

    def test_mel_coral_ot_with_pool_and_graceful_fallback(self) -> None:
        w1, w2, _ = _get_ssb_pair_wavs()

        prof = extract_clone_profile([w1, w2], name="ssb_test", profile_id="ssb_test", orig_sr_hint=SR)
        cfg = dc_replace(DEFAULT_XLING_CLONE_CONFIG, mel_coral_ot=True)

        y_pool, c_pool, meta_pool = synthesize_multilingual_native(
            "The morning train arrived right on time at the central station.",
            seam_params=DEFAULT_SEAM_PARAMS,
            target_profile=prof,
            xling_clone=True,
            target_enroll_lang="zh",
            xling_cfg=cfg,
            return_events=True,
            seed=2026,
        )
        self.assertTrue(check_wav_sanity(y_pool, SR, expected_sr=SR)["ok"])
        self.assertTrue(bool(meta_pool["clone"].get("mel_coral_ot")))
        self.assertTrue(np.all(np.isfinite(c_pool.log_env)))

        # Fallback 1: voiced_pool=None -> falls back to manifold_codebook_b64 without crashing
        prof_nopool = dc_replace(prof, voiced_pool=None)
        y_nopool, c_nopool, _ = synthesize_multilingual_native(
            "The morning train arrived right on time at the central station.",
            seam_params=DEFAULT_SEAM_PARAMS,
            target_profile=prof_nopool,
            xling_clone=True,
            target_enroll_lang="zh",
            xling_cfg=cfg,
            seed=2026,
        )
        self.assertTrue(check_wav_sanity(y_nopool, SR, expected_sr=SR)["ok"])
        self.assertTrue(np.all(np.isfinite(c_nopool.log_env)))

        # Fallback 2: voiced_pool=None and tiny codebook (< 24 frames) -> graceful Mel-CORAL skip
        tiny_cb = encode_manifold_codebook_b64(
            np.zeros((8, 48), dtype=np.float64),
            np.zeros((8, 6), dtype=np.float64),
            np.zeros((4, 28), dtype=np.float64),
            np.ones(12, dtype=np.float64),
        )
        prof_tiny = dc_replace(prof, voiced_pool=None, manifold_codebook_b64=tiny_cb)
        _, ctrl_base, meta_ev = synthesize_multilingual_native(
            "The morning train arrived right on time at the central station.",
            return_events=True,
            seed=2026,
        )
        ctrl_tiny, _ph, meta_tiny = apply_xling_clone_to_control(
            ctrl_base,
            meta_ev["events"],
            prof_tiny,
            strength=0.90,
            target_enroll_lang="zh",
            seam_params=DEFAULT_SEAM_PARAMS,
            cfg=cfg,
        )
        self.assertFalse(bool(meta_tiny.get("mel_coral_ot")))
        self.assertTrue(np.all(np.isfinite(ctrl_tiny.log_env)))

    def test_bap0_and_en_f0_slew_bounds(self) -> None:
        w1, w2, _ = _get_ssb_pair_wavs()
        prof = extract_clone_profile([w1, w2], name="ssb_slew", profile_id="ssb_slew", orig_sr_hint=SR)
        cfg = dc_replace(DEFAULT_XLING_CLONE_CONFIG, mel_coral_ot=True)

        wav, ctrl, _ = synthesize_multilingual_native(
            "David bought a bright blue bicycle and rode down the gravel road behind the garden.",
            seam_params=DEFAULT_SEAM_PARAMS,
            target_profile=prof,
            xling_clone=True,
            target_enroll_lang="zh",
            xling_cfg=cfg,
            seed=412,
        )
        self.assertTrue(check_wav_sanity(wav, SR, expected_sr=SR)["ok"])
        vm = np.asarray(ctrl.voiced, dtype=bool) & (np.asarray(ctrl.f0_hz, dtype=np.float64) > 40.0)
        bap0_med = float(np.median(ctrl.bap[vm, 0]))
        self.assertLess(bap0_med, 0.25)

        df0 = _adjacent_df0_st(ctrl)
        self.assertGreater(len(df0), 20)
        self.assertLessEqual(float(np.percentile(df0, 95)), 0.75)
        self.assertLessEqual(float(np.max(df0)), 0.95)

    def test_uncloned_mel_lsd_zero_invariance(self) -> None:
        for txt in (
            "今天天气真好，我们去公园散步吧。",
            "The morning train arrived right on time at the central station.",
        ):
            y1, c1, _ = synthesize_multilingual_native(txt, xling_clone=False, seed=2026)
            y2, c2, _ = synthesize_multilingual_native(txt, xling_clone=True, seed=2026)
            self.assertEqual(len(y1), len(y2))
            self.assertEqual(float(np.max(np.abs(y1 - y2))), 0.0)
            lsd_db = float(np.mean(np.sqrt(np.mean((8.685889638065035 * (c1.log_env - c2.log_env)) ** 2, axis=1))))
            self.assertEqual(lsd_db, 0.0)

    def test_webui_multilingual_s13_clone_e2e(self) -> None:
        _, _, w1_bytes = _get_ssb_pair_wavs()
        with tempfile.TemporaryDirectory() as tmpdir:
            eng = LarynxStudioEngine(
                default_save_dir=Path(tmpdir),
                clone_dir=Path(tmpdir) / "clones",
            )
            eng.ensure_ready()
            prof = eng.extract_and_save_clone_profile("SSBMaleP3", [w1_bytes], save_to_disk=False)
            rec = eng.synthesize_segment(
                "Please open the configuration file on your desk.",
                {
                    "engine_mode": "multilingual_s13",
                    "primary_lang": "en",
                    "clone_profile_id": prof.profile_id,
                    "imitation_strength": 0.90,
                    "seed": 123,
                },
            )
            self.assertGreater(len(rec.wav_bytes), 4000)
            self.assertLess(rec.f0_median_hz, 170.0)

    def test_coral_transform_rel_scale_invariance_and_same_lang_path(self) -> None:
        rng = np.random.default_rng(2026)
        # 1. Realistic low-variance upper-Mel dims (std ~ 0.2 -> 0.4): relative reg preserves covariance scaling
        xs = rng.normal(0.0, 1.0, size=(300, 6))
        xs[:, 5] *= 0.20
        xt = rng.normal(0.5, 1.0, size=(300, 6))
        xt[:, 5] *= 0.40
        ms, mt, w_rel = _coral_transform_rel(xs, xt, reg_rel=0.35)
        self.assertEqual(ms.shape, (6,))
        self.assertEqual(mt.shape, (6,))
        self.assertEqual(w_rel.shape, (6, 6))
        self.assertTrue(np.all(np.isfinite(w_rel)))
        self.assertGreater(float(abs(w_rel[5, 5])), 1.50)

        # 2. Near-zero degenerate variance dims (below 1e-4 floor) remain finite and well-conditioned
        xs_deg = xs.copy()
        xt_deg = xt.copy()
        xs_deg[:, 5] *= 1e-3
        xt_deg[:, 5] *= 1.5e-3
        _, _, w_deg = _coral_transform_rel(xs_deg, xt_deg, reg_rel=0.35)
        self.assertTrue(np.all(np.isfinite(w_deg)))
        self.assertLess(float(np.max(np.abs(w_deg))), 10.0)

        w1, w2, _ = _get_ssb_pair_wavs()
        prof = extract_clone_profile([w1, w2], name="ssb_same", profile_id="ssb_same", orig_sr_hint=SR)
        wav_zh, c_zh, meta_zh = synthesize_multilingual_native(
            "今天天气真好，我们去公园散步吧。",
            seam_params=DEFAULT_SEAM_PARAMS,
            target_profile=prof,
            xling_clone=True,
            target_enroll_lang="zh",
            return_events=True,
            seed=2026,
        )
        self.assertTrue(check_wav_sanity(wav_zh, SR, expected_sr=SR)["ok"])
        self.assertTrue(bool(meta_zh["clone"].get("mel_coral_ot")))
        self.assertFalse(bool(meta_zh["clone"].get("is_cross_lingual")))
        self.assertTrue(np.all(np.isfinite(c_zh.log_env)))


if __name__ == "__main__":
    unittest.main()
