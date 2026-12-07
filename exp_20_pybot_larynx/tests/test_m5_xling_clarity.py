"""Unit tests for M5 state-conditioned articulatory GMM-OT (0.0 MB ML weights)."""
from __future__ import annotations

import ast
from dataclasses import replace as dc_replace
from pathlib import Path
import unittest

import numpy as np
from numpy.fft import rfftfreq

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.clone.gmm_ot import (
    _GMM_OT_CACHE,
    _LO_BP,
    ArticulatoryGMMOT,
    GMMOTConfig,
    apply_articulatory_gmm_ot,
)
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    _quantize_cep_int8,
    encode_manifold_codebook_b64,
    load_base_speaker_profile,
    log_env_to_mel_dct,
    mel_dct_to_log_env,
)
from exp_20_pybot_larynx.clone.xling_profile import (
    DEFAULT_XLING_CLONE_CONFIG,
    M5_GMM_OT_CANDIDATE_CONFIG,
    apply_xling_clone_to_control,
    load_sf_s13_source_profile,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.multilingual import (
    DEFAULT_SEAM_PARAMS,
    register_default_frontends,
    synthesize_multilingual_native,
)
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent
from exp_20_pybot_larynx.multilingual.vowel_hiatus import (
    prepare_vowel_hiatus,
    preserve_vowel_hiatus,
)
from exp_20_pybot_larynx.tests.test_runtime_has_no_neural_imports import FORBIDDEN_TOP_LEVEL
from exp_v5_eval.metrics import check_wav_sanity

REPO_ROOT = Path(__file__).resolve().parents[2]
GMM_OT_PATH = REPO_ROOT / "exp_20_pybot_larynx" / "clone" / "gmm_ot.py"


def _make_synthetic_pool(
    n_frames: int,
    *,
    seed: int,
    mel_offset_1_7: float = 0.0,
    mel_scale_8_23: float = 1.0,
    mel_offset_8_23: float = 0.0,
    mel_scale_24_42: float = 1.0,
    sparse_single_cluster: bool = False,
    pool_hash: str | None = None,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    mel48 = np.zeros((n_frames, 48), dtype=np.float64)
    if sparse_single_cluster:
        mel48[:, 1:8] = mel_offset_1_7 + rng.normal(0.0, 0.25, size=(n_frames, 7))
        mel48[:, 8:24] = mel_offset_8_23 + rng.normal(0.0, 0.20 * mel_scale_8_23, size=(n_frames, 16))
        mel48[:, 24:43] = rng.normal(0.0, 0.10 * mel_scale_24_42, size=(n_frames, 19))
    else:
        # Multi-modal articulatory variation across frames so multiple canonical states populate
        phase = np.linspace(0.0, 6.0 * np.pi, n_frames)
        mel48[:, 1] = mel_offset_1_7 + 1.8 * np.sin(phase) + rng.normal(0.0, 0.3, size=n_frames)
        mel48[:, 2] = mel_offset_1_7 + 1.4 * np.cos(phase * 1.3) + rng.normal(0.0, 0.3, size=n_frames)
        mel48[:, 3:8] = mel_offset_1_7 + rng.normal(0.0, 0.65, size=(n_frames, 5))
        mel48[:, 8:24] = mel_offset_8_23 + rng.normal(0.0, 0.55 * mel_scale_8_23, size=(n_frames, 16))
        mel48[:, 24:43] = rng.normal(0.0, 0.35 * mel_scale_24_42, size=(n_frames, 19))

    mid, half, q = _quantize_cep_int8(mel48)
    bap6_q = np.full((n_frames, N_BAP), 20, dtype=np.uint8)
    next_idx = np.arange(1, n_frames + 1, dtype=np.int32)
    next_idx[-1] = -1
    return {
        "mel48_mid": mid,
        "mel48_half": half,
        "mel48_q": q,
        "bap6_q": bap6_q,
        "next_idx": next_idx,
        "n_clips": 2,
        "pool_hash": pool_hash or f"syn_{seed}_{n_frames}",
    }


def _make_profile_with_pool(base: VoiceCloneProfile, pool: dict[str, object] | None, *, pid: str, f_scale: float = 1.0) -> VoiceCloneProfile:
    return dc_replace(
        base,
        profile_id=pid,
        f1_median_hz=round(float(base.f1_median_hz) * f_scale, 1),
        f2_median_hz=round(float(base.f2_median_hz) * f_scale, 1),
        f3_median_hz=round(float(base.f3_median_hz) * f_scale, 1),
        n_formant_frames=max(80, int(base.n_formant_frames)),
        voiced_pool=pool,
    )


def _make_synthetic_control(n_frames: int, *, seed: int = 7) -> LarynxControl:
    rng = np.random.default_rng(seed)
    freqs = rfftfreq(N_FFT, 1.0 / SR)
    base_slope = -0.00025 * freqs
    mel48 = np.zeros((n_frames, 48), dtype=np.float64)
    phase = np.linspace(0.0, 4.0 * np.pi, n_frames)
    mel48[:, 1] = 1.2 * np.sin(phase) + rng.normal(0.0, 0.25, size=n_frames)
    mel48[:, 2] = 0.9 * np.cos(phase) + rng.normal(0.0, 0.25, size=n_frames)
    mel48[:, 3:8] = rng.normal(0.0, 0.45, size=(n_frames, 5))
    mel48[:, 8:24] = rng.normal(0.0, 0.40, size=(n_frames, 16))
    mel48[:, 24:43] = rng.normal(0.0, 0.25, size=(n_frames, 19))
    log_env = base_slope[None, :] + mel_dct_to_log_env(mel48, n_bins=N_BINS, sr=SR)

    voiced = np.ones(n_frames, dtype=bool)
    voiced[:4] = False
    voiced[-4:] = False
    f0 = np.where(voiced, 185.0 + 15.0 * np.sin(phase), 0.0)
    bap = np.full((n_frames, N_BAP), 0.08, dtype=np.float64)
    return LarynxControl(
        f0_hz=f0,
        voiced=voiced,
        log_env=log_env,
        bap=bap,
        n_samples=n_frames * HOP,
    )


class TestM5ArticulatoryGMMOT(unittest.TestCase):
    def setUp(self) -> None:
        register_default_frontends()
        self.base = load_base_speaker_profile()

    def test_framewise_power_conservation_and_unvoiced_invariance(self) -> None:
        src_pool = _make_synthetic_pool(320, seed=11, mel_offset_1_7=-1.2, mel_scale_8_23=0.8)
        tgt_pool = _make_synthetic_pool(320, seed=22, mel_offset_1_7=1.5, mel_scale_8_23=1.6, mel_offset_8_23=0.9)
        src_prof = _make_profile_with_pool(self.base, src_pool, pid="src_pwr", f_scale=1.0)
        tgt_prof = _make_profile_with_pool(self.base, tgt_pool, pid="tgt_pwr", f_scale=0.88)

        ctrl = _make_synthetic_control(96, seed=101)
        gmm = ArticulatoryGMMOT()
        out, applied = gmm.apply(ctrl, src_prof, tgt_prof, strength=0.95)
        self.assertTrue(applied)

        vm = ctrl.voiced & (ctrl.f0_hz > 40.0)
        pre_pwr = np.sum(np.exp(2.0 * ctrl.log_env[vm]), axis=1)
        post_pwr = np.sum(np.exp(2.0 * out.log_env[vm]), axis=1)
        rel_err = np.max(np.abs(post_pwr - pre_pwr) / np.maximum(pre_pwr, 1e-18))
        self.assertLess(float(rel_err), 1e-9)
        self.assertTrue(np.array_equal(out.log_env[~vm], ctrl.log_env[~vm]))

        # Also verify with real SF source profile + synthesized multilingual control
        sf_en = load_sf_s13_source_profile("en")
        sf_zh = load_sf_s13_source_profile("zh")
        _, real_ctrl, meta = synthesize_multilingual_native(
            "Hello world, testing clarity.",
            return_events=True,
            seed=2026,
        )
        out_real, applied_real = gmm.apply(real_ctrl, sf_en, sf_zh, events=meta["events"], strength=0.90)
        self.assertTrue(applied_real)
        vm_r = real_ctrl.voiced & (real_ctrl.f0_hz > 40.0)
        pre_r = np.sum(np.exp(2.0 * real_ctrl.log_env[vm_r]), axis=1)
        post_r = np.sum(np.exp(2.0 * out_real.log_env[vm_r]), axis=1)
        self.assertLess(float(np.max(np.abs(post_r - pre_r) / np.maximum(pre_r, 1e-18))), 1e-9)
        self.assertTrue(np.array_equal(out_real.log_env[~vm_r], real_ctrl.log_env[~vm_r]))

    def test_mel_1_7_displacement_cap_across_manners(self) -> None:
        # Huge Mel[1..7] pool difference so raw shift would easily exceed manner caps
        src_pool = _make_synthetic_pool(360, seed=31, mel_offset_1_7=-3.5, mel_scale_8_23=0.7)
        tgt_pool = _make_synthetic_pool(360, seed=32, mel_offset_1_7=+3.5, mel_scale_8_23=1.8, mel_offset_8_23=1.1)
        src_prof = _make_profile_with_pool(self.base, src_pool, pid="src_cap")
        tgt_prof = _make_profile_with_pool(self.base, tgt_pool, pid="tgt_cap")

        # 84 frames: 4..24 vowel, 24..44 glide, 44..64 nasal, 64..80 voiced_obstruent
        ctrl = _make_synthetic_control(84, seed=55)
        events = [
            PhoneEvent(ipa="SIL", allophone="SIL", lang="en", phone_key="en:SIL", prosody_tag=0, start_fr=0, end_fr=4, is_pause=True),
            PhoneEvent(ipa="a", allophone="a", lang="en", phone_key="en:a", prosody_tag=1, start_fr=4, end_fr=24, is_vowel=True),
            PhoneEvent(ipa="j", allophone="j", lang="en", phone_key="en:j", prosody_tag=0, start_fr=24, end_fr=44),
            PhoneEvent(ipa="m", allophone="m", lang="en", phone_key="en:m", prosody_tag=0, start_fr=44, end_fr=64),
            PhoneEvent(ipa="z", allophone="z", lang="en", phone_key="en:z", prosody_tag=0, start_fr=64, end_fr=80),
            PhoneEvent(ipa="SIL", allophone="SIL", lang="en", phone_key="en:SIL", prosody_tag=0, start_fr=80, end_fr=84, is_pause=True),
        ]

        cfg = GMMOTConfig()
        out, applied = apply_articulatory_gmm_ot(ctrl, src_prof, tgt_prof, events=events, strength=1.0, cfg=cfg)
        self.assertTrue(applied)

        delta_mel = log_env_to_mel_dct(out.log_env - ctrl.log_env, n_dim=48, sr=SR)
        lo_norms = np.linalg.norm(delta_mel[:, 1:8], axis=1)
        mid_norms = np.linalg.norm(delta_mel[:, 8:24], axis=1)

        v_max = float(np.max(lo_norms[4:24]))
        g_max = float(np.max(lo_norms[24:44]))
        n_max = float(np.max(lo_norms[44:64]))
        o_max = float(np.max(lo_norms[64:80]))

        self.assertLessEqual(v_max, cfg.cap_lo_l2_vowel + 1e-6)
        self.assertLessEqual(g_max, cfg.cap_lo_l2_glide + 1e-6)
        self.assertLessEqual(n_max, cfg.cap_lo_l2_nasal + 1e-6)
        self.assertLessEqual(o_max, cfg.cap_lo_l2_obstruent + 1e-6)
        # Vowels are permitted strictly more F1-F2 shift than glides > nasals > obstruents
        self.assertGreater(v_max, g_max)
        self.assertGreater(g_max, n_max)
        self.assertGreater(n_max, o_max)
        # Speaker identity core Mel[8..23] transforms substantially more than capped Mel[1..7]
        self.assertGreater(float(np.mean(mid_norms[4:80])), float(np.mean(lo_norms[4:80])))

    def test_k16_anchors_and_sparse_state_shrinkage(self) -> None:
        src_pool = _make_synthetic_pool(300, seed=41)
        tgt_pool = _make_synthetic_pool(40, seed=42, sparse_single_cluster=True, mel_offset_8_23=0.6)
        src_prof = _make_profile_with_pool(self.base, src_pool, pid="src_k16")
        tgt_prof = _make_profile_with_pool(self.base, tgt_pool, pid="tgt_sparse")

        for k in (12, 16):
            gmm = ArticulatoryGMMOT(GMMOTConfig(n_states=k))
            model = gmm.fit(src_prof, tgt_prof)
            self.assertIsNotNone(model)
            assert model is not None
            self.assertEqual(model.n_states, k)
            self.assertTrue(np.all(np.isfinite(model.ms_states)))
            self.assertTrue(np.all(np.isfinite(model.mt_states)))
            self.assertTrue(np.all(np.isfinite(model.w_mid_states)))
            self.assertTrue(np.all(np.isfinite(model.w_hi_states)))
            # Sparse target states shrink smoothly toward global target mean
            sparse_idx = int(np.argmin(model.tgt_state_counts))
            dist_to_global = float(np.linalg.norm(model.mt_states[sparse_idx] - model.mt_global))
            self.assertLess(dist_to_global, 0.5)

            ctrl = _make_synthetic_control(48, seed=43)
            out, applied = gmm.apply(ctrl, src_prof, tgt_prof, strength=0.85)
            self.assertTrue(applied)
            self.assertTrue(np.all(np.isfinite(out.log_env)))

    def test_fallback_safety_on_small_and_missing_pools(self) -> None:
        valid_pool = _make_synthetic_pool(120, seed=61)
        small_pool = _make_synthetic_pool(23, seed=62)
        boundary_pool = _make_synthetic_pool(24, seed=63)

        p_valid = _make_profile_with_pool(self.base, valid_pool, pid="p_valid")
        p_none = _make_profile_with_pool(self.base, None, pid="p_none")
        p_small = _make_profile_with_pool(self.base, small_pool, pid="p_small")
        p_bound = _make_profile_with_pool(self.base, boundary_pool, pid="p_bound")

        ctrl = _make_synthetic_control(48, seed=64)
        gmm = ArticulatoryGMMOT()

        for sp, tp in (
            (p_none, p_valid),
            (p_valid, p_none),
            (p_small, p_valid),
            (p_valid, p_small),
        ):
            out, applied = gmm.apply(ctrl, sp, tp, strength=0.90)
            self.assertFalse(applied)
            self.assertTrue(np.array_equal(out.log_env, ctrl.log_env))

        # Exactly 24 frames meets min_pool_frames=24
        out_ok, applied_ok = gmm.apply(ctrl, p_valid, p_bound, strength=0.90)
        self.assertTrue(applied_ok)
        self.assertTrue(np.all(np.isfinite(out_ok.log_env)))

        # Zero strength or too few voiced frames falls back cleanly
        out_zero, applied_zero = gmm.apply(ctrl, p_valid, p_bound, strength=0.0)
        self.assertFalse(applied_zero)
        self.assertTrue(np.array_equal(out_zero.log_env, ctrl.log_env))

        ctrl_tiny = _make_synthetic_control(10, seed=65)
        ctrl_tiny.voiced[:] = False
        ctrl_tiny.voiced[2:4] = True
        ctrl_tiny.f0_hz[:] = 0.0
        ctrl_tiny.f0_hz[2:4] = 180.0
        out_tiny, applied_tiny = gmm.apply(ctrl_tiny, p_valid, p_bound, strength=0.90)
        self.assertFalse(applied_tiny)
        self.assertTrue(np.array_equal(out_tiny.log_env, ctrl_tiny.log_env))

    def test_determinism_cache_and_zero_nan_inf(self) -> None:
        # Degenerate zero-variance pool + non-degenerate pool
        deg_pool = _make_synthetic_pool(64, seed=71, mel_scale_8_23=0.0, mel_scale_24_42=0.0, sparse_single_cluster=True)
        norm_pool = _make_synthetic_pool(180, seed=72)
        p_deg = _make_profile_with_pool(self.base, deg_pool, pid="p_deg")
        p_norm = _make_profile_with_pool(self.base, norm_pool, pid="p_norm")

        ctrl = _make_synthetic_control(64, seed=73)
        gmm = ArticulatoryGMMOT()

        _GMM_OT_CACHE.clear()
        out1, ok1 = gmm.apply(ctrl, p_deg, p_norm, strength=0.90)
        cache_len = len(_GMM_OT_CACHE)
        out2, ok2 = gmm.apply(ctrl, p_deg, p_norm, strength=0.90)
        self.assertTrue(ok1 and ok2)
        self.assertEqual(cache_len, 1)
        self.assertEqual(len(_GMM_OT_CACHE), 1)
        self.assertTrue(np.all(np.isfinite(out1.log_env)))
        self.assertTrue(np.array_equal(out1.log_env, out2.log_env))

        # Different cfg_key creates distinct cache entry
        gmm_alt = ArticulatoryGMMOT(GMMOTConfig(reg_rel_mid=0.55))
        out3, ok3 = gmm_alt.apply(ctrl, p_deg, p_norm, strength=0.90)
        self.assertTrue(ok3)
        self.assertEqual(len(_GMM_OT_CACHE), 2)
        self.assertTrue(np.all(np.isfinite(out3.log_env)))
        self.assertFalse(np.allclose(out1.log_env, out3.log_env))

    def test_mean_aligned_mode_and_lo_bp_guardrail_on_real_profiles(self) -> None:
        sf_en = load_sf_s13_source_profile("en")
        sf_zh = load_sf_s13_source_profile("zh")
        _, ctrl, meta = synthesize_multilingual_native(
            "The morning train arrived right on time.",
            return_events=True,
            seed=2026,
        )
        cfg = GMMOTConfig(mean_aligned_already=True)
        out, applied = apply_articulatory_gmm_ot(
            ctrl, sf_en, sf_zh, events=meta["events"], strength=0.90, cfg=cfg
        )
        self.assertTrue(applied)
        self.assertTrue(np.all(np.isfinite(out.log_env)))

        vm = ctrl.voiced & (ctrl.f0_hz > 40.0)
        delta_env = out.log_env[vm] - ctrl.log_env[vm]
        # Where _LO_BP == 0 (< 60 Hz and > 10.7 kHz), spectral shape change is purely the scalar power offset
        m_zero_bp = _LO_BP < 1e-9
        self.assertTrue(np.any(m_zero_bp))
        zero_bp_spread = np.max(np.ptp(delta_env[:, m_zero_bp], axis=1))
        self.assertLess(float(zero_bp_spread), 1e-9)

        # Verify manner caps hold on real PhoneEvent timeline too
        delta_mel = log_env_to_mel_dct(delta_env, n_dim=48, sr=SR)
        lo_norms = np.linalg.norm(delta_mel[:, 1:8], axis=1)
        self.assertLessEqual(float(np.max(lo_norms)), cfg.cap_lo_l2_vowel + 1e-6)

    def test_xling_profile_m5_wiring_and_ko_slew_guard(self) -> None:
        self.assertFalse(DEFAULT_XLING_CLONE_CONFIG.mel_gmm_ot)
        self.assertFalse(DEFAULT_XLING_CLONE_CONFIG.use_synth_source_for_xling)
        self.assertTrue(M5_GMM_OT_CANDIDATE_CONFIG.mel_gmm_ot)
        self.assertTrue(M5_GMM_OT_CANDIDATE_CONFIG.use_synth_source_for_xling)

        tgt = load_sf_s13_source_profile("zh")
        # 1. Cross-lingual English & code-switched zh+en with M5_GMM_OT_CANDIDATE_CONFIG
        for txt, expected_srcs in (
            ("The morning train arrived right on time.", ("sf_s13_en", "sf_s13_en_p4")),
            ("这个 API 的 latency 明显降低了。", None),
        ):
            wav, ctrl, meta = synthesize_multilingual_native(
                txt,
                seam_params=DEFAULT_SEAM_PARAMS,
                target_profile=tgt,
                xling_clone=True,
                target_enroll_lang="zh",
                xling_cfg=M5_GMM_OT_CANDIDATE_CONFIG,
                seed=2026,
            )
            self.assertTrue(check_wav_sanity(wav, SR, expected_sr=SR)["ok"])
            self.assertTrue(np.all(np.isfinite(ctrl.log_env)))
            self.assertTrue(bool(meta["clone"].get("mel_gmm_ot")))
            if expected_srcs is not None:
                self.assertIn(meta["clone"]["src_profile_id"], expected_srcs)

        # 2. Fallback when tgt.voiced_pool is None:
        #    - profile with codebook falls back to Mel-CORAL OT
        #    - profile without pool or codebook skips both cleanly
        tgt_nopool_nocb = dc_replace(tgt, voiced_pool=None)
        wav_fb, ctrl_fb, meta_fb = synthesize_multilingual_native(
            "Please open the configuration file.",
            seam_params=DEFAULT_SEAM_PARAMS,
            target_profile=tgt_nopool_nocb,
            xling_clone=True,
            target_enroll_lang="zh",
            xling_cfg=M5_GMM_OT_CANDIDATE_CONFIG,
            seed=2026,
        )
        self.assertTrue(check_wav_sanity(wav_fb, SR, expected_sr=SR)["ok"])
        self.assertFalse(bool(meta_fb["clone"].get("mel_gmm_ot")))
        self.assertFalse(bool(meta_fb["clone"].get("mel_coral_ot")))

        # Profile with >=24-frame manifold_codebook_b64 falls back to Mel-CORAL when voiced_pool=None
        rng_cb = np.random.default_rng(77)
        cb_b64 = encode_manifold_codebook_b64(
            rng_cb.normal(0.0, 0.5, size=(32, 48)),
            np.full((32, 6), 0.1, dtype=np.float64),
            rng_cb.normal(0.0, 0.4, size=(12, 28)),
            np.ones(12, dtype=np.float64),
        )
        tgt_cb = dc_replace(tgt, voiced_pool=None, manifold_codebook_b64=cb_b64)
        wav_cb, _, meta_cb = synthesize_multilingual_native(
            "Please open the configuration file.",
            seam_params=DEFAULT_SEAM_PARAMS,
            target_profile=tgt_cb,
            xling_clone=True,
            target_enroll_lang="zh",
            xling_cfg=M5_GMM_OT_CANDIDATE_CONFIG,
            seed=2026,
        )
        self.assertTrue(check_wav_sanity(wav_cb, SR, expected_sr=SR)["ok"])
        self.assertFalse(bool(meta_cb["clone"].get("mel_gmm_ot")))
        self.assertTrue(bool(meta_cb["clone"].get("mel_coral_ot")))

        # 3. Korean post-F0 slew guard & voiced-boundary safety
        ko_ctrl = _make_synthetic_control(48, seed=88)
        ko_ctrl.f0_hz[18] = 285.0  # > 0.70 st jump spike
        ko_ctrl.voiced[2] = True
        ko_ctrl.f0_hz[2] = 15.0    # degenerate sub-40Hz voiced boundary frame
        ko_ctrl.f0_hz[1] = 120.0   # stray F0 on unvoiced frame
        ko_events = [
            PhoneEvent(ipa="SIL", allophone="SIL", lang="ko", phone_key="ko:SIL", prosody_tag=0, start_fr=0, end_fr=4, is_pause=True),
            PhoneEvent(ipa="a", allophone="a", lang="ko", phone_key="ko:a", prosody_tag=1, start_fr=4, end_fr=44, is_vowel=True),
            PhoneEvent(ipa="SIL", allophone="SIL", lang="ko", phone_key="ko:SIL", prosody_tag=0, start_fr=44, end_fr=48, is_pause=True),
        ]
        ko_out, _, _ = apply_xling_clone_to_control(
            ko_ctrl,
            ko_events,
            tgt,
            strength=0.90,
            target_enroll_lang="zh",
            cfg=M5_GMM_OT_CANDIDATE_CONFIG,
        )
        self.assertFalse(bool(ko_out.voiced[2]))
        self.assertEqual(float(ko_out.f0_hz[1]), 0.0)
        self.assertEqual(float(ko_out.f0_hz[2]), 0.0)
        idx_v = np.flatnonzero(ko_out.voiced & (ko_out.f0_hz > 40.0))
        adj = idx_v[1:] == (idx_v[:-1] + 1)
        df0 = np.abs(12.0 * np.log2(ko_out.f0_hz[idx_v[1:][adj]] / ko_out.f0_hz[idx_v[:-1][adj]]))
        self.assertLessEqual(float(np.max(df0)), 0.75)

    def test_generalized_vowel_hiatus_and_xling_vv_boundaries(self) -> None:
        n = 80
        src = LarynxControl(
            np.full(n, 150.0),
            np.ones(n, dtype=bool),
            np.zeros((n, 9), dtype=np.float64),
            np.zeros((n, N_BAP), dtype=np.float64),
            n_fft=16,
        )
        # 1. Cross-lingual zh->en V-V boundary (frames 10..40 -> 40..70)
        ev_vv = [
            PhoneEvent("a", "a", "zh", "zh:a", 1, 10, 40, word_id="w_zh", is_vowel=True),
            PhoneEvent("aɪ", "AY", "en", "en:AY", 0, 40, 70, word_id="w_en", is_vowel=True),
        ]
        src.log_env[39:42] -= 1.0  # ~8.7 dB dip right at V-V seam
        pre = prepare_vowel_hiatus(src, ev_vv)
        self.assertGreater(float(pre.log_env[40, 0]), float(src.log_env[40, 0]))
        # Outer steady nuclei (frames 10..20 and 60..70) are untouched by prepare & preserve
        np.testing.assert_array_equal(pre.log_env[:25], src.log_env[:25])
        np.testing.assert_array_equal(pre.log_env[55:], src.log_env[55:])

        # 2. Generalized English stressed->unstressed diphthong hiatus (e.g. "chaos": eɪ -> ɑ, 1 -> 0)
        ev_en = [
            PhoneEvent("eɪ", "EY", "en", "en:EY", 1, 10, 40, word_id="chaos", is_vowel=True),
            PhoneEvent("ɑ", "AA", "en", "en:AA", 0, 40, 70, word_id="chaos", is_vowel=True),
        ]
        frames = np.arange(n)
        cloned = pre.copy()
        cloned.log_env[:, 3] += (-1.0) ** frames * 0.4 + 1.0
        post = preserve_vowel_hiatus(pre, cloned, ev_en)
        # Steady outer vowel interiors untouched (ECAPA preservation), junction smoothed
        np.testing.assert_array_equal(post.log_env[:28], cloned.log_env[:28])
        np.testing.assert_array_equal(post.log_env[52:], cloned.log_env[52:])
        self.assertGreater(float(np.max(np.abs(post.log_env[35:45] - cloned.log_env[35:45]))), 0.05)

    def test_ast_zero_neural_imports_and_no_xling_cycle(self) -> None:
        self.assertTrue(GMM_OT_PATH.is_file())
        tree = ast.parse(GMM_OT_PATH.read_text(encoding="utf-8"), filename=str(GMM_OT_PATH))
        bad: list[str] = []
        imports_xling_profile = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top in FORBIDDEN_TOP_LEVEL:
                        bad.append(alias.name)
                    if "xling_profile" in alias.name:
                        imports_xling_profile = True
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                if top in FORBIDDEN_TOP_LEVEL:
                    bad.append(node.module)
                if "xling_profile" in node.module:
                    imports_xling_profile = True
        self.assertEqual(bad, [], f"Forbidden imports in gmm_ot.py: {bad}")
        self.assertFalse(imports_xling_profile, "gmm_ot.py must not import xling_profile (circular risk)")


if __name__ == "__main__":
    unittest.main()
