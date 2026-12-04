"""Unit tests for M8 ScaledTimbreField (RFF capacity, KNN contrastive residual, allow_pickle=False NPZ)."""
from __future__ import annotations

import ast
from pathlib import Path
import tempfile
import unittest

import numpy as np

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.clone.hq_refine import HQRefineConfig, refine_hq_control
from exp_20_pybot_larynx.clone.paired_timbre_model import SpeakerDescriptor, TrainingUtterance
from exp_20_pybot_larynx.clone.profile import (
    _quantize_cep_int8,
    load_base_speaker_profile,
    log_env_to_mel_dct,
    mel_dct_to_log_env,
)
from exp_20_pybot_larynx.clone.scaled_timbre_field import (
    ScaledTimbreConfig,
    ScaledTimbreField,
    ScaledTrainingUtterance,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent
from exp_20_pybot_larynx.tests.test_runtime_has_no_neural_imports import FORBIDDEN_TOP_LEVEL

REPO_ROOT = Path(__file__).resolve().parents[2]
SCALED_FIELD_PATH = REPO_ROOT / "exp_20_pybot_larynx" / "clone" / "scaled_timbre_field.py"
HQ_REFINE_PATH = REPO_ROOT / "exp_20_pybot_larynx" / "clone" / "hq_refine.py"
PROBE_SCALING_PATH = REPO_ROOT / "exp_20_pybot_larynx" / "clone" / "probe_m8_scaling_curve.py"
VOICE_CUE_M8_PATH = REPO_ROOT / "exp_20_pybot_larynx" / "clone" / "build_voice_cue_17_m8.py"


def _make_synthetic_multispeaker_data(
    *,
    n_speakers: int = 4,
    n_utts_per_spk: int = 3,
    n_frames: int = 72,
    seed: int = 2026,
) -> tuple[list[ScaledTrainingUtterance], dict[str, list[np.ndarray]]]:
    rng = np.random.default_rng(seed)
    pairs: list[ScaledTrainingUtterance] = []
    enrollment: dict[str, list[np.ndarray]] = {}

    for spk_idx in range(n_speakers):
        spk_id = f"dev_spk_{spk_idx}"
        # Speaker-specific timbre signature in Mel[1..47]
        spk_mean = np.zeros(48, dtype=np.float64)
        spk_mean[1:8] = rng.normal(0.0, 0.35, size=7)
        spk_mean[8:24] = rng.normal(0.4 * (spk_idx - 1.5), 0.50, size=16)
        spk_mean[24:48] = rng.normal(0.0, 0.20, size=24)

        enroll_list: list[np.ndarray] = []
        for utt_idx in range(n_utts_per_spk):
            phase = np.linspace(0.0, 4.0 * np.pi, n_frames) + 0.4 * utt_idx
            base = np.zeros((n_frames, 48), dtype=np.float64)
            base[:, 0] = 10.0 + 1.2 * np.sin(phase)
            base[:, 1] = 1.6 * np.sin(phase) + rng.normal(0.0, 0.15, size=n_frames)
            base[:, 2] = 1.2 * np.cos(phase * 1.3) + rng.normal(0.0, 0.15, size=n_frames)
            base[:, 3:8] = rng.normal(0.0, 0.40, size=(n_frames, 5))
            base[:, 8:24] = rng.normal(0.0, 0.45, size=(n_frames, 16))
            base[:, 24:48] = rng.normal(0.0, 0.25, size=(n_frames, 24))

            # Nonlinear + temporal + speaker-specific target
            tgt = base.copy()
            tgt[:, 1:8] += spk_mean[1:8] + 0.25 * np.tanh(base[:, 1:8])
            tgt[:, 8:24] += spk_mean[8:24] + 0.35 * np.cos(0.7 * base[:, 1:2][:, :1])
            tgt[:, 24:48] += spk_mean[24:48] + 0.10 * base[:, 24:48]

            mask = np.ones(n_frames, dtype=bool)
            mask[:4] = False
            mask[-4:] = False
            f0 = np.where(mask, 160.0 + 25.0 * spk_idx + 18.0 * np.sin(phase), 0.0)
            events = [
                PhoneEvent("SIL", "SIL", "en", "en:SIL", 0, 0, 4, is_pause=True),
                PhoneEvent("a", "AA", "en", "en:AA", 1, 4, 28, is_vowel=True),
                PhoneEvent("m", "M", "en", "en:M", 0, 28, 48),
                PhoneEvent("z", "Z", "en", "en:Z", 0, 48, 68),
                PhoneEvent("SIL", "SIL", "en", "en:SIL", 0, 68, 72, is_pause=True),
            ]
            pairs.append(
                ScaledTrainingUtterance(
                    speaker=spk_id,
                    baseline=base,
                    target=tgt,
                    mask=mask,
                    f0_hz=f0,
                    events=events,
                )
            )
            enroll_list.append(tgt[mask])
        enrollment[spk_id] = enroll_list
    return pairs, enrollment


class TestM8ScaledTimbreField(unittest.TestCase):
    def test_capacity_scaling_and_fit_predict_roundtrip(self) -> None:
        pairs, enrollment = _make_synthetic_multispeaker_data(n_speakers=3, n_utts_per_spk=3, n_frames=64)
        for n_st in (16, 32, 64):
            with self.subTest(n_states=n_st):
                cfg = ScaledTimbreConfig(n_states=n_st, rff_dim=32)
                field = ScaledTimbreField.fit(pairs, enrollment, cfg=cfg)
                self.assertEqual(len(field.centers), n_st)
                self.assertEqual(field.rff_omega.shape, (32, 8))
                self.assertEqual(len(field.donor_ids), 3)

                sample = pairs[0]
                desc = field.describe(enrollment[sample.speaker])
                pred = field.predict(
                    sample.baseline,
                    desc,
                    sample.mask,
                    f0_hz=sample.f0_hz,
                    events=sample.events,
                )
                self.assertTrue(np.all(np.isfinite(pred)))
                # Mel[0] and unmasked frames stay bit-exact
                np.testing.assert_array_equal(pred[:, 0], sample.baseline[:, 0])
                assert sample.mask is not None
                np.testing.assert_array_equal(pred[~sample.mask], sample.baseline[~sample.mask])

                # Prediction reduces error vs unadapted baseline
                base_rmse = float(np.sqrt(np.mean((sample.baseline[sample.mask, 1:] - sample.target[sample.mask, 1:]) ** 2)))
                pred_rmse = float(np.sqrt(np.mean((pred[sample.mask, 1:] - sample.target[sample.mask, 1:]) ** 2)))
                self.assertLess(pred_rmse, base_rmse)

                # Graceful default when f0_hz=None and events=None
                pred_plain = field.predict(sample.baseline, desc, sample.mask)
                self.assertTrue(np.all(np.isfinite(pred_plain)))

        # Accepts legacy TrainingUtterance as well
        legacy_pairs = [TrainingUtterance(p.speaker, p.baseline, p.target, p.mask) for p in pairs[:4]]
        legacy_enroll = {p.speaker: enrollment[p.speaker] for p in legacy_pairs}
        f_leg = ScaledTimbreField.fit(legacy_pairs, legacy_enroll, cfg=ScaledTimbreConfig(n_states=16))
        self.assertTrue(np.all(np.isfinite(f_leg.coefficients)))

    def test_npz_allow_pickle_false_reload_bit_exactness(self) -> None:
        pairs, enrollment = _make_synthetic_multispeaker_data(n_speakers=3, n_utts_per_spk=2, n_frames=56)
        cfg = ScaledTimbreConfig(n_states=32, rff_dim=48, knn_metric="l2")
        field = ScaledTimbreField.fit(pairs, enrollment, cfg=cfg)
        sample = pairs[1]
        desc = field.describe(enrollment[sample.speaker])

        with tempfile.TemporaryDirectory() as tmpdir:
            npz_path = Path(tmpdir) / "scaled_field.npz"
            field.save_npz(npz_path)
            with np.load(npz_path, allow_pickle=False) as raw:
                self.assertIn("coefficients", raw)
                self.assertIn("donor_ids", raw)
            loaded = ScaledTimbreField.load_npz(npz_path)

        self.assertEqual(loaded.cfg, field.cfg)
        self.assertEqual(loaded.donor_ids, field.donor_ids)
        p1 = field.predict(sample.baseline, desc, sample.mask, f0_hz=sample.f0_hz, events=sample.events)
        p2 = loaded.predict(sample.baseline, desc, sample.mask, f0_hz=sample.f0_hz, events=sample.events)
        np.testing.assert_array_equal(p1, p2)

        c1 = field.predict_contrastive(sample.baseline, desc, sample.mask, f0_hz=sample.f0_hz, events=sample.events)
        c2 = loaded.predict_contrastive(sample.baseline, desc, sample.mask, f0_hz=sample.f0_hz, events=sample.events)
        np.testing.assert_array_equal(c1, c2)

    def test_knn_contrastive_zero_mean_invariance(self) -> None:
        pairs, enrollment = _make_synthetic_multispeaker_data(n_speakers=2, n_utts_per_spk=2, n_frames=48)
        cfg = ScaledTimbreConfig(n_states=16, rff_dim=16, k_donors=4, knn_metric="l2", knn_tau=0.5)
        field = ScaledTimbreField.fit(pairs, enrollment, cfg=cfg)

        # Build an exactly symmetric 4-donor descriptor bank around a center descriptor
        rng = np.random.default_rng(99)
        base_mean = np.zeros(47, dtype=np.float64)
        base_scale = np.ones(47, dtype=np.float64)
        base_states = rng.normal(0.0, 0.3, size=(16, 47))
        d1 = rng.normal(0.0, 0.4, size=(16, 47))
        d2 = rng.normal(0.0, 0.4, size=(16, 47))
        # Equalize norms of d1 and d2 so all 4 symmetric donors are equidistant from base_states
        d2 = d2 * (np.linalg.norm(d1) / np.linalg.norm(d2))

        sym_donors = (
            SpeakerDescriptor(base_mean, base_scale, base_states + d1),
            SpeakerDescriptor(base_mean, base_scale, base_states - d1),
            SpeakerDescriptor(base_mean, base_scale, base_states + d2),
            SpeakerDescriptor(base_mean, base_scale, base_states - d2),
        )
        sym_field = ScaledTimbreField(
            cfg=cfg,
            scale_floor=field.scale_floor,
            centers=field.centers,
            temperature=field.temperature,
            prior_states=field.prior_states,
            rff_omega=field.rff_omega,
            rff_bias=field.rff_bias,
            coefficients=field.coefficients,
            anchor_strength=np.full(47, 0.65, dtype=np.float64),
            donor_ids=("d0", "d1", "d2", "d3"),
            donor_descriptors=sym_donors,
        )
        target_avg = SpeakerDescriptor(base_mean, base_scale, base_states)
        x = pairs[0].baseline
        out_avg = sym_field.predict_contrastive(x, target_avg, pairs[0].mask)
        # Contrastive residual is identically zero when target equals donor average
        np.testing.assert_allclose(out_avg, x, atol=1e-11, rtol=0.0)

        # Single-donor self-match (k_donors=1) also cancels identically
        out_self = sym_field.predict_contrastive(x, sym_donors[0], pairs[0].mask, k_donors=1)
        np.testing.assert_allclose(out_self, x, atol=1e-11, rtol=0.0)

        # Off-center target yields non-zero speaker residual in Mel[8..23]
        target_off = SpeakerDescriptor(base_mean, base_scale, base_states + 1.5 * d1)
        out_off = sym_field.predict_contrastive(x, target_off, pairs[0].mask)
        self.assertGreater(float(np.max(np.abs(out_off[:, 8:24] - x[:, 8:24]))), 1e-3)

    def test_mel_1_7_clamp_enforcement_and_band_decoupling(self) -> None:
        pairs, enrollment = _make_synthetic_multispeaker_data(n_speakers=3, n_utts_per_spk=2, n_frames=60)
        cfg = ScaledTimbreConfig(
            n_states=16,
            rff_dim=24,
            gain_lo=5.0,       # deliberately huge gain to stress clamp
            gain_mid=1.2,
            gain_hi=0.5,
            cap_lo_l2=0.22,
            cap_lo_inf=0.14,
            apply_hi_band=True,
        )
        field = ScaledTimbreField.fit(pairs, enrollment, cfg=cfg)
        desc_tgt = SpeakerDescriptor(
            mean=np.full(47, 2.5, dtype=np.float64),
            scale=np.full(47, 1.5, dtype=np.float64),
            state_means=np.full((16, 47), 2.5, dtype=np.float64),
        )
        x = pairs[0].baseline
        out = field.predict_contrastive(x, desc_tgt, pairs[0].mask)
        diff = out[pairs[0].mask] - x[pairs[0].mask]

        self.assertLessEqual(float(np.max(np.abs(diff[:, 1:8]))), cfg.cap_lo_inf + 1e-9)
        self.assertLessEqual(float(np.max(np.linalg.norm(diff[:, 1:8], axis=1))), cfg.cap_lo_l2 + 1e-9)
        np.testing.assert_array_equal(out[:, 0], x[:, 0])

        # With apply_hi_band=False, Mel[24..47] stays bit-exact
        cfg_no_hi = ScaledTimbreConfig(
            n_states=16,
            rff_dim=24,
            cap_lo_l2=0.22,
            cap_lo_inf=0.14,
            apply_hi_band=False,
        )
        f_no_hi = ScaledTimbreField.fit(pairs, enrollment, cfg=cfg_no_hi)
        out_no_hi = f_no_hi.predict_contrastive(x, desc_tgt, pairs[0].mask)
        np.testing.assert_array_equal(out_no_hi[:, 24:48], x[:, 24:48])

        # Edge cases: single-frame input & all-False mask produce zero NaN/Inf
        x1 = x[:1].copy()
        out1 = f_no_hi.predict_contrastive(x1, desc_tgt)
        self.assertTrue(np.all(np.isfinite(out1)))
        out_unmasked = f_no_hi.predict_contrastive(x, desc_tgt, np.zeros(len(x), dtype=bool))
        np.testing.assert_array_equal(out_unmasked, x)

    def test_ast_zero_neural_imports(self) -> None:
        for path in (SCALED_FIELD_PATH, HQ_REFINE_PATH, PROBE_SCALING_PATH, VOICE_CUE_M8_PATH):
            with self.subTest(file=path.name):
                self.assertTrue(path.is_file())
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                bad: list[str] = []
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if alias.name.split(".", 1)[0] in FORBIDDEN_TOP_LEVEL:
                                bad.append(alias.name)
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        if node.module.split(".", 1)[0] in FORBIDDEN_TOP_LEVEL:
                            bad.append(node.module)
                self.assertEqual(bad, [], f"Forbidden imports in {path.name}: {bad}")

    def test_hq_refine_convergence_power_clarity_and_antibuzz(self) -> None:
        from dataclasses import replace as dc_replace
        from numpy.fft import rfftfreq

        rng = np.random.default_rng(314)
        base = load_base_speaker_profile()

        def _pool(offset_mid: float, scale_mid: float, seed_v: int) -> dict[str, object]:
            r = np.random.default_rng(seed_v)
            m = np.zeros((96, 48), dtype=np.float64)
            ph = np.linspace(0.0, 4.0 * np.pi, 96)
            m[:, 1] = 1.4 * np.sin(ph) + r.normal(0.0, 0.2, 96)
            m[:, 2] = 1.1 * np.cos(ph) + r.normal(0.0, 0.2, 96)
            m[:, 8:24] = offset_mid + r.normal(0.0, scale_mid, size=(96, 16))
            m[:, 24:43] = r.normal(0.0, 0.2, size=(96, 19))
            mid, half, q = _quantize_cep_int8(m)
            return {
                "mel48_mid": mid,
                "mel48_half": half,
                "mel48_q": q,
                "bap6_q": np.full((96, N_BAP), 20, dtype=np.uint8),
                "next_idx": np.arange(1, 97, dtype=np.int32) - 2,
                "n_clips": 2,
                "pool_hash": f"hq_{seed_v}",
            }

        src_prof = dc_replace(base, profile_id="hq_src", n_formant_frames=80, voiced_pool=_pool(0.0, 0.4, 1))
        tgt_prof = dc_replace(base, profile_id="hq_tgt", n_formant_frames=80, voiced_pool=_pool(1.2, 0.7, 2))

        n_fr = 60
        freqs = rfftfreq(N_FFT, 1.0 / SR)
        mel48 = np.zeros((n_fr, 48), dtype=np.float64)
        mel48[:, 1:8] = rng.normal(0.0, 0.4, size=(n_fr, 7))
        mel48[:, 8:24] = rng.normal(-0.5, 0.3, size=(n_fr, 16))
        log_env = (-0.00025 * freqs)[None, :] + mel_dct_to_log_env(mel48, n_bins=N_BINS, sr=SR)
        # Inject sharp 2.5-5 kHz buzz peak & F0 spike + multi-lang seam
        m_buzz = (freqs >= 3200.0) & (freqs <= 3700.0)
        log_env[:, m_buzz] += 3.5

        voiced = np.ones(n_fr, dtype=bool)
        voiced[:4] = False
        voiced[-4:] = False
        f0 = np.where(voiced, 175.0, 0.0)
        f0[18] = 240.0  # > 0.70 st jump on en segment
        bap = np.full((n_fr, N_BAP), 0.02, dtype=np.float64)
        ctrl = LarynxControl(f0_hz=f0, voiced=voiced, log_env=log_env, bap=bap, n_samples=n_fr * HOP)
        events = [
            PhoneEvent("SIL", "SIL", "zh", "zh:SIL", 0, 0, 4, is_pause=True),
            PhoneEvent("a", "a", "en", "en:a", 1, 4, 30, is_vowel=True),
            PhoneEvent("a", "a", "zh", "zh:a", 1, 30, 56, is_vowel=True),
            PhoneEvent("SIL", "SIL", "zh", "zh:SIL", 0, 56, 60, is_pause=True),
        ]

        cfg = HQRefineConfig(max_iters=3, step_damping=0.55)
        out, diag = refine_hq_control(ctrl, events, src_prof, tgt_prof, max_iters=5, cfg=cfg)
        self.assertTrue(diag["applied"])
        self.assertLessEqual(diag["iters"], 3)
        self.assertGreaterEqual(len(diag["residual_history"]), 2)
        # Monotonic residual reduction
        for a, b in zip(diag["residual_history"], diag["residual_history"][1:]):
            self.assertLessEqual(b, a + 1e-6)
        self.assertLess(diag["residual_history"][-1], diag["residual_history"][0])

        # F1-F2 Mel[1..7] clarity drift clamp
        self.assertLessEqual(diag["max_mel_lo_l2"], cfg.mel_lo_cap_l2 + 1e-5)
        self.assertLessEqual(diag["max_mel_lo_inf"], cfg.mel_lo_cap_inf + 1e-5)

        # Frame-wise power conservation & unvoiced invariance
        vm = ctrl.voiced & (ctrl.f0_hz > 40.0)
        pre_pwr = np.sum(np.exp(2.0 * ctrl.log_env[vm]), axis=1)
        post_pwr = np.sum(np.exp(2.0 * out.log_env[vm]), axis=1)
        self.assertLess(float(np.max(np.abs(post_pwr - pre_pwr) / np.maximum(pre_pwr, 1e-18))), 1e-9)
        np.testing.assert_array_equal(out.log_env[~vm], ctrl.log_env[~vm])

        # Anti-buzz bap floor & F0 slew clamp & seam check
        self.assertGreater(diag["bap_buzz_frames"], 0)
        self.assertGreaterEqual(float(np.median(out.bap[vm, 2])), cfg.bap_2500_5000_floor - 1e-6)
        self.assertGreater(diag["slew_islands_adjusted"], 0)
        idx_v = np.flatnonzero(vm)
        adj = idx_v[1:] == (idx_v[:-1] + 1)
        max_df0 = float(np.max(np.abs(12.0 * np.log2(out.f0_hz[idx_v[1:][adj]] / out.f0_hz[idx_v[:-1][adj]]))))
        self.assertLessEqual(max_df0, 0.75)
        self.assertTrue(diag["seam"]["multi_lang"])
        self.assertGreaterEqual(diag["seam"]["seams_checked"], 1)

        # Also works when ScaledTimbreField is supplied & early-stops on clean already-converged input
        pairs, enrollment = _make_synthetic_multispeaker_data(n_speakers=2, n_utts_per_spk=2, n_frames=48)
        tf = ScaledTimbreField.fit(pairs, enrollment, cfg=ScaledTimbreConfig(n_states=16, rff_dim=16))
        out_tf, diag_tf = refine_hq_control(out, events, src_prof, tgt_prof, timbre_field=tf, max_iters=3)
        self.assertEqual(diag_tf["target_mode"], "timbre_field")
        self.assertLessEqual(diag_tf["iters"], 3)
        self.assertTrue(np.all(np.isfinite(out_tf.log_env)))

    def test_realtime_bit_exact_invariance_end_to_end(self) -> None:
        from exp_20_pybot_larynx.clone.profile import load_base_male_speaker_profile
        from exp_20_pybot_larynx.clone.xling_profile import DEFAULT_XLING_CLONE_CONFIG, apply_xling_clone_to_control
        from exp_20_pybot_larynx.multilingual.renderer import (
            DEFAULT_SEAM_PARAMS,
            build_multilingual_native_utterance,
            synthesize_multilingual_native,
        )

        tgt = load_base_male_speaker_profile()
        text = "你好，hello world"
        ctrl_def, _ = build_multilingual_native_utterance(
            text, target_profile=tgt, base_policy="auto", habit_strength=0.35, return_events=True, seed=2026
        )
        ctrl_rt, _ = build_multilingual_native_utterance(
            text,
            target_profile=tgt,
            base_policy="auto",
            habit_strength=0.35,
            quality_tier="realtime",
            return_events=True,
            seed=2026,
        )
        np.testing.assert_array_equal(ctrl_def.log_env, ctrl_rt.log_env)
        np.testing.assert_array_equal(ctrl_def.f0_hz, ctrl_rt.f0_hz)
        np.testing.assert_array_equal(ctrl_def.bap, ctrl_rt.bap)

        wav_def, c_def, _ = synthesize_multilingual_native(
            text,
            target_profile=tgt,
            xling_clone=True,
            base_policy="auto",
            habit_strength=0.35,
            seam_params=DEFAULT_SEAM_PARAMS,
            xling_cfg=DEFAULT_XLING_CLONE_CONFIG,
            seed=2026,
        )
        wav_rt, c_rt, _ = synthesize_multilingual_native(
            text,
            target_profile=tgt,
            xling_clone=True,
            base_policy="auto",
            habit_strength=0.35,
            seam_params=DEFAULT_SEAM_PARAMS,
            xling_cfg=DEFAULT_XLING_CLONE_CONFIG,
            quality_tier="realtime",
            seed=2026,
        )
        np.testing.assert_array_equal(wav_def, wav_rt)
        np.testing.assert_array_equal(c_def.log_env, c_rt.log_env)

        # Direct apply_xling_clone_to_control realtime matches default bit-for-bit
        ctrl_raw, meta_raw = build_multilingual_native_utterance(text, return_events=True, seed=2026)
        x_def, _, _ = apply_xling_clone_to_control(ctrl_raw, meta_raw["events"], tgt)
        x_rt, _, _ = apply_xling_clone_to_control(ctrl_raw, meta_raw["events"], tgt, quality_tier="realtime")
        np.testing.assert_array_equal(x_def.log_env, x_rt.log_env)

    def test_hq_end_to_end_zh_en_ja_ko_and_rtf(self) -> None:
        from dataclasses import replace as dc_replace
        import time

        from exp_20_pybot_larynx.multilingual.renderer import DEFAULT_SEAM_PARAMS, synthesize_multilingual_native
        from exp_20_pybot_larynx.clone.xling_profile import DEFAULT_XLING_CLONE_CONFIG

        base = load_base_speaker_profile()
        rng = np.random.default_rng(77)
        m = np.zeros((64, 48), dtype=np.float64)
        m[:, 1:8] = rng.normal(0.0, 0.35, size=(64, 7))
        m[:, 8:24] = rng.normal(0.6, 0.45, size=(64, 16))
        m[:, 24:43] = rng.normal(0.0, 0.25, size=(64, 19))
        mid, half, q = _quantize_cep_int8(m)
        tgt = dc_replace(
            base,
            profile_id="hq_e2e_tgt",
            voiced_pool={
                "mel48_mid": mid,
                "mel48_half": half,
                "mel48_q": q,
                "bap6_q": np.full((64, N_BAP), 20, dtype=np.uint8),
                "next_idx": np.arange(1, 65, dtype=np.int32) - 2,
                "n_clips": 2,
                "pool_hash": "hq_e2e_77",
            },
        )

        # Warm cached loaders & cold language dictionaries (jieba/pyopenjtalk/g2pk) before timing steady-state RTF
        for warm_txt in (
            "今天天气很好",
            "你好 world [ja]こんにちは[/ja] [ko]안녕하세요[/ko]",
        ):
            wav0, _, meta0 = synthesize_multilingual_native(
                warm_txt,
                target_profile=tgt,
                xling_clone=True,
                base_policy="auto",
                habit_strength=0.35,
                seam_params=DEFAULT_SEAM_PARAMS,
                xling_cfg=DEFAULT_XLING_CLONE_CONFIG,
                quality_tier="hq",
                seed=2026,
            )
        self.assertEqual(meta0.get("quality_tier"), "hq")
        self.assertTrue(meta0["clone"]["scaled_timbre_field"]["applied"])
        self.assertEqual(meta0["clone"]["hq_refine"]["target_mode"], "timbre_field_precomputed")
        self.assertEqual(meta0["clone"]["hq_refine"]["iters"], 0)
        self.assertTrue(np.all(np.isfinite(wav0)))

        samples = [
            "今天天气很好",
            "Hello world, testing clarity",
            "[ja]こんにちは、元気ですか[/ja]",
            "[ko]안녕하세요 반갑습니다[/ko]",
        ]
        tot_compute = 0.0
        tot_audio = 0.0
        for s_txt in samples:
            t0 = time.perf_counter()
            wav_s, _, _ = synthesize_multilingual_native(
                s_txt,
                target_profile=tgt,
                xling_clone=True,
                base_policy="auto",
                habit_strength=0.35,
                seam_params=DEFAULT_SEAM_PARAMS,
                xling_cfg=DEFAULT_XLING_CLONE_CONFIG,
                quality_tier="hq",
                seed=2026,
            )
            tot_compute += time.perf_counter() - t0
            tot_audio += len(wav_s) / float(SR)
            self.assertTrue(np.all(np.isfinite(wav_s)))
            self.assertGreater(len(wav_s), SR // 5)
        self.assertLess(tot_compute / max(tot_audio, 1e-4), 0.35)

    def test_hq_packs_override_fallback(self) -> None:
        from exp_20_pybot_larynx.clone import scaled_timbre_field as stf

        default_field = stf.load_default_scaled_timbre_field()
        self.assertIsNotNone(default_field)
        assert default_field is not None
        self.assertEqual(len(default_field.donor_ids), 30)

        pairs, enrollment = _make_synthetic_multispeaker_data(n_speakers=2, n_utts_per_spk=2, n_frames=40)
        custom_field = ScaledTimbreField.fit(pairs, enrollment, cfg=ScaledTimbreConfig(n_states=16, rff_dim=16))

        orig_hq = stf._HQ_PACK_FIELD_PATH
        orig_m8 = stf._M8_N30_FIELD_PATH
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_p = Path(tmpdir)
                hq_path = tmp_p / "scaled_timbre_field_hq.npz"
                m8_path = tmp_p / "scaled_timbre_field_m8_n30.npz"
                default_field.save_npz(m8_path)
                custom_field.save_npz(hq_path)

                stf._M8_N30_FIELD_PATH = m8_path
                # 1. hq_packs/ override wins when present
                stf._HQ_PACK_FIELD_PATH = hq_path
                f1 = stf.load_default_scaled_timbre_field()
                self.assertIsNotNone(f1)
                assert f1 is not None
                self.assertEqual(len(f1.donor_ids), 2)

                # 2. Falls back to M8 30-speaker field when hq_packs/ absent
                stf._HQ_PACK_FIELD_PATH = tmp_p / "missing_hq.npz"
                f2 = stf.load_default_scaled_timbre_field()
                self.assertIsNotNone(f2)
                assert f2 is not None
                self.assertEqual(len(f2.donor_ids), 30)

                # 3. Returns None gracefully when neither exists
                stf._M8_N30_FIELD_PATH = tmp_p / "missing_m8.npz"
                self.assertIsNone(stf.load_default_scaled_timbre_field())
        finally:
            stf._HQ_PACK_FIELD_PATH = orig_hq
            stf._M8_N30_FIELD_PATH = orig_m8


if __name__ == "__main__":
    unittest.main()
