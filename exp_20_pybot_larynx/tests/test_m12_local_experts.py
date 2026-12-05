"""Unit tests for M12 PiecewiseTimbreExperts (articulatory local ridge, shrinkage, KNN, allow_pickle=False)."""
from __future__ import annotations

import ast
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from exp_20_pybot_larynx.clone import local_expert_field as lef
from exp_20_pybot_larynx.clone.local_expert_field import (
    LocalExpertConfig,
    PiecewiseTimbreExperts,
    load_default_timbre_expert,
)
from exp_20_pybot_larynx.clone.paired_timbre_model import SpeakerDescriptor
from exp_20_pybot_larynx.clone.scaled_timbre_field import ScaledTrainingUtterance
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent
from exp_20_pybot_larynx.tests.test_runtime_has_no_neural_imports import FORBIDDEN_TOP_LEVEL

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_EXPERT_PATH = REPO_ROOT / "exp_20_pybot_larynx" / "clone" / "local_expert_field.py"
PROBE_M12_PATH = REPO_ROOT / "exp_20_pybot_larynx" / "clone" / "probe_m12_scaling_curve.py"


def _make_piecewise_synthetic_data(
    *,
    n_speakers: int = 5,
    n_utts_per_spk: int = 3,
    n_frames: int = 80,
    seed: int = 202612,
) -> tuple[list[ScaledTrainingUtterance], dict[str, list[np.ndarray]], dict[str, float]]:
    rng = np.random.default_rng(seed)
    pairs: list[ScaledTrainingUtterance] = []
    enrollment: dict[str, list[np.ndarray]] = {}
    f0_meds: dict[str, float] = {}

    for spk_idx in range(n_speakers):
        spk_id = f"m12_spk_{spk_idx:02d}"
        f0_base = 105.0 + 32.0 * spk_idx
        f0_meds[spk_id] = f0_base

        # Articulatory-dependent speaker shift (front vowel vs back vowel vs nasal)
        front_shift = rng.normal(0.35 * (spk_idx - 2), 0.30, size=48)
        back_shift = rng.normal(-0.35 * (spk_idx - 2), 0.30, size=48)
        nasal_shift = rng.normal(0.0, 0.15, size=48)

        enr_list: list[np.ndarray] = []
        for u_idx in range(n_utts_per_spk):
            ph = np.linspace(0.0, 3.0 * np.pi, n_frames) + 0.35 * u_idx
            base = np.zeros((n_frames, 48), dtype=np.float64)
            base[:, 0] = 10.0 + np.sin(ph)
            base[:, 1:8] = rng.normal(0.0, 0.45, size=(n_frames, 7))
            base[:, 8:24] = rng.normal(0.0, 0.50, size=(n_frames, 16))
            base[:, 24:48] = rng.normal(0.0, 0.25, size=(n_frames, 24))

            tgt = base.copy()
            # Front vowel (frames 4..28), back vowel (28..52), nasal (52..68), glide/obst (68..76)
            tgt[4:28, 1:] += 0.25 * front_shift[1:] + 0.30 * base[4:28, 1:]
            tgt[28:52, 1:] += 0.25 * back_shift[1:] - 0.20 * base[28:52, 1:]
            tgt[52:68, 8:24] += 0.35 * nasal_shift[8:24]
            tgt[68:76, 8:24] += 0.20 * front_shift[8:24]

            mask = np.ones(n_frames, dtype=bool)
            mask[:4] = False
            mask[-4:] = False
            f0 = np.where(mask, f0_base + 12.0 * np.sin(ph), 0.0)
            events = [
                PhoneEvent("SIL", "SIL", "zh", "zh:SIL", False, 0, 4, is_pause=True),
                PhoneEvent("i", "i", "zh", "zh:i", True, 4, 28),
                PhoneEvent("a", "a", "zh", "zh:a", True, 28, 52),
                PhoneEvent("m", "m", "en", "en:m", False, 52, 68),
                PhoneEvent("z", "z", "en", "en:z", False, 68, 76),
                PhoneEvent("SIL", "SIL", "zh", "zh:SIL", False, 76, 80, is_pause=True),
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
            enr_list.append(tgt[mask])
        enrollment[spk_id] = enr_list
    return pairs, enrollment, f0_meds


class TestM12LocalExperts(unittest.TestCase):
    def test_fit_predict_capacities_and_sparse_shrinkage(self) -> None:
        pairs, enr, f0_meds = _make_piecewise_synthetic_data(n_speakers=4, n_utts_per_spk=3, n_frames=80)
        for k_exp in (16, 24, 32):
            with self.subTest(n_experts=k_exp):
                cfg = LocalExpertConfig(n_experts=k_exp, rff_dim=32, k_donors=3)
                model = PiecewiseTimbreExperts.fit(pairs, enr, cfg=cfg, donor_f0_meds=f0_meds)
                self.assertEqual(len(model.centers), k_exp)
                self.assertEqual(model.expert_coef.shape[0], k_exp)

                sample = pairs[0]
                desc = model.describe(enr[sample.speaker])
                pred = model.predict(sample.baseline, desc, sample.mask, f0_hz=sample.f0_hz, events=sample.events)
                self.assertTrue(np.all(np.isfinite(pred)))
                np.testing.assert_array_equal(pred[:, 0], sample.baseline[:, 0])
                assert sample.mask is not None
                np.testing.assert_array_equal(pred[~sample.mask], sample.baseline[~sample.mask])

                base_rmse = float(np.sqrt(np.mean((sample.baseline[sample.mask, 1:] - sample.target[sample.mask, 1:]) ** 2)))
                pred_rmse = float(np.sqrt(np.mean((pred[sample.mask, 1:] - sample.target[sample.mask, 1:]) ** 2)))
                self.assertLess(pred_rmse, base_rmse)

                # Sparse/unseen cluster (e.g. liquid GLIDE_LIQ=2 with 0 direct examples) shrinks tightly toward global ridge
                glide_mask = model.expert_manner == 2
                vowel_mask = (model.expert_manner == 0) | (model.expert_manner == 1)
                self.assertTrue(np.any(glide_mask))
                self.assertLess(float(np.mean(model.expert_mass[glide_mask])), float(np.mean(model.expert_mass[vowel_mask])))
                glide_dev = float(np.max(np.abs(model.expert_coef[glide_mask] - model.global_coef[None, :, :])))
                vowel_dev = float(np.max(np.abs(model.expert_coef[vowel_mask] - model.global_coef[None, :, :])))
                self.assertLess(glide_dev, vowel_dev)
                # Zero-data expert fallback at high shrink_tau matches global_coef closely
                sparse_model = PiecewiseTimbreExperts.fit(
                    pairs,
                    enr,
                    cfg=LocalExpertConfig(n_experts=k_exp, rff_dim=32, manner_gate_weight=1.0, expert_shrink_tau=100.0),
                    donor_f0_meds=f0_meds,
                )
                np.testing.assert_allclose(sparse_model.expert_coef[glide_mask][0], sparse_model.global_coef, atol=1e-4, rtol=1e-4)

    def test_npz_allow_pickle_false_bit_exact_reload_and_default_loader(self) -> None:
        pairs, enr, f0_meds = _make_piecewise_synthetic_data(n_speakers=3, n_utts_per_spk=2, n_frames=64)
        for pdt in ("float32", "float16"):
            with self.subTest(pack_dtype=pdt):
                cfg = LocalExpertConfig(n_experts=24, rff_dim=32, k_donors=3, pack_dtype=pdt)
                model = PiecewiseTimbreExperts.fit(pairs, enr, cfg=cfg, donor_f0_meds=f0_meds)
                s = pairs[1]
                desc = model.describe(enr[s.speaker])

                with tempfile.TemporaryDirectory() as tmpdir:
                    p = Path(tmpdir) / "local_experts_zhen_200spk.npz"
                    model.save_npz(p)
                    with np.load(p, allow_pickle=False) as raw:
                        self.assertIn("expert_coef", raw)
                        self.assertIn("global_coef", raw)
                    loaded = PiecewiseTimbreExperts.load_npz(p)

                    self.assertEqual(loaded.cfg, model.cfg)
                    self.assertEqual(loaded.donor_ids, model.donor_ids)
                    p1 = model.predict(s.baseline, desc, s.mask, f0_hz=s.f0_hz, events=s.events)
                    p2 = loaded.predict(s.baseline, desc, s.mask, f0_hz=s.f0_hz, events=s.events)
                    np.testing.assert_array_equal(p1, p2)

                    c1 = model.predict_contrastive(
                        s.baseline, desc, s.mask, f0_hz=s.f0_hz, events=s.events, target_f0_hz=f0_meds[s.speaker]
                    )
                    c2 = loaded.predict_contrastive(
                        s.baseline, desc, s.mask, f0_hz=s.f0_hz, events=s.events, target_f0_hz=f0_meds[s.speaker]
                    )
                    np.testing.assert_array_equal(c1, c2)

                    orig_hq = lef._HQ_EXPERT_PATH
                    try:
                        lef._HQ_EXPERT_PATH = p
                        cached = load_default_timbre_expert()
                        self.assertIsNotNone(cached)
                        assert cached is not None
                        self.assertEqual(len(cached.centers), 24)
                        lef._HQ_EXPERT_PATH = Path(tmpdir) / "missing.npz"
                        self.assertIsNone(load_default_timbre_expert())
                    finally:
                        lef._HQ_EXPERT_PATH = orig_hq

    def test_mel_1_7_manner_clarity_caps(self) -> None:
        pairs, enr, f0_meds = _make_piecewise_synthetic_data(n_speakers=3, n_utts_per_spk=2, n_frames=80)
        cfg = LocalExpertConfig(
            n_experts=24,
            rff_dim=24,
            gain_lo=8.0,   # deliberately huge to stress manner-dependent Mel[1..7] clamp
            gain_mid=1.0,
            gain_hi=0.5,
            cap_lo_l2_vowel=0.38,
            cap_lo_inf_vowel=0.25,
            cap_lo_l2_nasal=0.16,
            cap_lo_inf_nasal=0.11,
            cap_lo_l2_obst=0.12,
            cap_lo_inf_obst=0.08,
        )
        model = PiecewiseTimbreExperts.fit(pairs, enr, cfg=cfg, donor_f0_meds=f0_meds)
        tgt_desc = SpeakerDescriptor(
            mean=np.full(47, 2.2, dtype=np.float64),
            scale=np.full(47, 1.4, dtype=np.float64),
            state_means=np.full((24, 47), 2.2, dtype=np.float64),
        )
        s = pairs[0]
        out = model.predict_contrastive(s.baseline, tgt_desc, s.mask, f0_hz=s.f0_hz, events=s.events)
        diff = out[:, 1:8] - s.baseline[:, 1:8]

        # Vowel (4..28) obeys vowel cap
        self.assertLessEqual(float(np.max(np.abs(diff[4:28]))), cfg.cap_lo_inf_vowel + 1e-9)
        self.assertLessEqual(float(np.max(np.linalg.norm(diff[4:28], axis=1))), cfg.cap_lo_l2_vowel + 1e-9)
        # Nasal (52..68) obeys stricter nasal cap
        self.assertLessEqual(float(np.max(np.abs(diff[52:68]))), cfg.cap_lo_inf_nasal + 1e-9)
        self.assertLessEqual(float(np.max(np.linalg.norm(diff[52:68], axis=1))), cfg.cap_lo_l2_nasal + 1e-9)
        # Voiced obstruent (68..76) obeys strictest obstruent cap
        self.assertLessEqual(float(np.max(np.abs(diff[68:76]))), cfg.cap_lo_inf_obst + 1e-9)
        self.assertLessEqual(float(np.max(np.linalg.norm(diff[68:76], axis=1))), cfg.cap_lo_l2_obst + 1e-9)
        np.testing.assert_array_equal(out[:, 0], s.baseline[:, 0])

    def test_knn_contrastive_zero_mean_invariance_and_f0_register(self) -> None:
        pairs, enr, f0_meds = _make_piecewise_synthetic_data(n_speakers=4, n_utts_per_spk=2, n_frames=64)
        cfg = LocalExpertConfig(n_experts=16, rff_dim=16, k_donors=4, knn_metric="l2", knn_tau=0.5, donor_contrast_weight=1.0)
        model = PiecewiseTimbreExperts.fit(pairs, enr, cfg=cfg, donor_f0_meds=f0_meds)

        rng = np.random.default_rng(7)
        base_m = np.zeros(47, dtype=np.float64)
        base_s = np.ones(47, dtype=np.float64)
        st = rng.normal(0.0, 0.3, size=(16, 47))
        d1 = rng.normal(0.0, 0.4, size=(16, 47))
        d2 = rng.normal(0.0, 0.4, size=(16, 47))
        d2 = d2 * (np.linalg.norm(d1) / np.linalg.norm(d2))

        sym_model = PiecewiseTimbreExperts(
            cfg=cfg,
            scale_floor=model.scale_floor,
            centers=model.centers,
            expert_manner=model.expert_manner,
            temperature=model.temperature,
            prior_states=model.prior_states,
            rff_omega=model.rff_omega,
            rff_bias=model.rff_bias,
            global_coef=model.global_coef,
            global_anchor=model.global_anchor,
            expert_coef=model.expert_coef,
            expert_anchor=np.full((16, 47), 0.55, dtype=np.float64),
            expert_mass=model.expert_mass,
            donor_ids=("d0", "d1", "d2", "d3"),
            donor_descriptors=(
                SpeakerDescriptor(base_m, base_s, st + d1),
                SpeakerDescriptor(base_m, base_s, st - d1),
                SpeakerDescriptor(base_m, base_s, st + d2),
                SpeakerDescriptor(base_m, base_s, st - d2),
            ),
            donor_f0_meds=np.array([105.0, 140.0, 190.0, 240.0], dtype=np.float64),
        )
        x = pairs[0].baseline
        mask = pairs[0].mask
        out_avg = sym_model.predict_contrastive(x, SpeakerDescriptor(base_m, base_s, st), mask)
        np.testing.assert_allclose(out_avg, x, atol=1e-6, rtol=0.0)

        # Register F0 matching picks the matching-F0 donor first when descriptors tie
        tie_model = PiecewiseTimbreExperts(
            cfg=LocalExpertConfig(n_experts=16, rff_dim=16, k_donors=2, register_f0_weight=2.0),
            scale_floor=model.scale_floor,
            centers=model.centers,
            expert_manner=model.expert_manner,
            temperature=model.temperature,
            prior_states=model.prior_states,
            rff_omega=model.rff_omega,
            rff_bias=model.rff_bias,
            global_coef=model.global_coef,
            global_anchor=model.global_anchor,
            expert_coef=model.expert_coef,
            expert_anchor=model.expert_anchor,
            expert_mass=model.expert_mass,
            donor_ids=("bass", "bright"),
            donor_descriptors=(
                SpeakerDescriptor(base_m, base_s, st),
                SpeakerDescriptor(base_m, base_s, st),
            ),
            donor_f0_meds=np.array([105.0, 245.0], dtype=np.float64),
        )
        idxs_bass, _ = tie_model.knn_donor_weights(SpeakerDescriptor(base_m, base_s, st), target_f0_hz=110.0)
        idxs_bright, _ = tie_model.knn_donor_weights(SpeakerDescriptor(base_m, base_s, st), target_f0_hz=240.0)
        self.assertEqual(idxs_bass[0], 0)
        self.assertEqual(idxs_bright[0], 1)

    def test_inference_rtf_overhead_under_0p02(self) -> None:
        # 2.5s utterance = 500 frames @ 5 ms, K=24 experts, k_donors=12
        pairs, enr, f0_meds = _make_piecewise_synthetic_data(n_speakers=16, n_utts_per_spk=2, n_frames=60)
        cfg = LocalExpertConfig(n_experts=24, rff_dim=48, k_donors=12)
        model = PiecewiseTimbreExperts.fit(pairs, enr, cfg=cfg, donor_f0_meds=f0_meds)
        desc = model.describe(enr[pairs[0].speaker])

        n_fr = 500  # 2.50 seconds of audio
        rng = np.random.default_rng(11)
        x = rng.normal(0.0, 0.5, size=(n_fr, 48))
        mask = np.ones(n_fr, dtype=bool)
        f0 = np.full(n_fr, 145.0)
        evs = [
            PhoneEvent("i", "i", "zh", "zh:i", True, 0, 160),
            PhoneEvent("a", "a", "zh", "zh:a", True, 160, 320),
            PhoneEvent("m", "m", "en", "en:m", False, 320, 500),
        ]
        # Warmup once
        _ = model.predict_contrastive(x, desc, mask, f0_hz=f0, events=evs, target_f0_hz=145.0)

        t0 = time.perf_counter()
        n_rep = 5
        for _ in range(n_rep):
            out = model.predict_contrastive(x, desc, mask, f0_hz=f0, events=evs, target_f0_hz=145.0)
            self.assertTrue(np.all(np.isfinite(out)))
        dt_per_utt = (time.perf_counter() - t0) / float(n_rep)
        rtf_overhead = dt_per_utt / 2.50
        self.assertLess(rtf_overhead, 0.02, f"M12 inference RTF overhead too high: {rtf_overhead:.4f}")

    def test_ast_zero_neural_imports(self) -> None:
        for path in (LOCAL_EXPERT_PATH, PROBE_M12_PATH):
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

    def test_end_to_end_hq_wiring_fallback_and_ja_ko_isolation(self) -> None:
        from dataclasses import replace as dc_replace

        from exp_20_pybot_larynx import N_BAP
        from exp_20_pybot_larynx.clone.profile import _quantize_cep_int8, load_base_speaker_profile
        from exp_20_pybot_larynx.clone.scaled_timbre_field import load_default_scaled_timbre_field
        from exp_20_pybot_larynx.clone.xling_profile import DEFAULT_XLING_CLONE_CONFIG
        from exp_20_pybot_larynx.multilingual.renderer import (
            DEFAULT_SEAM_PARAMS,
            register_default_frontends,
            synthesize_multilingual_native,
        )

        register_default_frontends()
        base = load_base_speaker_profile()
        rng = np.random.default_rng(121)
        m = np.zeros((64, 48), dtype=np.float64)
        m[:, 1:8] = rng.normal(0.0, 0.30, size=(64, 7))
        m[:, 8:24] = rng.normal(0.55, 0.40, size=(64, 16))
        m[:, 24:43] = rng.normal(0.0, 0.20, size=(64, 19))
        mid, half, q = _quantize_cep_int8(m)
        tgt = dc_replace(
            base,
            profile_id="m12_e2e_tgt",
            voiced_pool={
                "mel48_mid": mid,
                "mel48_half": half,
                "mel48_q": q,
                "bap6_q": np.full((64, N_BAP), 20, dtype=np.uint8),
                "next_idx": np.arange(1, 65, dtype=np.int32) - 2,
                "n_clips": 2,
                "pool_hash": "m12_e2e_121",
            },
        )

        pairs, enr, f0_meds = _make_piecewise_synthetic_data(n_speakers=3, n_utts_per_spk=2, n_frames=64)
        exp_model = PiecewiseTimbreExperts.fit(
            pairs, enr, cfg=LocalExpertConfig(n_experts=16, rff_dim=24, k_donors=3), donor_f0_meds=f0_meds
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            empty_packs = Path(tmpdir) / "empty_packs"
            empty_packs.mkdir(parents=True, exist_ok=True)
            pop_packs = Path(tmpdir) / "pop_packs"
            pop_packs.mkdir(parents=True, exist_ok=True)
            exp_model.save_npz(pop_packs / "local_experts_zhen_200spk.npz")

            # 1. Absent hq_packs/ (empty_packs) matches explicit M8/M9 ScaledTimbreField fallback bit-identically
            # regardless of whether M11/M12 packs are staged in the real hq_packs/ directory.
            default_sf = load_default_scaled_timbre_field()
            self.assertIsNotNone(default_sf)
            assert default_sf is not None
            explicit_sf = dc_replace(
                default_sf,
                cfg=dc_replace(default_sf.cfg, gain_lo=0.0, gain_mid=0.60, gain_hi=0.0),
            )
            for txt in ("你好，hello", "[ja]こんにちは[/ja]", "[ko]안녕하세요[/ko]"):
                w_exp, _, meta_exp = synthesize_multilingual_native(
                    txt,
                    target_profile=tgt,
                    xling_clone=True,
                    base_policy="auto",
                    habit_strength=0.35,
                    seam_params=DEFAULT_SEAM_PARAMS,
                    xling_cfg=DEFAULT_XLING_CLONE_CONFIG,
                    quality_tier="hq",
                    timbre_field=explicit_sf,
                    hq_packs_dir=empty_packs,
                    seed=2026,
                )
                w_emp, _, meta_emp = synthesize_multilingual_native(
                    txt,
                    target_profile=tgt,
                    xling_clone=True,
                    base_policy="auto",
                    habit_strength=0.35,
                    seam_params=DEFAULT_SEAM_PARAMS,
                    xling_cfg=DEFAULT_XLING_CLONE_CONFIG,
                    quality_tier="hq",
                    hq_packs_dir=empty_packs,
                    seed=2026,
                )
                np.testing.assert_array_equal(w_exp, w_emp)
                self.assertFalse(meta_exp["clone"]["scaled_timbre_field"]["local_expert_field"])
                self.assertFalse(meta_emp["clone"]["scaled_timbre_field"]["local_expert_field"])
                self.assertEqual(meta_emp["clone"]["scaled_timbre_field"]["field_kind"], "scaled_timbre_field")

            # 2. Populated hq_packs_dir triggers PiecewiseTimbreExperts on ZH/EN, leaves JA/KO unaffected
            w_zh, _, meta_zh = synthesize_multilingual_native(
                "你好，hello",
                target_profile=tgt,
                xling_clone=True,
                base_policy="auto",
                habit_strength=0.35,
                seam_params=DEFAULT_SEAM_PARAMS,
                xling_cfg=DEFAULT_XLING_CLONE_CONFIG,
                quality_tier="hq",
                hq_packs_dir=pop_packs,
                seed=2026,
            )
            self.assertTrue(np.all(np.isfinite(w_zh)))
            self.assertTrue(meta_zh["clone"]["scaled_timbre_field"]["applied"])
            self.assertTrue(meta_zh["clone"]["scaled_timbre_field"]["local_expert_field"])
            self.assertEqual(meta_zh["clone"]["scaled_timbre_field"]["field_kind"], "piecewise_local_experts")

            for fx_txt in ("[ja]こんにちは[/ja]", "[ko]안녕하세요[/ko]"):
                w_base, _, _ = synthesize_multilingual_native(
                    fx_txt,
                    target_profile=tgt,
                    xling_clone=True,
                    base_policy="auto",
                    habit_strength=0.35,
                    seam_params=DEFAULT_SEAM_PARAMS,
                    xling_cfg=DEFAULT_XLING_CLONE_CONFIG,
                    quality_tier="hq",
                    hq_packs_dir=empty_packs,
                    seed=2026,
                )
                w_pop, _, meta_pop = synthesize_multilingual_native(
                    fx_txt,
                    target_profile=tgt,
                    xling_clone=True,
                    base_policy="auto",
                    habit_strength=0.35,
                    seam_params=DEFAULT_SEAM_PARAMS,
                    xling_cfg=DEFAULT_XLING_CLONE_CONFIG,
                    quality_tier="hq",
                    hq_packs_dir=pop_packs,
                    seed=2026,
                )
                np.testing.assert_array_equal(w_base, w_pop)
                self.assertFalse(meta_pop["clone"]["scaled_timbre_field"]["local_expert_field"])

    def test_prepare_donor_cache_skips_short_enrollment_gracefully(self) -> None:
        import soundfile as sf

        from exp_20_pybot_larynx import SR
        from exp_20_pybot_larynx.clone.probe_m12_scaling_curve import _load_any_waves, _prepare_m12_donor_cache_job

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_p = Path(tmpdir)
            short_wav = tmp_p / "short_00.wav"
            bad_wav = tmp_p / "corrupt_01.wav"
            sf.write(str(short_wav), np.zeros(int(0.20 * SR), dtype=np.float32), SR, subtype="PCM_16")
            bad_wav.write_bytes(b"NOT_A_WAV_FILE")

            spec = {
                "speaker": "short_spk",
                "lang": "en",
                "source_kind": "stage2_wav",
                "enroll_utts": [
                    {"uid": "short_00", "text": "", "wav": str(short_wav), "lang": "en"},
                    {"uid": "corrupt_01", "text": "", "wav": str(bad_wav), "lang": "en"},
                ],
                "train_utts": [],
            }
            decoded = _load_any_waves(spec, "enroll")
            self.assertEqual(len(decoded), 1)
            cache_dir = tmp_p / "cache"
            status = _prepare_m12_donor_cache_job((spec, cache_dir))
            self.assertTrue(status.startswith("short_spk:skip_prof:"), f"Unexpected status: {status}")
            self.assertFalse((cache_dir / "short_spk.npz").exists())


if __name__ == "__main__":
    unittest.main()
