"""Unit tests for Stage P8 Track 8A: Dual-Band Decoupled Vocal Tract Prior + Articulation Protection."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from exp_20_pybot_larynx import N_BAP, N_BINS, SR
from exp_20_pybot_larynx.clone.profile import extract_clone_profile, normalize_env_shared_band
from exp_20_pybot_larynx.clone.zh_p7_runtime import (
    _AW2,
    apply_zh_p7_spectral_to_control,
    enroll_zh_p7_speaker,
    load_zh_p7_prior,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.multilingual.renderer import MandarinFrontend
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent
from tools.naturalness import zh_p8_spectral as _p8
from tools.naturalness.zh_p8_spectral import (
    NASAL_BACK_ID,
    NASAL_FRONT_ID,
    N_P8_CLASSES,
    P8_PHONE_CLASSES,
    P8_SPECTRAL_PRESETS,
    _P8ASpectralPatch,
    _apply_p8_spectral_core,
    align_events_to_p8_buckets,
    apply_binwise_variance_restore,
    apply_closed_loop_eq6,
    apply_measured_bap_antiguard,
    apply_zh_p8_spectral_to_control,
    compute_articulation_lo_mask,
    compute_delta_cep_contiguous,
    compute_measured_tilt_bias,
    ipa_to_p8_class,
    prepare_p8_target_model,
)


def _synth_voiced_test_wav(f0_hz: float = 115.0, dur_s: float = 1.6) -> np.ndarray:
    t = np.arange(int(SR * dur_s), dtype=np.float64) / SR
    sig = np.zeros_like(t)
    for k in range(1, 95):
        fk = k * f0_hz
        if fk >= SR * 0.45:
            break
        amp = 1.0 / (k ** 1.15)
        f_gain = 1.0 + 1.5 * np.exp(-0.5 * ((fk - 520.0) / 180.0) ** 2) + 1.2 * np.exp(-0.5 * ((fk - 1650.0) / 300.0) ** 2)
        sig += amp * f_gain * np.sin(2.0 * np.pi * fk * t)
    sig *= 0.15 / max(1e-6, float(np.sqrt(np.mean(sig * sig))))
    return sig


def test_p8_split_nasal_classes_and_alignment() -> None:
    assert N_P8_CLASSES == 15
    assert P8_PHONE_CLASSES[NASAL_FRONT_ID] == "NASAL_FRONT"
    assert P8_PHONE_CLASSES[NASAL_BACK_ID] == "NASAL_BACK"
    assert ipa_to_p8_class("n") == NASAL_FRONT_ID
    assert ipa_to_p8_class("m") == NASAL_FRONT_ID
    assert ipa_to_p8_class("ŋ") == NASAL_BACK_ID
    assert ipa_to_p8_class("a") == 0

    evs = [
        PhoneEvent(ipa="a", allophone="a", lang="zh", phone_key="zh:a", prosody_tag=0, start_fr=0, end_fr=8, is_vowel=True),
        PhoneEvent(ipa="n", allophone="n", lang="zh", phone_key="zh:n", prosody_tag=0, start_fr=8, end_fr=14, is_coda=True),
        PhoneEvent(ipa="ɑ", allophone="ɑ", lang="zh", phone_key="zh:ɑ", prosody_tag=0, start_fr=14, end_fr=22, is_vowel=True),
        PhoneEvent(ipa="ŋ", allophone="ŋ", lang="zh", phone_key="zh:ŋ", prosody_tag=0, start_fr=22, end_fr=30, is_coda=True),
    ]
    hard, soft = align_events_to_p8_buckets(evs, 30)
    assert hard.shape == (30,)
    assert soft.shape == (30, N_P8_CLASSES)
    assert hard[10] == NASAL_FRONT_ID
    assert hard[26] == NASAL_BACK_ID
    assert np.allclose(np.sum(soft, axis=1), 1.0, atol=1e-6)


def test_articulation_lo_mask_tapers_cv_vot_coda() -> None:
    evs = [
        PhoneEvent(ipa="pʰ", allophone="pʰ", lang="zh", phone_key="zh:pʰ", prosody_tag=0, start_fr=0, end_fr=6, is_vowel=False),
        PhoneEvent(ipa="a", allophone="a", lang="zh", phone_key="zh:a", prosody_tag=0, start_fr=6, end_fr=24, is_vowel=True),
        PhoneEvent(ipa="ŋ", allophone="ŋ", lang="zh", phone_key="zh:ŋ", prosody_tag=0, start_fr=24, end_fr=32, is_coda=True),
    ]
    v_mask = np.ones(32, dtype=bool)
    w = compute_articulation_lo_mask(evs, v_mask, onset_frames=5, coda_frames=3, vot_frames=5, min_weight=0.25)
    assert w.shape == (32,)
    assert np.all((w >= 0.25) & (w <= 1.0))
    # Obstruent + VOT/CV onset (< 25 ms after consonant) is tapered cleanly
    assert float(w[2]) <= 0.26
    assert float(w[6]) < 0.55
    # Steady vowel nucleus stays near 1.0
    assert float(w[15]) == 1.0
    # Coda transition & nasal coda are protected
    assert float(w[23]) < 0.90
    assert float(w[27]) <= 0.66


def test_delta_cep_contiguous_respects_run_boundaries() -> None:
    # Two runs: [0..4] increasing slope +1, [4..8] jumping by +100 with slope +2
    cep = np.array([[0.0], [1.0], [2.0], [3.0], [103.0], [105.0], [107.0], [109.0]], dtype=np.float64)
    next_idx = np.array([1, 2, 3, -1, 5, 6, 7, -1], dtype=np.int32)
    d = compute_delta_cep_contiguous(cep, next_idx)
    assert np.allclose(d[:4, 0], [1.0, 1.0, 1.0, 1.0], atol=1e-12)
    assert np.allclose(d[4:, 0], [2.0, 2.0, 2.0, 2.0], atol=1e-12)


def test_p8_dualband_identity_aw_power_measured_guard_and_zero_ml() -> None:
    import exp_20_pybot_larynx.clone.zh_p7_runtime as _rt

    # 1. Strictly 0.0 MB ML weights (zero neural/ML imports)
    src_txt = Path(_p8.__file__).read_text(encoding="utf-8")
    for line in src_txt.splitlines():
        st = line.strip()
        if st.startswith(("import ", "from ")):
            for ml_mod in ("torch", "torchaudio", "onnxruntime", "transformers", "safetensors", "tensorflow", "sklearn"):
                assert f" {ml_mod}" not in f" {st}" and f"from {ml_mod}" not in st

    # 2. Enroll target speaker into P7 sidecar format & verify P8 K=15 preparation
    prior = load_zh_p7_prior()
    wav_tgt = _synth_voiced_test_wav(112.0, dur_s=1.8)
    tgt_prof = extract_clone_profile([wav_tgt], name="test_p8", profile_id="test_p8_112", orig_sr_hint=SR)
    p7_data = enroll_zh_p7_speaker([wav_tgt], tgt_prof, prior=prior)
    p8_tgt = prepare_p8_target_model(p7_data)
    assert p8_tgt["post_w15"].shape == (len(p7_data["env"]), N_P8_CLASSES)
    assert p8_tgt["class_cep64_15"].shape[0] == N_P8_CLASSES
    assert p8_tgt["class_lsf48_15"].shape == (N_P8_CLASSES, 48)
    assert p8_tgt["pool_dcep_z"].shape == (len(p7_data["env"]), 18)
    assert p8_tgt["tgt_env_std"].shape == (N_BINS,)
    if "bap_pool_full" in p7_data and len(p7_data["bap_pool_full"]) > 0:
        assert np.allclose(p8_tgt["bap_med_hi"], np.median(np.asarray(p7_data["bap_pool_full"])[:, 2:], axis=0), atol=1e-6)

    # 3. Synthesize test control frames & verify strength=0 / clone_f0=False identity + _AW2 power + orthogonality
    fe = MandarinFrontend()
    evs, f0_hz, voiced = fe.plan_run("今天天气真好，安全安静。", base_f0_hz=128.0)
    n_fr = len(f0_hz)
    freqs = np.fft.rfftfreq(1024, 1.0 / SR)
    rng = np.random.default_rng(108)
    raw_env = normalize_env_shared_band(-0.00045 * freqs[None, :] + rng.normal(0.0, 0.08, size=(n_fr, N_BINS)), freqs) - 3.0
    v_mask = voiced & (f0_hz > 40.0)
    raw_v = raw_env[v_mask]

    src_prof = extract_clone_profile([_synth_voiced_test_wav(130.0, dur_s=1.8)], name="src_p8", profile_id="src_p8", orig_sr_hint=SR)
    src_stats = {
        "bank_name": "test_p8_src",
        "env": raw_v[:120].copy(),
        "h_voc": np.zeros(N_BINS, dtype=np.float64),
        "prof": src_prof,
        "f0_med_hz": float(src_prof.f0_median_hz),
        "f1_med_hz": float(src_prof.f1_median_hz),
        "f2_med_hz": float(src_prof.f2_median_hz),
        "f3_med_hz": float(src_prof.f3_median_hz),
    }

    aw_pre = np.sum(np.exp(2.0 * raw_v) * _AW2[None, :], axis=1)
    fb_pre = np.sum(np.exp(2.0 * raw_v[:, _p8._FULL_BAND_MASK]), axis=1)
    for preset in P8_SPECTRAL_PRESETS:
        out_id, _ = _apply_p8_spectral_core(raw_v, evs, v_mask, src_stats, p7_data, strength=0.0, preset=preset)
        assert np.allclose(out_id, raw_v, atol=1e-12)
        out_p8, idx_hi = _apply_p8_spectral_core(raw_v, evs, v_mask, src_stats, p7_data, strength=0.90, preset=preset)
        assert out_p8.shape == raw_v.shape
        assert idx_hi.shape == (len(raw_v),)
        assert np.all(np.isfinite(out_p8))
        aw_post = np.sum(np.exp(2.0 * out_p8) * _AW2[None, :], axis=1)
        fb_post = np.sum(np.exp(2.0 * out_p8[:, _p8._FULL_BAND_MASK]), axis=1)
        fn_w = float(_p8._P8_CFG[preset].get("full_norm_w", 0.0))
        e_pre = (1.0 - fn_w) * np.log(np.maximum(aw_pre, 1e-18)) + fn_w * np.log(np.maximum(fb_pre, 1e-18))
        e_post = (1.0 - fn_w) * np.log(np.maximum(aw_post, 1e-18)) + fn_w * np.log(np.maximum(fb_post, 1e-18))
        assert np.allclose(e_pre, e_post, atol=1e-3)

    ctrl = LarynxControl(
        f0_hz=f0_hz.copy(),
        voiced=voiced.copy(),
        log_env=raw_env.copy(),
        bap=np.full((n_fr, N_BAP), 0.72, dtype=np.float64),
        glottal_tilt_db_per_oct=np.full(n_fr, 1.10, dtype=np.float64),
        rd=np.full(n_fr, 1.05, dtype=np.float64),
    )

    # clone_f0=False & strength=0 exact identity
    c_off, meta_off = apply_zh_p8_spectral_to_control(ctrl, ctrl, evs, src_stats, p7_data, strength=0.90, clone_f0=False)
    assert meta_off["p8a_spectral"] is False
    assert np.allclose(c_off.log_env, ctrl.log_env, atol=1e-12)

    # Orthogonality + measured BAP anti-buzz guard + _P8ASpectralPatch hook lifecycle
    orig_fn = _rt.apply_zh_p7_spectral_to_control
    assert orig_fn is apply_zh_p7_spectral_to_control
    with _P8ASpectralPatch(preset="p8_decoupled_bal"):
        c_p8, meta_p8 = _rt.apply_zh_p7_spectral_to_control(ctrl, ctrl, evs, src_stats, p7_data, strength=0.90, clone_f0=True)
        assert meta_p8.get("p8a_spectral") is True
        assert meta_p8.get("p8a_preset") == "p8_decoupled_bal"
        assert np.allclose(c_p8.f0_hz, ctrl.f0_hz, atol=1e-12)
        assert np.array_equal(c_p8.voiced, ctrl.voiced)
        assert np.allclose(c_p8.rd, ctrl.rd, atol=1e-12)
        assert abs(float(np.mean(c_p8.glottal_tilt_db_per_oct[v_mask])) - 1.10 * 0.10) < 1e-6
        assert float(np.max(c_p8.bap[v_mask, 2:])) < 0.65  # anti-buzz guard damped high 0.72 BAP

    assert _rt.apply_zh_p7_spectral_to_control is orig_fn

    # Measured tilt bias stays strictly bounded without F0 discontinuity
    b_val = compute_measured_tilt_bias(p7_data["env_mean"], src_stats["env"][0], np.zeros(N_BINS))
    assert -0.26 <= b_val <= 0.16
    bap_chk = apply_measured_bap_antiguard(np.full((10, N_BAP), 0.70), np.ones(10, dtype=bool), np.full(4, 0.18), strength=1.0)
    assert float(np.max(bap_chk[:, 2:])) <= 0.461

    # Bin-wise dynamic variance restoration: identity at strength=0 and increases damped std
    damped = normalize_env_shared_band(raw_v, freqs) * 0.55
    vr_id = apply_binwise_variance_restore(damped, p8_tgt["tgt_env_std"], strength=0.0, var_w=0.60)
    assert np.allclose(vr_id, damped, atol=1e-12)
    vr_out = apply_binwise_variance_restore(damped, p8_tgt["tgt_env_std"], strength=0.90, var_w=0.60)
    assert float(np.mean(np.std(vr_out, axis=0))) > float(np.mean(np.std(damped, axis=0)))

    # Strictly above-F2 (>= 2.35 kHz) high-manifold ramp leaves <= 2.2 kHz F1/F2 untouched
    assert float(np.max(_p8._HI_MAN_RAMP[freqs <= 2200.0])) <= 1e-9
    assert float(np.min(_p8._HI_MAN_RAMP[(freqs >= 2900.0) & (freqs <= 7800.0)])) >= 0.99

    # Closed-loop 6-band EQ: identity at strength=0, closes residual bounded to +-5.5 dB (0.633 Np)
    eq_id = apply_closed_loop_eq6(raw_v, p7_data["env_mean"], strength=0.0, tgt_env_pwr_mean=p8_tgt["tgt_env_pwr_mean"])
    assert np.allclose(eq_id, raw_v, atol=1e-12)
    eq_out = apply_closed_loop_eq6(
        raw_v,
        p7_data["env_mean"],
        strength=0.90,
        tgt_env_pwr_mean=p8_tgt["tgt_env_pwr_mean"],
        eq_pwr_blend=0.45,
        max_eq_np=0.633,
    )
    pre_err = float(np.mean(np.abs(np.mean(normalize_env_shared_band(raw_v, freqs), axis=0) - p7_data["env_mean"])))
    post_err = float(np.mean(np.abs(np.mean(eq_out, axis=0) - p7_data["env_mean"])))
    assert post_err < pre_err
    assert float(np.max(np.abs(eq_out - normalize_env_shared_band(raw_v, freqs)))) <= 1.25


def test_p8a_spectral_patch_stage_b_8_of_8() -> None:
    from unittest.mock import patch
    from exp_20_pybot_larynx.clone import zh_p7_runtime as _rt
    from pybot_webui.engine import LarynxStudioEngine
    from tools.naturalness import zh_nat_p6_bank as _p6
    from tools.naturalness.zh_nat_p6_bank import _run_stage_b_controls

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    with eng._clone_lock:
        welt_prof = eng._clone_profiles["hsr_welt_zh"]
        sparkle_prof = eng._clone_profiles["hsr_sparkle_zh"]

    real_mk = _p6.make_isolated_contrast_profile

    def _mk_with_p7(prof, **kw):
        out = real_mk(prof, **kw)
        out.p7_data = getattr(prof, "p7_data", None)
        return out

    real_sel = _rt.select_zh_p7_base
    with patch.object(_p6, "make_isolated_contrast_profile", _mk_with_p7):
        with patch.object(_rt, "select_zh_p7_base", lambda prof, **kw: real_sel(welt_prof, **kw)):
            res_w = _run_stage_b_controls(eng, welt_prof, base_policy="male_s16", patches=[_P8ASpectralPatch(preset="p8_decoupled_bal")])
            assert res_w["all_ok"] is True, f"Welt Stage B failed: {res_w}"
        with patch.object(_rt, "select_zh_p7_base", lambda prof, **kw: real_sel(sparkle_prof, **kw)):
            res_s = _run_stage_b_controls(eng, sparkle_prof, base_policy="female_sf", patches=[_P8ASpectralPatch(preset="p8_decoupled_bal")])
            assert res_s["all_ok"] is True, f"Sparkle Stage B failed: {res_s}"
