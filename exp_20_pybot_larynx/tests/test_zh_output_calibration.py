"""Unit & engine-integration tests for ZhOutputCalibrator and Mandarin span extraction."""

from __future__ import annotations

import numpy as np

from exp_20_pybot_larynx import HOP, N_BAP, N_FFT, SR
from exp_20_pybot_larynx.arbiter import SyllableSpan
from exp_20_pybot_larynx.clone.zh_output_calibration import (
    PHONE_FEAT_DIM,
    ZhCalibrationConfig,
    ZhOutputCalibrator,
    extract_zh_phone_frame_features,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from pybot_webui.crossling import build_utterance_control
from pybot_webui.engine import LarynxStudioEngine
from pybot_webui.presets import VoiceParams


def _dummy_control(n_fr: int = 80, f0_hz: float = 110.0) -> LarynxControl:
    n_bins = N_FFT // 2 + 1
    rng = np.random.default_rng(7)
    freqs = np.linspace(0.0, 1.0, n_bins)
    base_slope = -1.2 * freqs[None, :] + 0.15 * np.sin(np.arange(n_fr)[:, None] * 0.15)
    base_slope += 0.05 * rng.normal(size=(n_fr, n_bins))
    voiced = np.ones(n_fr, dtype=bool)
    voiced[:12] = False
    voiced[40:50] = False
    f0 = np.where(voiced, f0_hz, 0.0)
    bap = np.full((n_fr, N_BAP), 0.12, dtype=np.float64)
    bap[~voiced] = 0.85
    return LarynxControl(f0_hz=f0, voiced=voiced, log_env=base_slope, bap=bap, sr=SR, hop=HOP, n_fft=N_FFT)


def _dummy_spans() -> list[SyllableSpan]:
    return [
        SyllableSpan(0, "你", "n", "i", 3, start_fr=6, split_fr=10, end_fr=32, pause_after_ms=0.0, prosodic_break=0),
        SyllableSpan(1, "好", "h", "ao", 3, start_fr=32, split_fr=44, end_fr=72, pause_after_ms=0.0, prosodic_break=2),
    ]


def test_phone_frame_features_and_zero_mask():
    ctrl = _dummy_control()
    spans = _dummy_spans()
    feats, mask = extract_zh_phone_frame_features(ctrl, spans)
    assert feats.shape == (len(ctrl.voiced), PHONE_FEAT_DIM)
    assert np.all(np.isfinite(feats))
    assert np.all(mask[6:72])
    assert not np.any(mask[:6]) and not np.any(mask[72:])

    f_empty, m_empty = extract_zh_phone_frame_features(ctrl, None)
    assert f_empty.shape == (len(ctrl.voiced), PHONE_FEAT_DIM)
    assert not np.any(m_empty)


def test_calibrator_fit_apply_save_load_roundtrip(tmp_path):
    ctrl = _dummy_control(80, f0_hz=115.0)
    spans = _dummy_spans()
    rend = synthesize_larynx_v2(ctrl, glottal_mode="dynamic_coherent", seed=11)

    # Create target with smoother bright tilt (+0.6 neper upper slope)
    ctrl_tgt = ctrl.copy()
    freqs = np.linspace(0.0, 1.0, ctrl.log_env.shape[1])
    ctrl_tgt.log_env += 0.55 * freqs[None, :]
    ref = synthesize_larynx_v2(ctrl_tgt, glottal_mode="dynamic_coherent", seed=11)

    cfg = ZhCalibrationConfig(mode="joint", n_centers=16, lam_scale=0.01, phone_lam_scale=0.05)
    cal = ZhOutputCalibrator.fit(
        [(ctrl, rend, spans, ref), (ctrl, rend, spans, ref)],
        config=cfg,
        objective="output",
        env_strength=1.0,
        level_strength=0.3,
        bap_strength=0.25,
        speaker_id="unit_test_spk",
    )

    # Zero scale is an exact no-op
    noop = cal.apply(ctrl, spans, scale=0.0)
    assert np.allclose(noop.log_env, ctrl.log_env)
    assert np.allclose(noop.bap, ctrl.bap)

    applied = cal.apply(ctrl, spans, scale=1.0)
    assert np.all(np.isfinite(applied.log_env))
    assert np.all((applied.bap >= 0.004) & (applied.bap <= 0.985))
    assert not np.allclose(applied.log_env[6:72], ctrl.log_env[6:72])

    # Save / load with allow_pickle=False
    npz_path = tmp_path / "unit_test_cal.npz"
    cal.save(npz_path)
    with np.load(npz_path, allow_pickle=False) as arc:
        assert str(arc["speaker_id"].item()) == "unit_test_spk"
    loaded = ZhOutputCalibrator.load(npz_path)
    reapplied = loaded.apply(ctrl, spans, scale=1.0)
    assert np.allclose(applied.log_env, reapplied.log_env, atol=1e-4)
    assert np.allclose(applied.bap, reapplied.bap, atol=1e-4)


def test_crossling_zh_spans_alignment_and_engine_bypass():
    eng = LarynxStudioEngine()
    eng.ensure_ready()
    vp = VoiceParams(seed=77)
    zh_spans: list[SyllableSpan] = []
    ctrl, meta = build_utterance_control(
        "你好，请稍等。我是测试音色。",
        "unit_spans",
        eng._kb,
        eng._arbiter,
        [eng._all_rules[k] for k in eng._all_rules],
        vp,
        zh_spans=zh_spans,
    )
    assert meta["n_zh"] == 11
    assert len(zh_spans) == 11
    n_fr = len(ctrl.voiced)
    for s in zh_spans:
        assert 0 <= s.start_fr <= s.split_fr <= s.end_fr <= n_fr

    # Sparkle has no _cal.npz -> resolver returns None cleanly
    sp_prof = eng.get_clone_profile("hsr_sparkle_zh")
    if sp_prof is not None:
        assert eng._resolve_zh_calibrator(active_kb=eng._kb, tgt_prof=sp_prof, clone_ceiling=None) is None
    assert eng._resolve_zh_calibrator(active_kb=eng._kb, tgt_prof=None, clone_ceiling=None) is None

    # Inject calibrator vs apply_zh_calibration=False bypass
    d_ctrl = _dummy_control(64)
    d_spans = _dummy_spans()[:1]
    rend = synthesize_larynx_v2(d_ctrl, glottal_mode="dynamic_coherent", seed=5)
    d_tgt = d_ctrl.copy()
    d_tgt.log_env += 0.4 * np.linspace(0.0, 1.0, d_ctrl.log_env.shape[1])[None, :]
    ref = synthesize_larynx_v2(d_tgt, glottal_mode="dynamic_coherent", seed=5)
    cal = ZhOutputCalibrator.fit([(d_ctrl, rend, d_spans, ref)], config=ZhCalibrationConfig(mode="state", n_centers=8))

    c_raw = eng.synthesize_segment("你好世界。", VoiceParams(seed=9), clip_id="bypass_test", apply_zh_calibration=False)
    c_cal = eng.synthesize_segment("你好世界。", VoiceParams(seed=9), clip_id="cal_test", zh_calibrator=cal)
    assert len(c_raw.samples) == len(c_cal.samples)
    assert not np.allclose(c_raw.samples, c_cal.samples)
