"""Unit & integration tests for Stage P8 Track 8C glottal & loudness refinement (`zh_p8_glottal.py`)."""

from __future__ import annotations

import ast
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.clone import zh_p7_runtime as _rt
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from tools.naturalness.en_nat_p4_welt_demo import STORY_PAIRS, _concat_with_pauses
from tools.naturalness.en_nat_step1 import STUDIO_SEED
from tools.naturalness.zh_p7_phase3_eval import _build_welt_ref_preview, audit_audio_realism
from tools.naturalness.zh_p8_diag import P8_OUT_ROOT
from tools.naturalness.zh_p8_eval import _run_prod_stage_b_controls, load_phase8_context
from tools.naturalness.zh_p8_glottal import (
    P8_GLOTTAL_SCHEMA,
    _P8CGlottalPatch,
    apply_zh_p8_glottal_to_control,
    refine_coherent_phasor,
)


def _dummy_ctrl(n_fr: int = 80, *, f0_hz: float = 95.0) -> LarynxControl:
    rng = np.random.default_rng(7)
    log_env = np.full((n_fr, N_BINS), -3.5, dtype=np.float64) + 0.08 * rng.standard_normal((n_fr, N_BINS))
    voiced = np.ones(n_fr, dtype=bool)
    voiced[:4] = False
    voiced[-6:] = False
    f0 = np.where(voiced, float(f0_hz), 0.0)
    bap = np.where(voiced[:, None], np.array([[0.18, 0.36, 0.45, 0.48, 0.48, 0.48]]), 0.96)
    rd = np.where(voiced, 1.10, 1.0)
    tilt = np.where(voiced, -0.10, 0.0)
    return LarynxControl(
        f0_hz=f0,
        voiced=voiced,
        log_env=np.clip(log_env, -16.0, 5.0),
        bap=np.clip(bap, 0.004, 0.985),
        rd=rd,
        glottal_tilt_db_per_oct=tilt,
        sr=SR,
        hop=HOP,
        n_fft=N_FFT,
    )


def _dummy_glottal(*, f0_med: float = 98.0, rd_med: float = 0.82) -> dict:
    return {
        "f0_med_hz": f0_med,
        "rd_med": rd_med,
        "bap6_med": [0.31, 0.88, 0.93, 0.985, 0.985, 0.985],
        "h1_h2_med_db": -3.1,
    }


def test_zh_p8_glottal_zero_ml_imports() -> None:
    src_path = Path(__file__).resolve().parent / "zh_p8_glottal.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden = ("torch", "torchaudio", "transformers", "onnxruntime", "whisper", "speechbrain", "pickle")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name.startswith(f) for f in forbidden), f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = str(node.module or "")
            assert not any(mod.startswith(f) for f in forbidden), f"Forbidden import: {mod}"


def test_strength_zero_and_events_empty_identity() -> None:
    ctrl = _dummy_ctrl()
    g = _dummy_glottal()
    out0, kw0 = apply_zh_p8_glottal_to_control(ctrl, (), g, strength=0.0)
    assert np.allclose(out0.log_env, ctrl.log_env)
    assert np.allclose(out0.f0_hz, ctrl.f0_hz)
    assert np.allclose(out0.bap, ctrl.bap)
    assert np.allclose(out0.rd, ctrl.rd)
    assert kw0["subharm_strength"] == 0.0

    # events=() with non-zero strength must also run cleanly without crashing
    out1, kw1 = apply_zh_p8_glottal_to_control(ctrl, (), g, strength=0.90)
    assert out1.log_env.shape == ctrl.log_env.shape
    assert np.all(np.isfinite(out1.log_env))
    assert kw1["subharm_strength"] == 0.0
    assert kw1["ap_glottal_mod"] <= 0.25


def test_clone_f0_false_invariance_and_bounds() -> None:
    ctrl = _dummy_ctrl(f0_hz=92.0)
    # Inject a 1-frame voicing drop at index 25 that repair_voicing=True would bridge
    ctrl.voiced[25] = False
    ctrl.f0_hz[25] = 0.0
    g = _dummy_glottal(f0_med=98.0, rd_med=0.82)
    tilt_before = ctrl.glottal_tilt_db_per_oct.copy()

    out, kw = apply_zh_p8_glottal_to_control(ctrl, (), g, strength=0.90, clone_f0=False)
    assert np.array_equal(out.voiced, ctrl.voiced)
    assert np.allclose(out.f0_hz, ctrl.f0_hz)
    assert np.allclose(out.glottal_tilt_db_per_oct, tilt_before)
    assert np.all((out.rd >= 0.72) & (out.rd <= 2.20))
    assert np.all((out.bap >= 0.004) & (out.bap <= 0.985))
    assert kw["subharm_strength"] == 0.0

    # With clone_f0=True, low-F0 cushion activates on Band 0/1 while preserving Band 2..5
    out_on, _ = apply_zh_p8_glottal_to_control(_dummy_ctrl(f0_hz=92.0), (), g, strength=0.90, clone_f0=True)
    vm = out_on.voiced & (out_on.f0_hz > 40.0)
    assert float(np.median(out_on.bap[vm, 0])) >= 0.24
    assert float(np.median(out_on.bap[vm, 1])) >= 0.50
    assert np.allclose(out_on.bap[vm, 2:], _dummy_ctrl(f0_hz=92.0).bap[vm, 2:])


def test_mid_f0_male_skips_deep_bass_cushion_and_tilt_trim() -> None:
    # Verify ssb0073 regime (f0_med=134.8 Hz >= 122.0 Hz) skips low-F0 cushion, -0.12 tilt trim, and ap_mod cap
    ctrl = _dummy_ctrl(f0_hz=110.0)
    tilt_before = ctrl.glottal_tilt_db_per_oct.copy()
    bap_before = ctrl.bap.copy()
    g_mid = _dummy_glottal(f0_med=134.8, rd_med=1.22)
    out_mid, kw_mid = apply_zh_p8_glottal_to_control(
        ctrl,
        (),
        g_mid,
        strength=0.90,
        clone_f0=True,
        base_synth_kw={"ap_glottal_mod": 0.60, "coh_mix": 0.36, "subharm_strength": 0.03},
    )
    vm = out_mid.voiced & (out_mid.f0_hz > 40.0)
    assert np.allclose(out_mid.bap[vm], bap_before[vm])
    assert np.allclose(out_mid.glottal_tilt_db_per_oct[vm], tilt_before[vm])
    assert kw_mid["ap_glottal_mod"] == 0.60
    assert kw_mid["subharm_strength"] == 0.0


def test_refine_coherent_phasor_unit_norm_and_blend() -> None:
    rng = np.random.default_rng(11)
    base_ph = np.exp(1j * rng.uniform(-0.4, 0.4, size=N_BINS))
    tgt_ph = np.exp(1j * rng.uniform(-0.4, 0.4, size=N_BINS))
    prof = SimpleNamespace(
        glottal_phase_frames=180,
        reconstruct_coherent_phasor=lambda n_fft=N_FFT, sr=SR: tgt_ph,
    )
    blended = refine_coherent_phasor(base_ph, prof, strength=0.90)
    assert blended is not None
    assert blended.shape == (N_BINS,)
    assert np.allclose(np.abs(blended), 1.0, atol=1e-6)
    assert float(np.max(np.abs(np.angle(blended) - np.angle(tgt_ph)))) < float(
        np.max(np.abs(np.angle(base_ph) - np.angle(tgt_ph)))
    )
    assert refine_coherent_phasor(base_ph, prof, strength=0.0) is base_ph


def test_p8c_glottal_patch_stage_b_8_of_8_and_story_realism() -> None:
    ctx = load_phase8_context()
    eng = ctx["eng"]
    mod_8a = ctx["mod_8a"]
    mod_8b = ctx["mod_8b"]
    prof_w = ctx["profs"]["welt"]

    # 1. Verify Stage B 8/8 orthogonality under full 8A + 8B + 8C (and reverse 8C + 8B + 8A order)
    for order_name, patches in [
        (
            "8A+8B+8C",
            [
                mod_8a._P8ASpectralPatch(),
                mod_8b._P8BProsodyPatch(ctx["prosody_by_sp"]["welt"]),
                _P8CGlottalPatch(),
            ],
        ),
        (
            "8C+8B+8A",
            [
                _P8CGlottalPatch(),
                mod_8b._P8BProsodyPatch(ctx["prosody_by_sp"]["welt"]),
                mod_8a._P8ASpectralPatch(),
            ],
        ),
    ]:
        sb = _run_prod_stage_b_controls(
            eng,
            prof_w,
            base_policy="auto",
            patches=patches,
            zh_p7_preset="clean_traj",
            imitation_strength=0.90,
        )
        assert sb["all_ok"], f"Stage B 8/8 failed under {order_name}: {sb}"

    # 2. Verify zh_p7_preset="off" & imitation_strength=0 identity wrt unpatched P8C
    txt = "今天天气真好，我们一起出去散散步吧。"
    pl_off = {
        "engine_mode": "multilingual_s13",
        "quality_tier": "realtime",
        "base_voice_policy": "auto",
        "clone_profile_id": prof_w.profile_id,
        "imitation_strength": 0.90,
        "habit_imitation_strength": 0.0,
        "deep_habit": False,
        "clone_f0": True,
        "clone_rate": False,
        "zh_p7_preset": "off",
        "seed": STUDIO_SEED,
    }
    ref_off = eng.synthesize_segment(txt, pl_off).samples
    with _P8CGlottalPatch():
        got_off = eng.synthesize_segment(txt, pl_off).samples
    assert np.allclose(ref_off, got_off, atol=1e-9)

    pl_s0 = {**pl_off, "zh_p7_preset": "clean_traj", "imitation_strength": 0.0}
    ref_s0 = eng.synthesize_segment(txt, pl_s0).samples
    with _P8CGlottalPatch():
        got_s0 = eng.synthesize_segment(txt, pl_s0).samples
    assert np.allclose(ref_s0, got_s0, atol=1e-9)

    # 3. Verify welt 6-paragraph story realism_ok=True, loudness_ok=True, drop18<=1, drop24=0 under 8A+8B+8C
    welt_ref_p = P8_OUT_ROOT / "p8_phase3_wavs" / "welt_ref_preview.wav"
    if not welt_ref_p.is_file():
        _build_welt_ref_preview(welt_ref_p)
    welt_ref = sf.read(welt_ref_p, dtype="float64")[0]
    zh_ex = [zh for zh, _ in STORY_PAIRS[:6]]
    pl_full = {**pl_off, "zh_p7_preset": "clean_traj", "imitation_strength": 0.90}

    with ExitStack() as stack:
        stack.enter_context(mod_8a._P8ASpectralPatch())
        stack.enter_context(mod_8b._P8BProsodyPatch(ctx["prosody_by_sp"]["welt"]))
        stack.enter_context(_P8CGlottalPatch())
        waves = [
            np.asarray(eng.synthesize_segment(t, {**pl_full, "seed": STUDIO_SEED + i}).samples, dtype=np.float64)
            for i, t in enumerate(zh_ex)
        ]
    cat = _concat_with_pauses(waves, pause_s=0.45)
    aud = audit_audio_realism(cat, welt_ref)
    assert P8_GLOTTAL_SCHEMA == "p8-glottal-v3"
    assert aud["drop24"] == 0, f"Expected drop24=0, got {aud}"
    assert aud["drop18"] <= 1, f"Expected drop18<=1, got {aud}"
    assert aud["realism_ok"], f"Expected realism_ok=True, got {aud}"
    assert aud["loudness_ok"], f"Expected loudness_ok=True, got {aud}"
