"""Unit tests for Stage P7 Track 3B Multi-Prototype Base Router & Low-Male Calibration."""

from __future__ import annotations

from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from exp_20_pybot_larynx import N_BAP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.multilingual import renderer as _mr
from tools.naturalness.en_nat_step3_diag import _synth_s13, make_isolated_contrast_profile
from tools.naturalness.zh_nat_p6_bank import OUT_ROOT as P6_OUT_ROOT
from tools.naturalness.zh_p7_multiprototype_router import (
    BASE_PROTOTYPES,
    _RateClarityPatch,
    get_routed_base_patches,
    select_best_base_prototype,
)


def _make_prof(
    f0: float,
    f1: float,
    f2: float,
    f3: float,
    *,
    syl_rate: float = 5.0,
    pid: str = "syn",
) -> Any:
    return SimpleNamespace(
        profile_id=pid,
        name=pid,
        f0_median_hz=float(f0),
        f1_median_hz=float(f1),
        f2_median_hz=float(f2),
        f3_median_hz=float(f3),
        syllable_rate_hz=float(syl_rate),
        voiced_ceps_q32=[],
        n_formant_frames=400,
    )


def test_base_prototypes_registry_zero_ml() -> None:
    assert set(BASE_PROTOTYPES.keys()) == {"studio_zh_male_500", "f5_zh_male_v2_500", "f5_zh_female_500"}
    for name, spec in BASE_PROTOTYPES.items():
        assert spec["bank_name"] == name
        assert spec["ml_weights_mb"] == 0.0
        assert spec["canon_base"] in ("male", "sf")
        assert spec["base_policy"] in ("male_s16", "female_sf")


@pytest.mark.parametrize(
    ("f0", "f1", "f2", "f3", "expected_bank", "expected_policy"),
    [
        (105.0, 375.0, 1824.0, 2872.0, "studio_zh_male_500", "male_s16"),
        (135.0, 389.0, 1680.0, 2820.0, "f5_zh_male_v2_500", "male_s16"),
        (245.0, 601.0, 1776.0, 3295.0, "f5_zh_female_500", "female_sf"),
        (280.0, 634.0, 1977.0, 3937.0, "f5_zh_female_500", "female_sf"),
    ],
)
def test_deterministic_routing_four_registers(
    tmp_path: Any,
    f0: float,
    f1: float,
    f2: float,
    f3: float,
    expected_bank: str,
    expected_policy: str,
) -> None:
    prof = _make_prof(f0, f1, f2, f3)
    # Test both fallback metadata mode (empty dir) and materialized bank mode (if present on disk)
    r_fb_1 = select_best_base_prototype(prof, out_root=tmp_path)
    r_fb_2 = select_best_base_prototype(prof, out_root=tmp_path)
    assert r_fb_1 == r_fb_2
    assert r_fb_1["bank_name"] == expected_bank
    assert r_fb_1["base_policy"] == expected_policy
    assert set(r_fb_1["distances"].keys()) == set(BASE_PROTOTYPES.keys())
    if expected_bank == "studio_zh_male_500":
        assert r_fb_1["rate_comp"] > 1.10
        assert r_fb_1["presence_np"] == 0.0
        assert r_fb_1["uv_crisp_np"] > 0.0
        r_leg = select_best_base_prototype(prof, out_root=tmp_path, same_domain_voiced=False)
        assert r_leg["presence_np"] > 0.0 and r_leg["uv_crisp_np"] == 0.0
    else:
        assert r_fb_1["rate_comp"] == 1.0
        assert r_fb_1["presence_np"] == 0.0
        assert r_fb_1["uv_crisp_np"] == 0.0

    if (P6_OUT_ROOT / expected_bank / f"{expected_bank}_zh_profile.json").is_file():
        r_disk = select_best_base_prototype(prof, out_root=P6_OUT_ROOT)
        assert r_disk["bank_name"] == expected_bank
        assert r_disk["base_policy"] == expected_policy


def test_rate_clarity_patch_uv_only_preserves_voiced_silence_and_clone_rate() -> None:
    seen_speeds: list[float] = []
    seen_envs: list[np.ndarray] = []

    def _fake_build(*args: Any, **kwargs: Any) -> tuple[LarynxControl, dict[str, Any]]:
        params = kwargs.get("params")
        sp = float(getattr(params, "speed", kwargs.get("speed", 1.0)))
        seen_speeds.append(sp)
        n_fr = 12
        # Frames 0..1: silence (-16); 2..4: active unvoiced (-4); 5..9: voiced (-2); 10..11: silence (-16)
        voiced = np.array([False, False, False, False, False, True, True, True, True, True, False, False], dtype=bool)
        f0 = np.where(voiced, 105.0, 0.0)
        log_env = np.full((n_fr, N_BINS), -16.0, dtype=np.float64)
        log_env[2:5, :] = -4.0
        log_env[5:10, :] = -2.0
        ctrl = LarynxControl(
            f0_hz=f0,
            voiced=voiced,
            log_env=log_env,
            bap=np.full((n_fr, N_BAP), 0.1, dtype=np.float64),
            glottal_tilt_db_per_oct=np.zeros(n_fr, dtype=np.float64),
            jitter_frac=np.full(n_fr, 0.005, dtype=np.float64),
            shimmer_frac=np.full(n_fr, 0.02, dtype=np.float64),
            n_samples=n_fr * 120,
            rd=np.ones(n_fr, dtype=np.float64),
        )
        return ctrl, {}

    def _fake_synth(ctrl: LarynxControl, *args: Any, **kwargs: Any) -> np.ndarray:
        seen_envs.append(np.asarray(ctrl.log_env, dtype=np.float64).copy())
        return np.zeros(ctrl.n_samples, dtype=np.float64)

    cm = _RateClarityPatch(rate_comp=1.1359, post_presence_np=0.0, uv_crisp_np=0.08)
    with patch.object(_mr, "build_multilingual_native_utterance", _fake_build), patch.object(
        _mr, "synthesize_larynx_v2", _fake_synth
    ):
        # Enter & exit twice to confirm reusability across ExitStack runs
        for cr_flag in (False, True):
            with ExitStack() as stack:
                stack.enter_context(cm)
                params = SimpleNamespace(speed=1.0, clone_rate=cr_flag)
                ctrl, _ = _mr.build_multilingual_native_utterance("测试", params=params, clone_rate=cr_flag)
                _mr.synthesize_larynx_v2(ctrl)

    assert len(seen_speeds) == 2
    assert seen_speeds[0] == pytest.approx(1.1359, abs=1e-6)
    assert seen_speeds[1] == pytest.approx(1.00, abs=1e-6)

    env = seen_envs[0]
    # Silence and voiced frames remain bit-exact untouched (zero voiced LTAS drift!)
    assert np.allclose(env[0:2], -16.0)
    assert np.allclose(env[10:12], -16.0)
    assert np.allclose(env[5:10], -2.0)

    # Active unvoiced frames gain gentle high-band burst crispness while keeping s (>5 kHz) >= sh (3-4 kHz)
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    b_800 = int(np.argmin(np.abs(freqs - 800.0)))
    b_4k2 = int(np.argmin(np.abs(freqs - 4200.0)))
    b_7k8 = int(np.argmin(np.abs(freqs - 7800.0)))
    assert env[2, b_800] == pytest.approx(-4.0, abs=1e-6)
    assert env[2, b_4k2] > -4.0
    assert env[2, b_7k8] >= env[2, b_4k2]


def test_get_routed_base_patches_override_and_stage_b_clone_rate_invariance() -> None:
    if not (P6_OUT_ROOT / "studio_zh_male_500" / "knowledge_studio_zh_male_500.npz").is_file():
        pytest.skip("P6 banks not materialized on disk")

    from pybot_webui.engine import LarynxStudioEngine

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    with eng._clone_lock:
        welt_prof = eng._clone_profiles["hsr_welt_zh"]

    routing, patches, src_stats = get_routed_base_patches(welt_prof)
    assert routing["bank_name"] == "studio_zh_male_500"
    assert routing["overridden"] is False
    assert routing["presence_np"] == 0.0
    assert routing["uv_crisp_np"] > 0.0
    assert src_stats["bank_name"] == "studio_zh_male_500"
    assert "h_voc" in src_stats and src_stats["h_voc"].shape == (N_BINS,)

    ov_routing, ov_patches, ov_src = get_routed_base_patches(welt_prof, bank_override="f5_zh_male_v2_500")
    assert ov_routing["bank_name"] == "f5_zh_male_v2_500"
    assert ov_routing["overridden"] is True
    assert ov_src["bank_name"] == "f5_zh_male_v2_500"
    assert len(ov_patches) == 3  # no rate_comp/clarity patch needed for f5_zh_male_v2_500

    with pytest.raises(ValueError):
        get_routed_base_patches(welt_prof, bank_override="nonexistent_bank")

    # Stage B clone_rate invariance & speed monotonicity using routed studio_zh_male_500 patches
    rt_sl = make_isolated_contrast_profile(welt_prof, profile_id="test_3b_rt_sl", rate_ratio=0.82)
    rt_fs = make_isolated_contrast_profile(welt_prof, profile_id="test_3b_rt_fs", rate_ratio=1.18)
    with eng._clone_lock:
        eng._clone_profiles[rt_sl.profile_id] = rt_sl
        eng._clone_profiles[rt_fs.profile_id] = rt_fs

    txt = "今天天气真好，我们一起出去散散步吧。"
    with ExitStack() as stack:
        for cm in patches:
            stack.enter_context(cm)
        d_sl_off = _synth_s13(eng, txt, profile_id=rt_sl.profile_id, base_voice_policy=routing["base_policy"], quality_tier="realtime", deep_habit=False, clone_rate=False).duration_s
        d_fs_off = _synth_s13(eng, txt, profile_id=rt_fs.profile_id, base_voice_policy=routing["base_policy"], quality_tier="realtime", deep_habit=False, clone_rate=False).duration_s
        d_sl_on = _synth_s13(eng, txt, profile_id=rt_sl.profile_id, base_voice_policy=routing["base_policy"], quality_tier="realtime", deep_habit=False, clone_rate=True).duration_s
        d_fs_on = _synth_s13(eng, txt, profile_id=rt_fs.profile_id, base_voice_policy=routing["base_policy"], quality_tier="realtime", deep_habit=False, clone_rate=True).duration_s
        d_sp085 = _synth_s13(eng, txt, profile_id="hsr_welt_zh", base_voice_policy=routing["base_policy"], quality_tier="realtime", deep_habit=False, speed=0.85, clone_rate=False).duration_s
        d_sp100 = _synth_s13(eng, txt, profile_id="hsr_welt_zh", base_voice_policy=routing["base_policy"], quality_tier="realtime", deep_habit=False, speed=1.00, clone_rate=False).duration_s
        d_sp120 = _synth_s13(eng, txt, profile_id="hsr_welt_zh", base_voice_policy=routing["base_policy"], quality_tier="realtime", deep_habit=False, speed=1.20, clone_rate=False).duration_s

    assert abs(d_sl_off - d_fs_off) < 1e-3
    assert d_sl_on > d_fs_on * 1.15
    assert d_sp085 > d_sp100 > d_sp120
