"""Unit tests for B1 control-side region masks, source splits, and error computations."""

import numpy as np
import pytest

from exp_20_pybot_larynx import HOP, N_BINS, SR
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from tools.naturalness.b1_control_localize import (
    DB_PER_NEPER,
    build_region_masks,
    build_source_splits,
    compute_control_errors,
)


def _dummy_ctrl(n_fr: int, f0_val: float = 200.0, log_val: float = -4.0, voiced_mask=None) -> LarynxControl:
    voiced = np.ones(n_fr, dtype=bool) if voiced_mask is None else np.asarray(voiced_mask, dtype=bool).copy()
    f0 = np.where(voiced, f0_val, 0.0).astype(np.float64)
    log_env = np.full((n_fr, N_BINS), log_val, dtype=np.float64)
    bap = np.full((n_fr, 6), 0.25, dtype=np.float64)
    return LarynxControl(f0_hz=f0, voiced=voiced, log_env=log_env, bap=bap, n_samples=n_fr * HOP, sr=SR, hop=HOP)


def test_build_region_masks_disjoint_and_exhaustive():
    n_fr = 50
    phones = [
        {"ipa": "s"},       # obstruent: [5:12]
        {"ipa": "i"},       # vowel:     [12:24]
        {"ipa": "n_coda"},  # sonorant:  [24:34]
        {"ipa": "tʰ"},      # obstruent: [34:42]
    ]
    spans = np.array([[5, 12], [12, 24], [24, 34], [34, 42]])
    ref_voiced = np.zeros(n_fr, dtype=bool)
    ref_voiced[12:36] = True

    masks = build_region_masks(n_fr, phones, spans, ref_voiced, boundary_half_frames=3)

    assert np.array_equal(masks["speech"] | masks["pauses"], masks["all"])
    assert not np.any(masks["speech"] & masks["pauses"])
    assert np.array_equal(masks["vowels"] | masks["sonorants"] | masks["obstruents"], masks["speech"])
    assert not np.any(masks["vowels"] & masks["consonants"])
    assert not np.any(masks["sonorants"] & masks["obstruents"])
    assert np.array_equal(masks["sonorants"] | masks["obstruents"], masks["consonants"])
    assert np.array_equal(masks["boundaries"] | masks["interiors"], masks["speech"])
    assert not np.any(masks["boundaries"] & masks["interiors"])
    assert np.array_equal(masks["voiced_frames"] | masks["unvoiced_frames"], masks["all"])
    assert int(masks["vowels"].sum()) == 12
    assert int(masks["sonorants"].sum()) == 10
    assert int(masks["obstruents"].sum()) == 15
    assert int(masks["pauses"].sum()) == 13


def test_build_source_splits_behavior():
    n_fr = 10
    clock_v = np.array([False, True, True, True, False, False, True, True, False, False])
    ref_v = np.array([False, False, True, True, True, True, True, False, False, False])

    clock = _dummy_ctrl(n_fr, f0_val=150.0, voiced_mask=clock_v)
    clock.f0_hz[clock_v] = np.array([150.0, 160.0, 170.0, 190.0, 200.0])

    ref = _dummy_ctrl(n_fr, f0_val=300.0, voiced_mask=ref_v)

    f0_only, v_only = build_source_splits(clock, ref)

    np.testing.assert_array_equal(f0_only.voiced, clock_v)
    assert f0_only.f0_hz[1] == pytest.approx(150.0)
    assert f0_only.f0_hz[2] == pytest.approx(300.0)
    assert f0_only.f0_hz[3] == pytest.approx(300.0)
    assert f0_only.f0_hz[6] == pytest.approx(300.0)
    assert f0_only.f0_hz[4] == pytest.approx(0.0)

    np.testing.assert_array_equal(v_only.voiced, ref_v)
    np.testing.assert_array_equal(v_only.f0_hz[~ref_v], 0.0)
    assert v_only.f0_hz[2] == pytest.approx(160.0)
    assert v_only.f0_hz[3] == pytest.approx(170.0)
    # Frames 4 and 5 filled via linear interpolation between frame 3 (170 Hz) and frame 6 (190 Hz), NOT ref (300 Hz).
    assert 170.0 < v_only.f0_hz[4] < v_only.f0_hz[5] < 190.0


def test_compute_control_errors_exact_values():
    n_fr = 8
    phones = [{"ipa": "s"}, {"ipa": "a"}]
    spans = np.array([[0, 4], [4, 8]])
    ref_v = np.array([False, False, False, False, True, True, True, True])
    ref = _dummy_ctrl(n_fr, f0_val=200.0, log_val=-4.0, voiced_mask=ref_v)
    masks = build_region_masks(n_fr, phones, spans, ref_v, boundary_half_frames=2)

    zero_reg, _ = compute_control_errors(ref, ref, masks)
    assert zero_reg["all"]["env_rmse_db"] == pytest.approx(0.0)
    assert zero_reg["vowels"]["voicing_mismatch"] == pytest.approx(0.0)
    assert zero_reg["vowels"]["f0_rmse_st"] == pytest.approx(0.0)

    # Perturb clock: +1 neper env everywhere, 1 false-voiced frame in obstruent, 1 false-unvoiced + 2x F0 in vowel
    clk_v = np.array([True, False, False, False, False, True, True, True])
    clock = _dummy_ctrl(n_fr, f0_val=400.0, log_val=-3.0, voiced_mask=clk_v)

    reg, f0_sum = compute_control_errors(clock, ref, masks)
    assert reg["all"]["env_rmse_db"] == pytest.approx(DB_PER_NEPER)
    assert reg["all"]["level_rmse_db"] == pytest.approx(DB_PER_NEPER, rel=1e-5)
    assert reg["obstruents"]["false_voiced"] == pytest.approx(0.25)
    assert reg["obstruents"]["false_unvoiced"] == pytest.approx(0.0)
    assert reg["obstruents"]["f0_rmse_st"] is None
    assert reg["vowels"]["false_unvoiced"] == pytest.approx(0.25)
    assert reg["vowels"]["f0_rmse_st"] == pytest.approx(12.0)
    assert f0_sum["f0_rmse_st"] == pytest.approx(12.0)
    assert f0_sum["f0_bias_st"] == pytest.approx(12.0)
