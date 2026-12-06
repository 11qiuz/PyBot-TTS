"""Unit tests for V1 Vocoder Audit conversions, frame alignment, and 24-pair blind builder."""

from collections import Counter

import numpy as np
import pytest

from exp_20_pybot_larynx import HOP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from tools.naturalness.v1_vocoder_audit import (
    REPEAT_GROUPS,
    align_frames,
    build_pairs_from_cases,
    pybot_to_world_features,
    world_to_pybot_control,
)


def test_align_frames_pads_and_trims():
    arr = np.arange(10, dtype=np.float64).reshape(5, 2)
    assert align_frames(arr, 5).shape == (5, 2)
    np.testing.assert_array_equal(align_frames(arr, 3), arr[:3])
    padded = align_frames(arr, 7)
    assert padded.shape == (7, 2)
    np.testing.assert_array_equal(padded[5], arr[-1])
    np.testing.assert_array_equal(padded[6], arr[-1])


def test_pybot_world_feature_round_trip_shapes_and_ranges():
    n_fr = 12
    f0 = np.array([0.0, 0.0, 180.0, 185.0, 190.0, 0.0, 200.0, 205.0, 210.0, 200.0, 0.0, 0.0])
    voiced = f0 > 40.0
    log_env = np.full((n_fr, N_BINS), -4.5, dtype=np.float64)
    bap = np.full((n_fr, 6), 0.25, dtype=np.float64)
    ctrl = LarynxControl(f0_hz=f0, voiced=voiced, log_env=log_env, bap=bap, n_samples=n_fr * HOP)

    wf0, wsp, wap = pybot_to_world_features(ctrl, sr=SR, n_fft=N_FFT)
    assert wf0.shape == (n_fr,) and wsp.shape == (n_fr, N_BINS) and wap.shape == (n_fr, N_BINS)
    assert np.all(wsp > 0.0) and np.all((wap >= 1e-6) & (wap <= 1.0))
    np.testing.assert_array_equal(wap[~voiced], 1.0)

    back = world_to_pybot_control(wf0, wsp, wap, n_samples=n_fr * HOP, sr=SR, hop=HOP, n_fft=N_FFT)
    np.testing.assert_array_equal(back.voiced, voiced)
    np.testing.assert_allclose(back.f0_hz, f0)
    np.testing.assert_allclose(back.log_env, log_env, atol=1e-10)
    assert back.bap.shape == (n_fr, 6)
    assert np.all((back.bap >= 0.004) & (back.bap <= 0.995))
    assert back.bap[2, 0] == pytest.approx(0.25, abs=0.05)
    np.testing.assert_allclose(back.bap[~voiced], 0.995)


def test_v1_blind_pairs_counts_balance_and_repeats():
    short = [f"S{i}" for i in range(4)]
    long = [f"L{i}" for i in range(4)]
    first, meta1 = build_pairs_from_cases(short, long)
    second, meta2 = build_pairs_from_cases(short, long)
    assert first == second and meta1 == meta2
    assert len(first) == 24

    main = [p for p in first if not p.get("repeat_of")]
    repeats = [p for p in first if p.get("repeat_of")]
    assert len(main) == 20 and len(repeats) == 4
    assert Counter(p["group"] for p in main) == {
        "world_c0_vs_pybot_c0": 4,
        "human_vs_world_c0": 4,
        "pybot_ana_world_syn_vs_pybot_c0": 4,
        "world_ana_pybot_syn_vs_pybot_c0": 4,
        "stage10_world_vs_baseline": 4,
    }
    assert sum(p["left_is_a"] for p in main) == 10

    by_id = {p["id"]: p for p in main}
    assert {r["group"] for r in repeats} == set(REPEAT_GROUPS)
    for r in repeats:
        src = by_id[r["repeat_of"]]
        assert (r["a"], r["b"]) == (src["a"], src["b"])
        assert r["left_is_a"] != src["left_is_a"]
        assert first.index(r) >= len(main) // 2
