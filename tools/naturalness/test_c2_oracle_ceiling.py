"""Unit tests for Stage 3A (C2-Oracle) piecewise trajectory solvers & ceiling helpers."""

from __future__ import annotations

import numpy as np

from tools.naturalness.c2_oracle_ceiling import (
    detect_stop_burst_frame,
    paired_ci_95,
    piecewise_mlpg_trajectory,
    piecewise_qta_trajectory,
    solve_mlpg_segment,
)


def test_piecewise_qta_preserves_stop_closure_discontinuity() -> None:
    # Frames [0..5): silence/closure at -10; [5..15): burst/vowel jump to +5
    tgt = np.concatenate([np.full((5, 2), -10.0), np.full((10, 2), 5.0)], axis=0)
    out = piecewise_qta_trajectory(tgt, break_starts=[0, 5, 15], tau_ms=20.0)
    # Closure and burst/vowel are constant within their own segments, so no bleed across frame 5
    assert np.allclose(out[:5], -10.0, atol=1e-12)
    assert np.allclose(out[5:], 5.0, atol=1e-12)

    # Inside one contiguous segment with a transition (no break at 10), qTA must smooth smoothly
    tgt2 = np.concatenate([np.full((10, 1), -2.0), np.full((10, 1), 2.0)], axis=0)
    out2 = piecewise_qta_trajectory(tgt2, break_starts=[0, 20], tau_ms=16.0)
    assert np.all(np.diff(out2[:, 0]) >= -1e-12)
    assert out2[9, 0] > -1.9 and out2[10, 0] < 1.9


def test_mlpg_constant_monotonic_and_piecewise_isolation() -> None:
    # Constant target + zero deltas -> exact identity
    t_len = 16
    mu = np.full((t_len, 3), 2.75, dtype=np.float64)
    z = np.zeros_like(mu)
    sol_const = solve_mlpg_segment(mu, z, z, w1=1.0, w2=0.5)
    assert float(np.max(np.abs(sol_const - mu))) < 1e-10

    # Step target with zero delta targets -> smooth monotonic transition without ringing
    mu_step = np.r_[np.zeros((8, 1)), np.ones((8, 1))]
    z_step = np.zeros_like(mu_step)
    sol_step = solve_mlpg_segment(mu_step, z_step, z_step, w1=1.0, w2=0.5)
    assert sol_step[7, 0] < sol_step[8, 0]
    assert np.all(np.diff(sol_step[:, 0]) >= -1e-6)
    assert float(np.min(sol_step)) >= -1e-4 and float(np.max(sol_step)) <= 1.0 + 1e-4

    # Piecewise MLPG isolates across break_start=8 cleanly
    pw = piecewise_mlpg_trajectory(mu_step, z_step, z_step, break_starts=[0, 8, 16], w1=1.0, w2=0.5)
    assert np.allclose(pw[:8], 0.0, atol=1e-10)
    assert np.allclose(pw[8:], 1.0, atol=1e-10)


def test_detect_stop_burst_and_paired_ci() -> None:
    env = np.full((10, 8), -6.0, dtype=np.float64)
    env[4:] += 6.0 / 8.685889638
    assert detect_stop_burst_frame(env, 0, 10, burst_jump_db=3.0) == 4
    assert detect_stop_burst_frame(env, 0, 1, burst_jump_db=3.0) == 0

    ci = paired_ci_95([1.2, 1.4, 1.3, 1.5, 1.1, 1.6, 1.2, 1.3])
    assert abs(ci["mean"] - 1.325) < 1e-9
    assert ci["lo95"] > 1.0
    assert ci["hi95"] > ci["mean"]
