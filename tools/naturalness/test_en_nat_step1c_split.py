"""Unit tests for Option A (Step 1c) S_env_noglob vs S_env_bap decomposition."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from tools.naturalness.en_nat_step1 import OPTION_LETTERS
from tools.naturalness.en_nat_step1c_split import (
    _deglobalized_shape_delta,
    apply_env_noglob,
    apply_env_plus_bap_voiced,
    build_split_html,
)


def _pair_controls():
    n_base = 36
    n_f5 = 44
    base_f0 = np.full(n_base, 120.0, dtype=np.float64)
    base_f0[:4] = 0.0
    base_ctrl = LarynxControl(
        f0_hz=base_f0,
        voiced=base_f0 > 40.0,
        log_env=np.full((n_base, N_BINS), -5.5, dtype=np.float64),
        bap=np.full((n_base, N_BAP), 0.35, dtype=np.float64),
        n_samples=n_base * HOP,
    )

    f5_f0 = np.full(n_f5, 175.0, dtype=np.float64)
    f5_f0[:6] = 0.0  # 2 frames extra unvoiced onset vs PyBot
    f5_env = np.full((n_f5, N_BINS), -4.2, dtype=np.float64)
    # Add global LTAS tilt difference + contextual variation between phone 1 and phone 2
    f_slope = np.linspace(-1.0, 1.0, N_BINS)[None, :]
    f5_env[6:24, :] += 1.2 * f_slope + 0.6 * f_slope
    f5_env[24:44, :] += 1.2 * f_slope - 0.6 * f_slope
    f5_bap = np.full((n_f5, N_BAP), 0.20, dtype=np.float64)
    f5_bap[6:24, :] += 0.08
    f5_bap[24:44, :] -= 0.08
    f5_bap[:6, :] = 0.99

    f5_ctrl = LarynxControl(
        f0_hz=f5_f0,
        voiced=f5_f0 > 40.0,
        log_env=f5_env,
        bap=f5_bap,
        n_samples=n_f5 * HOP,
    )
    base_sp = np.array([[4, 20], [20, 36]], dtype=int)
    f5_sp = np.array([[4, 24], [24, 44]], dtype=int)
    return base_ctrl, base_sp, f5_ctrl, f5_sp


def test_deglobalized_shape_has_zero_class_mean() -> None:
    base_ctrl, _, f5_ctrl, _ = _pair_controls()
    # Compare on same length slice
    c_eq = LarynxControl(
        f0_hz=f5_ctrl.f0_hz.copy(),
        voiced=f5_ctrl.voiced.copy(),
        log_env=np.full((len(f5_ctrl.voiced), N_BINS), -5.5),
        bap=f5_ctrl.bap.copy(),
        n_samples=len(f5_ctrl.voiced) * HOP,
    )
    mask = np.ones(len(f5_ctrl.voiced), dtype=bool)
    noglob, _ = _deglobalized_shape_delta(c_eq, f5_ctrl, mask)
    v_take = mask & f5_ctrl.voiced
    assert float(np.max(np.abs(noglob[v_take].mean(axis=0)))) < 1e-12


def test_apply_env_noglob_keeps_bap_and_voiced_untouched() -> None:
    base_ctrl, base_sp, f5_ctrl, f5_sp = _pair_controls()
    out, meta = apply_env_noglob(base_ctrl, base_sp, f5_ctrl, f5_sp)
    assert meta["noglob_env_rms_db"] > 1.0
    assert float(np.max(np.abs(out.bap[6:] - 0.35))) < 1e-9
    assert not bool(out.voiced[3])
    assert bool(out.voiced[5])  # retains PyBot boundary (4..6 was voiced in PyBot, unvoiced in F5)


def test_apply_env_plus_bap_voiced_transfers_flips_and_relative_bap() -> None:
    base_ctrl, base_sp, f5_ctrl, f5_sp = _pair_controls()
    out, meta = apply_env_plus_bap_voiced(base_ctrl, base_sp, f5_ctrl, f5_sp)
    assert meta["voiced_boundary_flips"] == 2
    assert not bool(out.voiced[5])  # adopted F5 unvoiced boundary
    assert out.f0_hz[5] == 0.0
    v = out.voiced & (out.f0_hz > 40.0)
    # Anchored to PyBot F0 (~120 Hz) and PyBot voiced BAP (~0.35), while carrying F5 dynamic range
    assert abs(float(np.median(out.f0_hz[v])) - 120.0) < 6.0
    assert abs(float(np.median(out.bap[v])) - 0.35) < 0.02
    assert float(np.mean(out.bap[6:24]) - np.mean(out.bap[24:44])) > 0.10


def test_split_html_hides_condition_labels(tmp_path: Path) -> None:
    dummy = tmp_path / "x.wav"
    dummy.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    items = [
        {
            "split_id": "c01",
            "key": "bdl_a0051",
            "text": "Test sentence.",
            "blind_wavs": {o: str(dummy) for o in OPTION_LETTERS},
            "f5_ref_wav": str(dummy),
        }
    ]
    out_html = tmp_path / "listen_split.html"
    build_split_html(items, out_html)
    raw = out_html.read_text(encoding="utf-8")
    for secret in ("G0_base", "S_env_noglob", "S_env_bap", "C0_F5", "bdl_a0051"):
        assert secret not in raw
    assert "参考上限：F5 原声" in raw
