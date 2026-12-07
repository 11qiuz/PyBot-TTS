"""Unit tests for BDL Step 1b Vocoder Expressivity & Full-Phone Motion diagnostics."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from tools.naturalness.en_nat_step1 import OPTION_LETTERS
from tools.naturalness.en_nat_step1b_diag import (
    apply_delivery_plus_phone_motion,
    build_c0_f5_control,
    build_diag_html,
)


def test_delivery_plus_phone_motion_keeps_zero_mean_shift() -> None:
    n_base = 36
    n_f5 = 44
    base_f0 = np.full(n_base, 118.0, dtype=np.float64)
    base_f0[:4] = 0.0
    base_ctrl = LarynxControl(
        f0_hz=base_f0,
        voiced=base_f0 > 40.0,
        log_env=np.full((n_base, N_BINS), -5.5, dtype=np.float64),
        bap=np.full((n_base, N_BAP), 0.32, dtype=np.float64),
        n_samples=n_base * HOP,
    )
    f5_f0 = np.full(n_f5, 175.0, dtype=np.float64)
    f5_f0[:4] = 0.0
    f5_env = np.full((n_f5, N_BINS), -4.0, dtype=np.float64)
    # Give F5 strong within-phone spectral shape trajectory across frequencies & time
    t_tilt = np.linspace(-0.9, 0.9, 20)[:, None]
    f_slope = np.linspace(-1.0, 1.0, N_BINS)[None, :]
    f5_env[4:24, :] += t_tilt * f_slope
    f5_env[24:44, :] -= t_tilt * f_slope
    f5_ctrl = LarynxControl(
        f0_hz=f5_f0,
        voiced=f5_f0 > 40.0,
        log_env=f5_env,
        bap=np.full((n_f5, N_BAP), 0.25, dtype=np.float64),
        n_samples=n_f5 * HOP,
    )
    base_sp = np.array([[4, 20], [20, 36]], dtype=int)
    f5_sp = np.array([[4, 24], [24, 44]], dtype=int)

    out, meta = apply_delivery_plus_phone_motion(base_ctrl, base_sp, f5_ctrl, f5_sp)
    assert meta["motion_rms_db"] > 2.0
    assert meta["frame_power_max_diff_db"] < 0.02
    assert len(out.voiced) == n_f5


def test_build_c0_f5_control_fills_studio_arrays() -> None:
    base_ctrl = LarynxControl(
        f0_hz=np.full(10, 120.0),
        voiced=np.ones(10, dtype=bool),
        log_env=np.full((10, N_BINS), -5.0),
        bap=np.full((10, N_BAP), 0.3),
        glottal_tilt_db_per_oct=np.zeros(10),
        jitter_frac=np.full(10, 0.006),
        shimmer_frac=np.full(10, 0.028),
        rd=np.full(10, 1.1),
        n_samples=10 * HOP,
    )
    f5_ctrl = LarynxControl(
        f0_hz=np.full(16, 145.0),
        voiced=np.ones(16, dtype=bool),
        log_env=np.full((16, N_BINS), -4.5),
        bap=np.full((16, N_BAP), 0.22),
        n_samples=16 * HOP + 53,
    )
    # Simulate omitted optional vocoder arrays to verify base_ctrl median fallback
    f5_ctrl.rd = None
    f5_ctrl.jitter_frac = None
    adapted = build_c0_f5_control(base_ctrl, f5_ctrl)
    assert adapted.n_samples == 16 * HOP
    assert adapted.rd is not None and len(adapted.rd) == 16
    assert np.isclose(adapted.rd[0], 1.1)
    assert adapted.jitter_frac is not None and np.isclose(adapted.jitter_frac[0], 0.006)


def test_diag_html_hides_blind_condition_labels(tmp_path: Path) -> None:
    dummy = tmp_path / "x.wav"
    dummy.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    items = [
        {
            "diag_id": "d01",
            "key": "bdl_a0051",
            "text": "Test sentence.",
            "blind_wavs": {o: str(dummy) for o in OPTION_LETTERS},
            "f5_ref_wav": str(dummy),
        }
    ]
    html_p = tmp_path / "listen_diag.html"
    build_diag_html(items, html_p)
    raw = html_p.read_text(encoding="utf-8")
    for secret in ("G0_base", "G3_both", "D_motion", "C0_F5", "bdl_a0051"):
        assert secret not in raw
    assert "参考上限：F5 原声" in raw
