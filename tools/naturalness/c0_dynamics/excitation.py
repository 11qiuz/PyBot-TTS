"""Split the frozen renderer at its two generated excitations for physical interventions.

The unmodified route is checked against render_spoken. Both channels are
regenerated on every evaluation from the explicit control and an integer
seed. There is no access to a microphone, recording archive or phase array.
"""

from __future__ import annotations
from dataclasses import dataclass, replace

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .control import DB, SR, clean, validate
from .render import configuration

HZ = np.fft.rfftfreq(1024, 1 / SR)


@dataclass(frozen=True)
class Sources:
    control: object
    magnitude_h: np.ndarray
    magnitude_n: np.ndarray
    cfg: object
    highpass: float
    seed: int


@dataclass(frozen=True)
class Emission:
    periodic: np.ndarray
    air: np.ndarray
    total: np.ndarray
    normalized: np.ndarray


def prepare(ctrl, seed):
    """The same gains as R5.2 speech before LF tilt and the room simulation."""
    from pybot_singer.performance import source
    from pybot_cyber_larynx._cycles import _split_air
    from pybot_cyber_larynx.core import _polish_control_v4, build_blended_d4c_ap_513

    validate(ctrl)
    cfg = configuration().nat_v4_cfg
    cfg = replace(
        cfg, hf_lift_db=cfg.hf_lift_db * 2.0 / 3.6, extra_hf_air_db=cfg.extra_hf_air_db * 0.8 / 1.8
    )
    c = _polish_control_v4(ctrl, cfg)
    pitch = c.f0_hz
    v = c.voiced & (pitch > 55.0)
    median = float(np.median(pitch[v])) if v.any() else 165.0
    spec, ap = source.spectrum(c, slice(None))
    ap = build_blended_d4c_ap_513(c, ap, cfg.to_v3_compat())
    texture = _split_air(spec, ap, v)
    gain = np.exp(spec) * source._AA
    periodic = gain * np.sqrt(np.maximum(0.0, 1.0 - ap * ap))
    periodic[~v] = 0.0
    noise = gain * ap * texture
    if cfg.clean_uv_noise_cut:
        cutoff = np.where(v, np.maximum(74, 0.85 * pitch), max(130, 0.85 * median))
        noise *= np.minimum(1.0, HZ[None, :] / cutoff[:, None]) ** 3
    noise *= np.exp(DB * cfg.extra_hf_air_db * np.clip((HZ - 3800) / 2800, 0.0, 1.0))
    hp = float(np.clip(cfg.hpf_f0_ratio * median, cfg.hpf_min_hz, cfg.hpf_max_hz))
    return Sources(c, periodic, noise, cfg, hp, int(seed))


def generate(src, db_h=None, db_n=None):
    """Apply only real-valued frequency gains, before synthesis of minimum-phase pulses."""
    from pybot_cyber_larynx._cycles import _periodic, _aspiration
    from pybot_cyber_larynx.core import _normalize_mono, _add_room_air

    def offset(mag, d):
        if d is None:
            return mag
        if d.shape != mag.shape or not np.isfinite(d).all() or abs(d).max() > 40.0:
            raise ValueError("Invalid physical gain field")
        return mag * np.exp(DB * d)

    c, seed, cfg = src.control, src.seed, src.cfg
    h, gate = _periodic(
        c,
        np.random.default_rng(seed + 89),
        offset(src.magnitude_h, db_h),
        phase_offset=0.81,
        dispersion=0.41,
    )
    mod = gate * np.sqrt(1.0 + 0.5 * 0.43**2) - 1.0
    gate = np.where(gate == 1.0, 1.0, (1.0 + 0.66 * mod) / np.sqrt(1.0 + 0.5 * (0.43 * 0.66) ** 2))
    n = _aspiration(offset(src.magnitude_n, db_n), np.random.default_rng(seed + 41), gate)
    h = h[: c.n_samples]
    n = n[: c.n_samples]
    combined = h + n
    if len(h) > 64:
        if cfg.f0_adaptive_hpf:
            sos = butter(4, src.highpass, btype="high", fs=SR, output="sos")
            combined = sosfiltfilt(sos, combined)
            h = sosfiltfilt(sos, h)
            n = sosfiltfilt(sos, n)
        if cfg.room_air_dbfs is not None:
            room = _add_room_air(combined, cfg.room_air_dbfs, seed)
            n = n + (room - combined)
            combined = room
            if cfg.room_air_hpf_hz > 0:
                sos = butter(2, cfg.room_air_hpf_hz, btype="high", fs=SR, output="sos")
                combined = sosfiltfilt(sos, combined)
                h = sosfiltfilt(sos, h)
                n = sosfiltfilt(sos, n)
    if not np.allclose(h + n, combined, atol=1.0e-8, rtol=1.0e-8):
        raise ValueError("Incompatible component reconstruction")
    opt = configuration()
    y = _normalize_mono(combined, target_rms=opt.target_rms, peak_limit=opt.peak_limit)
    clean()
    return Emission(h, n, combined, y)
