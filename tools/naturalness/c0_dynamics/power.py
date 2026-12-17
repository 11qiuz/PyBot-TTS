"""Compare integrated and pitch-sampled power in the R5.2 speech path.

A quasi-static prediction. This does not synthesize a pulse, align a target,
or use the phase or waveform of a recording.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfreqz

from .control import DB, SR, level
from .render import configuration

HZ = np.fft.rfftfreq(1024, 1 / SR)


def integral(p):
    return (p[:, 0] + p[:, -1] + 2 * p[:, 1:-1].sum(axis=1)) / 1024.0


def harmonic_sum(amplitude, pitch, tilt=None):
    """Energy of a periodic impulse train passed through this magnitude response.

    The impulse has amplitude sqrt(period), hence ± each positive harmonic
    has power |H|^2 / period, neglecting truncation and cycle variation.
    """
    if not len(pitch):
        return np.empty(0)
    if np.any(pitch < 55.0) or amplitude.shape != (len(pitch), len(HZ)):
        raise ValueError("Expected a voiced spectrum on the speech FFT grid")
    n = int(np.floor(12000.0 / np.min(pitch)))
    index = (pitch[:, None] * (1024.0 / SR)) * np.arange(1, n + 1)
    u = np.clip(index, 0.0, 511.999999)
    j = u.astype(int)
    r = np.arange(len(pitch))[:, None]
    y = (1 - (u - j)) * amplitude[r, j] + (u - j) * amplitude[r, j + 1]
    y[index >= 512] = 0.0
    if tilt is not None:
        y *= np.exp(tilt[:, np.minimum(np.arange(n), tilt.shape[1] - 1)])
    return (2 * pitch / SR) * np.sum(y * y, axis=1)


@dataclass
class Budget:
    intended: np.ndarray
    comb: np.ndarray
    full: np.ndarray
    smooth: np.ndarray
    unfiltered: np.ndarray
    voiced: np.ndarray

    def offset(self, mode):
        if mode == "comb":
            return self.comb - self.intended
        if mode == "full":
            return self.full - self.intended
        if mode == "smooth":
            return self.smooth - self.intended
        if mode == "sampled":
            return self.full - self.smooth
        if mode == "hp":
            return self.full - self.unfiltered
        if mode == "nofilter":
            return self.unfiltered - self.intended
        raise ValueError(mode)


def estimate(ctrl):
    """Frozen equivalent magnitude gains including the frequency response of filtfilt."""
    from pybot_singer.performance import source
    from pybot_cyber_larynx._cycles import _split_air
    from pybot_cyber_larynx.core import _polish_control_v4, build_blended_d4c_ap_513

    goal = level(ctrl.log_env) / DB
    cfg = configuration().nat_v4_cfg
    cfg = replace(
        cfg, hf_lift_db=cfg.hf_lift_db * 2.0 / 3.6, extra_hf_air_db=cfg.extra_hf_air_db * 0.8 / 1.8
    )
    c = _polish_control_v4(ctrl, cfg)
    v = c.voiced & (c.f0_hz > 55)
    pitch = c.f0_hz
    f = np.median(pitch[v]) if v.any() else 165.0
    # Deliberately simple, no color or aspiration: pure sampling effect.
    comb = goal.copy()
    comb[v] = 10 * np.log10(harmonic_sum(np.exp(ctrl.log_env[v]), ctrl.f0_hz[v]).clip(1.0e-18))
    x, ap = source.spectrum(c, slice(None))
    ap = build_blended_d4c_ap_513(c, ap, cfg.to_v3_compat())
    texture = _split_air(x, ap, v)
    gain = np.exp(x) * source._AA
    filt = np.ones_like(HZ)
    if cfg.f0_adaptive_hpf:
        cutoff = np.clip(cfg.hpf_f0_ratio * f, cfg.hpf_min_hz, cfg.hpf_max_hz)
        filt *= (
            abs(sosfreqz(butter(4, cutoff, btype="high", fs=SR, output="sos"), worN=HZ, fs=SR)[1])
            ** 2
        )
    if cfg.room_air_dbfs is not None and cfg.room_air_hpf_hz > 0:
        filt *= (
            abs(
                sosfreqz(
                    butter(2, cfg.room_air_hpf_hz, btype="high", fs=SR, output="sos"),
                    worN=HZ,
                    fs=SR,
                )[1]
            )
            ** 2
        )
    noise = gain * ap * texture
    if cfg.clean_uv_noise_cut:
        cutoff = np.where(v, np.maximum(74, 0.85 * pitch), max(130, 0.85 * f))
        noise *= np.minimum(1, HZ[None, :] / cutoff[:, None]) ** 3
    noise *= np.exp(DB * cfg.extra_hf_air_db * np.clip((HZ - 3800) / 2800, 0, 1))
    noise_power = integral((noise * filt) ** 2)
    full = noise_power.copy()
    unfiltered = integral(noise**2)
    smooth = noise_power.copy()
    if v.any():
        amp = gain[v] * np.sqrt(np.maximum(0.0, 1.0 - ap[v] ** 2))
        tilt, _ = source._shape(c.rd[v], source._MAX_HARM, wide=True)
        full[v] += harmonic_sum(amp * filt, pitch[v], tilt)
        unfiltered[v] += harmonic_sum(amp, pitch[v], tilt)
        partial = np.clip(HZ[None, :] / pitch[v, None] - 1.0, 0, source._MAX_HARM - 1.00001)
        j = partial.astype(int)
        rows = np.arange(len(tilt))[:, None]
        extra = tilt[rows, j] + (partial - j) * (tilt[rows, j + 1] - tilt[rows, j])
        smooth[v] += integral((amp * filt * np.exp(extra)) ** 2)
    # The quiet simulated room noise is deliberately excluded from active-speech estimates.
    return Budget(
        goal, comb, 10 * np.log10(full.clip(1.0e-18)), 10 * np.log10(smooth.clip(1.0e-18)), 10 * np.log10(unfiltered.clip(1.e-18)), v
    )


def change(c, amount):
    """Scalar gain only, preserving all normalized spectral shapes."""
    out = c.copy()
    out.log_env += (DB * np.asarray(amount))[:, None]
    return out


def correction(budget, mode="full", *, delay=0, sign=-1.0):
    # Do not chase near-silence or alter the presence of consonants.
    pivot = np.percentile(budget.intended, 90)
    weight = np.clip((budget.intended - pivot + 40) / 14, 0.0, 1.0)
    raw = sign * budget.offset(mode)
    if delay:
        raw = raw[np.clip(np.arange(len(raw)) - delay, 0, len(raw) - 1)]
    return gaussian_filter1d(weight * np.clip(raw, -6.0, 6.0), 0.8, mode="nearest")
