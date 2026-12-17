"""Cycle-synchronous speech excitation for the optional speech presets.

Periodic glottal closures and short blocks of continuous aspiration share
the same moving spectral envelope. All phases and excitations are generated
from controls and the requested seed.
"""

from __future__ import annotations

from dataclasses import replace
import numpy as np
from scipy.fft import irfft, rfft
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.signal import butter, sosfiltfilt

from exp_20_pybot_larynx import HOP, N_FFT, SR

from .core import (
    LarynxControl,
    NaturalV4Config,
    RenderConfig,
    RenderResult,
    _add_room_air,
    _normalize_mono,
    _polish_control_v4,
    build_auto_poles,
    build_blended_d4c_ap_513,
)

_HZ = np.fft.rfftfreq(N_FFT, 1 / SR)
_HALF = N_FFT // 2
_LIFTER = np.r_[1.0, np.full(_HALF - 1, 2.0), 1.0, np.zeros(_HALF - 1)]
_TAPER = np.sin(np.clip((0.5 - np.abs(np.arange(N_FFT) / N_FFT - 0.5)) * 8.0, 0, 1) * np.pi / 2) ** 2


def _minimum_phase(gain):
    log_amp = np.log(np.maximum(gain, 1.0e-10))
    log_amp[:, 0] = log_amp[:, 1]
    log_amp[:, -9:] = log_amp[:, -10, None]
    return rfft(irfft(log_amp, axis=1) * _LIFTER, axis=1).imag


def _sample(frames, positions):
    """Interpolate scalar or vector controls at fractional frame positions."""
    at = positions.clip(0, len(frames) - 1)
    lower = at.astype(int)
    upper = np.minimum(len(frames) - 1, lower + 1)
    weight = at - lower
    if frames.ndim == 2:
        weight = weight[:, None]
    return frames[lower] * (1 - weight) + frames[upper] * weight


def _closures(c, rng, aperture):
    from pybot_singer.performance import source

    active = c.voiced & (c.f0_hz > 55)
    edges = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
    for start, stop in edges:
        samples = np.arange((stop - start) * HOP)
        frame = (samples + 0.5) / HOP - 0.5
        pitch = np.interp(frame, np.arange(stop - start), c.f0_hz[start:stop])
        cycles = np.cumsum(pitch) / SR
        whole = np.arange(int(cycles[-1]) + 2)
        jitter = np.interp(cycles, whole, source._smoothed_random(rng, len(whole), 0.36))
        cycles = np.cumsum(pitch * (1.0 + jitter * _sample(c.jitter_frac[start:stop], frame))) / SR
        origin = rng.uniform(0.26, 0.74)
        times = np.interp(np.arange(origin, cycles[-1], 1.0), cycles, samples)
        if not len(times):
            continue
        pos = start * HOP + times
        # Do not interpolate across a voiced-unvoiced boundary.
        at = np.clip((pos + 0.5) / HOP - 0.5, start, stop - 1.0)
        f0 = _sample(c.f0_hz, at)
        amp = np.sqrt(np.clip(SR / f0, 38, 420))
        shimmer = source._smoothed_random(rng, len(pos), 0.46)
        amp *= 1.0 + _sample(c.shimmer_frac, at) * shimmer
        amp *= np.minimum(1.0, (times + HOP * 0.15) / HOP) * np.minimum(
            1.0, (len(pitch) + HOP * 0.20 - times) / HOP
        )
        depth = 0.43
        aperture[start * HOP : stop * HOP] = (
            1.0 - depth * np.cos(2 * np.pi * (cycles - origin - 0.12))
        ) / np.sqrt(1.0 + 0.5 * depth**2)
        yield pos, at, f0, amp


def _periodic(c, rng, amplitude, *, phase_offset=0.0, dispersion=0.72):
    from pybot_singer.performance import source
    from pybot_singer.performance.dispersion import differential

    size = len(c.voiced) * HOP
    signal = np.zeros(size + N_FFT)
    aperture = np.ones(size)
    closures = list(_closures(c, rng, aperture))
    if not closures:
        return signal[:size], aperture
    times, frame, pitch, amplitude_scale = (np.concatenate(x) for x in zip(*closures, strict=True))
    poles = build_auto_poles(c, weight_gain=dispersion)
    for start in range(0, len(times), 240):
        sl = slice(start, start + 240)
        t, at, f = times[sl], frame[sl], pitch[sl]
        gain = _sample(amplitude, at)
        # Evaluate the LF pulse table between partials on the absolute-frequency grid.
        delta, phase = source._shape(_sample(c.rd, at), source._MAX_HARM, wide=True)
        partial = np.clip(_HZ[None, :] / f[:, None] - 1, 0.0, source._MAX_HARM - 1.00001)
        rows = np.arange(len(at))[:, None]
        index = partial.astype(int)
        weight = partial - index
        extra = (1.0 - weight) * phase[rows, index] + weight * phase[rows, index + 1]
        tilt = (1.0 - weight) * delta[rows, index] + weight * delta[rows, index + 1]
        gain *= np.exp(tilt)
        if phase_offset:
            # Rotate positive frequencies together to change the asymmetry of a
            # closure. The opposite phase on the other FFT half keeps it real.
            extra += phase_offset
        extra += differential(_sample(poles, at), np.broadcast_to(_HZ[None, :], gain.shape))
        delay = np.exp(-2j * np.pi / SR * (t - t.astype(int))[:, None] * _HZ[None, :])
        response = gain * np.exp(1j * (_minimum_phase(gain) + extra)) * delay
        response[:, 0] = 0.0
        pulses = np.roll(irfft(response, axis=1), _HALF, axis=1) * amplitude_scale[sl, None]
        pulses *= _TAPER
        for position, pulse in zip(t.astype(int), pulses, strict=True):
            signal[position : position + N_FFT] += pulse
    return signal[_HALF : _HALF + size], aperture


def _aspiration(noise_gain, rng, aperture):
    """Update the tract every 2.5 ms while retaining the previous filter's ringing."""
    size = len(aperture)
    block = HOP // 2
    signal = np.zeros(size + N_FFT)
    indices = np.arange(0, size, block)
    white = (rng.normal(size=size) * aperture).reshape(-1, block)
    center = _HALF - block // 2
    for start in range(0, len(indices), 192):
        sl = slice(start, start + 192)
        pos = indices[sl]
        gain = _sample(noise_gain, (pos + block * 0.5) / HOP - 0.5)
        spectrum = np.exp(1j * _minimum_phase(gain)) * gain
        segments = irfft(rfft(white[sl], n=N_FFT, axis=1) * spectrum, axis=1)
        for at, segment in zip(pos, np.roll(segments, center, axis=1), strict=True):
            signal[at : at + N_FFT] += segment
    return signal[center : center + size]


def _split_air(spec, fraction, voiced):
    """Adjust the aperiodic-to-periodic ratio without changing their total power."""
    relative_db = np.interp(
        _HZ, [0, 380, 900, 1800, 2900, 4200, 8000, 12000], [0.4, 1.55, 3.05, 4.3, 3.6, 1.65, 0.2, 0.0]
    )
    ratio = np.exp(-0.29 * (np.log(10.0) / 20.0) * relative_db)
    a = fraction[voiced]
    fraction[voiced] = np.minimum(0.965, a * ratio / np.sqrt(1.0 + a * a * (ratio * ratio - 1.0)))
    # Keep aspiration aligned with fast consonant transients. Work on each
    # side of a voicing boundary separately to avoid pre-echoing a stop.
    edges = np.r_[0, 1 + np.flatnonzero(np.diff(voiced)), len(voiced)]
    out = np.ones_like(spec)
    for a, b in zip(edges, edges[1:]):
        if b - a < 2:
            continue
        if voiced[a]:
            x = smooth(spec[a:b], 0.85, axis=1)
            rate, cap, amount = 0.86, 0.66, 0.73
        else:
            x = spec[a:b]
            rate, cap, amount = 0.96, 0.93, 0.75
        change = x - smooth(x, rate, axis=0, mode="nearest")
        out[a:b] = np.exp((amount * cap) * np.tanh(change / cap))
    return out


def render_cycles(
    ctrl: LarynxControl,
    cfg: RenderConfig,
    seed: int,
    *,
    phase_offset: float = 0.0,
    dispersion: float = 0.72,
    detail: bool = False,
) -> RenderResult:
    from pybot_singer.performance import source

    if (ctrl.sr, ctrl.hop, ctrl.n_fft) != (SR, HOP, N_FFT) or not len(ctrl.voiced):
        raise ValueError("Expected nonempty 24 kHz / 5 ms / 1024-bin FFT controls")
    if ctrl.n_samples is not None and not 0 < ctrl.n_samples <= len(ctrl.voiced) * HOP:
        raise ValueError("Requested sample count is outside the control timeline")
    if not np.isfinite(ctrl.f0_hz).all() or not np.isfinite(ctrl.log_env).all():
        raise ValueError("Nonfinite pitch or envelope")
    config = cfg.nat_v4_cfg or NaturalV4Config.for_speech()
    if detail:
        config = replace(
            config,
            hf_lift_db=config.hf_lift_db * 2.0 / 3.6,
            extra_hf_air_db=config.extra_hf_air_db * 0.8 / 1.8,
        )
    c = _polish_control_v4(ctrl, config)
    pitch = c.f0_hz
    voiced = c.voiced & (pitch > 55)
    median = float(np.median(pitch[voiced])) if voiced.any() else 165.0
    spec, ap = source.spectrum(c, slice(0, len(voiced)))
    ap = build_blended_d4c_ap_513(c, ap, config.to_v3_compat())
    texture = _split_air(spec, ap, voiced) if detail else None
    cutoff = np.where(voiced, np.maximum(74, 0.85 * pitch), max(130, 0.85 * median))
    gain = np.exp(spec) * source._AA
    periodic = gain * np.sqrt(np.maximum(0.0, 1.0 - ap * ap))
    periodic[~voiced] = 0.0
    noise = gain * ap
    if texture is not None:
        noise *= texture
    if config.clean_uv_noise_cut:
        noise *= np.minimum(1, _HZ[None, :] / cutoff[:, None]) ** 3
    noise *= np.exp((np.log(10.0) / 20) * config.extra_hf_air_db * np.clip((_HZ - 3800) / 2800, 0, 1))
    signal, gate = _periodic(
        c, np.random.default_rng(seed + 89), periodic, phase_offset=phase_offset, dispersion=dispersion
    )
    if detail:
        # Reduce pulsation of the breath while preserving its RMS.
        mod = gate * np.sqrt(1.0 + 0.5 * 0.43**2) - 1.0
        gate = np.where(gate == 1.0, 1.0, (1.0 + 0.66 * mod) / np.sqrt(1.0 + 0.5 * (0.43 * 0.66) ** 2))
    raw = (signal + _aspiration(noise, np.random.default_rng(seed + 41), gate))[: c.n_samples]
    cutoff_hz = np.clip(config.hpf_f0_ratio * median, config.hpf_min_hz, config.hpf_max_hz)
    if len(raw) > 64:
        if config.f0_adaptive_hpf:
            raw = sosfiltfilt(butter(4, cutoff_hz, btype="high", fs=SR, output="sos"), raw)
        if config.room_air_dbfs is not None:
            raw = _add_room_air(raw, config.room_air_dbfs, seed)
            if config.room_air_hpf_hz > 0:
                raw = sosfiltfilt(
                    butter(2, config.room_air_hpf_hz, btype="high", fs=SR, output="sos"), raw
                )
    if not np.isfinite(raw).all():
        raise ValueError("Invalid speech controls or nonfinite excitation")
    wav = (
        _normalize_mono(raw, target_rms=cfg.target_rms, peak_limit=cfg.peak_limit)
        if cfg.normalize
        else raw.astype(np.float32)
    )
    return RenderResult(
        wav=wav, sr=SR, ctrl=ctrl, engine_mode="cycles", meta=dict(mode="cycles", seed=seed)
    )


def render_spoken(ctrl: LarynxControl, cfg: RenderConfig, seed: int) -> RenderResult:
    """R5 speech uses a more asymmetric closure with narrower dispersion."""
    return render_cycles(ctrl, cfg, seed, phase_offset=0.81, dispersion=0.41, detail=True)
