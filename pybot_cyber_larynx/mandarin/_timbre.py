"""Measure the first rendering to correct timbre on the second pass.

The input is the synthetic waveform and its *known* pitch. The enrollment
contributes distributions of log magnitudes, level and periodicity. We do
not splice, store, or transfer waveform samples or phase.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, maximum_filter1d
from scipy.special import expit

from .._alignment import ltas, power
from .._contour import FREQ, at_level, curve, limit, rms_db
from .._path import continuous
from .._speaker_motion import restore
from .._speech_path import bands, expand
from ..clone import analyze_coherence_d4c_bap6
from ._detail import across_frequency as frequency, detail, variation

_BAND = curve(
    [0, 100, 280, 530, 1000, 1880, 2950, 4200, 5850, 7200, 8900, 10200, 11800],
    [0.1, 0.46, 0.61, 0.54, 0.65, 0.72, 0.87, 1.0, 0.97, 1.0, 0.94, 0.81, 0.35],
)


def _spectrum(signal, frames, pitch):
    """Power-normalized Hann windows of three cycles, 12 to 37.5 ms each."""
    offset = np.arange(-450, 450)
    length = np.clip(np.rint(72000 / pitch), 288, 900).astype(int)
    pos = offset + (length // 2)[:, None]
    window = 0.5 - 0.5 * np.cos(2 * np.pi * (pos / (length - 1)[:, None]).clip(0.0, 1.0))
    waves = signal[660 + 120 * frames[:, None] + offset]
    dc = (waves * window).sum(1, keepdims=True) / window.sum(1, keepdims=True)
    scale = window / np.sqrt((window * window).sum(1, keepdims=True))
    x = (waves - dc) * scale
    db = 10.0 * np.log10((x * x).sum(axis=1).clip(1e-11))
    nfft = 2048
    magnitude = np.abs(rfft(x, n=nfft))
    width = np.ceil(0.28 * pitch * nfft / 24000.0).astype(int)
    result = np.empty((len(frames), len(FREQ)))
    for radius in np.unique(width):
        take = np.flatnonzero(width == radius)
        table = maximum_filter1d(magnitude[take], 2 * radius + 1, axis=-1)
        for row, j in enumerate(take):
            harmonics = np.arange(int(11760.0 // pitch[j]) + 1) * pitch[j]
            peaks = table[row, np.rint(harmonics * nfft / 24000).astype(int)]
            peaks[0] = 0.15 * peaks[1]
            result[j] = np.interp(FREQ, harmonics, np.log(peaks.clip(1.0e-9)))
    return result, db


def observe(wav, control):
    """Analyze only voiced centers. Bound the memory used by the FFT."""
    frames = np.flatnonzero(control.voiced)
    pad = 600 + max(0, len(control.voiced) * 120 - len(wav))
    signal = np.pad(np.asarray(wav, dtype=np.float64), (600, pad))
    pitch = control.f0_hz[frames]
    if not np.all(np.isfinite(pitch) & (pitch > 55) & (pitch < 1200)):
        raise ValueError("Expected finite speech pitch on voiced frames")
    spectra = np.empty((len(frames), len(FREQ)))
    levels = np.empty(len(frames))
    for start in range(0, len(frames), 256):
        part = slice(start, start + 256)
        spectra[part], levels[part] = _spectrum(signal, frames[part], pitch[part])
    return power(spectra), levels


def _distribution(signal, reference, anchor=0):
    quantiles = np.linspace(0.018, 0.982, 53)
    a = np.quantile(signal, quantiles)
    b = np.quantile(reference, quantiles)
    offset = np.percentile(signal, anchor) - np.percentile(reference, anchor) if anchor else 0
    return np.interp(signal, a, gaussian_filter1d(b - a + offset, 1.17))


def _bands(observed, target):
    x, y = bands(observed), bands(target)
    q = np.linspace(0.02, 0.98, 39)
    source = np.quantile(x, q, axis=0)
    delta = np.quantile(y, q, axis=0) - source
    adjustment = gaussian_filter1d(frequency(delta, 0.85), 0.91, axis=0)
    return expand(
        np.column_stack(
            [
                np.interp(v, a, shift)
                for v, a, shift in zip(x.T, source.T, adjustment.T, strict=True)
            ]
        )
    )


def _pitch(f0, frames, reference):
    pitch = 12.0 * np.log2(f0 / np.median(f0))
    fast, mid = variation(pitch, frames, 1.63, 4.36)
    shift = (np.clip(np.std(reference) / (np.std(pitch) + 0.04), 0.87, 1.22) - 1.0) * pitch
    return limit(0.87 * fast + 0.44 * mid, 0.83) + 0.43 * limit(shift, 1.72)


def _contrast(observed, target):
    small = observed - frequency(observed, 4.3)
    actual = target - frequency(target, 4.3)
    ratio = frequency(actual.std(0) / (0.04 + small.std(0)), 3.25)
    return small * (ratio - 1.0).clip(-0.38, 1.05)


def _color(observed, reference, env, ix, weight, motion):
    target = reference.shape
    mean = frequency(
        0.47 * (ltas(target) - ltas(observed)) + 0.53 * (target.mean(0) - observed.mean(0)), 2.76
    )
    mean = limit(0.19 * frequency(mean, 10.3) + 0.81 * mean, 1.03) * _BAND
    shift = _bands(observed, target)
    shift = limit(continuous(shift - shift.mean(0), ix, 1.19), 0.98) * weight
    # Ignore the absolute mismatch between the two analysis methods.
    residual = env - observed
    fine = frequency(residual - residual.mean(0), 1.42)
    fine = limit(0.54 * continuous(fine, ix, 1.56) + 0.46 * fine, 1.16) * weight
    peaks = limit(_contrast(observed, target), 0.51) * weight
    local, speed = detail(env, ix)
    env += 0.74 * mean + 0.61 * shift + 0.51 * (motion * weight)
    env += 0.17 * fine + 0.41 * peaks + 0.53 * local + 0.41 * speed
    return env


def calibrate(control, wav, reference):
    """Adjust a working control in place. Keep the voiced/unvoiced decisions."""
    ix = np.flatnonzero(control.voiced)
    if len(ix) < 4:
        return
    obs, db = observe(wav, control)
    env = power(control.log_env[ix])
    level = rms_db(control.log_env[ix])
    edge = distance_transform_edt(control.voiced)[ix]
    core = expit((db - np.percentile(db, 74) + 11.0) * 0.52)
    strength = 0.45 + 0.55 * core * np.clip(edge / 4, 0, 1)
    motion, pressure = restore(obs, db, ix, reference.motion)
    env = _color(obs, reference, env, ix, _BAND * strength[:, None], motion)
    offset = _distribution(db, reference.level, 77)
    lost = (level - np.median(level)) - (db - np.median(db))
    gain = 0.51 * limit(continuous(offset, ix, 1.13), 5.0)
    gain += 0.26 * limit(continuous(lost, ix, 1.11), 3.8) + 0.49 * pressure
    ap = analyze_coherence_d4c_bap6(wav[60:], control.f0_hz, control.voiced)[ix]
    change = np.column_stack(
        [_distribution(u, z) for u, z in zip(ap.T, reference.noise.T, strict=True)]
    )
    ap_shift = continuous(change, ix, 2.14) * strength[:, None]
    semitones = _pitch(control.f0_hz[ix], ix, reference.pitch)
    control.f0_hz[ix] = np.clip(control.f0_hz[ix] * np.exp2(0.54 * semitones / 12.0), 62.0, 480.0)
    control.log_env[ix] = at_level(env, level + limit(gain, 5.6))
    control.bap[ix] = np.clip(control.bap[ix] + 0.52 * ap_shift, 0.005, 0.986)
