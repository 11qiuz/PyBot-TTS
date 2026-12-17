"""Experimental waveform-domain timbre correction for 24 kHz mono speech.

Reference audio supplies only unordered, level-independent log-band shapes.
The source retains its complex STFT phase, timeline and silences. No text,
parallel recordings, learned weights or speaker-verification models required.
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy import fft, ndimage, signal

SR = 24_000
_NFFT, _WINDOW, _HOP = 1024, 720, 120
_BANDS = 96
_MAX_REF = 3072
_BLOCK = SR * 6
_OVERLAP = SR // 4

# Triangles in Mel coordinates. Analysis averages power, synthesis interpolates dB.
_FREQ = np.fft.rfftfreq(_NFFT, 1 / SR)
_GRID = np.linspace(0, np.log1p(10500 / 700), _BANDS)
_TRI = np.maximum(0, 1 - abs(np.log1p(_FREQ[:, None] / 700) - _GRID) / _GRID[1])
_ANALYSIS = _TRI / _TRI.sum(axis=0)
_INTERP = _TRI.T.copy()
_INTERP[-1, _FREQ > 10500] = 1


def _mono(wave: np.ndarray) -> np.ndarray:
    x = np.asarray(wave, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite mono samples")
    return x


def _analyze(x: np.ndarray):
    spec = signal.stft(x, fs=SR, nfft=_NFFT, nperseg=_WINDOW, noverlap=_WINDOW - _HOP)[2].T
    power = np.abs(spec)**2
    bands = power @ _ANALYSIS
    level = 10 * np.log10(power.sum(axis=1) + 1e-14)
    active = (level > np.percentile(level, 95) - 32) & (level > -95)
    floor = max(1e-18, np.percentile(bands, 99.98) * 1e-8)
    db = 10 * np.log10(bands[active] + floor)
    return spec, active, db


def reference_shapes(waves: Iterable[np.ndarray]) -> np.ndarray:
    """Build an unordered, bounded reference pool. Do not join clips across edges."""
    rows = []
    for wave in waves:
        x = _mono(wave)
        for start in range(0, len(x), 10 * SR):
            block = x[start:start + 10 * SR]
            if len(block) >= _WINDOW:
                rows.append(_analyze(block)[2])
    if not rows or sum(map(len, rows)) < 20:
        raise ValueError("Too little active reference speech")
    ref = np.vstack(rows)[::2]
    if len(ref) > _MAX_REF:
        ref = ref[np.linspace(0, len(ref) - 1, _MAX_REF, dtype=int)]
    return ref - ref.mean(axis=1, keepdims=True)


def _coordinates(frames):
    cep = fft.dct(frames, norm="ortho")[:, 1:33]
    # Shrink noisy high orders instead of forcing all coefficients to unit variance.
    return (cep - cep.mean(axis=0)) / (cep.std(axis=0) + 12)


def _match(source, reference):
    """Soft, partially balanced transport. A hard assignment can switch vowels."""
    x, y = _coordinates(source), _coordinates(reference)
    cost = (x*x).sum(axis=1)[:, None] + (y*y).sum(axis=1) - 2 * (x @ y.T)
    width = max(float(np.median(cost)) * 0.022, 1e-6)
    cost -= cost.min(axis=1, keepdims=True)
    weights = np.exp(np.maximum(-cost / width, -80))
    v = np.ones(len(reference))
    # Finite Sinkhorn iterations reduce repeated matches without forcing a short
    # input to contain every sound in a much longer reference.
    for _ in range(6):
        u = 1 / (weights @ v + 1e-22)
        v = 1 / (weights.T @ u + 1e-22)
    mapped = (weights @ (reference * v[:, None])) / ((weights @ v)[:, None] + 1e-22)
    stretch = np.clip(reference.std(axis=0) / (mapped.std(axis=0) + .01), 1, 2)
    return (mapped - mapped.mean(axis=0)) * stretch + reference.mean(axis=0)


def _correct_block(x, ref, amount):
    spec, active, db = _analyze(x)
    if active.sum() < 20:
        return x.copy()
    shape = db - db.mean(axis=1, keepdims=True)
    delta = _match(shape, ref) - shape
    gain = np.zeros((len(spec), _BANDS))
    gain[active] = np.clip(amount * delta, -11, 11)
    gain = ndimage.gaussian_filter(gain, (1.6, .8))
    spec *= 10**((gain @ _INTERP) / 20)
    return signal.istft(spec.T, fs=SR, nfft=_NFFT, nperseg=_WINDOW,
                        noverlap=_WINDOW - _HOP)[1][:len(x)]


def correct_timbre(wave: np.ndarray, ref: np.ndarray, *, amount: float = 0.70) -> np.ndarray:
    """Return a length-preserving PCM float waveform, with no resampling."""
    x = _mono(wave)
    if not 0 <= amount <= 1:
        raise ValueError("amount must be in [0, 1]")
    if not amount or len(x) < _WINDOW:
        return x.copy()
    ref = np.asarray(ref, dtype=np.float64)
    if ref.ndim != 2 or ref.shape[1] != _BANDS or not 10 <= len(ref) <= _MAX_REF or not np.isfinite(ref).all():
        raise ValueError("Invalid reference pool")
    out = np.empty_like(x)
    # Crossfade overlapping estimates to bound memory on longer utterances.
    for i in range(0, len(x), _BLOCK - _OVERLAP):
        end = min(i + _BLOCK, len(x))
        block = _correct_block(x[i:end], ref, amount)
        if i:
            ramp = np.sin(np.linspace(0, np.pi/2, _OVERLAP))**2
            block[:_OVERLAP] = out[i:i + _OVERLAP]*(1-ramp) + block[:_OVERLAP]*ramp
        out[i:end] = block
        if end == len(x):
            break
    peak = np.max(np.abs(out))
    if peak > 0.99:
        out *= 0.99 / peak
    return out
