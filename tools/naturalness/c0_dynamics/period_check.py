"""Independent time-domain pitch check with a cumulative mean difference function.

No F0, phase, voicing decisions or octave candidates from the C0 analyzer
enter this measurement. Centered, fixed-width comparisons and pre-emphasis
reduce the dominance of one strong low partial. Uncertainty remains explicit.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import rfft, irfft, next_fast_len
from scipy.signal import butter, sosfiltfilt, lfilter

from .control import SR

SIZE = 600
MAX = 400
MIN = 52


def difference(x):
    """Squared separation of samples, for all integer spacings in one FFT."""
    size = x.shape[1]
    if size != SIZE + MAX + 1:
        raise ValueError("Bad time aperture")
    ref = x[:, :SIZE]
    w = next_fast_len(size, real=True)
    dot = irfft(rfft(x, n=w) * rfft(ref, n=w).conj(), n=w)[:, : MAX + 2]
    p = np.cumsum(np.column_stack([np.zeros(len(x)), x * x]), axis=1)
    d = p[:, [SIZE]] + p[:, SIZE:] - p[:, : MAX + 2] - 2.0 * dot
    return d.clip(0.0)


def estimate(wav, centers, *, pre=0.94, first_below=0.16, tolerance=0.0):
    if not len(centers):
        raise ValueError("No measurement locations")
    x = sosfiltfilt(butter(4, (65.0, 2900.0), fs=SR, btype="bandpass", output="sos"), wav)
    x = lfilter([1.0, -pre], [1.0], x)
    index = centers[:, None] + np.arange(SIZE + MAX + 1)
    y = np.pad(x, (SIZE // 2 + 80, MAX + SIZE))[index]
    d = difference(y)
    avg = np.cumsum(d[:, 1:], axis=1) / np.arange(1, MAX + 2)
    q = np.ones_like(d)
    np.divide(d[:, 1:], avg, out=q[:, 1:], where=avg > 1.0e-12)
    local = (q[:, 1:-1] <= q[:, 2:]) & (q[:, 1:-1] < q[:, :-2])
    local[:, : MIN - 1] = False
    cand = np.where(local, q[:, 1:-1], np.inf)
    limit = np.maximum(first_below, np.min(cand, axis=1, keepdims=True) + tolerance)
    first = np.argmax(cand < limit, axis=1)
    pick = np.where(first > 0, first, np.argmin(cand, axis=1)) + 1
    j = np.arange(len(pick))
    loss = cand[j, pick - 1]
    a, b, c = q[j, pick - 1], q[j, pick], q[j, pick + 1]
    delta = np.clip(0.5 * (a - c) / (a + c - 2.0 * b).clip(1.0e-12), -0.5, 0.5)
    freq = np.where(loss < 0.38, SR / (pick + delta), 0.0)
    return freq, np.minimum(1.0, loss)


def distance(a, b):
    """Absolute semitones, missing estimates receive a one-octave penalty."""
    return np.where((a > 0) & (b > 0), abs(12 * np.log2(np.maximum(1, a) / np.maximum(1, b))), 12.0)


def probe(index, case):
    """Known synthetic controls. A strong second harmonic may obscure a weak first."""
    rng = np.random.default_rng(10491 + index)
    duration = 1.0
    t = np.arange(int(SR * duration)) / SR
    f = rng.uniform(90.0, 192.0) * np.exp(0.082 * np.sin(2 * np.pi * (t * 1.6 + 0.03 * index)))
    cycles = np.cumsum(f) / SR
    y = np.zeros_like(t)
    for k in range(1, 25):
        # Held even partials are identical between low and high conditions.
        if k % 2:
            a = {"high": 0.0, "low": 0.17, "soft": 0.064, "one": 0.18 if k == 3 else 0.0}[case]
        else:
            a = 1.0
        if k > 3:
            a *= rng.uniform(0.12, 1.0) * (3.0 / k) ** 1.45
        angle = rng.uniform(-np.pi, np.pi)
        y += a * np.sin(2 * np.pi * k * cycles + angle)
    y += rng.standard_normal(len(y)) * 0.025
    return y, f
