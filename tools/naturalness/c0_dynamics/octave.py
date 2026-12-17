"""Can subharmonic peaks explain the over-regularity of some C0 renditions?

This module runs only in the analysis step. Measure interleaved spectral
peaks then choose between the original and double-period hypotheses. The
synthesis side needs only the selected F0 and a fresh magnitude analysis.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import rfft

from .control import HOP, SR
from .intervention import runs


def ridges(wav, c):
    """Peak evidence on odd half-multiples versus offsets of a quarter fundamental."""
    eligible = c.voiced & (c.f0_hz >= 130.0)
    frames = np.flatnonzero(eligible)
    score = np.zeros((len(eligible), 6))
    if not len(frames):
        return score
    freq = c.f0_hz[frames]
    half = np.rint(4.6 * SR / freq).astype(int)
    radius = half.max()
    k = np.arange(-radius, radius + 1)
    window = 0.5 + 0.5 * np.cos(np.pi * np.clip(k[None, :] / half[:, None], -1.0, 1.0))
    v = np.pad(np.asarray(wav, float), radius)[frames[:, None] * HOP + radius + k[None, :]]
    v -= np.sum(window * v, axis=1, keepdims=True) / window.sum(1, keepdims=True)
    bins = 4096
    amp = abs(rfft(v * window, n=bins))
    orders = np.arange(0.5, 6.0, 1.0)
    j = np.arange(len(frames))[:, None]
    expected = freq[:, None] * orders
    center = expected * bins / SR
    strength = np.max(amp[:, : int(2200 * bins / SR)], axis=1)
    # Up to 5.5% displacement inside an odd slot, never use the next even peak.
    delta = np.minimum(0.055 * orders + 0.022, 0.115) * freq[:, None] * bins / SR

    def gather(position):
        i = position.astype(int)
        w = position - i
        return amp[j, i] * (1.0 - w) + amp[j, i + 1] * w

    peak = np.maximum.reduce([gather(center + u * delta) for u in (-1.0, -0.5, 0.0, 0.5, 1.0)])
    left, right = (gather(center + u * freq[:, None] * bins / SR) for u in (-0.25, 0.25))
    floor = strength[:, None] * 1.0e-3 + 1.0e-10
    # Require a local maximum and appreciable level at the same position.
    shape = 20.0 * np.log10((peak + floor) / (np.sqrt((left + floor) * (right + floor))))
    relative = 20.0 * np.log10((peak + floor) / (strength[:, None] + floor))
    credible = np.clip((shape - 4.0) / 10.0, 0.0, 1.0) * np.clip((relative + 36.0) / 15.0, 0.0, 1.0)
    score[frames] = np.where(expected <= 2200.0, credible, 0.0)
    return score


def choose(c, peaks, *, prior=0.68, continuity=4.0, switch=1.3):
    """Viterbi decision over F and F/2. There is no absolute sex or speaker prior."""
    if peaks.shape != (len(c.voiced), 6):
        raise ValueError("Peak evidence shape")
    strength = np.sort(peaks, axis=1)[:, -3:]
    reward = strength @ np.array([0.45, 1.0, 0.8]) - prior
    use = np.zeros_like(c.voiced)
    for start, end in runs(c.voiced):
        pitch = c.f0_hz[start:end, None] * np.array([1.0, 0.5])
        possible = pitch >= 65.0
        cost = np.column_stack([np.zeros(end - start), -reward[start:end]])
        cost[~possible] = np.inf
        jumps = np.abs(np.log2(pitch[1:, None, :] / pitch[:-1, :, None]))
        transition = continuity * np.minimum(1.0, jumps) ** 2 + switch * (1.0 - np.eye(2))
        value = cost[0]
        back = np.zeros_like(cost, dtype=int)
        for i in range(1, end - start):
            q = value[:, None] + transition[i - 1]
            value = q.min(axis=0) + cost[i]
            back[i] = q.argmin(axis=0)
        state = int(value.argmin())
        for i in range(end - start - 1, -1, -1):
            use[start + i] = bool(state)
            state = back[i, state]
    return use


def adjust(c, selected):
    x = c.copy()
    if (
        not np.issubdtype(selected.dtype, np.bool_)
        or selected.shape != c.voiced.shape
        or np.any(selected & (~c.voiced | (c.f0_hz < 130.0)))
    ):
        raise ValueError("Invalid double-period selection")
    x.f0_hz[selected] *= 0.5
    return x


def recalc(wav, c, selected):
    """Re-encode only selected voiced frames at the supplied fundamental.

    Reuse the reference analyzer's window lengths, harmonic peak lobes and
    BAP filter bank. Running this with the old frequencies is the equality
    control. Only the magnitudes, noise fractions and F0 leave analysis.
    """
    from scipy.fft import rfftfreq
    from scipy.signal import sosfiltfilt
    from exp_v9_clarity_pro.hnm_v9 import _band_sos_v9
    from .control import level

    if np.any(selected & ~c.voiced):
        raise ValueError("Cannot reanalyze unvoiced frames as voiced")
    q = c.copy()
    if not selected.any():
        return q
    y = np.pad(wav.astype(float), 512)
    x = np.pad(wav.astype(float), 480)
    bands = np.stack([sosfiltfilt(sos, x) for sos in _band_sos_v9(SR)])
    omega = rfftfreq(1024, 1.0 / SR)
    for j in np.flatnonzero(selected):
        f = float(c.f0_hz[j])
        period = SR / f
        length = int(np.clip(round(3 * SR / f), 288, 900))
        a = j * HOP + 512 - length // 2
        frame = y[a : a + length]
        window = np.hanning(length)
        window = window / np.sqrt(np.sum(window**2))
        u = (frame - frame.mean()) * window
        mag = abs(rfft(u, n=2048))
        k = np.arange(1, int((SR * 0.49) // f) + 1) * f
        lo = np.maximum(1, np.floor((k - 0.28 * f) * 2048 / SR).astype(int))
        hi = np.minimum(len(mag) - 1, np.ceil((k + 0.28 * f) * 2048 / SR).astype(int))
        # Inclusive max over the same local spectral peak neighborhood.
        idx = lo[:, None] + np.arange((hi - lo).max() + 1)
        gain = mag[np.minimum(idx, hi[:, None])].max(axis=1).clip(1.0e-9)
        samples = np.r_[max(1.0e-9, gain[0] * 0.15), gain, gain[-1]]
        env = np.interp(omega, np.r_[0.0, k, SR / 2], np.log(samples))
        power = np.sum(u * u)
        if power > 1.0e-18:
            env += 0.5 * np.log(power) - level(env[None, :])[0]
        q.log_env[j] = env

        d = int(np.floor(period))
        w = int(np.clip(round(2.0 * period), 160, 360))
        s = int(np.clip(j * HOP + 480 - w // 2, 0, len(x) - w - d - 2))
        z = bands[:, s : s + w]
        other = (1.0 - (period - d)) * bands[:, s + d : s + d + w] + (period - d) * bands[
            :, s + d + 1 : s + d + 1 + w
        ]
        den = np.sqrt(np.maximum(1.0e-24, (z * z).sum(1) * (other * other).sum(1)))
        corr = np.clip((z * other).sum(1) / den / 0.975, 0.0, 1.0)
        q.bap[j] = 0.5 * np.sqrt(np.clip(1.0 - corr, 0.0004, 0.985))
    return q
