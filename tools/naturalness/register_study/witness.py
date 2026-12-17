"""What makes the reader or recording cross a periodicity threshold near a rime?"""

from __future__ import annotations
import numpy as np
from scipy.fft import rfft, irfft, next_fast_len
from scipy.signal import sosfiltfilt, butter
from ..c0_dynamics.control import HOP, SR


def windows(y, index, n):
    p = np.pad(y, (n // 2, n // 2 + HOP))
    a = p[index[:, None] + np.arange(n)]
    return a


def ncc(x, lag):
    n = x.shape[1]
    x = x - x.mean(1, keepdims=True)
    m = next_fast_len(n + max(lag) + 1)
    dot = irfft(abs(rfft(x, m)) ** 2, m)[:, lag]
    power = np.cumsum(x * x, axis=1)
    p = power[:, n - lag - 1] * (power[:, -1, None] - power[:, lag - 1])
    return (dot / np.sqrt(np.maximum(p, 1e-24))).clip(-1.0, 1.0)


def remove_single(a):
    b = a.copy()
    b[1:-1] &= a[:-2] | a[2:]
    return b


def classify(x):
    lag = np.arange(56, 344)
    c = ncc(x, lag)
    peaks = (c[:, 1:-1] >= c[:, 2:]) & (c[:, 1:-1] >= c[:, :-2])
    top = np.where(peaks, c[:, 1:-1], -1.0).max(1)
    rms = np.sqrt(np.mean(x * x, axis=1))
    gate = rms >= max(0.008, 0.06 * max(rms))
    eligible = gate & (top >= 0.54)
    rel = rms >= 0.06 * max(rms)
    levels = 20 * np.log10(rms.clip(1e-12) / np.percentile(rms, 90))
    return dict(
        db=levels,
        gate=gate,
        peak=top,
        possible=eligible,
        tracked=remove_single(eligible),
        relative=remove_single(rel & (top >= 0.54)),
        loose=remove_single(rel & (top >= 0.4)),
        firm=remove_single(rel & (top >= 0.68)),
    )


def passband(y, lo, hi):
    f = butter(5, [lo, hi], btype="bandpass", output="sos", fs=SR)
    return sosfiltfilt(f, y)


def companion(y, idx):
    # The lower band selects a single recurrence lag. No search in the separate upper band.
    lag = np.arange(119, 483)
    lo = passband(y, 60, 810)
    hi = passband(y, 1120, 4520)
    a = ncc(windows(lo, idx, 1152), lag)
    b = ncc(windows(hi, idx, 1152), lag)
    peaks = (a[:, 1:-1] >= a[:, 2:]) & (a[:, 1:-1] >= a[:, :-2])
    c = np.where(peaks, a[:, 1:-1], -2.0)
    top = c.max(1)
    which = np.argmax(c >= top[:, None] - 0.06, axis=1) + 1
    row = np.arange(len(idx))
    period = lag[which]
    lower = a[row, which]
    upper = b[row, which]
    other = b[row, np.roll(which, max(1, len(which) // 2))]
    common = (lower >= 0.58) & (upper >= 0.22) & (top > 0)
    null = (lower >= 0.58) & (other >= 0.22) & (top > 0)
    slow = common & (period > SR / 70)
    return dict(
        low=lower, upper=upper, shuffled=other, lag=period, repeat=common, sham=null, slow=slow
    )


def observe(y, n, real=False):
    p = HOP * np.arange(n) + (0 if real else HOP // 2)
    data = classify(windows(y, p, 960))
    data.update(companion(y, p))
    return data


def switch(a):
    return np.any(a[:, 1:] != a[:, :-1], 1)


def flags(d, centers):
    q = np.rint(centers).astype(int)[:, None] + np.arange(-3, 4)
    mask = d["tracked"][q]
    base = {
        k: switch(d[k][q]).astype(float)
        for k in (
            "command",
            "tracked",
            "possible",
            "relative",
            "loose",
            "firm",
            "gate",
            "repeat",
            "sham",
        )
    }
    return dict(
        **base,
        declined=(~mask).mean(1),
        nonperiod=(~d["repeat"][q]).mean(1),
        common=d["repeat"][q].mean(1),
        random=d["sham"][q].mean(1),
        slow_count=d["slow"][q].mean(1),
        db=d["db"][q].mean(1),
        low=d["low"][q].mean(1),
        upper=d["upper"][q].mean(1),
        peak=d["peak"][q].mean(1),
        meanstep=abs(np.diff(d["peak"][q], axis=1)).mean(1),
        jitter=abs(np.diff(d["low"][q], axis=1)).mean(1),
        edge=switch(d["tracked"][q]) & np.all(d["gate"][q], axis=1),
    )


def fixture():
    x = np.arange(SR) * 2 * np.pi / SR
    rng = np.random.default_rng(98101)

    def tone(f, n=1, p=0.0):
        return np.cos(f * x * n + p)

    def example(f):
        return (
            tone(f)
            + 0.45 * tone(f, 5, 0.3)
            + 0.58 * tone(f, round(1340 / f), 0.2)
            + 0.4 * tone(f, round(2500 / f), 0.5)
        ) * 0.06

    out = {}
    for name, y in (
        ("normal", example(100)),
        ("slow", example(57)),
        ("noise", rng.standard_normal(len(x)) * 0.09),
        ("two", 0.1 * tone(100) + 0.09 * tone(145, 10, 0.17) + 0.07 * tone(151, 13, 0.51)),
    ):
        d = observe(y, 200, True)
        out[name] = {k: float(np.mean(v[12:-12])) for k, v in d.items()}
    return out
