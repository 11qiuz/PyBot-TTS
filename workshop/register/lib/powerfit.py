"""Five-clip registration. Powerfit."""

from __future__ import annotations


from common import *

from cells import *

from decoder import Track

from speaker import reference

from dataclasses import dataclass

from functools import lru_cache

@dataclass(frozen=True)
class Scale:
    frame: int
    hop: int
    bands: int
    offset: int

M = Scale(720, 240, 72, 1700)

S = Scale(240, 120, 14, 2600)

@lru_cache(None)
def masks(scale):
    n, h, b, d = (scale.frame, scale.hop, scale.bands, scale.offset)
    f = np.linspace(0, 12000, n // 2 + 1)
    x = (b - 1) * np.log1p(f / d) / np.log1p(12000 / d)
    U = np.maximum(0, 1 - abs(x[:, None] - np.arange(b)))
    w = signal.windows.hann(n, sym=False)
    return (w, U)

def analysis(x, scale):
    w, U = masks(scale)
    n, h = (scale.frame, scale.hop)
    frame = np.lib.stride_tricks.sliding_window_view(np.pad(x, n // 2), n)[::h]
    return fft.rfft(frame * w, axis=1)

def measure(x, scale):
    w, U = masks(scale)
    P = abs(analysis(x, scale)) ** 2 @ U
    return logpower(P / (scale.frame * (w @ w)) * 2)

def observe(x, scales=(M, S)):
    return {k: np.round(measure(x, k) * 2) * 0.5 for k in scales}

def c0(x):
    s = reference(x)
    n = len(s) * HOP
    x = np.pad(x, (0, n - len(x)))
    win = signal.windows.hann(4 * HOP)
    win /= win.sum()
    levels = logpower(signal.fftconvolve(x * x, win, mode='same')[::HOP])
    return (Track(s, levels, np.zeros((0, 3)), [], np.zeros(0), np.zeros(0), {}), observe(x))
