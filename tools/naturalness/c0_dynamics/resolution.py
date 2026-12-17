"""High-resolution measurements independent of the pitch hypotheses and coding grid."""

from __future__ import annotations
import numpy as np
from scipy.fft import rfft
from .control import SR


def detail(wav, t, width=1200):
    """Unit-norm 50 ms magnitude spectra, no input pitch or harmonic samples."""
    nfft = 2048
    z = np.pad(wav, width)[t[:, None] + np.arange(width) + width // 2] * np.hanning(width)
    p = abs(rfft(z, n=nfft)[:, 7:240])
    return p / np.maximum(1.0e-10, np.linalg.norm(p, axis=1, keepdims=True))


def fine(wav, t, n=48):
    """An independent, log-spaced 48-filter measurement with soft overlaps."""
    length = 624
    nfft = 1024
    bins = np.fft.rfftfreq(nfft, 1.0 / SR)
    warp = np.log1p(bins / 350.0)
    x = n * (warp - warp[3]) / (np.log1p(11200.0 / 350.0) - warp[3])
    bank = np.maximum(0.0, 1.0 - abs(x[:, None] - np.arange(n)))
    b = np.hanning(length)
    z = np.pad(wav, length)[t[:, None] + np.arange(length) + length // 2] * (b / np.linalg.norm(b))
    p = abs(rfft(z, n=nfft)) ** 2
    return 10 * np.log10((p @ bank * (2.0 / nfft)).clip(1.0e-14))


def specdist(x, y):
    return 1.0 - (x * y).sum(axis=1)


def fine_gap(ref, out, mask):
    """Clip only below a shared relative floor. Remove one utterance-wide level."""

    def relative(x):
        db = 10.0 * np.log10((10.0 ** (0.1 * x)).sum(1))
        return np.maximum(x - db[mask].mean(), -68.0)

    d = relative(out) - relative(ref)
    return float(np.sqrt(np.mean(d[mask] ** 2)))
