"""Separate local spectral contrast from changes within each voiced island."""

from __future__ import annotations

from scipy.ndimage import gaussian_filter1d

from .._contour import curve, limit
from .._path import continuous

_RESONANCE = curve(
    [0, 130, 370, 830, 1500, 2400, 3850, 5200, 7600, 10000, 12000],
    [0.0, 0.08, 0.18, 0.45, 0.92, 1.0, 0.73, 0.59, 0.38, 0.18, 0.09],
)
_MOTION = curve([0, 190, 610, 4000, 7800, 12000], [0.12, 0.3, 0.82, 0.92, 0.69, 0.32])


def across_frequency(x, sigma):
    return gaussian_filter1d(x, sigma, axis=-1, mode="nearest")


def variation(x, frames, fast, slow):
    near = continuous(x, frames, fast)
    return x - near, near - continuous(x, frames, slow)


def detail(x, frames):
    near = across_frequency(x, 1.6)
    mid = across_frequency(x, 5.1)
    wide = across_frequency(x, 13.4)
    peaks = 0.41 * (x - near) + 0.49 * (near - mid) + 0.22 * (mid - wide)
    rapid, movement = variation(x, frames, 1.52, 3.76)
    return limit(peaks, 0.57) * _RESONANCE, limit(0.62 * rapid + 0.14 * movement, 0.64) * _MOTION
