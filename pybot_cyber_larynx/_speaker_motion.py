"""Recover the speaker's spectral and pressure variation after voice conversion.

The Gaussian transport is fitted separately for fast changes, transitions,
and the remaining slow motion. Each block contains mel-band log magnitudes
and a single calibrated energy coordinate. No pitch or phase enters the fit.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import gaussian_filter1d as smooth

from ._alignment import power
from ._contour import DB, limit
from ._path import continuous
from ._speech_path import bands, expand


def _roots(matrix):
    values, axes = eigh(matrix, check_finite=False, driver="evd")
    scale = np.sqrt(np.maximum(1.0e-9, values))
    return (axes * scale) @ axes.T, (axes / scale) @ axes.T


def _change(x, target, ridge):
    """Regularized Gaussian transport with a small diagonal component."""
    centered = x - x.mean(0)
    src = centered.T @ centered / len(centered)
    identity = ridge * np.eye(src.shape[0])
    root, inverse = _roots(src + identity)
    shared, _ = _roots(root @ (target + identity) @ root)
    delta = centered @ inverse @ shared @ inverse - centered
    eps = 0.26 * ridge
    diagonal = np.sqrt((target.diagonal() + eps) / (src.diagonal() + eps))
    gain = smooth(diagonal, 1.16).clip(0.76, 2.35)
    return 0.77 * delta + 0.23 * centered * (gain - 1.0)


def _parts(env, level, frames):
    x = np.column_stack([bands(power(env)), (level - np.median(level)) * DB * 3.2])
    near = continuous(x, frames, 1.37)
    slow = continuous(x, frames, 5.31)
    return x - near, near - slow, slow


def reference_motion(env, level, frames):
    """The three small reference covariances can be reused for every utterance."""

    def covariance(x):
        centered = x - x.mean(0)
        return centered.T @ centered / len(x)

    return tuple(covariance(f) for f in _parts(env, level, frames))


def restore(env, level, frames, reference):
    changes = np.zeros((len(frames), reference[0].shape[0]))
    for x, target, ridge, amount in zip(
        _parts(env, level, frames),
        reference,
        (0.006, 0.041, 0.17),
        (1.14, 0.79, 0.31),
        strict=True,
    ):
        changes += amount * _change(x, target, ridge)
    color = limit(expand(changes[:, :-1]), 1.18)
    pressure = limit(changes[:, -1] / (DB * 3.2), 4.3)
    return color, pressure
