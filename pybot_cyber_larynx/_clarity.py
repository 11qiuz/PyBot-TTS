"""Recover vowel motion lost in speaker conversion, before the cadence warp."""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import gaussian_filter1d as smooth

from tools.naturalness.zh_p9_trajectory_match import DB, FREQ, interp, rms_db, shape

from .core import LarynxControl

_GRID = 640 * np.expm1(np.linspace(np.log1p(95 / 640), np.log1p(9400 / 640), 48))
_BAND = np.interp(
    FREQ,
    [0, 240, 510, 1100, 2200, 2950, 3700, 4500, 7200, 12000],
    [0, 0, 0.8, 1.0, 1.0, 0.80, 0.38, 0.06, 0.0, 0.0],
)


def _set_level(env, levels):
    return env + DB * (levels - rms_db(env))[:, None]


def _coordinates(env):
    normalized = _set_level(env, np.zeros(len(env)))
    return interp(normalized, FREQ, _GRID).astype(np.float64)


def _power_ltas(env):
    """Long term log spectrum with each frame normalized to unit power."""
    normalized = env - 0.5 * np.log(
        np.mean(np.exp(np.clip(2 * env, -30.0, 20.0)), axis=1, keepdims=True) + 1.0e-15
    )
    return 0.5 * np.log(np.mean(np.exp(np.clip(2 * normalized, -30.0, 20.0)), axis=0) + 1.0e-15)


def _matrix_power(mat, power):
    values, basis = eigh(0.5 * (mat + mat.T), driver="evd")
    return (basis * np.maximum(1.0e-5, values) ** power) @ basis.T


def _match_motion(recovered, target, reference):
    """Regularized covariance transport in a 48-band log spectral space."""
    src = _coordinates(recovered)
    current = _coordinates(target)
    enrolled = _coordinates(np.asarray(reference, dtype=np.float32))
    centered = src - src.mean(0)
    # The current utterance determines most of the covariance. Keep the mean
    # fixed to avoid importing the phoneme distribution of a short enrollment.
    goal = 0.67 * np.cov(current.T) + 0.33 * np.cov(enrolled.T)
    ridge = np.eye(len(_GRID)) * 0.015
    cov = centered.T @ centered / len(src) + ridge
    root = _matrix_power(cov, 0.5)
    inv = _matrix_power(cov, -0.5)
    mapped = centered @ inv @ _matrix_power(root @ (goal + ridge) @ root, 0.5) @ inv
    shift = mapped + current.mean(0) - src
    return shape(recovered + 0.94 * interp(shift, _GRID, FREQ))


def preserve_formants(
    source: LarynxControl, target: LarynxControl, axis: np.ndarray, reference: np.ndarray
) -> LarynxControl:
    """Retain part of the source's relative formant motion on the target's vocal-tract axis.

    Both tracks must still be on the same timeline. Leave unvoiced consonants,
    weak tails, frame power, pitch and all non-envelope controls alone.
    """
    if source.log_env.shape != target.log_env.shape:
        raise ValueError("Source and target must be aligned before cadence adjustment")
    out = target.copy()
    if len(target.voiced) < 4 or len(reference) < 2:
        return out
    levels = rms_db(target.log_env)
    active = target.voiced & source.voiced & (levels > np.percentile(levels, 92) - 28.0)
    if np.count_nonzero(active) < 4:
        return out
    current = shape(target.log_env[active])
    warped = shape(interp(source.log_env[active], FREQ, axis)).astype(np.float64)
    difference = smooth(warped - current, 2.15, axis=1)
    difference -= np.median(difference, axis=0)
    difference -= np.average(difference, axis=1, weights=_BAND)[:, None]
    recovered = shape(current + _BAND * 0.75 * np.tanh(difference / 0.99))
    correction = np.zeros_like(target.log_env)
    correction[active] = _match_motion(recovered, current, reference) - current
    # Never blur across an occlusion or a gap between syllables.
    edges = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
    for start, stop in edges:
        if stop - start > 1:
            correction[start:stop] = smooth(correction[start:stop], 0.55, axis=0, mode="nearest")
    updated = current + correction[active]
    delta = _power_ltas(current) - _power_ltas(updated)
    updated += 0.93 * smooth(delta, 2.35).clip(-0.42, 0.42)
    out.log_env[active] = _set_level(updated, levels[active])
    return out
