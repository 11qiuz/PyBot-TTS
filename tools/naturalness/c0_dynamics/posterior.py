"""Conservative smoothing of local alignment evidence without knowing the clean trajectory."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .lag_filter import project
from .intervention import runs


@dataclass(frozen=True)
class Prior:
    width: float = 0.65
    rate: float = 0.065
    strength: float = 0.6
    radius: int = 5


def smooth(field, voice, prior=Prior()):
    """Return posterior mean lag in 5 ms frames with zero anchors at voicing transitions."""
    r = prior.radius
    if field.shape != (len(voice), 2 * r + 1):
        raise ValueError("Alignment field axes differ")
    k = np.arange(-r, r + 1)
    A = np.exp(-0.5 * ((k[:, None] - k) / prior.width) ** 2)
    A /= A.sum(axis=1, keepdims=True)
    A *= np.exp(-prior.rate * abs(k))[None, :]
    y = np.zeros(len(voice))
    for start, end in runs(voice):
        a, b = start + 3, end - 3
        if b - a < 10:
            continue
        likelihood = np.exp(prior.strength * field[a:b].clip(-4, 4))
        alpha = np.zeros_like(likelihood)
        beta = np.zeros_like(likelihood)
        alpha[0, r] = beta[-1, r] = 1.0
        for j in range(1, b - a):
            f = (alpha[j - 1] @ A) * likelihood[j]
            alpha[j] = f / f.sum()
            g = A @ (beta[-j] * likelihood[-j])
            beta[-j - 1] = g / g.sum()
        post = alpha * beta
        y[a:b] = post @ k / post.sum(1)
    return project(gaussian_filter1d(y, 0.85), voice)


def estimate(
    field,
    voice,
    prior=Prior(0.60, 0.04, 0.90),
    *,
    penalty=2.0,
    scale=1.0,
    minimum=0.0,
    return_runs=False,
):
    """Compare a variable time path with the exact zero path on each voicing run.

    Scores share observations. The resulting evidence is a working statistic,
    not calibrated posterior odds for a perceptual judgment.
    """
    from scipy.special import expit

    r = prior.radius
    if field.shape != (len(voice), 2 * r + 1):
        raise ValueError("Unexpected clock field")
    k = np.arange(-r, r + 1)
    A = np.exp(-0.5 * ((k[:, None] - k) / prior.width) ** 2)
    A /= A.sum(axis=1, keepdims=True)
    A *= np.exp(-prior.rate * abs(k))[None, :]
    y = np.zeros(len(voice))
    evidence = []
    for start, end in runs(voice):
        a, b = start + 3, end - 3
        if b - a < 10:
            continue
        ll = prior.strength * field[a:b].clip(-4, 4)
        likelihood = np.exp(ll - ll[:, [r]])
        alpha = np.zeros_like(likelihood)
        beta = np.zeros_like(likelihood)
        alpha[0, r] = beta[-1, r] = 1.0
        total = 0.0
        for j in range(1, b - a):
            f = (alpha[j - 1] @ A) * likelihood[j]
            alpha[j] = f / f.sum()
            total += np.log(f.sum())
            g = A @ (beta[-j] * likelihood[-j])
            beta[-j - 1] = g / g.sum()
        base = np.linalg.matrix_power(A, b - a - 1)[r, r]
        ratio = total + np.log(alpha[-1, r] / base)
        post = alpha * beta
        d = post @ k / post.sum(1)
        evidence.append((a, b, ratio, d))
        w = expit((ratio - penalty) * scale)
        if w >= minimum:
            y[a:b] = w * d
    if return_runs:
        return evidence
    return project(gaussian_filter1d(y, 0.85), voice)
