"""Feasible two-moment sets and a certificate for two generated source gains."""

from __future__ import annotations

from dataclasses import replace
import numpy as np
from .aperture import ellipse
from .intervention import runs


def lower(r):
    return 2.0 * r**2 - 1.0


def position(a, b):
    """Fraction of variance left between the Jensen and endpoint bounds."""
    d = lower(a)
    return np.divide(b - d, 1.0 - d, out=np.zeros_like(b, dtype=float), where=(1.0 - d) > 1.0e-12)


def recover(a, p):
    return lower(a) + (1.0 - lower(a)) * p


def reverse(m, voiced):
    """Keep r1 and band powers intact. Break timing of r2 or its feasible coordinate."""
    if len(voiced) != len(m.db):
        raise ValueError("Mismatched time grid")
    p = position(m.first, m.second)
    if np.min(p) < -1.0e-7 or np.max(p) > 1.0000001:
        raise ValueError("Target variance out of bounds")
    real = m.second.copy()
    frac = p.copy()
    for a, b in runs(voiced):
        real[a:b] = real[a:b][::-1]
        frac[a:b] = frac[a:b][::-1]
    allowed = np.where(voiced[:, None], recover(m.first, frac.clip(0.0, 1.0)), 0.0)
    return replace(m, second=real), replace(m, second=allowed)


def forms(analysis, periodic, air):
    """Gram matrices for energy and two real cosine moments."""
    h, n = map(analysis.spectrum, (periodic, air))
    a = analysis.integrals(abs(h) ** 2)
    b = analysis.integrals((h * n.conjugate()).real)
    c = analysis.integrals(abs(n) ** 2)
    gram = np.stack((a, b, b, c), axis=-1).reshape(*a.shape, 2, 2)
    return np.moveaxis(gram, -3, 0)


def bounds(q, r, s, goal, steps=256):
    """Bound minimum distance to the full real-gain curve, even allowing negative gains.

    For the closest ellipse point there is a grid sample at most pi/steps
    radians away on the parameter circle. Half the grid spacing therefore
    controls the possible overestimate. The Frobenius norm bounds the
    operator norm. Ignore singular Q in this certificate.
    """
    if steps < 4 or goal.shape != q.shape[:-1]:
        raise ValueError("Invalid projection")
    center, matrix, _ = ellipse(q, r, s, floor=0.0)
    offset = goal - center
    x = np.arange(steps) * (2 * np.pi / steps)
    best = np.full(q.shape[:-2], np.inf)
    for u, v in zip(np.cos(x), np.sin(x), strict=True):
        ex = matrix[..., 0, 0] * u + matrix[..., 0, 1] * v - offset[..., 0]
        ey = matrix[..., 1, 0] * u + matrix[..., 1, 1] * v - offset[..., 1]
        best = np.minimum(best, ex**2 + ey**2)
    upper = np.sqrt(best)
    bound = np.linalg.norm(matrix, axis=(-2, -1)) * 2.0 * np.sin(0.5 * np.pi / steps)
    return (upper - bound - 1.0e-10).clip(0), upper


def diagnostic(analysis, output, target, mask):
    q, r, s = forms(analysis, output.periodic, output.air)
    ev = np.linalg.eigvalsh(q)
    ok = (ev[..., 0] > np.maximum(1.0e-15, ev[..., 1] * 1.0e-7)) & mask
    desired = np.stack([target.first, target.second], axis=2)
    lo, hi = bounds(q[ok], r[ok], s[ok], desired[ok])

    def rms(x):
        return float(np.sqrt(np.mean(x**2)))

    original = np.stack(
        [m.sum(axis=(-1, -2)) / q.sum(axis=(-1, -2)).clip(1.0e-20) for m in (r, s)], axis=-1
    )
    wrong, paired = reverse(target, analysis.voiced)
    return dict(
        eligible=int(ok.sum()),
        considered=int(mask.sum()),
        initial=rms(np.linalg.norm((original - desired)[ok], axis=1)),
        bound=rms(lo),
        grid=rms(hi),
        outside=float((lo > 0.05).mean()),
        distant=float((lo > 0.15).mean()),
        reverse_invalid=float((wrong.second[mask] < lower(target.first[mask]) - 1.0e-8).mean()),
        paired_invalid=float((paired.second[mask] < lower(target.first[mask]) - 1.0e-8).mean()),
    )
