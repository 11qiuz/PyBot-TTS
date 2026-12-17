"""Fit the amount of variance transfer separately for each time and spectral scale.

All optimization works on four-by-four Gram matrices. No waveform, example
trajectory, phase or reference timing is consulted during text synthesis.
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares
from . import coupling as cp, acoustic_path as ap

SLICES = (
    slice(0, 4),
    slice(4, 16),
    slice(16, ap.LOUD),
    slice(ap.LOUD, ap.LOUD + 1),
    slice(ap.PITCH, ap.PITCH + 1),
    ap.NOISE,
)
LAGS = (0, 1, 4, 10)
KINDS = ("common", "flex", "strict", "inverse")
D = ap.WIDTH


def fields(q, model, coef=None):
    """Deltas relative to q.x. Origin is the least-squares estimate."""
    y = cp.trajectory(q, model.coef if coef is None else coef)
    start, end = y[:, :D], y[:, D:]
    h = ap.bands(q.x - start, q.v)
    out = np.zeros((len(q.x), 4, D))
    out[:, 0] = end - q.x
    for i in (0, 1):
        use = q.v == bool(i)
        a = model.maps[i, cp.METHODS.index("least")]
        b = model.maps[i, cp.METHODS.index("limit")]
        out[use, 0] += h[use].reshape(-1, 3 * D) @ a.reshape(3 * D, D)
        out[use, 1:] = np.einsum("ijk,jkl->ijl", h[use], b - a, optimize=True)
    if not np.isfinite(out).all():
        raise ValueError("Invalid fields")
    return out


def deviation(q, model, alpha):
    if (
        alpha.shape != (2, 3, D)
        or not np.isfinite(alpha).all()
        or np.min(alpha) < 0.0
        or np.max(alpha) > 1.50
    ):
        raise ValueError("Unstable coefficients")
    y = fields(q, model)
    return y[:, 0] + np.sum(y[:, 1:] * alpha[q.v.astype(int)], axis=1)


def gram_design(q, data):
    """Index 0: observation, 1: estimate at the origin, 2:5: three directions."""
    p = np.concatenate([q.y[:, None, :], data], axis=1)
    p[:, 1] += q.x
    out = np.zeros((2, len(SLICES), len(LAGS) + 1, 5, 5))
    for i in (0, 1):
        w = q.weight * (q.v == bool(i))
        if w.sum() < 1.0e-6:
            continue
        for t, lag in enumerate((None, *LAGS)):
            if lag is None:
                h = p.copy()
                h[:, 1] -= h[:, 0]
                a = w
            elif lag == 0:
                h = p - np.einsum("n,nij->ij", w / w.sum(), p)
                a = w
            else:
                h = p[lag:] - p[:-lag]
                a = np.minimum(w[lag:], w[:-lag])
            for j, s in enumerate(SLICES):
                x = h[:, :, s]
                out[i, j, t] = np.einsum("njk,nik->ji", x * a[:, None, None], x, optimize=True)
    return out


def learn_grams(items, model):
    parts = [cp.sufficient(q) for q in items]
    base = sum(x[0] for x in parts)
    rhs = sum(x[1] for x in parts)
    total = 0
    for q, (g, h) in zip(items, parts, strict=True):
        # Leave each utterance out of both typical-trajectory fits.
        omitted = np.stack([cp.regress(u, v) for u, v in zip(base - g, rhs - h, strict=True)])
        total += gram_design(q, fields(q, model, omitted))
    return total


def loss_terms(grams, stiffness):
    use = grams[1:, 0, 0] > 1.0e-8
    if not use[0]:
        return lambda beta: np.r_[np.asarray(beta) - 0.5, np.zeros(4)]
    error = grams[0, 1:, 1:] / grams[1, 0, 0]
    moments = grams[1:][use]
    normalized = moments[:, 1:, 1:] / moments[:, 0, 0, None, None]
    # Factorization admits rank-deficient and unvoiced cases.
    eig, u = np.linalg.eigh(error)
    root = np.sqrt(eig.clip(0))[:, None] * u.T

    def fun(beta):
        e = np.r_[1.0, np.broadcast_to(beta, (3,))]
        scale = np.sqrt(np.einsum("i,nij,j->n", e, normalized, e).clip(1.0e-14))
        return np.r_[root @ e, np.sqrt(stiffness) * (scale - 1.0), 0.06 * (e[1:] - 0.5)]

    return fun


def fit(grams, stiffness=4.0, joint=False):
    a = np.empty((2, 3, D))
    for i in (0, 1):
        for j, s in enumerate(SLICES):
            fun = loss_terms(grams[i, j], stiffness)
            trials = []
            for init in (0.30, 1.0):
                start = np.full(1 if joint else 3, init)
                r = least_squares(
                    fun, start, bounds=(0.0, 1.45), max_nfev=180, ftol=1.0e-10, xtol=1.0e-10
                )
                if not r.success or not np.isfinite(r.cost):
                    raise ValueError("Motion solver failed")
                trials.append(r)
            best = min(trials, key=lambda r: r.cost)
            a[i, :, s] = best.x[:, None]
    return a


def choices(grams):
    flex = fit(grams)
    return dict(
        common=fit(grams, joint=True),
        flex=flex,
        strict=fit(grams, 24.0),
        inverse=flex[:, ::-1].copy(),
    )
