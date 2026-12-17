"""Coupled regression of Mandarin paths and their multiscale departures.

A spline predicts text and target phone positions separately. On training
utterances omitted one at a time, learn how departures from those positions
covary. Inference needs only the spline and small linear operators.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve
from . import acoustic_path as path

METHODS = (
    "paired",
    "radial",
    "diagonal",
    "least",
    "separate",
    "limit",
    "balanced",
    "pooled",
    "unconditioned",
)
MODES = METHODS + ("typical", "difference", "unchanged")
RIDGE = 12.0
PRIOR = 0.34
SHRINK = 0.055
K = path.WIDTH


def power(a, sign):
    z, q = np.linalg.eigh((a + a.T) * 0.5)
    if z.min() <= 0:
        raise ValueError("Singular covariance")
    return (q * (z ** (0.5 * sign))) @ q.T


def transfer(x, y, xy, prior=PRIOR):
    """Return the row-vector maps. Covariance equalities use regularized moments."""
    a = power(x, -1)
    b = power(y, 1)
    d = power(y, -1)
    whitened = a @ xy @ d
    u, s, t = np.linalg.svd(whitened + prior * np.eye(len(x)), full_matrices=False)
    out = a @ (u @ t) @ b
    radial = a @ b
    if not np.allclose(out.T @ x @ out, y, rtol=2e-6, atol=1.0e-8):
        raise ValueError("Covariance mismatch")
    return out, radial


def constrained(x, y, xy, mu):
    """Quadratic error plus mu times squared Gaussian Wasserstein distance.

    For row vectors, put H=X**.5 T, A=X**-.5 XY. Up to a constant
    the objective is ||H-A||^2 + mu min_O ||H-O Y**.5||^2 for O
    orthogonal. Minimizing H analytically leaves one polar factor.
    """
    if not 0 <= mu:
        raise ValueError("Invalid constraint weight")
    a = power(x, -1)
    b = power(y, 1)
    target = a @ xy
    u, s, t = np.linalg.svd(target @ b, full_matrices=False)
    frame = (u @ t) @ b
    fraction = 1.0 if np.isinf(mu) else mu / (1.0 + mu)
    return a @ ((1.0 - fraction) * target + fraction * frame)


def operators(second):
    x, y, xy = second[:K, :K], second[K:, K:], second[:K, K:]
    common = max(1e-9, SHRINK * 0.5 * (x.trace() + y.trace()) / K)
    # Prior floor around identity even on an unobserved feature.
    x = x + common * np.eye(K)
    y = y + common * np.eye(K)
    xy = xy + common * np.eye(K)
    paired, radial = transfer(x, y, xy)
    diagonal = np.diag(np.sqrt(np.diag(y) / np.diag(x)))
    least = solve(x, xy, assume_a="pos", check_finite=False)
    separate = np.zeros_like(paired)
    for s in (
        path.SHAPE,
        slice(path.LOUD, path.LOUD + 1),
        slice(path.PITCH, path.PITCH + 1),
        path.NOISE,
    ):
        separate[s, s] = transfer(x[s, s], y[s, s], xy[s, s])[0]
    limit = constrained(x, y, xy, np.inf)
    balanced = constrained(x, y, xy, 1.0)
    if not np.allclose(0.5 * (limit + least), balanced, atol=1.0e-8):
        raise ValueError("Unexpected optimum")
    return np.stack([paired, radial, diagonal, least, separate, limit, balanced])


def moments(a, w):
    n = w.sum()
    if min(w) < 0 or n <= 0:
        raise ValueError("Missing observations")
    x = a - (w @ a) / n
    return x.T @ (x * w[:, None]) / n


def regress(g, h):
    penalty = np.full(len(h), RIDGE)
    penalty[0] = 1.0e-7
    return solve(g + np.diag(penalty), h, assume_a="pos", check_finite=False)


def sufficient(q):
    if q.weight is None or q.y is None:
        raise ValueError("Training needs a paired observation")
    out = []
    y = np.column_stack((q.x, q.y))
    for flag in (False, True):
        use = (q.v == flag) & (q.weight > 0.0)
        x = q.z[use]
        z = x.T * q.weight[use]
        out.append((z @ x, z @ y[use]))
    return np.stack([a for a, b in out]), np.stack([b for a, b in out])


def trajectory(q, coef):
    return np.where(q.v[:, None], q.z @ coef[1], q.z @ coef[0])


def box(q, coef):
    raw = np.column_stack((q.x, q.y))
    e = raw - trajectory(q, coef)
    # Do not let unavailable neighbors enter the smoothed trajectory as full errors.
    reliable = np.minimum(1.0, q.weight / 0.34)[:, None]
    blended = path.bands(e * reliable, q.v)
    return blended, e, raw


@dataclass(frozen=True)
class Model:
    coef: np.ndarray
    maps: np.ndarray
    mean: np.ndarray

    def __post_init__(self):
        if (
            self.coef.ndim != 3
            or self.coef.shape[0] != 2
            or self.coef.shape[2] != 2 * K
            or self.maps.shape != (2, len(METHODS), 3, K, K)
            or self.mean.shape != (2, 2 * K)
        ):
            raise ValueError("Bad model shape")
        if not all(np.isfinite(x).all() for x in (self.coef, self.maps, self.mean)):
            raise ValueError("Nonfinite model")

    def deviation(self, q, mode="paired"):
        if mode not in MODES:
            raise ValueError("Unknown conditional operator")
        if mode == "unchanged":
            return np.zeros_like(q.x)
        y = trajectory(q, self.coef) if mode != "unconditioned" else self.mean[q.v.astype(int)]
        start, end = y[:, :K], y[:, K:]
        if mode == "typical":
            return end - q.x
        if mode == "difference":
            return end - start
        h = path.bands(q.x - start, q.v)
        d = end - q.x
        for flag in (0, 1):
            use = q.v == bool(flag)
            mat = self.maps[flag, METHODS.index(mode)]
            d[use] += h[use].reshape(-1, 3 * K) @ mat.reshape(3 * K, K)
        return d


def learn(items):
    if len(items) < 4:
        raise ValueError("Too few utterances")
    pairs = [sufficient(q) for q in items]
    gram = sum(x[0] for x in pairs)
    rhs = sum(x[1] for x in pairs)
    coef = np.stack([regress(g, h) for g, h in zip(gram, rhs, strict=True)])
    samples = []
    for q, (gi, hi) in zip(items, pairs, strict=True):
        # Exact leave-one-utterance-out conditional templates.
        omitted = np.stack([regress(g, h) for g, h in zip(gram - gi, rhs - hi, strict=True)])
        samples.append(box(q, omitted))
    scales, departures, raw = (np.concatenate(a) for a in zip(*samples, strict=True))
    w = np.concatenate([q.weight for q in items])
    v = np.concatenate([q.v for q in items])
    means = []
    maps = []
    for flag in (False, True):
        weights = w * (v == flag)
        means.append((weights @ raw) / weights.sum())
        by_band = np.stack([operators(moments(scales[:, j], weights)) for j in range(3)], axis=1)
        pooled = operators(moments(departures, weights))[0]
        joint = operators(moments(raw, weights))[0]
        control = np.repeat(np.stack([pooled, joint])[:, None], 3, axis=1)
        maps.append(np.concatenate([by_band, control]))
    return Model(coef, np.stack(maps), np.stack(means))
