"""One scalar of aggregate periodic support and its nearest bandwise realization."""

from __future__ import annotations
from functools import lru_cache
import argparse

import numpy as np

from ..c0_dynamics.aperture import Target
from ..c0_dynamics.control import clean, load, stream
from ..c0_dynamics.corpus import digest, fingerprint
from ..c0_dynamics.feasible import position, recover
from ..c0_dynamics.moments import CENTERS
from . import depth, features, labels, moments, trees
from .corpus import CACHE

VERSION = digest(depth.VERSION + moments.VERSION + fingerprint(__file__))
ROOT = CACHE / ("support-" + VERSION[:14])


def importance(log_power):
    """Fixed rising amplitude response and a smooth rolloff above the speech body."""
    f = CENTERS / 1000.0
    response = f**2 / (1.0 + (f / 3.0) ** 6)
    mass = 10 ** ((log_power - np.max(log_power, axis=1, keepdims=True)) / 10.0) * response
    return mass / mass.sum(1, keepdims=True)


def aggregate(r, w):
    return (r * w).sum(1)


def nearest(r, w, value):
    """Euclidean projection onto the box and a single weighted-mean constraint."""
    if (
        r.ndim != 2
        or w.shape != r.shape
        or value.shape != (len(r),)
        or np.any(w < 0.0)
        or not np.isfinite(value).all()
        or not np.isfinite(r).all()
        or not np.allclose(w.sum(1), 1.0, atol=1.0e-12, rtol=1.0e-12)
        or np.max(abs(value)) > 1.000000001
        or np.max(abs(r)) > 1.000000001
    ):
        raise ValueError("Invalid affine target")
    target = value.clip(-1.0, 1.0)

    def place(t):
        return (r + t[:, None] * w).clip(-1.0, 1.0)

    t = (target - aggregate(r, w)) / (w**2).sum(1)
    y = place(t)
    # The unconstrained solution is exact unless a band hits the box.
    active = abs(aggregate(y, w) - target) > 1.0e-11
    if not active.any():
        return y
    a, b = w[active], r[active]
    d = target[active]

    def apply(k):
        return (b + k[:, None] * a).clip(-1.0, 1.0)

    lo = np.full(len(a), -2.0)
    hi = -lo
    for _ in range(60):
        left = aggregate(apply(lo), a) > d + 1.0e-13
        right = aggregate(apply(hi), a) < d - 1.0e-13
        if not np.any(left | right):
            break
        lo[left] *= 2.0
        hi[right] *= 2.0
    for _ in range(60):
        k = (lo + hi) / 2.0
        below = aggregate(apply(k), a) < d
        lo = np.where(below, k, lo)
        hi = np.where(below, hi, k)
    y[active] = apply((lo + hi) / 2.0)
    if np.max(abs(aggregate(y, w) - target)) > 1.0e-9:
        raise ValueError("Infeasible scalar target")
    return y


def match_size(original, estimated, projected):
    """Same framewise L2 change in R as the projection, with the original direction."""
    length = np.linalg.norm(estimated - original, axis=1)
    moved = np.linalg.norm(projected - original, axis=1)
    if np.any(moved > length + 1.0e-8):
        raise ValueError("Projection did not contain anchor")
    ratio = np.divide(moved, length, out=np.zeros_like(moved), where=length > 1.0e-12)
    return original + (estimated - original) * ratio[:, None]


def replace_r(target, r):
    v = position(target.first, target.second)
    if v.min() < -1.0e-7 or v.max() > 1.0000001:
        raise ValueError("Invalid normalized variance")
    return Target(target.db, r, recover(r, v.clip(0.0, 1.0)))


def design(c):
    x = features.design(c)
    bands, base, _, _ = moments.design(c)
    w = importance(base)
    terms = np.einsum("tb,tbd->td", w, bands)
    return np.column_stack([x.motion, w, terms]), w, x.voiced


def path(s):
    if s not in depth.VOICES:
        raise ValueError("Unknown voice")
    return ROOT / (s + ".npz")


def files():
    return [path(s) for s in depth.VOICES]


@lru_cache(maxsize=7)
def model(s):
    return trees.read(path(s), VERSION)


def fit(s):
    if not path(s).exists():
        data = []
        for r in depth.training(s):
            x, w, v = design(load(r))
            y = aggregate(labels.fetch(r)[0].first, w)
            data.append((x[v], y[v], np.full(v.sum(), 1.0 / v.sum())))
        a, b, c = zip(*data, strict=True)
        reg = trees.fit(np.vstack(a), np.concatenate(b), np.concatenate(c))
        reg.write(path(s), VERSION)
    model(s)
    clean()
    return s


def estimate(c, s):
    x, w, v = design(c)
    return np.where(v, model(s)(x).clip(-1.0, 1.0), 0.0), w


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    for key in stream(fit, depth.VOICES, args.workers):
        print(VERSION[:14], key, flush=True)
