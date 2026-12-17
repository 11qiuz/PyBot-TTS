"""A clock on acoustic paths using geodesic arcs of band-power compositions.

Duration is an affine function of context plus a nonnegative sum of path
lengths. The latter are additive over segments and can be spent locally.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.optimize import nnls
from ..c0_dynamics.corpus import read
from . import corpus, loops, gestures, syllabic, coherent

STEPS = 16
SPEEDS = (
    "pressure",
    "level",
    "cycle",
    "sphere",
    "log",
    "low",
    "mid",
    "high",
    "air",
    "body",
    "joint",
    "sweep",
)
FILE = corpus.DOCS / "length-model.json"
MODES = (
    "time",
    "phone",
    "control",
    "arc",
    "joint",
    "free",
    "straight",
    "order",
    "elsewhere",
    "slow",
    "rapid",
    "target",
    "oracle",
    "target_order",
)


def intervals(w, span, n):
    idx, m = loops.runs(w, span, n)
    return idx[np.diff(m)[idx] >= 6], m


def segments(x, m, ids, count=STEPS):
    u = np.linspace(0.0, 1.0, count + 1)
    at = (1.0 - u) * m[ids, None] + u * m[ids + 1, None]
    y = np.stack([np.interp(at, np.arange(len(x)), v) for v in x.T], axis=2)
    if y.shape != (len(ids), count + 1, loops.WIDTH):
        raise ValueError("Bad trajectory knots")
    return y


def distance(z):
    """Each column is a nonnegative distance between consecutive locations."""
    p = (10 ** z[:, :, :8] - 10**-4.8).clip(0.0) + 1.0e-6
    total = p.sum(2)
    frac = p / total[:, :, None]
    unit = np.sqrt(frac)
    dot = np.sum(unit[:, :-1] * unit[:, 1:], axis=2).clip(-1.0, 1.0)
    angle = np.arccos(dot) / 2.55
    db = np.log10(frac + 0.00045)
    delta = np.diff(db, axis=1)
    ell = np.linalg.norm(delta, axis=2) / 13.0

    def change(z):
        return np.abs(np.diff(z, axis=1))

    pressure = change(total**0.38) * 0.56
    level = change(np.log10(total + 1.0e-4)) * 0.21
    phonation = change(z[:, :, 9] / 3.3) * 0.58

    def extent(a, b):
        return change(np.sqrt(frac[:, :, a:b].sum(2))) * 0.44

    low = extent(0, 2)
    mid = extent(2, 5)
    high = extent(5, 8)
    air = change(p[:, :, 5:].sum(2) ** 0.38)
    body = change(p[:, :, :2].sum(2) ** 0.38) * 0.62
    joint = np.sqrt(angle**2 + pressure**2 + phonation**2) * 0.68
    sweep = np.abs(np.diff(np.cumsum(frac, axis=2), axis=1)).sum(2) * 0.16
    return np.stack(
        (pressure, level, phonation, angle, ell, low, mid, high, air, body, joint, sweep), axis=-1
    )


def positions(w, ids):
    g = gestures.design(w)
    a, b = ids, ids + 1
    pre, post = coherent.numbering(w)
    return np.column_stack(
        (
            g["position"][a],
            g["position"][b],
            0.48 * g["tone"][a],
            0.64 * g["tone"][b],
            0.48 * g["phone"][a],
            0.91 * g["phone"][b],
            0.32 * g["adjacent"][a],
            0.32 * g["adjacent"][b],
            0.75 * np.exp(-pre[a] / 3.0),
            0.75 * np.exp(-post[b] / 3.0),
        )
    )


@dataclass(frozen=True)
class Model:
    center: np.ndarray
    bias: float
    beta: np.ndarray
    price: np.ndarray

    def predict(self, features, increments):
        flat = self.bias + (features - self.center) @ self.beta
        curve = increments @ self.price
        total = flat + curve.sum(1)
        return (32.0 * total).clip(9.0, 64.0), curve

    def as_dict(self):
        return dict(
            center=self.center.tolist(),
            beta=self.beta.tolist(),
            bias=float(self.bias),
            price=self.price.tolist(),
        )


def fit(x, deltas, y, free=False):
    """Huber reweighting with a partially constrained ridge. y is in frames."""
    z = deltas.sum(1)
    cm = x.mean(0)
    X = np.column_stack((np.ones(len(y)), x - cm))
    A = X.T
    b = y.astype(float) / 32.0
    ridge = np.full(len(A), 2.8)
    ridge[0] = 1.0e-6
    weight = np.ones(len(y))
    for _ in range(7):
        data = A * weight
        G = data @ X + np.diag(ridge)
        V = np.linalg.solve(G, data @ np.column_stack((b, z)))
        u, T = V[:, 0], V[:, 1:]
        h = z - X @ T
        if z.shape[1]:
            if free:
                price = np.linalg.solve(
                    z.T @ (h * weight[:, None]) + 4.8 * np.eye(z.shape[1]),
                    z.T @ (weight * (b - X @ u)),
                )
            else:
                B = np.vstack(
                    (
                        h * np.sqrt(weight[:, None]),
                        T * np.sqrt(ridge[:, None]),
                        np.sqrt(4.8) * np.eye(z.shape[1]),
                    )
                )
                r = np.r_[np.sqrt(weight) * (b - X @ u), np.sqrt(ridge) * u, np.zeros(z.shape[1])]
                price = nnls(B, r)[0]
        else:
            price = np.zeros(0)
        f = u - T @ price
        err = b - X @ f - z @ price
        weight = np.minimum(1.0, 0.18 / np.maximum(1.0e-7, abs(err)))
    if not np.isfinite(price).all() or not np.isfinite(f).all():
        raise ValueError("Invalid regression")
    return Model(cm, float(f[0]), f[1:], price)


def features(context, clock, mode):
    parts = []
    if mode != "time":
        parts.append(context)
    if mode not in ("phone", "arc", "oracle"):
        u = clock / 32.0
        parts.extend((u, u**2 * 0.22))
    return np.column_stack(parts)


def pressure_path(z, mode):
    if mode in ("time", "phone", "control"):
        return z[:, :-1, :0]
    if mode == "straight":
        u = np.linspace(0.0, 1.0, z.shape[1])[None, :, None]
        z = z[:, 0:1] * (1.0 - u) + z[:, -1:] * u
    if mode in ("order", "target_order"):
        rng = np.random.default_rng(8203)
        j = np.r_[0, rng.permutation(np.arange(1, z.shape[1] - 1)), z.shape[1] - 1]
        z = z[:, j]
    if mode == "elsewhere":
        z = np.roll(z, len(z) // 2, axis=0)
    if mode == "slow":
        z = z[:, ::2]
    return distance(z)


def describe(w, frame, ids, mode="joint"):
    mark = syllabic.anchors(w, frame)[1]
    intervals = np.diff(mark)[ids]
    x = features(positions(w, ids), intervals, mode)
    z = segments(frame.curve, mark, ids, 2 * STEPS if mode == "rapid" else STEPS)
    d = pressure_path(z, mode)
    return x, d


@lru_cache(maxsize=1)
def load():
    d = read(FILE)
    if d["order"] != list(SPEEDS):
        raise ValueError("Invalid geometry basis")
    return {
        k: Model(**{u: np.asarray(v) if u != "bias" else v for u, v in obj.items()})
        for k, obj in d["models"].items()
    }
