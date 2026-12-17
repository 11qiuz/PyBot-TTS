"""W41b. Infer pressure as a potential, or from local work along a spectral path.

The normalized input spectrum contains no absolute gain. In the edge model
the gradient of a quadratic potential is augmented by an antisymmetric
bilinear form. Its integral can depend on the path between the endpoints.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.linalg import solveh_banded
from ..c0_dynamics.excitation import HZ
from ..c0_dynamics.control import DB, level
from . import corpus

EDGES = np.array(
    [
        47.0,
        180.0,
        285.0,
        395.0,
        520.0,
        680.0,
        865.0,
        1070.0,
        1325.0,
        1620.0,
        1960.0,
        2360.0,
        2810.0,
        3420.0,
        4070.0,
        4950.0,
        6080.0,
        7520.0,
        9450.0,
    ]
)
BANDS = len(EDGES) - 1
SIZE = BANDS + 1
UPPER, J = np.triu_indices(SIZE)
U, V = np.triu_indices(SIZE, 1)
STEPS = (1, 3, 8, 16)
WEIGHT = (1.0, 0.32, 0.12, 0.055)
REG = 0.034
FLOOR = -48.0
BANK = corpus.DOCS / "work-vectors.json"


def input_shape(env, v):
    # Integrate power in fixed bands. All conditioning is homogeneous in gain.
    a = env - env.max(axis=1, keepdims=True)
    b = np.add.reduceat(np.exp(2.0 * a), np.searchsorted(HZ, EDGES), axis=1)[:, :-1]
    s = (b / b.sum(axis=1, keepdims=True)).clip(10 ** (FLOOR / 10))
    return np.column_stack(((10 * np.log10(s) + 25.0) / 13.0, v.astype(float) - 0.5))


def target(c):
    y = level(c.log_env) / DB
    return (y - np.percentile(y, 90.0)).clip(-55.0, 8.0)


def potential(x):
    return np.column_stack((x, x[:, UPPER] * x[:, J]))


def flux(x, g, k, twist=True):
    d = g[k:] - g[:-k]
    if twist:
        a = x[:-k, U] * x[k:, V] - x[:-k, V] * x[k:, U]
        return np.column_stack((d, a))
    return d


def predictions(x, m):
    g = potential(x)
    h = g @ m.static[1:] + m.static[0]
    a = g @ m.gradient

    def delta(u, k):
        return u[k:] - u[:-k]

    return h, [delta(a, k) for k in STEPS], [flux(x, g, k) @ m.current for k in STEPS]


@dataclass(frozen=True)
class Params:
    static: np.ndarray
    gradient: np.ndarray
    current: np.ndarray

    def fields(self):
        return {k: getattr(self, k).tolist() for k in ("static", "gradient", "current")}


def train(examples):
    d = SIZE + len(UPPER)
    e = d + len(U)
    a = np.zeros((d + 1, d + 2))
    b = np.zeros((e, e + 1))
    for x, y in examples:
        if x.shape != (len(y), SIZE):
            raise ValueError("Shape and level not paired")
        g = potential(x)
        f = np.column_stack((np.ones(len(g)), g))
        a += f.T @ np.column_stack((f, y))
        for k, weight in zip(STEPS, WEIGHT, strict=True):
            z = flux(x, g, k)
            b += weight * (z.T @ np.column_stack((z, y[k:] - y[:-k])))
    ridge = 0.002 * a[0, 0]
    a[:, 0:-1] += np.diag(np.r_[0.0, np.ones(d)]) * ridge
    b[:, 0:-1] += np.eye(e) * ridge

    def solve(t, n):
        return np.linalg.solve(t[:n, :n], t[:n, -1])

    return Params(solve(a, d + 1), solve(b, d), solve(b, e))


@lru_cache(maxsize=12)
def system(n, reg):
    if reg <= 0 or not n > max(STEPS):
        raise ValueError("Expected a positive mass and at least one edge at each lag")
    t = np.zeros((max(STEPS) + 1, n))
    t[0] = reg
    for k, w in zip(STEPS, WEIGHT, strict=True):
        t[k, :-k] = -w
        t[0, :-k] += w
        t[0, k:] += w
    return t


def integrate(prior, diff, reg=REG, grid=None, observed=None):
    """Minimize edge errors and screened point errors subject to exact cell means."""
    n = len(prior)
    mat = system(n, reg)
    rhs = reg * prior.copy()
    for k, w, x in zip(STEPS, WEIGHT, diff, strict=True):
        rhs[k:] += x * w
        rhs[:-k] -= x * w
    if grid is None:
        if observed is not None:
            raise ValueError("Unexpected pressure")
        return solveh_banded(mat, rhs, lower=True)
    grid = np.asarray(grid, float)
    if observed is None or grid.shape != (len(observed), n):
        raise ValueError("Invalid cell means")
    # Schur complement of the banded graph Laplacian with block constraints.
    prediction = solveh_banded(mat, np.column_stack((rhs, grid.T)), lower=True)
    x = prediction[:, 0]
    q = prediction[:, 1:]
    final = x + q @ np.linalg.solve(grid @ q, observed - grid @ x)
    if not np.allclose(grid @ final, observed, rtol=0.0, atol=1.0e-8):
        raise ValueError("Grid damaged")
    return final


def cells(n, span, offset=0):
    if not (1 <= span <= n and 0 <= offset < span):
        raise ValueError("Invalid exposure")
    j = (np.arange(n) + offset) // span
    t = (np.arange(j[-1] + 1)[:, None] == j).astype(float)
    return t / t.sum(axis=1, keepdims=True)


def estimate(x, m):
    direct, gradient, work = predictions(x, m)
    z = [np.zeros_like(a) for a in work]
    return dict(
        static=direct,
        smooth=integrate(direct, z),
        gradient=integrate(direct, gradient),
        work=integrate(direct, work),
        reverse=integrate(direct, [-q for q in work]),
    )


def fill(x, m, grid, observed):
    direct, gradient, work = predictions(x, m)
    empty = [np.zeros_like(a) for a in work]
    return dict(
        spline=integrate(np.zeros(len(x)), empty, 1.0e-6, grid, observed),
        static=integrate(direct, empty, REG, grid, observed),
        gradient=integrate(direct, gradient, REG, grid, observed),
        work=integrate(direct, work, REG, grid, observed),
        reverse=integrate(direct, [-q for q in work], REG, grid, observed),
    )
