"""Posterior distribution of monotone correspondence paths, for enrollment only.

Each cell costs the distance between a target analysis frame and a numerical
text frame. The posterior is used to measure uncertainty, never to pick
recorded neighbors at synthesis time.
"""

from __future__ import annotations
from dataclasses import dataclass, fields
import numpy as np
from scipy.spatial.distance import cdist
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import DB, level
from ..c0_dynamics.excitation import HZ
from . import body, corpus, extended, shadows

TEMP = 0.57
PENALTY = 0.38
ROOT = corpus.CACHE / "path_confidence"
EDGES = np.geomspace(505.0, 9390.0, 29) - 400.0
BANK = np.stack(
    [
        np.clip(np.minimum((HZ - a) / (b - a), (c - HZ) / (c - b)), 0.0, 1.0)
        for a, b, c in zip(EDGES, EDGES[1:], EDGES[2:])
    ],
    axis=1,
)
BANK /= BANK.sum(0, keepdims=True)


def evidence(c):
    db = level(c.log_env) / DB
    db -= np.percentile(db, 90.0)
    p = 0.5 * np.log((np.exp(2 * c.log_env) @ BANK).clip(1e-22)) / DB
    p -= p.mean(1, keepdims=True)
    p = gaussian_filter1d(p, 0.95, axis=0)
    active = db > -24
    bias = np.median(p[active], 0)
    scale = np.std(p[active], axis=0)
    v = np.clip((p - bias) / (scale + 1.8), -3.0, 3.0) * np.clip(
        (db[:, None] + 38) / 18.0, 0.0, 1.0
    )
    vel = gaussian_filter1d(v, 2.0, axis=0, order=1) * 4.0
    return db.clip(-42.0, 8.0), v, vel.clip(-2.0, 2.0)


def costs(ref, query):
    x, p, dx = evidence(ref)
    y, q, dy = evidence(query)
    d = 1.08 * (ref.voiced[:, None] != query.voiced[None, :])
    d += np.minimum(((x[:, None] - y[None, :]) / 15.0) ** 2, 3.6)

    def dist(a, b):
        return np.minimum(cdist(a, b, "sqeuclidean") / a.shape[1], 3.0)

    d += 1.61 * dist(p, q)
    d += 0.41 * dist(dx, dy)
    t = np.linspace(0.0, 1.0, len(x))[:, None] - np.linspace(0.0, 1.0, len(y))[None, :]
    d += np.minimum((t / 0.29) ** 2, 3.8)
    return d


def traverse(d, penalty):
    """Log Boltzmann mass ending at every cell, including the local cost in d."""
    n, m = d.shape
    x = np.full((n + 1, m + 1), -np.inf)
    x[0, 0] = 0.0
    for k in range(n + m - 1):
        i = np.arange(max(0, k - m + 1), min(n, k + 1))
        j = k - i
        step = np.logaddexp(x[i, j + 1], x[i + 1, j]) - penalty
        x[i + 1, j + 1] = d[i, j] + np.logaddexp(x[i, j], step)
    return x[1:, 1:]


def posterior(d, temp=TEMP, penalty=PENALTY):
    if d.ndim != 2 or min(d.shape) < 1 or not np.isfinite(d).all() or temp <= 0 or penalty < 0:
        raise ValueError("Invalid path grid")
    z = -d / temp
    f = traverse(z, penalty / temp)
    b = traverse(z[::-1, ::-1], penalty / temp)[::-1, ::-1]
    if abs(f[-1, -1] - b[0, 0]) > 2e-7:
        raise ValueError("Forward/backward disagreement")
    p = np.exp(f + b - z - f[-1, -1])
    if p.max() > 1.0000002 or min(p.sum(0).min(), p.sum(1).min()) < 0.9999998:
        raise ValueError("Invalid occupation probabilities")
    return p


def mean_sd(p):
    t = np.arange(p.shape[1])
    total = p.sum(1)
    mean = (p @ t) / total
    var = p @ (t * t) / total - mean * mean
    return mean, np.sqrt(var.clip(0))


def clock(p):
    """Distribute one unit of target time across each row of visited text cells."""
    mass = (p / p.sum(1, keepdims=True)).sum(0)
    centers = np.cumsum(mass) - 0.5 * (1.0 + mass)
    if min(mass) <= 0 or not np.isclose(mass.sum(), p.shape[0]):
        raise ValueError("Nonmonotone map")
    return centers.clip(0, p.shape[0] - 1), mass


@dataclass(frozen=True)
class Alignment:
    ref_at: np.ndarray
    text_at: np.ndarray
    ref_sd: np.ndarray
    text_sd: np.ndarray
    ref_mass: np.ndarray
    text_mass: np.ndarray
    confidence: np.ndarray
    voicing: np.ndarray
    distance: np.ndarray

    def arrays(self):
        return {f.name: getattr(self, f.name) for f in fields(self)}


def align(ref, text):
    d = costs(ref, text)
    p = posterior(d)
    ref_at, mass = clock(p)
    text_at, other = clock(p.T)
    mean, sigma = mean_sd(p.T)
    _, sigma2 = mean_sd(p)
    same = p.T @ ref.voiced / p.sum(0)
    same = np.where(text.voiced, same, 1.0 - same).clip(0, 1)
    cost = (p * d).sum(0) / p.sum(0)
    width = np.hypot(sigma, ref_at - mean)
    conf = np.exp(-np.maximum(cost - 0.45, 0.0) / 2.05) / np.sqrt(1.0 + (width / 4.0) ** 2)
    conf *= np.minimum(1.0, mass / 0.46) * np.minimum(1.0, 2.8 / mass)
    return Alignment(ref_at, text_at, sigma, sigma2, mass, other, conf, same, cost)


def train_rows(size="extended"):
    if size not in ("short", "extended"):
        raise ValueError("Unsupported enrollment")
    return corpus.rows("enroll", "welt") + (extended.rows("more") if size == "extended" else [])


def source(r):
    if r not in train_rows():
        raise ValueError("Only enrollment transcripts")
    return body.control(corpus.load(r, True), "welt"), extended.labels(r)


def report(a, ref, text):
    at = np.rint(a.ref_at).astype(int)
    good = evidence(text)[0] > -28.0
    i, j = shadows.path(shadows.costs(ref, text, "bands"))
    old = np.bincount(j, weights=i) / np.bincount(j)
    use = (a.confidence > 0.4) & good
    if not use.any():
        raise ValueError("Unmatched data")
    return dict(
        frames=len(good),
        used=int(use.sum()),
        active=int(good.sum()),
        source_frames=len(ref.voiced),
        agreement=float(np.mean(text.voiced[good] == ref.voiced[at[good]])),
        reliable_agreement=float(np.mean(text.voiced[use] == ref.voiced[at[use]])),
        usable=float(use.sum() / good.sum()),
        mean_weight=float(np.mean(a.confidence[good])),
        sd_quantiles_ms=(5 * np.quantile(a.ref_sd[good], [0.1, 0.5, 0.9, 0.99])).tolist(),
        discrepancy_ms=(
            5 * np.quantile(abs(old[good] - a.ref_at[good]), [0.5, 0.9, 0.99])
        ).tolist(),
    )
