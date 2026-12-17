"""Text is the sampling unit. Never use speaker scores to choose a take."""

from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy.stats import t

REPS = 10000
SEED = 85002


def stat(values):
    v = np.asarray(values, float)
    return dict(
        mean=float(np.mean(v)),
        sd=float(np.std(v, ddof=1)) if len(v) > 1 else None,
        p05=float(np.percentile(v, 5)),
        median=float(np.median(v)),
        p95=float(np.percentile(v, 95)),
    )


def distribution(x):
    # Resample texts, excluding no observed text from the reported point estimate.
    return [float(q) for q in np.percentile(x, [2.5, 97.5])]


def unit_vectors(v):
    x = np.asarray(v, dtype=np.float64)
    if (
        x.ndim != 2
        or not len(x)
        or not np.isfinite(x).all()
        or not np.allclose(np.linalg.norm(x, axis=1), 1.0, rtol=0, atol=1.0e-6)
    ):
        raise ValueError("Expected complete normalized observations")
    return x


def stability(v):
    x = unit_vectors(v)
    n = len(x)
    if n < 2:
        return {}
    G = x @ x.T
    dist = G[np.triu_indices(n, 1)]
    desc = stat(dist)
    # U-statistic identity using the squared sum of the utterance vectors.
    fast = (np.sum(x.sum(axis=0) ** 2) - np.sum(x * x)) / (n * (n - 1))
    if not np.isclose(fast, desc["mean"], rtol=1.0e-10, atol=1.0e-12):
        raise ValueError("Pairing disagreement")
    return dict(count=len(dist), **desc)


def leave(v):
    x = unit_vectors(v)
    n = len(x)
    if n < 3:
        raise ValueError("Insufficient text clusters")
    s = x @ x.sum(axis=0) - np.sum(x * x, axis=1)
    return (s.sum() - 2 * s) / ((n - 1) * (n - 2))


def compare_stability(a, b):
    if len(a) != len(b) or len(a) < 3:
        raise ValueError("Missing paired texts")
    n = len(a)
    diff = leave(b) - leave(a)
    point = float(diff.mean())
    se = float(np.sqrt((n - 1) / n * np.sum((diff - point) ** 2)))
    delta = float(t.ppf(0.975, df=n - 1)) * se
    return dict(delta=point, se=se, interval=[point - delta, point + delta])


@lru_cache(maxsize=5)
def weights(n):
    if not 2 <= n <= 2000:
        raise ValueError("Text bootstrap size")
    # Every column is a paired observation, including the original CER denominators.
    rng = np.random.default_rng([SEED, n])
    w = rng.multinomial(n, np.full(n, 1.0 / n), size=REPS).astype(float)
    w.setflags(write=False)
    return w


def means(d):
    x = np.asarray(d, dtype=np.float64)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected one value per sentence")
    n = len(x)
    return dict(
        delta=float(x.mean()),
        interval=distribution(weights(n) @ x / n) if n > 1 else None,
        positive=int(np.sum(x > 1.0e-10)),
        negative=int(np.sum(x < -1.0e-10)),
        same=int(np.sum(abs(x) <= 1.0e-10)),
    )


def cer(items):
    e = sum(r["edits"] for r in items)
    n = sum(r["n"] for r in items)
    if n <= 0:
        raise ValueError("Empty transcript")
    return dict(edits=e, n=n, rate=100 * e / n)


def change(a, b):
    if (
        not a
        or [r["uid"] for r in a] != [r["uid"] for r in b]
        or any(left["n"] != r["n"] or left["sp"] != r["sp"] for left, r in zip(a, b, strict=True))
    ):
        raise ValueError("Unpaired transcripts")
    d = np.array([r["edits"] - left["edits"] for left, r in zip(a, b, strict=True)], float)
    n = np.array([z["n"] for z in a], float)
    ci = None
    if len(a) > 1:
        counts = weights(len(d))
        ci = distribution(100 * (counts @ d) / (counts @ n))
    return dict(
        delta=float(100 * d.sum() / n.sum()),
        interval=ci,
        more=int(np.sum(d > 0)),
        fewer=int(np.sum(d < 0)),
        same=int(np.sum(d == 0)),
    )
