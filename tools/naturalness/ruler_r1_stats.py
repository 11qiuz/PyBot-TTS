"""Pure statistics for RULER-R1 (no audio, no models)."""

from __future__ import annotations

import math

import numpy as np

Z_MDE = 2.8  # z_{0.975} + z_{0.80} for a two-sided paired test at alpha=0.05 with 80% power


def spearman(x, y):
    """Spearman rank correlation with average ranks for ties."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Spearman needs two equally long sequences")

    def ranks(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        r[order] = np.arange(len(v), dtype=float)
        for value in np.unique(v):
            tie = v == value
            r[tie] = r[tie].mean()
        return r

    rx, ry = ranks(x), ranks(y)
    sx, sy = rx.std(), ry.std()
    if sx == 0 or sy == 0:
        return 0.0
    return float(np.mean((rx - rx.mean()) * (ry - ry.mean())) / (sx * sy))


def ladder_monotonicity(scores):
    """``scores``: (n_cases, n_levels) with level 0 the most natural.  Higher score = better."""
    scores = np.asarray(scores, float)
    target = -np.arange(scores.shape[1], dtype=float)
    rhos = np.array([spearman(target, row) for row in scores])
    strict = np.all(np.diff(scores, axis=1) < 0, axis=1)
    return {"mean_rho": float(rhos.mean()), "rho": rhos.tolist(), "fully_monotone": int(strict.sum()),
            "cases": int(len(scores))}


def grouped_bootstrap(diffs, groups, n=10_000, seed=0):
    """95% interval for the mean of paired differences, resampling whole groups."""
    diffs = np.asarray(diffs, float)
    groups = np.asarray(groups)
    labels = np.unique(groups)
    members = [diffs[groups == g] for g in labels]
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(labels), size=(n, len(labels)))
    sums = np.array([m.sum() for m in members])
    counts = np.array([len(m) for m in members])
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(diffs.mean()), float(lo), float(hi)


def wilson(successes, total, z=1.959963984540054):
    if total == 0:
        return float("nan"), float("nan")
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return centre - half, centre + half


def mde(sigma_diff, n):
    """Smallest mean paired difference detectable on ``n`` sentences (alpha=0.05, power 0.8)."""
    return Z_MDE * float(sigma_diff) / math.sqrt(n)


def seed_sigma(retest):
    """``retest``: (n_cases, n_seeds).  SD of pairwise seed-to-seed differences, pooled over pairs."""
    retest = np.asarray(retest, float)
    k = retest.shape[1]
    diffs = [retest[:, i] - retest[:, j] for i in range(k) for j in range(i + 1, k)]
    return float(np.std(np.concatenate(diffs), ddof=1))


def binomial_threshold(n, alpha=0.05):
    """Smallest k such that a one-sided binomial test of k/n against 0.5 has p < alpha."""
    total = 0.0
    for k in range(n, -1, -1):
        total += math.comb(n, k) / 2 ** n
        if total >= alpha:
            return k + 1
    return 0
