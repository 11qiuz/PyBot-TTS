"""Five-clip registration. Evidence."""

from __future__ import annotations


from lab import *

from atlas import Atlas

from dataclasses import replace

def calibrate(m, x, labels, select):
    """Regularized Fisher directions, borrowing class centroids for rare phones."""
    ix = m.label(labels)
    ok = select & (ix >= 0)
    z = x[ok]
    tags = ix[ok]
    offset = np.mean(z - m.averages[tags], axis=0)
    mu0 = m.averages + offset
    n = len(mu0)
    centers = np.zeros_like(mu0)
    np.add.at(centers, tags, z)
    counts = np.bincount(tags, minlength=n)
    prior = 15.0
    mu = (centers + prior * mu0) / (counts[:, None] + prior)
    C = z - mu[tags]
    cov = C.T @ C / len(C)
    diag = cov.diagonal()
    cov += np.diag((0.21 + min(0.85, 240.0 / len(z))) * (diag + 0.31 * np.mean(diag)))
    mean = z.mean(0)
    w = np.linalg.solve(cov, (mu - mean).T).T
    w *= np.sqrt((12.0 + counts) / (31.0 + counts))[:, None]
    bias = -0.5 * ((mu + mean) * w).sum(axis=1)
    native = replace(m, intercept=bias, beta=w, mean=mean, averages=mu)
    neutral = replace(m, intercept=m.intercept - m.beta @ offset, mean=m.mean + offset, averages=mu0)
    return (native, neutral)

def margin(m, features, label):
    score = m.predict(features)
    idx = m.label(label)
    true = score[np.arange(len(score)), idx]
    score[np.arange(len(score)), idx] = -np.inf
    return np.where(idx >= 0, true - score.max(axis=1), 0.0)

class ClearAtlas(Atlas):
    pass
