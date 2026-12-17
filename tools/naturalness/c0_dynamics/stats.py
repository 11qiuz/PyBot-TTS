"""Equal weight for each of these speakers; sample sentences within speaker."""

from __future__ import annotations

from functools import lru_cache
import numpy as np

from .corpus import SPEAKERS

REPEATS = 10000


@lru_cache(maxsize=32)
def bootstrap(sizes):
    rng = np.random.default_rng(16122026)
    weights = []
    for n in sizes:
        weights.append(rng.multinomial(n, np.ones(n) / n, size=REPEATS) / n)
    return np.column_stack(weights) / len(sizes)


def summarize(by_speaker, *, primary=False):
    """Estimate only for represented speakers. No independence assumption for frames."""
    ordered = {
        s: np.asarray(by_speaker[s], float)
        for s in SPEAKERS
        if s in by_speaker and len(by_speaker[s])
    }
    if not ordered or set(by_speaker) - set(SPEAKERS):
        raise ValueError("Invalid speaker strata")
    counts = tuple(map(len, ordered.values()))
    vec = np.concatenate(list(ordered.values()), axis=0)
    if vec.ndim != 1 or not np.isfinite(vec).all():
        raise ValueError("Expected scalar finite sentence-level contrasts")
    means = {s: float(a.mean()) for s, a in ordered.items()}
    tail = 0.0125 if primary else 0.025
    lo, hi = np.quantile(bootstrap(counts) @ vec, [tail, 1 - tail])
    return dict(
        mean=float(np.mean(list(means.values()))),
        lo=float(lo),
        hi=float(hi),
        coverage=1.0 - 2 * tail,
        sentences=len(vec),
        positive=int((vec > 0).sum()),
        speakers=len(means),
        by_speaker=means,
    )
