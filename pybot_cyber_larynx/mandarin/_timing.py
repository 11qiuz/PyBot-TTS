"""Map syllable boundaries onto a new, monotonically warped control timeline."""

from __future__ import annotations

import numpy as np


def _matching_edges(before, after, start, stop):
    """Match rising and falling voicing edges, tolerating lost weak syllables.

    An insertion or deletion costs one. Matching different types costs four,
    so a rising edge never locks to a falling edge. For very long scripts
    retain the overall time ratio instead of building a large distance table.
    """
    n, m = len(start), len(stop)
    if not n or not m:
        return (), ()
    scaled = start * (len(after) / len(before))
    if n == m and np.array_equal(before[start], after[stop]):
        if np.percentile(np.abs(stop - scaled), 98) < max(14, len(after) * 0.05):
            return start, stop
    if n * m > 512_000:
        return (), ()
    sigma = 6.0 + 0.018 * len(after)
    cost = 4.0 * (before[start, None] != after[stop])
    cost += np.square((scaled[:, None] - stop[None, :]) / sigma)
    best = np.zeros((n + 1, m + 1))
    best[0] = np.arange(m + 1)
    best[:, 0] = np.arange(n + 1)
    for i, row in enumerate(cost):
        for j, loss in enumerate(row):
            best[i + 1, j + 1] = min(best[i, j] + loss, best[i + 1, j] + 1.0, best[i, j + 1] + 1.0)
    left, right = [], []
    while n and m:
        if best[n, m] == best[n - 1, m] + 1:
            n -= 1
        elif best[n, m] == best[n, m - 1] + 1:
            m -= 1
        else:
            n -= 1
            m -= 1
            left.append(start[n])
            right.append(stop[m])
    return left[::-1], right[::-1]


def map_spans(spans, before, after):
    """Return start, rime and end frames, including the two timeline endpoints."""
    spans = np.asarray(spans, dtype=float)
    before, after = np.asarray(before, bool), np.asarray(after, bool)
    if before.ndim != 1 or after.ndim != 1 or not len(before) or not len(after):
        raise ValueError("Expected nonempty voicing tracks")
    if (
        spans.ndim != 2
        or spans.shape[1] != 3
        or not len(spans)
        or not np.isfinite(spans).all()
        or spans[0, 0] < 0
        or spans[-1, 2] > len(before)
        or np.any(np.diff(spans.ravel()) < 0)
    ):
        raise ValueError("Expected ordered syllable spans")
    start = np.flatnonzero(np.diff(before)) + 1
    stop = np.flatnonzero(np.diff(after)) + 1
    left, right = _matching_edges(before, after, start, stop)
    locations = np.interp(spans, np.r_[0, left, len(before)], np.r_[0, right, len(after)])
    return np.rint(locations).astype(np.intp)
