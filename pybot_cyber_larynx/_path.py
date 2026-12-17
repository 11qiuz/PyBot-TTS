"""Match color trajectories without carrying samples or phase into a reading.

The search sees a short mel-band neighborhood, F0 and pressure. The output
is a sequence of *control* indices. A second, banded solve lets timbre vary
more slowly than articulation, especially across jumps in enrollment time.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.spatial.distance import cdist

from ._contour import warp

_GRID = 710.0 * np.expm1(np.linspace(np.log1p(100 / 710), np.log1p(10150 / 710), 58))
_PLACE = np.interp(
    _GRID,
    [0, 140, 440, 770, 1550, 2250, 3000, 4300, 5600, 9500, 12000],
    [0.32, 0.47, 1.38, 1.5, 1.51, 1.25, 1.0, 0.74, 0.58, 0.46, 0.28],
)


def standard(x):
    return ((x - np.median(x)) / (np.std(x) + 0.001)).clip(-2.8, 2.8)


def continuous(x, frames, sigma):
    """Low-pass on each voiced interval. Do not fill stops or pauses."""
    out = x.copy()
    edges = np.r_[0, np.flatnonzero(np.diff(frames) > 1) + 1, len(frames)]
    for a, b in zip(edges, edges[1:]):
        if b - a > 1:
            out[a:b] = smooth(x[a:b], min(sigma, b - a), axis=0, mode="nearest")
    return out


def _features(env, level, st, frames):
    def normalize(x):
        return (x - x.mean(0)) / (0.25 + 0.75 * (x.std(0) + 0.001))

    bands = warp(smooth(env, 1.33, axis=1, mode="nearest", truncate=3.35), _GRID)
    peaks = bands - 0.78 * smooth(bands, 6.5, axis=1, mode="nearest", truncate=3.35)
    spec = normalize(peaks) * _PLACE * 0.72 + 0.28 * normalize(bands)
    x = np.column_stack([spec, 1.45 * standard(level), 1.45 * standard(st)])
    # A neighbor separated by silence is not part of this movement.
    i = np.arange(len(frames))
    a = np.maximum(0, i - 4)
    b = np.minimum(len(frames) - 1, i + 4)
    a = np.where(frames - frames[a] == i - a, a, i)
    b = np.where(frames[b] - frames == b - i, b, i)
    return np.column_stack([x, 0.42 * x[a], 0.42 * x[b]]).astype(np.float32), bands


def _shortlist(query, bank):
    """Stay bounded in utterance length times reference length.

    Keep a few states reachable from neighboring frames in addition to the
    nearest individual matches. Materialize only a small tile of distances
    during the two passes, including the temporary arrays used by partition.
    """
    n, m = len(query), len(bank)
    width = min(36, m)
    block = max(1, min(n, 2_000_000 // m))
    rank = min(m - 1, 25)
    top = np.empty((n, width), np.int32)
    near = np.empty((n, min(10, width)), np.int32)
    scales = np.empty(n, np.float32)
    sq = np.sum(bank * bank, axis=1)

    def tiles():
        for first in range(0, n, block):
            part = slice(first, first + block)
            a = query[part]
            dist = (a * a).sum(1, keepdims=True) - 2 * a @ bank.T + sq
            dist -= dist.min(axis=1, keepdims=True)
            yield part, dist

    for part, dist in tiles():
        best = np.argpartition(dist, width - 1, axis=1)[:, :width]
        top[part] = best
        costs = np.take_along_axis(dist, best, axis=1)
        order = costs.argsort(axis=1)
        near[part] = np.take_along_axis(best, order[:, : near.shape[1]], axis=1)
        scales[part] = np.take_along_axis(costs, order[:, rank : rank + 1], axis=1)[:, 0]
    scale = max(0.001, float(np.median(scales)))
    i = np.arange(n)
    paths = [top] + [(near[(i - r).clip(0, n - 1)] + r).clip(0, m - 1) for r in (-4, -2, -1, 1, 2, 4)]
    states = np.column_stack(paths)
    loss = np.empty(states.shape, float)
    for part, dist in tiles():
        loss[part] = np.take_along_axis(dist, states[part], axis=1) / scale
    return states, loss


def _decode(states, loss, frames, source, times, target):
    n, width = states.shape
    back = np.empty(states.shape, dtype=np.int32)
    cost = loss[0]
    cols = np.arange(width)
    velocity = np.diff(source, axis=0)
    for i in range(1, n):
        if frames[i] != frames[i - 1] + 1:
            back[i] = cost.argmin()
            cost = loss[i]
            continue
        left, right = states[i - 1], states[i]
        delta = times[right][None, :] - times[left][:, None]
        expected = target[left] + 0.71 * velocity[i - 1]
        diff = cdist(expected, target[right], "sqeuclidean") / target.shape[1]
        jump = 2.5 + 0.90 * 1.8 * np.sqrt(diff) + 0.9 * np.maximum(diff - 0.19, 0.0)
        step = np.where(delta == 1, 0.0, np.where(delta == 0, 0.30, 0.32)) + 0.44 * np.sqrt(diff)
        total = np.where((delta < 0) | (delta > 2), jump, step) + cost[:, None]
        back[i] = total.argmin(axis=0)
        cost = loss[i] + total[back[i], cols]
    path = np.empty(n, np.int32)
    best = cost.argmin()
    for i in range(n - 1, -1, -1):
        path[i] = states[i, best]
        if i:
            best = back[i, best]
    return path


def select_path(env, level, pitch, frames, ref, ref_level, ref_pitch, times):
    """Return the chosen color indices and derivative penalties for their joins."""
    q, x = _features(env, level, pitch, frames)
    k, y = _features(ref, ref_level, ref_pitch, times)
    states, loss = _shortlist(q, k)
    source = np.column_stack([x[:, ::2], np.zeros((len(frames), 2))])
    target = np.column_stack([y[:, ::2], 1.25 * standard(ref_level), 1.95 * standard(ref_pitch)])
    path = _decode(states, loss, frames, source, times, target)
    advance = np.diff(times[path])
    cuts = np.diff(frames) > 1
    joins = ((advance < 0) | (advance > 2)) & ~cuts
    first = 1.0 + 5.0 * joins
    second = 1.0 + 4.0 * (joins[1:] | joins[:-1])
    first[cuts] = 0.0
    second[cuts[1:] | cuts[:-1]] = 0.0
    return path, first, second


def trajectory(target, guide, velocity, acceleration):
    """Minimize squared error plus first and second differences of the offset.

    The system for the offset is I + D1.T V D1 + D2.T A D2. Its three
    lower diagonals cost linear space, even with many frequency channels.
    """
    n = len(target)
    if n < 3:
        return target.copy()
    band = np.zeros((3, n))
    band[0] = 1.0
    band[0, :-1] += velocity
    band[0, 1:] += velocity
    band[1, :-1] -= velocity
    band[0, :-2] += acceleration
    band[0, 1:-1] += 4 * acceleration
    band[0, 2:] += acceleration
    band[1, :-2] -= 2 * acceleration
    band[1, 1:-1] -= 2 * acceleration
    band[2, :-2] += acceleration
    return guide + solveh_banded(band, target - guide, lower=True, check_finite=False)
