"""Directed bounds on pitch change, with hard anchors and a minimax solution.

Every row x[i] - x[j] <= slack is an upper bound on the change to an
interval. All slacks are nonnegative: keeping the old pronunciation is
feasible. Time order and lexical order can be different graphs.
"""

from __future__ import annotations
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
import numpy as np


@dataclass(frozen=True)
class Limits:
    n: int
    i: np.ndarray
    j: np.ndarray
    slack: np.ndarray

    def __post_init__(self):
        if (
            type(self.n) is not int
            or self.n < 1
            or self.i.dtype.kind not in "ui"
            or self.j.dtype.kind not in "ui"
            or self.i.shape != self.j.shape
            or self.i.ndim != 1
            or self.i.shape != self.slack.shape
            or not np.isfinite(self.slack).all()
            or np.any(self.slack < 0.0)
            or any(np.any((s < 0) | (s >= self.n)) for s in (self.i, self.j))
        ):
            raise ValueError("Inconsistent pitch bounds")

    def flip(self):
        return Limits(self.n, self.j, self.i, self.slack)

    def violation(self, x):
        return float(np.max(x[self.i] - x[self.j] - self.slack, initial=0.0))

    def minorant(self, z):
        """Largest feasible vector below z. Multi-source reverse Dijkstra."""
        if np.shape(z) != (self.n,) or not np.isfinite(z).all():
            raise ValueError("Bad pitch target")
        start = [[] for _ in range(self.n)]
        for a, b, s in zip(self.i.tolist(), self.j.tolist(), self.slack.tolist(), strict=True):
            start[b].append((a, s))
        x = np.array(z, dtype=float).tolist()
        queue = [(d, k) for k, d in enumerate(x)]
        heapify(queue)
        while queue:
            d, k = heappop(queue)
            if d > x[k]:
                continue
            for j, w in start[k]:
                v = d + w
                if v < x[j]:
                    x[j] = v
                    heappush(queue, (v, j))
        return np.array(x)

    def majorant(self, z):
        return -self.flip().minorant(-np.asarray(z))

    def minimax(self, z, lower, upper):
        """Minimize maximum absolute error with simultaneous interval bounds.

        Feasible vectors are closed under min and max. Without bounds the
        midpoint of the two envelopes attains half the largest violation
        over all paths. Clip it between the envelopes of the hard bounds;
        displacement to each such envelope is also necessary.
        """
        z = np.asarray(z, float)
        lo = self.majorant(lower)
        hi = self.minorant(upper)
        if np.any(lo > hi + 1e-9):
            raise ValueError("Infeasible pitch anchors")
        floor = self.minorant(z)
        ceil = self.majorant(z)
        out = np.clip(0.5 * (floor + ceil), lo, hi)
        bound = max(
            float(np.max(z - floor)) * 0.5, float(np.max(lo - z)), float(np.max(z - hi)), 0.0
        )
        if self.violation(out) > 1e-8 or abs(np.max(abs(out - z)) - bound) > 1e-8:
            raise ValueError("Inexact pitch envelope")
        return out, bound


def mandarin(previous, lexical, voice, spans, tones, *, step=0.62, retain=0.70):
    """Limit time derivatives and preserve the ordering of lexical pitch."""
    previous = np.asarray(previous, float)
    lexical = np.asarray(lexical, float)
    if (
        not 0.0 < step <= 3.0
        or not 0.0 <= retain <= 1.0
        or previous.shape != lexical.shape
        or voice.shape != previous.shape
    ):
        raise ValueError("Incompatible pitch tracks")
    k = np.flatnonzero(voice[1:] & voice[:-1])
    diff = previous[k + 1] - previous[k]
    margin = np.maximum(abs(diff), step)
    a, b, s = [k, k + 1], [k + 1, k], [margin + diff, margin - diff]
    for (_, u, w), tone in zip(spans, tones, strict=True):
        if tone not in (1, 2, 3, 4):
            continue
        ids = np.flatnonzero(voice[u:w]) + u
        if len(ids) < 2:
            continue
        ix = ids[np.argsort(lexical[ids], kind="stable")]
        slack = np.diff(previous[ix] - retain * lexical[ix])
        if np.min(slack) < -1.0e-6:
            raise ValueError("Infeasible starting pronunciation")
        a.append(ix[:-1])
        b.append(ix[1:])
        s.append(np.maximum(slack, 0.0))
        same = (np.diff(lexical[ix]) == 0.0) & (abs(slack) <= 1.0e-8)
        if same.any():
            a.append(ix[1:][same])
            b.append(ix[:-1][same])
            s.append(np.zeros(int(same.sum())))
    return Limits(len(voice), np.concatenate(a), np.concatenate(b), np.concatenate(s))
