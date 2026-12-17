"""Distinguish analysis state, a bounded missing pulse train and an acoustic valley."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from . import loops, cadence

TYPES = ("sonorant", "vowel", "stop")


@dataclass(frozen=True)
class Drop:
    index: int
    first: int
    end: int
    family: str
    left: int
    right: int


def classify(w, t, v):
    """Strictly bracketed within one pair of adjacent rime midpoints."""
    steps, mark = loops.runs(w, t, len(v))
    fam = loops.family(w)
    out = []
    for i in steps:
        lo, h = mark[i], mark[i + 1]
        j = i + 1
        if h - lo < 6 or fam[j] not in TYPES:
            continue
        z = cadence.runs(~v[lo:h]) + lo
        if len(z) != 1:
            continue
        a, b = z[0]
        if a - lo < 3 or h - b < 3 or not (2 <= b - a <= 17):
            continue
        if b < t[j, 0] - 4 or a > t[j, 1] + 7:
            continue
        out.append(Drop(int(j), int(a), int(b), str(fam[j]), int(lo), int(h)))
    return out


def features(x, lo, h):
    u = x[lo : h + 1]
    if h - lo < 3 or not np.isfinite(u).all():
        raise ValueError("No joint gesture")
    v = u[:, 8] * 10.0
    bottom = u[:, 0] * 10.0
    repeat = u[:, 9] / 3.3

    def valley(a):
        lo = np.maximum.accumulate(a)
        hi = np.maximum.accumulate(a[::-1])[::-1]
        return float(np.max(np.minimum(lo, hi) - a))

    def jump(a):
        return float(np.max(np.abs(a[2:] - a[:-2])))

    low = (10.0 ** u[:, :2] - 10**-4.8).clip(0.0).sum(1)
    shelf = 10 * np.log10(low + 10**-4.8)
    return dict(
        total=float(np.min(v)),
        bass=float(np.min(bottom)),
        low=float(np.min(shelf)),
        cycle=float(np.min(repeat)),
        voice=float(np.mean(repeat)),
        valley=valley(v),
        drop=valley(bottom),
        width=valley(shelf),
        notch=valley(repeat),
        edge=jump(v),
        edge_low=jump(shelf),
        edge_cycle=jump(repeat),
        energy=float(v.mean()),
        fast=float(np.max(np.sqrt(np.mean(np.diff(10 * u[:, :8], axis=0) ** 2, axis=1)))),
    )


def describe(x, v, lo, h):
    gaps = cadence.runs(~v[lo:h])
    size = max((int(b - a) for a, b in gaps), default=0)
    return dict(
        **features(x, lo, h),
        duration=float(5 * (h - lo)),
        gap=float(5 * size),
        present=int(size > 0),
        long=int(size >= 5),
        off=float((~v[lo:h]).mean()),
    )


def compare(goal, obs):
    return {key: abs(v - goal[key]) for key, v in obs.items()}
