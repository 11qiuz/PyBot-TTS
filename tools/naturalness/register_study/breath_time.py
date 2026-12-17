"""Redistribute the artificial dilation of quiet intervals at unpunctuated breaks."""

from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import level, DB
from . import lingual, retime, cadence, channels

MODES = ("old", "other", "after")


def candidates(c, w, b, base):
    db = level(c.log_env) / DB
    db -= np.percentile(db, 92)
    for lo, hi in cadence.runs((db < -30) & ~c.voiced):
        if hi - lo < 22 or np.sum(np.maximum(0.0, base[lo:hi] - 1.0)) < 0.5:
            continue
        # Limit changes to silences overlapping a weak planned break. Ends and punctuation are protected.
        j = int(np.searchsorted(b[:, 2], (lo + hi) * 0.5))
        options = [i for i in (j - 1, j) if i >= 0 and i + 1 < len(w)]
        if not options:
            continue
        i = min(options, key=lambda t: abs((b[t, 2] + b[t + 1, 0]) - (lo + hi)))
        if w[i]["punctuation"] or w[i]["pause"] < 35 or hi < b[i, 2] or lo > b[i + 1, 0]:
            continue
        last = i + 1
        while last + 1 < len(w) and w[last]["pause"] < 35:
            last += 1
        if last - i < 3:
            continue
        yield i, last, lo, hi


def transfer(c, w, b, base, indices):
    # The expansion of each rime is bounded by the distance to its R5.2 time.
    weight = np.zeros_like(base)
    for j in indices:
        lo, m, hi = b[j]
        if hi <= m:
            continue
        size = np.sum(base[lo:hi])
        want = 0.21 + 0.79 * channels.fade((40.0 - size) / 14.0)
        if w[j]["light"]:
            want *= 0.47
        weight[m:hi] = want
    return gaussian_filter1d(weight, 1.45, mode="nearest") * c.voiced * (weight > 0)


def pour(available, cap, weight):
    # Weighted water filling with an exact scalar budget.
    high = float(np.max(np.divide(cap, weight, out=np.zeros_like(weight), where=weight > 0)))
    low = 0.0
    for _ in range(52):
        m = (low + high) / 2
        if np.minimum(cap, m * weight).sum() < available:
            low = m
        else:
            high = m
    return np.minimum(cap, 0.5 * (low + high) * weight)


def plan(c, w, b, mode="after"):
    if mode not in MODES:
        raise ValueError("Unknown break experiment")
    base = lingual.base_clock(c)
    z = base.copy()
    cases = []
    for i, last, lo, hi in candidates(c, w, b, base):
        freed = (base[lo:hi] - 1.0).clip(min=0)
        cap = (1.0 - z).clip(min=0)
        inner = transfer(c, w, b, base, range(i + 1, last + 1))
        outside = transfer(c, w, b, base, [j for j in range(len(w)) if j <= i or j > last])
        amount = min(float(freed.sum()), float(cap[inner > 0].sum()))
        if mode != "old" and amount > 0:
            chosen = inner if mode == "after" else outside
            if cap[chosen > 0].sum() + 1e-8 < amount:
                chosen = inner + outside
            increase = pour(amount, cap, chosen)
            if abs(increase.sum() - amount) > 1e-7:
                raise ValueError("Unpaid time")
            z[lo:hi] -= amount / freed.sum() * freed
            z += increase
        cases.append(
            dict(
                before=i,
                last=last,
                left=int(lo),
                right=int(hi),
                budget_ms=amount * 5.0,
                quiet_ms=float(z[lo:hi].sum() * 5.0),
            )
        )
    if abs(z.sum() - base.sum()) > 1.0e-7:
        raise ValueError("Sentence length changed")
    return z, cases


def place(c, w, b, mode="after"):
    scale, info = plan(c, w, b, mode)
    return retime.apply(c, scale), lingual.project(b, c, scale), info
