"""Change only very quiet internal gaps of an already computed text command."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from ..c0_dynamics.control import HOP, validate
from ..c0_dynamics.public import FIELDS
from ..register_study import pressure
from ..harmonic_study import performance as pf, mixture as m


def find(src, t):
    c = src.control
    db = pressure.db(pressure.average(m.power(src)))
    ok = (~c.voiced) & (db < np.percentile(db, 90) - 40.0)
    result = []
    for i, (a, b) in enumerate(zip(t[:-1, 2], t[1:, 0])):
        if b - a < 12:
            continue
        runs = np.flatnonzero(np.diff(np.r_[False, ok[a:b], False])).reshape(-1, 2) + a
        if len(runs):
            start, end = max(runs, key=lambda z: z[1] - z[0])
            if end - start >= 12:
                result.append((i, int(start), int(end)))
    return result


def trim(item, amount=0.54):
    if not 0.0 <= amount <= 0.85:
        raise ValueError("Unsafe pause change")
    if amount == 0:
        return item
    src = item.src
    c = src.control
    keep = np.ones(len(c.voiced), bool)
    for _, a, b in find(src, item.spans):
        n = min(b - a - 10, round((b - a) * amount))
        j = (a + b - n) // 2
        keep[j : j + n] = False
    if np.any(c.voiced[~keep]):
        raise ValueError("Voiced interval crossed")
    if np.all(keep):
        return item
    ctrl = c.copy()
    for k in FIELDS:
        setattr(ctrl, k, getattr(c, k)[keep].copy())
    ctrl.n_samples -= HOP * int((~keep).sum())
    validate(ctrl)
    out = replace(
        src, control=ctrl, magnitude_h=src.magnitude_h[keep], magnitude_n=src.magnitude_n[keep]
    )
    times = np.searchsorted(np.flatnonzero(keep), item.spans)
    if not np.array_equal(np.diff(times, axis=1), np.diff(item.spans, axis=1)):
        raise ValueError("Changed articulation")
    return pf.Reading(out, times, item.pos[keep])
