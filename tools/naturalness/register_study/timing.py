"""Local rate constraint. Keep the R5.2 order, stop intervals, syllable windows and pauses.

Find the least total weighted change satisfying lower bounds on overlapping
three-syllable spans. Map every acoustic channel through the same clock.
"""

from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from . import lingual, retime, channels

MODES = ("old", "uniform", "local")


def windows(w, sp):
    head = 0
    for j, k in enumerate(w):
        if j + 1 < len(w) and k["pause"] < 35:
            continue
        for end in range(head + 2, j + 1):
            a, b = int(sp[end - 2, 0]), int(sp[end, 2])
            if b <= a:
                continue
            count = j - end
            final = 1.0 if j + 1 == len(w) else 0.77 if k["punctuation"] else 0.38
            yield end - 2, a, b, count, final
        head = j + 1


def constraints(w, sp, clock):
    limits = []
    for k, a, b, count, final in windows(w, sp):
        speed = clock[a:b].mean()
        # Avoid compounding the end-of-phrase pressure fade with a sudden
        # acceleration. No dependence on the actual syllable labels.
        stressed = channels.fade((0.93 - speed) / 0.115)
        close = final * np.exp(-0.5 * (max(0, count - 1) / 1.25) ** 2)
        short = channels.fade((96.0 - clock[a:b].sum()) / 25.0)
        weight = float(np.maximum(0.40 * short, close))
        wish = weight * stressed * max(0.0, 0.987 - speed) * (b - a)
        if wish > 0.02:
            limits.append((a, b, float(wish)))
    return limits


def stretch(c, base, limits):
    if not limits:
        return np.zeros_like(base)
    # Dual variables per overlapping interval. Boundary differences and
    # prefix sums avoid an intervals-by-frames matrix even on long text.
    a, b, want = (np.asarray(row) for row in zip(*limits, strict=True))
    cap = np.maximum(0.0, 1.06 - base)
    weight = 0.22 + 0.78 * gaussian_filter1d(c.voiced.astype(float), 1.7)
    n = len(base)

    def nudge(lam):
        diff = np.bincount(a, lam, minlength=n + 1) - np.bincount(b, lam, minlength=n + 1)
        d = np.maximum(0.0, np.cumsum(diff[:-1]))
        return np.minimum(cap, d * weight), d

    def loss(lam):
        x, d = nudge(lam)
        q = np.r_[0.0, np.cumsum(x)]
        return float(x @ d - 0.5 * ((x * x) / weight).sum() - want @ lam), q[b] - q[a] - want

    opt = minimize(
        loss,
        np.zeros(len(want)),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * len(want),
        options=dict(ftol=1e-14, gtol=1e-9, maxiter=800),
    )
    z = nudge(opt.x)[0]
    if np.min(loss(opt.x)[1]) < -1.0e-4:
        raise ValueError("Time constraints failed")
    return z


def curve(c, w, sp, k="local"):
    if k not in MODES:
        raise ValueError("Invalid timing intervention")
    raw = lingual.base_clock(c)
    if k == "old":
        return raw
    gain = stretch(c, raw, constraints(w, sp, raw))
    if k == "uniform":
        live = np.zeros(len(raw))
        for a, m, b in sp:
            live[a:b] = 1.0
        mass = raw * live
        gain = mass * (gain.sum() / mass.sum())
    return raw + gain


def place(c, w, b, k):
    scale = curve(c, w, b, k)
    return retime.apply(c, scale), lingual.project(b, c, scale)
