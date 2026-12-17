"""Signed geometry and temporal centers at syllable handoffs."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.fft import rfft
from ..c0_dynamics.control import HOP, SR
from . import loops as lp

PAIRS = dict(
    sweep=(0, 6),
    air=(0, 7),
    low=(1, 8),
    edge=(6, 8),
    body=(0, 1),
    track=(8, 9),
)
MAIN = ("sweep", "timing", "rate", "cross", "rel", "low", "multi", "wide", "path")
DELAY = 18


def labels():
    return [
        a + "_" + b
        for a, b in zip(np.array(lp.LABELS)[lp.LEFT], np.array(lp.LABELS)[lp.RIGHT], strict=True)
    ]


def pair(i, j):
    return np.flatnonzero((lp.LEFT == i) & (lp.RIGHT == j)).item()


def center(d, z):
    w = np.maximum(0.0, 1.0 - (d / 90.0) ** 8) * np.power(10.0, 0.60 * z)
    return (w @ d) / w.sum(axis=1)


def timing(x, a, b):
    t = np.arange(-DELAY, DELAY + 1)
    peak = np.array(
        [i + np.argmax(x[i : j + 1, 6] - x[i : j + 1, 0]) for i, j in zip(a, b, strict=True)]
    )
    z = x[(peak[:, None] + t).clip(0, len(x) - 1)]
    d = t * 5.0
    return center(d, z[:, :, 6]) - center(d, -z[:, :, 0])


def precise(y, span, w, real=False):
    """An independent 1 ms grid centered at each planned onset midpoint.

    Measure the lag over a fixed window with a light taper. No peak search.
    """
    j = syllables(w)
    tick = HOP * 0.5 * (span[j, 0] + span[j, 1]) + (0.0 if real else HOP / 2)
    n = 888
    t = np.arange(-90, 91)
    offsets = np.rint(tick[:, None] + t * (SR / 1000.0)).astype(int).clip(0, len(y) - 1)
    z = np.pad(y, n // 2)
    f = np.fft.rfftfreq(2048, 1 / SR)
    bands = np.searchsorted(f, [45.0, 235.0, 3530.0, 5860.0])
    amp = []
    for k in offsets:
        p = abs(rfft(z[k[:, None] + np.arange(n)] * np.hanning(n), n=2048)) ** 2
        e = np.add.reduceat(p, bands, axis=1)[:, [0, 2]]
        amp.append(e)
    out = np.array(amp)
    db = np.log10(out / out.max(axis=(1, 2), keepdims=True).clip(1.0e-20) + 10**-4.8)
    return center(t, db[:, :, 1]) - center(t, -db[:, :, 0])


def syllables(w):
    pre, _ = lp.coherent.numbering(w)
    return np.flatnonzero((lp.family(w) == "sibilant") & (pre > 0))


@dataclass(frozen=True)
class Events:
    values: dict
    length: np.ndarray
    period: np.ndarray


def observations(w, reading):
    x = reading.curve
    ix, at = lp.runs(w, reading.span, len(x))
    j = syllables(w)
    if not len(j) or not np.isin(j - 1, ix).all():
        raise ValueError("No eligible transitions")
    a, b = at[j - 1], at[j]
    area, length, chord = lp.segments(x, a, b)
    values = {k: area[:, pair(*v)] for k, v in PAIRS.items()}
    range2 = []
    for lo, hi in zip(a, b, strict=True):
        p = x[lo : hi + 1]
        range2.append(np.ptp(p, axis=0))
    ranges = np.vstack(range2)
    scale = ranges[:, lp.LEFT] * ranges[:, lp.RIGHT] + 0.045
    values.update(
        rel=values["sweep"] / scale[:, pair(0, 6)],
        cross=area[:, (lp.LEFT < 2) & (lp.RIGHT >= 5) & (lp.RIGHT < 8)].mean(1),
        timing=timing(x, a, b),
        path=length,
        chord=np.linalg.norm(chord, axis=1),
        peak=ranges[:, 6],
        dip=ranges[:, 0],
        multi=area,
        wide=area / scale,
    )
    return Events(values, 5.0 * (b - a), j)


def line(w, y, n, span, real=False, other=False):
    z = lp.Reading(lp.observe(y, n, real, other), span)
    e = observations(w, z)
    if not other:
        e.values["rate"] = precise(y, span, w, real)
    return e


def scores(a, b):
    """Clock-independent area plus separate raw duration and co-timing endpoints."""
    if not np.array_equal(a.period, b.period):
        raise ValueError("Unmatched events")
    out = dict(
        n=len(a.period), short=int(np.count_nonzero(a.length < 30)), duration=float(b.length.mean())
    )
    for name, x in a.values.items():
        y = b.values[name]
        if y.shape != x.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Invalid paired observations")
        d = y - x
        out["bias_" + name] = float(np.mean(abs(d.mean(0))))
        out["err_" + name] = float(np.mean(abs(d)))
        out["spread_" + name] = float(np.mean(abs(y.std(0) - x.std(0))))
        out["amp_" + name] = float(np.mean(abs(y)))
        if y.ndim == 1:
            out[name] = float(y.mean())
            out["goal_" + name] = float(x.mean())
            out["sd_" + name] = float(y.std())
            out["positive_" + name] = float(np.mean(y > 0))
    return out
