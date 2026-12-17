"""Opt-in smooth register movement with a per-rime bound on lexical pitch erosion."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solveh_banded, cholesky_banded, cho_solve_banded
from scipy.optimize import isotonic_regression


@dataclass(frozen=True)
class Segment:
    ix: np.ndarray
    offset: np.ndarray
    unique: np.ndarray
    counts: np.ndarray


def limits(c, spans, tones, retain=0.70):
    if not 0.0 <= retain <= 1.0 or len(tones) != len(spans):
        raise ValueError("Invalid tone protection")
    f = np.where(c.voiced, c.f0_hz, 102.0)
    p = 12.0 * np.log2(f / 102.0)
    if not c.voiced.any():
        raise ValueError("A voiced nucleus is needed for performance")
    center = float(np.median(f[c.voiced]))
    low_hz = max(64.0, 0.56 * center)
    high_hz = min(543.0, max(179.0, 1.57 * center))
    floor = np.minimum(0.0, 12.0 * np.log2(low_hz / f)).clip(-3.8, 0.0)
    ceiling = np.maximum(0.0, 12.0 * np.log2(high_hz / f)).clip(0.0, 4.5)
    groups = []
    occupied = np.zeros_like(c.voiced)
    for (_, start, end), tone in zip(spans, tones, strict=True):
        ids = np.flatnonzero(c.voiced[start:end]) + start
        if np.any(occupied[ids]):
            raise ValueError("Overlapping rimes")
        occupied[ids] = True
        if len(ids) < 2:
            continue
        # Single feasible range per nucleus, including zero. Enabling a pitch
        # floor cannot itself compress a tone around the floor.
        floor[ids] = np.max(floor[ids])
        ceiling[ids] = np.min(ceiling[ids])
        if tone not in (1, 2, 3, 4):
            continue
        ix = ids[np.argsort(p[ids], kind="stable")]
        off = (1.0 - retain) * p[ix]
        idx = np.r_[0, np.flatnonzero(np.diff(p[ix])) + 1]
        groups.append(Segment(ix, off, idx, np.diff(np.r_[idx, len(ix)])))
    return groups, floor, ceiling


def ordered(x, groups):
    # Sort by original pitch, not by time. Monotonicity of delta+(1-r)*pitch
    # guarantees every original pitch difference keeps at least the fraction r.
    z = x.copy()
    for s in groups:
        y = x[s.ix] + s.offset
        tie = len(s.counts) != len(y)
        if tie:
            v = np.add.reduceat(y, s.unique) / s.counts
            t = np.repeat(isotonic_regression(v, weights=s.counts).x, s.counts)
        elif np.all(np.diff(y) >= 0.0):
            continue
        else:
            t = isotonic_regression(y).x
        z[s.ix] = t - s.offset
    return z


def bands(n, weight, speed, bend):
    if n < 3 or min(speed, bend) < 0 or np.min(weight) <= 0:
        raise ValueError("Invalid trajectory penalty")
    a = np.zeros((3, n))
    a[0] = weight
    a[0, :-1] += speed
    a[0, 1:] += speed
    a[1, :-1] -= speed
    a[0, :-2] += bend
    a[0, 1:-1] += 4 * bend
    a[0, 2:] += bend
    a[1, :-2] -= 2 * bend
    a[1, 1:-1] -= 2 * bend
    a[2, :-2] += bend
    return a


def constrain(c, spans, tones, desire, weight, *, retain=0.70, protect=True):
    if (
        desire.shape != c.voiced.shape
        or weight.shape != desire.shape
        or not np.isfinite(desire + weight).all()
    ):
        raise ValueError("Invalid score")
    a = bands(len(weight), weight, 2.6, 29.0)
    q = weight * desire
    raw = solveh_banded(a, q, lower=True, check_finite=False)
    groups, lo, hi = limits(c, spans, tones, retain)
    if not protect:
        return np.clip(raw, -3.8, 4.5)
    # Consensus ADMM, projecting the two constraint sets separately.
    u = ordered(raw, groups)
    z = np.clip(raw, lo, hi)
    if max(np.max(abs(u - raw)), np.max(abs(z - raw))) < 1.0e-10:
        return np.clip(u, lo, hi)
    rho = 1.8
    a[0] += 2 * rho
    factor = cholesky_banded(a, lower=True)
    d, e = np.zeros_like(u), np.zeros_like(u)
    for _ in range(80):
        x = cho_solve_banded((factor, True), q + rho * (u - d + z - e), check_finite=False)
        old = u + z
        u = ordered(x + d, groups)
        z = np.clip(x + e, lo, hi)
        d += x - u
        e += x - z
        if max(np.max(abs(u - x)), np.max(abs(z - x)), rho * np.max(abs(u + z - old))) < 0.00015:
            break
    # Bounds are common to a rime. Clipping the ordered result is feasible,
    # even at finite stopping tolerance.
    u = np.clip(u, lo, hi)
    if any(np.any(np.diff(u[s.ix] + s.offset) < -1.0e-9) for s in groups):
        raise ValueError("Tone inequality violated")
    return u
