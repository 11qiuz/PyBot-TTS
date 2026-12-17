"""Move the availability of periodic excitation in time without lifting output power.

Transfers are local to one clause. Convert energy fractions after the pulse,
harmonic sampling and high-pass model back into gains on the two sources.
Only real-valued magnitude controls are used. A low pitch or a long vowel
does not by itself trigger a change.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from scipy.special import expit
from ..register_study import channels
from . import probe

MODES = ("carry", "free", "matched", "even", "edge", "donor")
BALANCED = ("carry", "even", "edge")


@dataclass(frozen=True)
class Loan:
    # All three vectors are fractions of each frame's radiated energy.
    add: np.ndarray
    cost: np.ndarray
    free: np.ndarray
    groups: tuple


def occupies(f):
    """A shoulder of one to two local cycles. Preserve the trailing release."""
    cycles = 0.005 * f
    total = np.sum(cycles)
    t = np.cumsum(cycles) - 0.5 * cycles
    u = t / max(total, 0.000001)
    rise = channels.fade(t / np.clip(0.21 * total, 0.85, 2.1))
    last = channels.fade((total - t) / np.clip(0.36 * total, 1.45, 3.75))
    return rise * last * (1.0 - 0.16 * channels.fade((u - 0.46) / 0.34))


def pieces(words):
    i = 0
    for j, w in enumerate(words):
        if w["punctuation"] or j == len(words) - 1:
            yield i, j + 1
            i = j + 1


def available(src, spans, r):
    c = src.control
    gate = np.zeros_like(r)
    for _, b, e in spans:
        ids = np.flatnonzero(c.voiced[b:e]) + b
        # Do not treat disconnected V regions as one continuous vowel.
        for part in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1):
            if len(part) >= 4:
                gate[part] = occupies(c.f0_hz[part])
    return gate


def allocation(src, spans, words, method, *, strength=1.0, enabled=None):
    if method not in MODES or not 0 <= strength <= 1.0:
        raise ValueError("Invalid transfer")
    if len(spans) != len(words) or (enabled is not None and len(enabled) != len(words)):
        raise ValueError("Bad phrase clock")
    h, n, w = probe.shares(src)
    r = np.divide(h, w, out=np.zeros_like(h), where=w > 1e-16).clip(0.0, 1.0)
    gate = available(src, spans, r)
    add, cost, free = np.zeros((3, len(w)))
    groups = []
    for first, stop in pieces(words):
        if enabled is not None and not any(enabled[first:stop]):
            continue
        i = int(spans[first, 0])
        j = int(spans[stop - 1, 2])
        if j <= i:
            continue
        s = slice(i, j)
        last_two = np.arange(i, j) >= spans[max(first, stop - 2), 1]
        # Disjoint donor and recipient ranges. No change to attacks, gaps or
        # unvoiced material. Cap increases to each source separately.
        v = r[s]
        z = gate[s]
        amount = np.minimum(0.79 - v, 6.8 * v).clip(min=0.0)
        cap = amount * last_two * (z > 0.0)
        budget = (
            np.minimum.reduce([v - 0.79, 1.4 * (1.0 - v), np.full_like(v, 0.12)]).clip(min=0.0)
            * z
        )
        ask = cap * z
        a = float(w[s] @ ask)
        b = float(w[s] @ budget)
        d = min(a, b) * strength
        free[s] = ask * strength
        if d > 1e-20:
            cost[s] = budget * (d / b)
            if method == "even":
                add[s] = cap * (d / (w[s] @ cap))
            elif method == "edge":
                # Same capacity, positive dose and donor. Prefer the
                # opposite moments using a scalar Lagrange multiplier.
                lo, hi = -62.0, 62.0
                for _ in range(64):
                    mid = 0.5 * (lo + hi)
                    if (w[s] @ (cap * expit(mid - 9.0 * z))) < d:
                        lo = mid
                    else:
                        hi = mid
                add[s] = cap * expit(0.5 * (lo + hi) - 9.0 * z)
            else:
                add[s] = ask * (d / a)
            if abs(w[s] @ (add[s] - cost[s])) > max(1e-16, d * 1e-9):
                raise ValueError("Budget not balanced")
        groups.append((i, j, float(w[s].sum()), a, b, d))
    return Loan(add, cost, free, tuple(groups))


def apply(src, delta):
    if delta.shape != src.control.voiced.shape or not np.isfinite(delta).all():
        raise ValueError("Bad periodic allocation")
    if not np.any(delta):
        return src
    h, n, w = probe.shares(src)
    ix = np.flatnonzero(delta)
    if np.any(~src.control.voiced[ix]) or np.min(h[ix]) <= 0 or np.min(n[ix]) <= 0:
        raise ValueError("No active source pair")
    a = w[ix] * delta[ix]
    ph = 1.0 + a / h[ix]
    pn = 1.0 - a / n[ix]
    if min(ph.min(), pn.min()) < 0.19 or max(ph.max(), pn.max()) > 7.81:
        raise ValueError("Large source transfer")
    x = src.magnitude_h.copy()
    y = src.magnitude_n.copy()
    x[ix] *= np.sqrt(ph[:, None])
    y[ix] *= np.sqrt(pn[:, None])
    q = replace(src, magnitude_h=x, magnitude_n=y)
    u, v, total = probe.shares(q)
    for first, second in ((total, w), (u, h + w * delta), (v, n - w * delta)):
        if not np.allclose(first, second, rtol=1e-7, atol=2e-15):
            raise ValueError("Source energy drift")
    return q


def route(src, spans, words, method="carry", *, strength=1.0, enabled=None):
    q = allocation(src, spans, words, method, strength=strength, enabled=enabled)
    if method == "free":
        shift = q.free
    elif method == "matched":
        shift = q.add
    elif method == "donor":
        shift = -q.cost
    else:
        shift = q.add - q.cost
    return apply(src, shift), q
