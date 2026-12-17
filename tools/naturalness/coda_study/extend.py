"""Counterfactual support for the end of an existing planned voiced run."""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from ..articulation_study import bend
from ..c0_dynamics.control import DB
from ..register_study import cadence, legato, coherent
from ..harmonic_study import mixture as mix


@dataclass(frozen=True)
class Tail:
    frames: np.ndarray
    pitch: np.ndarray
    bap: np.ndarray
    prior: int
    rime: int


def mapping(dt, voiced, scale=None):
    idx = np.rint(bend.project(dt, voiced)).astype(int)
    if scale is not None:
        idx = idx[np.rint(cadence.grid(scale, voiced)).astype(int)]
    return idx


def locate(t, k, meta, p, early_f0):
    """Visit only frames cut at release, contiguous with the last voiced part."""
    c = t.src.control
    _, a, b = t.spans[k]
    ix = np.flatnonzero(c.voiced[a:b]) + a
    keys = {j: i for i, j in enumerate(meta["cut"])}
    if len(ix) < 4 or not keys:
        return None
    lo = ix[-1] + 1
    hi = lo
    while hi < b and p[hi] in keys:
        hi += 1
    if hi == lo:
        return None
    target = np.arange(lo, hi)
    row = np.array([keys[p[j]] for j in target])
    if early_f0[p[ix[-1]]] <= 55.0 or np.any(c.voiced[target]):
        raise ValueError("Misaligned gate")
    off = 12 * np.log2(np.array(meta["pitch"])[row] / early_f0[p[ix[-1]]])
    pitch = c.f0_hz[ix[-1]] * np.exp2(np.clip(off, -2.0, 2.0) / 12)
    return Tail(target, pitch.clip(60, 510), np.asarray(meta["air"])[row], int(ix[-1]), int(a))


def recover(t, tail, *, amount=1.0, gain=0.0):
    """Change the H/N split and/or level, keeping the bin envelope and time fixed."""
    from pybot_singer.performance import source

    if not 0 <= amount <= 1.0 or not 0 <= gain <= 9.0:
        raise ValueError("Invalid arm")
    if tail is None or (not gain and not amount):
        return t
    z = t.src
    c = z.control.copy()
    ix = tail.frames
    a = tail.prior
    if not len(ix) or not c.voiced[a] or ix[0] != a + 1 or np.any(c.voiced[ix]):
        raise ValueError("Wrong source")
    power = mix.power(z)
    r = z
    if amount:
        c.voiced[ix] = True
        c.f0_hz[ix] = tail.pitch
        c.bap[ix] = tail.bap
        _, ap = source.spectrum(c, ix)
        # Use the continuous release BAP. Blend from current speaker into
        # this angle and taper only at the final frame.
        theta = np.arcsin(np.clip(ap, 0.0, 1.0))
        old = np.arctan2(z.magnitude_n[a], z.magnitude_h[a])
        w = np.minimum(1.0, (np.arange(len(ix)) + 0.65) / 2.0)[:, None]
        phi = old[None, :] + w * (theta - old[None, :])
        turn = amount * np.minimum(1.0, (len(ix) - np.arange(len(ix)) - 0.18) / 1.5)
        phi = np.pi / 2 - turn[:, None] * (np.pi / 2 - phi)
        energy = np.hypot(z.magnitude_h[ix], z.magnitude_n[ix])
        h, n = z.magnitude_h.copy(), z.magnitude_n.copy()
        h[ix], n[ix] = energy * np.cos(phi), energy * np.sin(phi)
        r = legato.power(replace(z, control=c, magnitude_h=h, magnitude_n=n), power)
        # Rounding outside this word is not an intervention.
        rest = np.ones(len(c.voiced), bool)
        rest[ix] = False
        r.magnitude_h[rest] = z.magnitude_h[rest]
        r.magnitude_n[rest] = z.magnitude_n[rest]
    d = np.zeros(len(c.voiced))
    if gain:
        onset = max(tail.rime, a - 4)
        # Restrict the ramp to the last contiguous voiced run of this rime.
        while onset < a and not np.all(c.voiced[onset : a + 1]):
            onset += 1
        ids = np.arange(onset, ix[-1] + 1)
        enter = np.clip((ids - onset + 0.5) / (a - onset + 1), 0, 1)
        leave = np.clip((ix[-1] + 0.5 - ids) / 2.25, 0, 1)
        d[ids] = gain * np.minimum(enter, leave)
        r = coherent.change(r, d)
    if not np.allclose(mix.power(r), power * np.exp(2 * DB * d), rtol=2.0e-7, atol=1.0e-16):
        raise ValueError("Tail energy budget")
    return replace(t, src=r)
