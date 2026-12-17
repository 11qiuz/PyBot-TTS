"""Paired sign swaps on level, spectral shape, pitch and noise trajectories.

Every nonzero displacement occurs equally often with either sign for each
channel. Common clock warps are physical controls, not a zero-change null.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .control import DB, HOP, compose, level, split

PAD = 16
GROUPS = {"shift": "LSX", "local": "LSFA"}
STEPS = {"shift": (1, 2, 4, 8), "local": (1, 2, 4)}
PAD_VALUE = -19.0


@dataclass(frozen=True)
class Map:
    kind: str
    names: str
    step: int
    offset: np.ndarray
    support: np.ndarray
    spans: tuple

    def signs(self):
        return ["".join(x) for x in product("+-", repeat=len(self.names))]

    def indices(self, sign):
        if sign not in ("+", "-"):
            raise ValueError("Expected a direction")
        return np.arange(len(self.offset)) + (1 if sign == "+" else -1) * self.offset


def pad(c):
    """Identical exterior silence. Sufficient for every integer shift in the protocol."""
    from exp_20_pybot_larynx.larynx.synth import LarynxControl

    return LarynxControl(
        np.pad(c.f0_hz, PAD),
        np.pad(c.voiced, PAD),
        np.pad(c.log_env, ((PAD, PAD), (0, 0)), constant_values=PAD_VALUE),
        np.pad(c.bap, ((PAD, PAD), (0, 0)), constant_values=1),
        n_samples=c.n_samples + 2 * HOP * PAD,
    )


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, np.asarray(mask, bool), False])).reshape(-1, 2)


def windows(c):
    """Stay in voiced, active regions with a four-frame guard on both ends."""
    db = level(c.log_env) / DB
    voiced = c.voiced & (c.f0_hz > 55) & (db > np.percentile(db, 90) - 26)
    for lo, hi in runs(voiced):
        a, b = int(lo + 4), int(hi - 4)
        if b - a < 15:
            continue
        # Distribute knots so that the last window is not a short orphan.
        n = 1 + (b - a - 1) // 48
        nodes = np.rint(np.linspace(a, b, n + 1)).astype(int)
        yield from zip(nodes[:-1].tolist(), nodes[1:].tolist(), strict=True)


def plan(c, kind, step):
    if kind not in STEPS or step not in STEPS[kind]:
        raise ValueError("Unexpected perturbation")
    n = len(c.voiced)
    if kind == "shift":
        return Map(
            kind,
            GROUPS[kind],
            step,
            np.full(n, step, dtype=int),
            (np.arange(n) >= PAD) & (np.arange(n) < n - PAD),
            (),
        )
    spans = tuple(windows(c))
    offset = np.zeros(n)
    for a, b in spans:
        amp = min(step, 0.70 * (b - a - 1) / np.pi)
        offset[a:b] = amp * np.sin(np.linspace(0, np.pi, b - a)) ** 2
        offset[a] = offset[b - 1] = 0
    return Map(kind, GROUPS[kind], step, offset, offset > 1e-10, spans)


def interp(x, t):
    """Linear sampling, with exact nodes and no circular wraparound."""
    t = np.clip(t, 0, len(x) - 1)
    if np.issubdtype(t.dtype, np.integer):
        return x[t]
    a = t.astype(int)
    w = t - a
    if x.ndim == 2:
        w = w[:, None]
    return x[a] + w * (x[np.minimum(a + 1, len(x) - 1)] - x[a])


def components(c, *, dc=False):
    if dc:
        # A deliberate alternate representation for which power is NOT invariant.
        m = c.log_env.mean(1)
        return m, c.log_env - m[:, None]
    return split(c.log_env)


def combine(lev, shape, *, dc=False):
    if dc:
        return shape + (lev - shape.mean(1))[:, None]
    return compose(lev, shape)


def transform(c, paths, *, dc=False):
    """Paths are output-to-input sample indices, one per intervened variable."""
    out = c.copy()
    if "L" in paths or "S" in paths:
        if (
            "L" in paths
            and "S" in paths
            and np.array_equal(paths["L"], paths["S"])
            and np.issubdtype(paths["S"].dtype, np.integer)
        ):
            out.log_env = interp(c.log_env, paths["S"]).copy()
        else:
            lev, shape = components(c, dc=dc)
            if "L" in paths:
                lev = interp(lev, paths["L"])
            if "S" in paths:
                shape = interp(shape, paths["S"])
            out.log_env = combine(lev, shape, dc=dc)
            same = np.ones(len(lev), bool)
            for key in ("S", "L"):
                if key in paths:
                    same &= paths[key] == np.arange(len(lev))
            out.log_env[same] = c.log_env[same]
    if "X" in paths:
        idx = paths["X"]
        if not np.issubdtype(idx.dtype, np.integer) or "F" in paths or "A" in paths:
            raise ValueError("An excitation shift includes voicing and must be integral")
        for name in (
            "voiced",
            "f0_hz",
            "bap",
            "rd",
            "jitter_frac",
            "shimmer_frac",
            "glottal_tilt_db_per_oct",
        ):
            setattr(out, name, interp(getattr(c, name), idx).copy())
    if "F" in paths:
        idx = paths["F"]
        moved = idx != np.arange(len(idx))
        p = interp(np.log(np.maximum(1.0, c.f0_hz)), idx)
        if np.any(moved & ~c.voiced) or np.any(
            interp(c.voiced.astype(float), idx)[moved] < 1 - 1e-12
        ):
            raise ValueError("F0 intervention would cross a voicing boundary")
        out.f0_hz[moved] = np.exp(p[moved])
    if "A" in paths:
        out.bap = interp(c.bap, paths["A"]).copy()
    return out


def apply(c, mapping, signs, *, dc=False):
    if len(signs) != len(mapping.names) or len(c.voiced) != len(mapping.offset):
        raise ValueError("Bad map or contrast")
    paths = {k: mapping.indices(s) for k, s in zip(mapping.names, signs, strict=True)}
    return transform(c, paths, dc=dc)


def inverse(mapping, sign):
    """Known-map interpolation bound. Not a deployable timing estimator."""
    i = np.arange(len(mapping.offset))
    if mapping.kind == "shift":
        return 2 * i - mapping.indices(sign)
    return np.interp(i, mapping.indices(sign), i)


def undo(c, mapping, signs):
    return transform(c, {k: inverse(mapping, s) for k, s in zip(mapping.names, signs, strict=True)})
