"""Construct exact ambiguities and synthetic checks with known acoustic responses."""

from __future__ import annotations
import numpy as np
from .control import SR
from .readout import rms
from .secant import OFFSETS, echo, inverse_power, matched_pair, geometry, bending, outside


def pole_interpolate(k, f, db):
    """Fit inverse power through k-3, k-1, k+1. Revert to the chord if it is nonpositive."""
    x = np.cos(2 * np.pi / SR * f[:, None] * (k[:, None] + OFFSETS[:3]))
    q = np.cos(2 * np.pi / SR * f * k)
    weights = []
    for i in range(3):
        a, b = (i + 1) % 3, (i + 2) % 3
        weights.append(
            ((q - x[:, a]) * (q - x[:, b])) / ((x[:, i] - x[:, a]) * (x[:, i] - x[:, b]))
        )
    z = (np.column_stack(weights) * 10.0 ** (-0.1 * db[:, :3])).sum(1)
    return np.where(z > 0, -10 * np.log10(z.clip(1.0e-20)), db[:, 1:3].mean(1)), z <= 0


def witnesses():
    p = np.arange(1, 80)
    grid = echo(p * 150.0)
    other = echo((p + 0.5) * 150.0)
    test = np.array([400.0, 500.0, 600.0])
    wide = matched_pair(0.970, 400.0, 600.0, test)
    sharp = matched_pair(0.994, 400.0, 600.0, test)
    return dict(
        grid_max_abs=float(abs(grid).max()),
        half_shift=float(np.mean(other)),
        retarget_minimax_db=float(np.min(abs(other)) / 2),
        two_endpoints={
            "broad": wide.tolist(),
            "narrow": sharp.tolist(),
            "mid_gap": float(abs(sharp[1] - wide[1])),
        },
    )


def probes(n=4096):
    """Same spread of pitches and levels in all arms. Known moving or stationary peaks."""
    rng = np.random.default_rng(20261216)
    k = rng.choice([5, 7, 9, 11, 13], size=n)
    f0 = rng.uniform(90.0, 250.0, n)
    u = rng.uniform(0.15, 0.9, n)
    # Opposite directions; the same center response.
    shifts = u[:, None] * np.array([-1.0, 0.0, 1.0])
    f = f0[:, None] * (1.0 + shifts / k[:, None])
    grid = f[:, :, None] * (k[:, None, None] + OFFSETS)
    x = grid / f0[:, None, None] - k[:, None, None]
    gain = rng.normal(size=(n, 3)) * 6
    slope = rng.normal(size=n) * 2
    curve = rng.uniform(-5.0, 3.0, n)
    delta = rng.normal(size=(n, 3, 4)) * 0.5
    center = f0 * k
    peak = center + f0 * rng.uniform(-1.25, 1.25, n)
    bandwidth = rng.uniform(60.0, 190.0, n)
    radius = np.exp(-np.pi * bandwidth / SR)
    results = {}
    for family in ("parabola", "pole"):
        for move in (0.0, 0.5, 1.0):
            if family == "parabola":
                arg = x - move * shifts[:, :, None]
                db = gain[:, :, None] + slope[:, None, None] * arg + curve[:, None, None] * arg**2
                target = gain[:, 1]
            else:
                freq = peak[:, None] + move * f0[:, None] * shifts
                db = gain[:, :, None] - 10 * np.log10(
                    inverse_power(grid, freq[:, :, None], radius[:, None, None])
                )
                target = gain[:, 1] - 10 * np.log10(inverse_power(center, peak, radius))
            for noise in (False, True):
                v = db + delta if noise else db
                baseline, motion, change = geometry(k, f, v)
                pole, bad = pole_interpolate(k, f0, v[:, 1])
                variants = dict(
                    linear=baseline,
                    cubic=baseline + outside(v[:, 1]),
                    sweep=baseline + bending(motion, change),
                    sparse=baseline + bending(motion, change, 0.16).clip(-8, 8),
                    known_motion=baseline + bending((1.0 - move) * motion, change),
                    pole=pole,
                )
                key = f"{family}_{move:g}_" + ("noise" if noise else "exact")
                results[key] = {a: rms(y - target) for a, y in variants.items()}
                results[key]["invalid_pole"] = float(bad.mean())
    return dict(n=n, proof=witnesses(), experiments=results)
