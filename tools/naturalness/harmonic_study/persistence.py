"""Measurements of repeatable voiced detail at two independent time scales."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from ..register_study import ridges as rd


def half_grid(wave, d, real=False):
    """Read the center and intervening points in the *same* window at known pitch."""
    hz = (1.0 + 0.5 * np.arange(2 * rd.HI - 1))[None, :] * d.f[:, None]
    full = rd.readout(wave, replace(d, hz=hz), real=real)
    return full[:, ::2], full[:, 1::2]


def stable(waves, d, real=False):
    """Temporal cross-products. Same harmonic order is not a fixed absolute frequency."""
    pairs = [half_grid(y, d, real) for y in waves]
    peaks = np.stack([q[0] for q in pairs])
    gaps = np.stack([q[1] for q in pairs])
    valley = 0.5 * (peaks[:, :, 1:] + peaks[:, :, :-1]) - gaps
    bends = rd.curvature(peaks)
    result = {}
    for key, (a, b) in list(rd.SLOTS.items())[:3]:
        reg = d.hz[:, 1:-1]
        centers = (d.hz[:, 1:] + d.hz[:, :-1]) * 0.5
        good = (reg >= a) & (reg < b)
        keep = (centers >= a) & (centers < b)
        result[key + "_valley"] = float(np.mean(valley[:, keep]))
        result[key + "_valley_sd"] = float(np.std(valley[:, keep]))
        result[key + "_depth_q10"] = float(np.quantile(peaks[:, :, 1:-1][:, good], 0.1))
        for lag in (4, 10):
            contiguous = d.row[lag:] - d.row[:-lag] == lag
            if lag == 10:
                # Exclude any overlap of the two 3.7-period analysis windows.
                contiguous &= (1.85 / d.f[lag:] + 1.85 / d.f[:-lag]) < 0.005 * lag
            mask = good[lag:] & good[:-lag] & contiguous[:, None]
            if not mask.any():
                raise ValueError("No matching stable sites")
            u = bends[:, lag:][:, mask]
            v = bends[:, :-lag][:, mask]
            prod = np.mean(u * v)
            stem = key + "_" + str(lag * 5)
            result[stem + "_ms"] = float(prod)
            result[stem + "_corr"] = float(
                prod / np.sqrt(np.mean(u * u) * np.mean(v * v)).clip(1.0e-15)
            )
            result[stem + "_step"] = float(np.sqrt(np.mean((u - v) ** 2)))
            result[stem + "_pairs"] = int(mask.sum())
    return result
