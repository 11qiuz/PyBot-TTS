"""Control-time redistribution with an exact per-sentence frame budget."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, distance_transform_edt
from ..c0_dynamics.control import DB, HOP, level, validate
from ..c0_dynamics.public import FIELDS
from . import cadence, channels


def redistribute(c, pace, bonus):
    """Protect active voiceless regions, paying for that time inside voiced runs."""
    if not -0.20 <= bonus <= 0.25:
        raise ValueError("Invalid time transfer")
    base = cadence.scale(c, pace, "both")
    v = c.voiced
    if not v.any() or v.all() or bonus == 0:
        return base
    db = level(c.log_env) / DB
    db -= np.percentile(db, 92)
    active = channels.fade((db + 32.0) / 14.0)
    fric = gaussian_filter1d((~v) * active, 1.25, mode="nearest") * (~v)
    core = channels.fade((distance_transform_edt(v) - 0.5) / 5.0) * v
    if min(fric.sum(), core.sum()) <= 1.0:
        return base
    amount = bonus * (fric - fric.sum() / core.sum() * core)
    # One global constraint retains the pause and sentence durations exactly.
    ratio = min(1.0, 0.16 / max(1e-12, -amount.min()), 0.25 / max(1e-12, amount.max()))
    scale = base + ratio * amount
    if not np.isclose(scale.sum(), base.sum(), rtol=1.0e-13) or scale.min() < 0.60:
        raise ValueError("Invalid frame budget")
    return scale


def warp(c, pace, bonus):
    p = cadence.grid(redistribute(c, pace, bonus), c.voiced)
    a = p.astype(int)
    b = np.minimum(a + 1, len(c.voiced) - 1)
    m = p - a
    z = c.copy()
    if np.any((m > 0) & (c.voiced[a] != c.voiced[b])):
        raise ValueError("Voicing crossed")
    for k in FIELDS:
        x = getattr(c, k)
        w = m if x.ndim == 1 else m[:, None]
        setattr(z, k, x[a].copy() if k == "voiced" else x[a] + w * (x[b] - x[a]))
    z.n_samples = c.n_samples + HOP * (len(p) - len(c.voiced))
    if z.n_samples != cadence.transform(c, pace).n_samples:
        raise ValueError("Time budget changed")
    return validate(z)


def learn(data, pace):
    # Use a pitch-independent event length. A 50 ms pseudocount softens rare fricatives.
    ratios = [
        (r["ref"]["high_time"] + 0.05) / (r["base"]["high_time"] + 0.05)
        for r in data
        if min(r["ref"]["high_time"], r["base"]["high_time"]) > 0.025
    ]
    if len(ratios) < 3:
        return 0.0
    return float(
        np.clip((np.median(ratios) - pace.sound) * len(ratios) / (len(ratios) + 2.0), -0.16, 0.20)
    )
