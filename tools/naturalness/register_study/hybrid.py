"""Run the older P1 moment solver on an independently calibrated procedural source."""

from __future__ import annotations

from copy import copy
import numpy as np
from ..c0_prediction.synth import Renderer
from ..c0_dynamics.moments import CENTERS
from ..c0_dynamics.aperture import Target, add
from ..c0_dynamics.feedback import Filter, WINDOW, LENGTH
from ..c0_dynamics.pulse_study import CONFIG
from ..c0_dynamics.control import clean


def solve(c, seed, out, mode="upper"):
    """The calibrated emission must share the same closure clock. No real pulse is used."""
    if mode not in ("all", "upper", "motion"):
        raise ValueError("Unknown target")
    engine = Renderer(c, seed, "transfer", text=True)
    q = copy(engine.q)
    q.core = copy(q.core)
    q.core.output = out
    b = Filter(out.periodic, out.air, c.f0_hz, q.core.origin)
    q.core.bank = b
    norm = add(np.broadcast_to(WINDOW**2, b.pos.shape), b.pos, b.samples, LENGTH)
    q.air_edge = (b.den - norm) * out.air
    own = q.core.analysis.encode(out.total)
    if mode == "motion":
        t = own
    else:
        d = engine.estimate.db - engine.own.db
        if mode == "upper":
            curve = np.interp(
                CENTERS,
                [165.0, 335.0, 560.0, 850.0, 2650.0, 4200.0, 8000.0],
                [0.0, 0.0, 0.25, 0.58, 0.65, 0.80, 0.86],
            )
            d = d * curve
        t = Target(own.db + d, own.first, own.second)
    y, _, _ = q.solve(t, engine.m, CONFIG)
    if y.shape != out.normalized.shape or not np.isfinite(y).all() or np.max(abs(y)) >= 1.0:
        raise ValueError("Invalid hybrid waveform")
    clean()
    return y
