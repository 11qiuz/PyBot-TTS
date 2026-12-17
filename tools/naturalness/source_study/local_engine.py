"""W61. Recompute excitation from an editable text score and its unwarped clock."""

from __future__ import annotations
import numpy as np
from ..c0_dynamics.control import HOP
from ..c0_dynamics.excitation import HZ
from ..register_study import pulse_form as pf, innovations as iv, event_test, air_budget
from . import event_noise as en

PATHS = ("serial", "period", "air", "both")


def build(base, item, which, *, counts=None):
    """Factor only the random streams. Rebuild every LF pulse from edited controls."""
    import pybot_cyber_larynx._cycles as cyc
    from pybot_singer.performance import source
    from pybot_singer.performance.dispersion import differential

    if which not in PATHS:
        raise ValueError("Invalid excitation path")
    src = item.src
    if which == "serial":
        return pf.build(src, "bands")
    cells = en.Cells.make(base, item)
    c = src.control
    aperture = np.ones(len(c.voiced) * HOP)
    if which in ("period", "both"):
        if counts is None:
            counts = en.clock(base.src.control, src.seed)
        parts = list(en.closures(c, src.seed, counts, aperture))
    else:
        parts = list(cyc._closures(c, np.random.default_rng(src.seed + 89), aperture))
    if not parts:
        raise ValueError("No pulses")
    t, at, f, weight = (np.concatenate(v) for v in zip(*parts, strict=True))
    gain = cyc._sample(src.magnitude_h, at)
    tilt, phi = source._shape(cyc._sample(c.rd, at), source._MAX_HARM, wide=True)
    part = (HZ[None, :] / f[:, None] - 1.0).clip(0.0, source._MAX_HARM - 1.00001)
    j = part.astype(int)
    rows = np.arange(len(at))[:, None]
    frac = part - j

    def sample(v):
        return (1.0 - frac) * v[rows, j] + frac * v[rows, j + 1]

    delta = sample(phi)
    gain *= np.exp(sample(tilt))
    minimum = cyc._minimum_phase(gain)
    poles = cyc.build_auto_poles(c, weight_gain=0.41)
    shift = differential(cyc._sample(poles, at), np.broadcast_to(HZ[None, :], gain.shape))
    n = (
        en.aspiration(src, aperture, cells)
        if which in ("air", "both")
        else iv.air(src, aperture, event_test.ARMS["air"])
    )
    n = air_budget.adjust(src, n, mode="expected", count=26, passes=3, gate=aperture)
    return pf.Engine(src, t, at, f, weight, gain, delta, minimum, shift, n)


def emit(base, item, which="both"):
    return pf.render(build(base, item, which))
