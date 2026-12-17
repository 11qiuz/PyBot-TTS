"""Common random numbers for 01. Realign the RNG at each new synthetic jitter sequence.

Keep the number of draws for one simulated closure run from affecting all
subsequent runs. Nothing here reads audio, model phases or measured pitch.
"""

from __future__ import annotations
from copy import deepcopy
import numpy as np
from scipy.signal import butter, sosfiltfilt
from ..c0_dynamics.control import HOP, SR, clean
from ..c0_dynamics.feedback import normalize


class Schedule:
    def __init__(self, seed, plan=None):
        self.rng = np.random.default_rng(seed + 89)
        self.plan = plan
        self.calls = []

    def draw(self, name, *args):
        if self.plan is not None:
            prior, state = self.plan[len(self.calls)]
            if prior != name:
                raise ValueError("Different excitation events")
            self.rng.bit_generator.state = deepcopy(state)
        self.calls.append((name, deepcopy(self.rng.bit_generator.state)))
        return getattr(self.rng, name)(*args)

    def uniform(self, *args):
        return self.draw("uniform", *args)

    def standard_normal(self, n):
        return self.draw("standard_normal", n)


def render(src, plan=None):
    from pybot_cyber_larynx._cycles import _periodic, _aspiration
    from pybot_cyber_larynx.core import _add_room_air

    c, cfg = src.control, src.cfg
    clock = Schedule(src.seed, plan)
    h, g = _periodic(c, clock, src.magnitude_h, phase_offset=0.81, dispersion=0.41)
    n = int(np.count_nonzero(np.diff(np.r_[False, c.voiced, False]))) // 2
    # This controlled comparison is only defined if every run produces a closure.
    if len(clock.calls) != 3 * n or plan is not None and len(plan) != len(clock.calls):
        raise ValueError("Cannot pair this schedule")
    mod = g * np.sqrt(1 + 0.5 * 0.43**2) - 1.0
    g = np.where(g == 1.0, 1.0, (1.0 + 0.66 * mod) / np.sqrt(1.0 + 0.5 * (0.43 * 0.66) ** 2))
    air = _aspiration(src.magnitude_n, np.random.default_rng(src.seed + 41), g)
    y = (h + air)[: c.n_samples]

    def hp(x, cut, order):
        return sosfiltfilt(butter(order, cut, btype="high", fs=SR, output="sos"), x)

    if cfg.f0_adaptive_hpf and src.highpass > 0:
        y = hp(y, src.highpass, 4)
    if cfg.room_air_dbfs is not None:
        y = _add_room_air(y, cfg.room_air_dbfs, src.seed)
        if cfg.room_air_hpf_hz > 0:
            y = hp(y, cfg.room_air_hpf_hz, 2)
    clean()
    return normalize(y), clock.calls, h + air


def compare(arms, cut):
    anchor = arms["old"]
    y, plan, z = render(anchor)
    waves = {"old": y}
    for k, src in arms.items():
        if k == "old":
            continue
        if not np.array_equal(src.control.voiced, anchor.control.voiced) or src.seed != anchor.seed:
            raise ValueError("Different synthesis clock")
        u, _, x = render(src, plan)
        start = cut * HOP + 1024
        if len(x) <= start or not np.array_equal(x[start:], z[start:]):
            raise ValueError("Changed simulated tail before filters")
        waves[k] = u
    return waves
