"""Random, monotone hidden clocks. Ground truth is kept outside the blind estimator."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .coordinates import move
from .intervention import runs, transform, interp
from .control import DB, level


@dataclass(frozen=True)
class Lesion:
    clean: object
    broken: object
    x: np.ndarray
    y: np.ndarray
    inverse: np.ndarray
    support: np.ndarray


def clocks(c, seed, *, severity=1.0, type_b=False):
    """Give both tracks an unknown warp and a varying relative offset.

    Independent signs, locations and durations. The estimator is not given
    these boundaries. No clean amplitude, waveform or trial key is exposed.
    """
    init = np.random.default_rng(seed + 934552)
    u = np.arange(len(c.voiced), dtype=float)
    x = u.copy()
    y = u.copy()
    for lo, hi in runs(c.voiced):
        a = int(lo + init.integers(3, 7))
        stop = int(hi - init.integers(3, 7))
        while stop - a >= 16:
            n = int(init.integers(24, 52))
            if stop - a - n < 16:
                n = stop - a
            b = a + n
            m = init.uniform(-0.9, 0.9)
            sign = init.choice([-1, 1])
            # Independent of signal levels. One eighth are sham events.
            amp = init.uniform(2.4, 5.7) * sign * severity if init.random() > 0.125 else 0.0
            p = np.linspace(0.0, 1.0, n)
            nuisance = m * np.sin(np.pi * p) ** 2
            if type_b:
                h = np.sin(np.pi * p) ** 2 * np.cos(np.pi * (p + init.uniform(-0.5, 0.5)))
                h *= np.sign(h[np.argmax(abs(h))]) / max(abs(h))
            else:
                h = np.sin(np.pi * p) ** 2
            common = nuisance
            d1 = common - amp * 0.5 * h
            d2 = common + amp * 0.5 * h
            scale = max(1.0, np.abs(np.diff([d1, d2], axis=1)).max() / 0.72)
            x[a:b] += d1 / scale
            y[a:b] += d2 / scale
            a = b + int(init.integers(0, 6))
    return x, y


def lesion(c, seed, **kwargs):
    x, y = clocks(c, seed, **kwargs)
    t = np.arange(len(x))
    target = transform(c, {k: x for k in "LSFA"})
    shifted = transform(c, dict(L=y, S=x, F=x, A=x))
    inverse = np.interp(x, y, t) - t
    return Lesion(target, shifted, x, y, inverse, abs(x - y) > 1.0e-6)


def known_bound(trial):
    x = level(trial.broken.log_env) / DB
    return move(trial.broken, x, np.arange(len(x)) + trial.inverse)


def gain_error(trial, lag):
    x = level(trial.broken.log_env) / DB
    y = level(trial.clean.log_env) / DB
    return interp(x, np.arange(len(x)) + lag) - y
