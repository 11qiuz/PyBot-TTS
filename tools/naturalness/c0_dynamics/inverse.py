"""Constrained control of band power and pitch-period covariance in two generated sources.

The encoder supplies only real scalars E and R/E per band. The decoder measures
two quadratic forms on its own synthetic periodic and aspiration channels.
A nonnegative direction in that 2D space sets R/E, then one overall scale
sets E. The new parameters drive a fresh excitation at every iteration.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .control import DB, HOP, level
from .excitation import HZ, prepare, generate
from .moments import FLOOR, Moments, from_emission, partition

BASIS = partition(HZ)
BAND_GRAM = BASIS.T @ BASIS
MAPPING = BAND_GRAM / BAND_GRAM.sum(axis=1, keepdims=True)
IDENTITY = np.eye(len(MAPPING))


@dataclass(frozen=True)
class Rule:
    gain: float = 0.80
    regularize: float = 0.0027
    width: float = 0.70
    undo: float = 0.50
    step_air: float = 16.0
    step_h: float = 10.0
    bound_air: float = 23.0
    bound_h: float = 17.0
    joint: bool = True
    energy: bool = True
    correlation: bool = True


def direction(forms, goal, rule=Rule()):
    """Return a dB ratio increment for the two nonnegative source gains.

    The energy form is positive semidefinite even when generated channels
    interfere. A small ridge selects ratios close to the unmodified one in
    bands with little identifiable information. The diagonal ablation drops
    the cross term from the direction selection only.
    """
    p = forms.hh.power
    q = forms.hh.scalar
    n = forms.nn.power
    m = forms.nn.scalar
    b = forms.hn.power if rule.joint else 0.0
    d = forms.hn.scalar if rule.joint else 0.0
    if not rule.correlation:
        return np.zeros_like(p)
    # Grid search handles non-monotone ratios and infeasible target moments.
    dist = None
    best = np.zeros_like(p)
    for db in (0, *range(1, 21), *range(-1, -21, -1)):
        a = np.exp(DB * db)
        power = p + 2 * a * b + a * a * n
        value = (q + 2 * a * d + a * a * m) / power.clip(FLOOR)
        loss = (value - goal) ** 2 + (db * rule.regularize) ** 2
        if dist is None:
            dist = loss
        else:
            better = loss < dist
            best[better] = db
            dist = np.minimum(loss, dist)
    return best


def tilt(ratio, forms, desired):
    """Given the desired ratio, solve one scalar energy equation exactly."""
    relative = np.exp(DB * ratio)
    p = forms.mix(n=relative).power
    db = desired - 10 * np.log10(p.clip(FLOOR))
    return db, db + ratio


def gains(forms, target, mask, voiced, rule):
    """Solve then project onto slowly varying log-amplitude fields."""
    ratio = direction(forms, target.rho, rule) * voiced[:, None]
    r = target.db
    if not rule.energy:
        r = forms.mix().normalized().db
    dh, dn = tilt(ratio, forms, r)
    inverse = np.linalg.solve((1.0 - rule.undo) * IDENTITY + rule.undo * MAPPING, IDENTITY)

    def regularize(db, bound):
        delta = db.clip(-bound, bound) @ inverse.T
        return rule.gain * gaussian_filter1d(
            delta * mask[:, None], rule.width, axis=0, mode="nearest"
        )

    return regularize(dh, rule.step_h), regularize(dn, rule.step_air)


class Decoder:
    def __init__(self, ctrl, seed, *, pad=0, observe=from_emission):
        self.observe = observe
        if not 0 <= pad < len(ctrl.voiced) // 2:
            raise ValueError("Padding consumes signal")
        self.src = prepare(ctrl, seed)
        self.pad = pad
        self.x = slice(pad, len(ctrl.voiced) - pad)
        self.f0 = ctrl.f0_hz[self.x]
        self.origin = pad * HOP + 60
        self.voiced = ctrl.voiced[self.x]
        db = level(ctrl.log_env[self.x]) / DB
        self.mask = np.clip((db - np.percentile(db, 90) + 43.0) / 14.0, 0.0, 1.0)
        self.initial = generate(self.src)
        self.forms = self.observe(self.initial, self.f0, self.origin)
        self.start = self.forms.mix().normalized()

    def run(self, target, *, steps=3, rule=Rule(), other_seed=None, ratios=20, confidence=None):
        """Yield each resynthesis and its two low-dimensional gain fields.

        Setting other_seed renders the selected gains with a new random seed.
        Estimation always uses the original seed only.
        """
        if not isinstance(target, Moments) or target.db.shape != self.start.db.shape:
            raise ValueError("Lengths or bands disagree")
        if steps < 1 or steps > 20:
            raise ValueError("Invalid iteration count")
        if confidence is not None:
            target = Moments(target.db, self.start.rho + confidence * (target.rho - self.start.rho))
        h = np.zeros_like(target.db)
        n = np.zeros_like(target.db)
        forms = self.forms

        def expand(x):
            return np.pad(x, ((self.pad, self.pad), (0, 0))) @ BASIS.T

        for j in range(steps):
            if j == ratios:
                rule = replace(rule, correlation=False)
            dh, dn = gains(forms, target, self.mask, self.voiced, rule)
            h = np.clip(h + dh, -rule.bound_h, rule.bound_h)
            n = np.clip(n + dn, -rule.bound_air, rule.bound_air)
            gh, gn = expand(h), expand(n)
            y = generate(self.src, gh, gn)
            if other_seed is None:
                yield y.normalized, h, n
            else:
                yield generate(replace(self.src, seed=other_seed), gh, gn).normalized, h, n
            if j + 1 < steps:
                observe = self.observe if j + 1 < ratios else from_emission
                forms = observe(y, self.f0, self.origin)
