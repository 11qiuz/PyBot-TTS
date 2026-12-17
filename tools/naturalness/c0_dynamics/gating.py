"""Cycle-synchronous modulation of generated aspiration under a real concentration target."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.fft import rfft, irfft
from scipy.ndimage import gaussian_filter1d

from .aperture import STRIDE, Target, add, frame
from .control import HOP
from .excitation import prepare
from .feedback import (
    Rule,
    Engine,
    LENGTH,
    WINDOW,
    TRANSPOSE,
    penalty,
    factors,
    normalize,
    weight_mask,
)
from .intervention import pad, PAD
from .pulsation import Meter, loud_gate, SHAPING


@dataclass(frozen=True)
class Settings:
    fit: Rule = Rule()
    level: float = 2.0
    noise_only: bool = True
    direction: float = 1.0
    size: float = 0.92
    smooth: float = 0.14
    ridge: float = 0.016


def clock(c, seed):
    """Recreate only this synthesizer's own glottal clock. No measured phase."""
    from pybot_cyber_larynx._cycles import _closures

    source = prepare(c, seed)
    gate = np.ones(len(c.voiced) * HOP)
    for _ in _closures(source.control, np.random.default_rng(seed + 89), gate):
        pass
    x = (1 - gate * np.sqrt(1.0 + 0.5 * 0.43**2)) / 0.43
    x[gate == 1.0] = 0.0
    active = gaussian_filter1d((gate != 1.0).astype(float), 0.5 * HOP)
    return x[: c.n_samples].clip(-1.0, 1.0), active[: c.n_samples]


class Envelope:
    """Interpolate bounded gate strengths with the matching transpose."""

    def __init__(self, ctrl, engine):
        self.x, active = clock(ctrl, engine.seed)
        self.n = len(engine.bank.pitch)
        index = (np.arange(len(self.x)) - engine.origin) / (HOP * STRIDE)
        t = index.clip(0, self.n - 1.0)
        self.left = np.minimum(t.astype(int), self.n - 2)
        self.right = self.left + 1
        self.b = (t - self.left) * active
        self.a = active - self.b

    def direct(self, z, direction):
        gain = z[self.left] * self.a + z[self.right] * self.b
        return loud_gate(gain, direction * self.x)

    def transpose(self, d):
        return np.bincount(self.left, weights=self.a * d, minlength=self.n) + np.bincount(
            self.right, weights=self.b * d, minlength=self.n
        )


class Synth:
    """The only measured inputs accepted by solve are band moments and one modulation depth."""

    def __init__(self, c, seed, guard=PAD):
        self.core = Engine(c, seed, guard)
        self.meter = Meter(c.f0_hz, self.core.analysis)
        self.gate = Envelope(pad(c) if guard else c, self.core)
        b = self.core.bank
        norm = add(np.broadcast_to(WINDOW**2, b.pos.shape), b.pos, b.samples, LENGTH)
        self.air_edge = (b.den - norm) * self.core.output.air

    def response(self, fields, alpha, cfg, mod):
        bank = self.core.bank
        raw, state = bank.response(fields, cfg.fit.mode, mod)
        if cfg.noise_only:
            seg = irfft(state[1], axis=1) * WINDOW
            driver = (add(seg, bank.pos, bank.samples, LENGTH) + self.air_edge) / bank.den
        else:
            driver = raw
        air = np.convolve(driver, SHAPING, mode="same")
        g, dg = self.gate.direct(alpha, cfg.direction)
        return raw + (g - 1.0) * air, (state, air, g, dg)

    def transpose(self, dy, cache, cfg, mod):
        bank = self.core.bank
        state, air, g, dg = cache
        da = self.gate.transpose(air * dy * dg)
        extra = np.convolve((g - 1.0) * dy, SHAPING, mode="same")
        if cfg.noise_only:
            grad = bank.transpose(dy, state, cfg.fit.mode, mod)
            s = rfft(frame(extra / bank.den, bank.pos, WINDOW, LENGTH), axis=1)
            v = s.real * state[1].real + s.imag * state[1].imag
            grad[1] += v @ TRANSPOSE
            grad[2] += (v * mod) @ TRANSPOSE
        else:
            grad = bank.transpose(dy + extra, state, cfg.fit.mode, mod)
        return grad, da

    def objective(self, t, m, cfg):
        rule = cfg.fit
        bank = self.core.bank
        if (
            not isinstance(t, Target)
            or t.db.shape != (len(bank.pitch), 12)
            or rule.mode not in ("color", "partial")
        ):
            raise ValueError("Incompatible moment controls")
        if rule.mode == "partial" and cfg.noise_only:
            raise ValueError("Gate on the mixture is required for the partial control")
        if (
            m.shape != bank.pitch.shape
            or not np.isfinite(m).all()
            or np.any((m < 0.0) | (m > 1.000001))
        ):
            raise ValueError("Expected one bounded modulation depth per observation")
        if (
            cfg.direction not in (-1.0, 1.0)
            or not 0 <= cfg.size <= 0.98
            or min(cfg.level, cfg.ridge, cfg.smooth) < 0
        ):
            raise ValueError("Invalid aperture")
        w = weight_mask(t)
        weights = (w, rule.first * w, rule.second * w)
        a = cfg.level * self.core.analysis.voiced * w[:, 7:11].mean(1)
        mod = bank.modulation(rule.mode)

        def objective(z):
            fields = z[: -len(m)].reshape(3, *t.db.shape)
            alpha = z[-len(m) :]
            y, chain = self.response(fields, alpha, cfg, mod)
            cost, d = self.core.analysis.evaluate(y, t, weights)
            if cfg.level > 0.0:
                extra, dy = self.meter.evaluate(y, m, a)
                cost += extra
                d += dy
            grad, da = self.transpose(d, chain, cfg, mod)
            penalty_cost, dreg = penalty(fields, rule)
            diff = np.diff(alpha)
            cost += penalty_cost + 0.5 * (cfg.ridge * alpha @ alpha + cfg.smooth * diff @ diff)
            da += cfg.ridge * alpha
            da[1:] += cfg.smooth * diff
            da[:-1] -= cfg.smooth * diff
            return float(cost), np.concatenate([(grad + dreg).ravel(), da])

        return objective

    def solve(self, t, m, cfg=Settings()):
        objective = self.objective(t, m, cfg)
        limit = np.repeat(np.array(factors(cfg.fit.mode)), t.db.size)
        cap = np.full(len(t.db), cfg.size)
        init = np.concatenate([np.zeros_like(limit), np.minimum(0.16, cap)])
        bounds = np.column_stack([np.r_[-limit, 0 * cap], np.r_[limit, cap]])
        result = minimize(
            objective,
            init,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options=dict(maxiter=cfg.fit.steps, maxcor=7, gtol=1.0e-7, ftol=1.0e-10),
        )
        if result.status not in (0, 1) or not np.isfinite(result.fun):
            raise ValueError("Unstable envelope optimization")
        fields = result.x[: -len(t.db)].reshape(3, *t.db.shape)
        alpha = result.x[-len(t.db) :]
        y, _ = self.response(fields, alpha, cfg, self.core.bank.modulation(cfg.fit.mode))
        return normalize(y), fields, alpha
