"""Fit real measurements of the model's own synthetic sources. No waveform target."""

from __future__ import annotations

from copy import copy
from dataclasses import replace

import numpy as np
from scipy.fft import irfft
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

from ..c0_dynamics.aperture import WIDTH, NFFT, BASIS, FLOOR, add, Target
from ..c0_dynamics.feedback import factors, weight_mask
from ..c0_dynamics.pulse_study import CONFIG

SHORT = CONFIG.fit.steps
LONG = 3 * SHORT
NO_REG = replace(
    CONFIG, ridge=0.0, smooth=0.0, fit=replace(CONFIG.fit, ridge=0.0, smooth=0.0, spectral=0.0)
)


def penalty(error, pi, scale, coupled):
    """Same diagonal and trace for both forms. Only cross products change."""
    weighted = error * pi
    if coupled:
        weighted = weighted.sum(axis=1, keepdims=True)
    derivative = scale[:, None] * weighted * pi
    return float(np.sum(derivative * error) * 0.5), derivative


class Direction:
    """Add a quadratic form to the original first-moment loss only."""

    def __init__(self, analysis, pi, coupled):
        self.parent = analysis
        self.voiced = analysis.voiced
        if (
            pi.shape != (len(self.voiced), 12)
            or not np.isfinite(pi).all()
            or np.min(pi) < 0.0
            or np.max(abs(pi.sum(1) - 1.0)) > 1.0e-10
        ):
            raise ValueError("Invalid band weights")
        self.pi = pi
        self.coupled = coupled

    def evaluate(self, y, target, weights):
        a = self.parent
        value, dy = a.evaluate(y, target, weights)
        x = a.spectrum(y)
        powers = a.integrals(x.real**2 + x.imag**2)
        e = powers[:, :, 0] + FLOOR
        r = powers[:, :, 1] / e
        scale = self.voiced * weights[1].sum(1) / np.sum(self.pi**2, axis=1)
        extra, dr = penalty(r - target.first, self.pi, scale, self.coupled)
        u = dr / e
        response = (u @ BASIS.T) * a.cos_a - (u * r) @ BASIS.T
        dx = irfft(2 * x * response, n=NFFT, axis=1)[:, :WIDTH]
        return float(value + extra), dy + add(dx * a.window, a.pos, len(y), WIDTH)


def plan(synth, t, m, pi, mode):
    if mode == "plain":
        return synth.objective(t, m, CONFIG)
    if mode == "free":
        return synth.objective(t, m, NO_REG)
    if mode not in ("rank", "diag"):
        raise ValueError("Unknown penalty")
    proxy = copy(synth)
    proxy.core = copy(synth.core)
    proxy.core.analysis = Direction(synth.core.analysis, pi, mode == "rank")
    return proxy.objective(t, m, CONFIG)


def initial(n):
    bound = np.repeat(np.asarray(factors(CONFIG.fit.mode)), n * 12)
    cap = np.full(n, CONFIG.size)
    start = np.r_[np.zeros_like(bound), np.minimum(0.16, cap)]
    bounds = np.column_stack([np.r_[-bound, 0 * cap], np.r_[bound, cap]])
    return start, bounds


def raw(synth, x):
    n = len(synth.core.bank.pitch)
    if len(x) != 37 * n or not np.isfinite(x).all():
        raise ValueError("Wrong field size")
    mod = synth.core.bank.modulation(CONFIG.fit.mode)
    return synth.response(x[:-n].reshape(3, n, 12), x[-n:], CONFIG, mod)[0]


def planted(n, seed):
    """One set of smooth, bounded gain fields, generated without any recording."""
    rng = np.random.default_rng(seed + 81271)
    noise = rng.standard_normal((3, n, 12))
    smooth = gaussian_filter1d(gaussian_filter1d(noise, 1.6, axis=1), 0.8, axis=2)
    fields = np.tanh(4.0 * smooth) * np.array([0.55, 0.65, 0.40])[:, None, None]
    envelope = 0.36 + 0.25 * np.tanh(2.8 * gaussian_filter1d(rng.standard_normal(n), 2.4))
    x = np.r_[fields.ravel(), envelope]
    _, b = initial(n)
    if not ((x > b[:, 0]) & (x < b[:, 1])).all():
        raise ValueError("Ground truth outside feasible domain")
    return x


def invert(synth, t, m, pi, mode, steps=LONG):
    if not isinstance(t, Target) or steps not in (SHORT, LONG):
        raise ValueError("Expected a real target and a fixed step budget")
    fn = plan(synth, t, m, pi, mode)
    start, limits = initial(len(m))
    checkpoints = {}
    iteration = 0

    def log(x):
        nonlocal iteration
        iteration += 1
        if iteration == SHORT:
            checkpoints[SHORT] = x.copy()

    result = minimize(
        fn,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=limits,
        options=dict(maxiter=steps, maxcor=7, gtol=1.0e-7, ftol=1.0e-10),
        callback=log,
    )
    if (
        result.status not in (0, 1)
        or iteration != result.nit
        or not np.isfinite(result.fun)
        or not np.isfinite(result.x).all()
        or np.any(result.x < limits[:, 0] - 1e-10)
        or np.any(result.x > limits[:, 1] + 1e-10)
    ):
        raise ValueError("Unexpected optimizer state")
    for i in (SHORT, steps):
        checkpoints.setdefault(i, result.x.copy())
    return checkpoints, iteration


def diagnostics(synth, t, m, x, pi):
    y = raw(synth, x)
    v = synth.core.analysis.voiced
    weight = weight_mask(t)
    first = CONFIG.fit.first * weight
    level = CONFIG.level * v * weight[:, 7:11].mean(1)
    total = weight.sum() + first.sum() + CONFIG.fit.second * weight.sum() + level.sum()
    error = synth.objective(t, m, NO_REG)(x)[0]
    cost = synth.objective(t, m, CONFIG)(x)[0]
    z = synth.core.analysis.encode(y)
    shift = z.first[v] - t.first[v]
    metrics = dict(
        loss=float(np.sqrt(2 * error / total)),
        regular=float(np.sqrt(2 * cost / total)),
        q_raw=float(np.mean(np.square((shift * pi[v]).sum(1))) ** 0.5),
        r=float(np.sqrt(np.mean(shift**2))),
        s=float(np.sqrt(np.mean((z.second[v] - t.second[v]) ** 2))),
        power=float(np.sqrt(np.mean((z.db[v] - t.db[v]) ** 2))),
        m=float(np.sqrt(np.mean((synth.meter.encode(y)[v] - m[v]) ** 2))),
    )
    return y, metrics
