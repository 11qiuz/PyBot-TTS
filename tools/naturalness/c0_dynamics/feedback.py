"""Fit real control amplitudes to moment targets by explicit FFT adjoints.

Only two signals produced from the synthesizer seed enter the filter bank.
The reference is a Target containing three real summaries per band. No
target waveform, phase or excitation is accepted by the solver.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.fft import rfft, irfft
from scipy.optimize import minimize

from .aperture import Analysis, Target, STRIDE, add, frame
from .control import HOP, SR
from .excitation import generate, prepare
from .intervention import PAD, pad
from .moments import partition
from .render import configuration

LENGTH = 1024
HZ = np.fft.rfftfreq(LENGTH, 1 / SR)
WINDOW = np.hanning(LENGTH)
BASIS = partition(HZ)
TRANSPOSE = BASIS * (2.0 / LENGTH)
TRANSPOSE[[0, -1]] *= 0.5


@dataclass(frozen=True)
class Rule:
    first: float = 0.70
    second: float = 0.70
    ridge: float = 0.006
    smooth: float = 0.015
    spectral: float = 0.003
    mode: str = "color"
    steps: int = 22


def factors(mode):
    if mode == "common":
        return (2.1,)
    if mode == "ratio":
        return (2.1, 2.5)
    if mode in ("color", "sham", "partial", "twice"):
        return (2.1, 2.5, 1.45)
    raise ValueError("Unknown source family")


class Filter:
    """Short-time real filters on synthetic excitation with overlap normalization."""

    def __init__(self, h, n, pitch, origin):
        self.samples = len(h)
        self.dry = h + n
        if h.ndim != 1 or h.shape != n.shape or not len(pitch):
            raise ValueError("Unexpected input dimensions")
        rows = np.arange(0, len(pitch), STRIDE)
        self.pitch = np.asarray(pitch)[rows]
        self.pos = rows[:, None] * HOP + origin + LENGTH + np.arange(LENGTH) - LENGTH // 2
        norm = add(np.broadcast_to(WINDOW**2, self.pos.shape), self.pos, self.samples, LENGTH)
        self.den = norm.clip(0.25)
        # The two distant edges of a padded utterance retain a dry synthetic path.
        self.edge = (self.den - norm) * self.dry
        self.h = rfft(frame(h, self.pos, WINDOW, LENGTH), axis=1)
        self.n = rfft(frame(n, self.pos, WINDOW, LENGTH), axis=1)
        self.clock = 2 * np.pi * HZ[None, :] / np.maximum(self.pitch[:, None], 60.0)

    def modulation(self, mode):
        if len(factors(mode)) < 3:
            return None
        ratio = {"sham": 1.4142135623730951, "twice": 2.0}.get(mode, 1.0)
        return np.cos(ratio * self.clock) * (self.pitch[:, None] >= 60.0)

    def response(self, fields, mode, modulation):
        if fields.shape != (len(factors(mode)), len(self.pitch), BASIS.shape[1]):
            raise ValueError("Invalid field array")
        gh = fields[0] @ BASIS.T
        gn = gh if mode == "common" else fields[1] @ BASIS.T
        if modulation is not None:
            offset = (fields[2] @ BASIS.T) * modulation
            if mode == "partial":
                gh = gh + offset
            else:
                gn = gn + offset
        p = self.h * np.exp(gh)
        a = self.n * np.exp(gn)
        raw = irfft(p + a, axis=1) * WINDOW
        return (add(raw, self.pos, self.samples, LENGTH) + self.edge) / self.den, (p, a)

    def transpose(self, dy, state, mode, modulation):
        p, a = state
        d = rfft(frame(dy / self.den, self.pos, WINDOW, LENGTH), axis=1)
        dh = d.real * p.real + d.imag * p.imag
        dn = d.real * a.real + d.imag * a.imag
        if mode == "common":
            return ((dh + dn) @ TRANSPOSE)[None, :, :]
        out = [dh @ TRANSPOSE, dn @ TRANSPOSE]
        if modulation is not None:
            out.append(((dh if mode == "partial" else dn) * modulation) @ TRANSPOSE)
        return np.stack(out)


def penalty(fields, rule):
    cost = rule.ridge * np.sum(fields**2)
    grad = rule.ridge * fields.copy()
    for axis, scale in [(1, rule.smooth), (2, rule.spectral)]:
        diff = np.diff(fields, axis=axis)
        cost += scale * np.sum(diff**2)
        if axis == 1:
            grad[:, 1:] += scale * diff
            grad[:, :-1] -= scale * diff
        else:
            grad[:, :, 1:] += scale * diff
            grad[:, :, :-1] -= scale * diff
    return cost * 0.5, grad


def weight_mask(target):
    high = np.max(target.db, axis=1, keepdims=True)
    main = high - np.percentile(high, 90)
    return np.clip((main + 44.0) / 16.0, 0.0, 1.0) * np.clip(
        (target.db - high + 55.0) / 16.0, 0.08, 1.0
    )


def normalize(x):
    from pybot_cyber_larynx.core import _normalize_mono

    cfg = configuration()
    return _normalize_mono(x, target_rms=cfg.target_rms, peak_limit=cfg.peak_limit)


@dataclass(frozen=True)
class Fit:
    signal: np.ndarray
    field: np.ndarray
    loss: float
    steps: int
    evaluations: int


class Engine:
    def __init__(self, c, seed, guard=PAD):
        if guard not in (0, PAD):
            raise ValueError("Unexpected clock")
        original = pad(c) if guard else c
        self.seed = int(seed)
        self.origin = guard * HOP + 60
        self.output = generate(prepare(original, seed))
        self.analysis = Analysis(c.f0_hz, self.origin)
        self.bank = Filter(self.output.periodic, self.output.air, c.f0_hz, self.origin)

    def loss(self, target, rule):
        if not isinstance(target, Target) or len(target.db) != len(self.bank.pitch):
            raise ValueError("Expected a phase-free target")
        if min(rule.first, rule.second, rule.ridge, rule.smooth, rule.spectral) < 0:
            raise ValueError("Negative objective weight")
        weights = weight_mask(target)
        w = (weights, rule.first * weights, rule.second * weights)
        mod = self.bank.modulation(rule.mode)

        def value(x):
            fields = x.reshape(len(factors(rule.mode)), *target.db.shape)
            y, state = self.bank.response(fields, rule.mode, mod)
            error, d = self.analysis.evaluate(y, target, w)
            pen, der = penalty(fields, rule)
            grad = self.bank.transpose(d, state, rule.mode, mod) + der
            return float(error + pen), grad.ravel()

        return value

    def apply(self, field, mode):
        if (
            not np.isfinite(field).all()
            or (np.max(abs(field), axis=(1, 2)) > np.asarray(factors(mode)) + 1.0e-8).any()
        ):
            raise ValueError("Unbounded filter")
        y, _ = self.bank.response(field, mode, self.bank.modulation(mode))
        return normalize(y)

    def solve(self, target, rule=Rule()):
        if not 1 <= rule.steps <= 120:
            raise ValueError("Invalid iteration budget")
        fun = self.loss(target, rule)
        shape = (len(factors(rule.mode)), *target.db.shape)
        bound = np.repeat(np.asarray(factors(rule.mode)), target.db.size)
        result = minimize(
            fun,
            np.zeros(len(bound)),
            jac=True,
            method="L-BFGS-B",
            bounds=np.column_stack((-bound, bound)),
            options=dict(maxiter=rule.steps, maxcor=7, gtol=1.0e-7, ftol=1.0e-10),
        )
        if result.status not in (0, 1) or not np.isfinite(result.fun):
            raise ValueError("Unstable moment optimization: " + str(result.message))
        field = result.x.reshape(shape)
        return Fit(
            self.apply(field, rule.mode),
            field,
            float(result.fun),
            int(result.nit),
            int(result.nfev),
        )
