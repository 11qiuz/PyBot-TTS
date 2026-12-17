"""Predict realizable band moments from ordinary C0 controls without an extra recording.

The physical baseline integrates continuous noise and sums the pulse comb
on its own harmonic lattice. A separate, small ridge fit on other speakers
can correct systematic discrepancies in static or time-dependent features.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import convolve1d

from .control import HOP, SR
from .excitation import HZ
from .moments import CENTERS, Moments, partition, WINDOW

BANDS = partition(HZ)
INTEGRAL = BANDS.copy() * (2.0 / 1024)
INTEGRAL[[0, -1]] *= 0.5
AP = np.asarray([500.0, 1500.0, 3000.0, 6000.0, 9000.0, 10900.0])
AP_TO_BAND = np.column_stack([np.interp(CENTERS, AP, row) for row in np.eye(len(AP))])
ACF = np.correlate(WINDOW, WINDOW, "full")[len(WINDOW) - 1 :]
SAMPLES = np.arange(len(WINDOW)) - len(WINDOW) // 2
CONTEXT = np.bincount(np.rint(SAMPLES / HOP).astype(int) + 3, weights=WINDOW**2)


@dataclass(frozen=True)
class Basis:
    analytic: Moments
    static: np.ndarray
    motion: np.ndarray
    active: np.ndarray
    voiced: np.ndarray


def convolve(x):
    return convolve1d(x, CONTEXT, axis=0, mode="nearest")


def comb(c):
    """Bandwise power on the commanded harmonic grid with no source coloration."""
    pitch = np.maximum(c.f0_hz, 55.0)
    n = int(np.floor(12000.0 / max(pitch[c.voiced].min(), 55.0))) if c.voiced.any() else 1
    hz = pitch[:, None] * np.arange(1, n + 1)
    bins = np.minimum(hz * (1024.0 / SR), 511.999999)
    k = bins.astype(int)
    j = np.arange(len(pitch))[:, None]
    d = bins - k
    h = (1.0 - d) * c.log_env[j, k] + d * c.log_env[j, k + 1]
    mass = (2.0 * pitch[:, None] / SR) * np.exp(2.0 * h) * (hz < 12000.0) * c.voiced[:, None]
    basis = partition(hz.ravel()).reshape(*hz.shape, len(CENTERS))
    return np.einsum("tf,tfb->tb", mass, basis)


def log(p):
    return 10.0 * np.log10(p.clip(1.0e-16))


def calculate(c):
    # Energy is in power units until the final log. This is important near stops.
    v = c.voiced
    p = np.exp(2.0 * c.log_env)
    integrated = p @ INTEGRAL
    level = integrated.sum(axis=1, keepdims=True)
    sampled = comb(c)
    coverage = sampled.sum(1, keepdims=True) / level.clip(1.0e-16)
    scale = np.where(v[:, None], np.clip(2.0 * c.bap, 0.0, 0.997), 1.0)
    air = (scale**2) @ AP_TO_BAND.T
    hp = (1.0 - air) * sampled
    npower = air * integrated
    blend = (hp + npower).clip(1.0e-20)
    fraction = hp / blend
    mean_p = blend * (level / blend.sum(axis=1, keepdims=True))
    # Finite-window autocorrelation at one period. For a stationary pulse train,
    # a longer lag loses window support even when there is no aspiration.
    f = np.maximum(c.f0_hz, 55.0)
    w = np.interp(SR / f, np.arange(len(ACF)), ACF)[:, None] * v[:, None]
    instant_db = log(mean_p)
    instant_rho = fraction * w
    temporal = convolve(mean_p)
    rho = convolve(instant_rho * mean_p) / temporal.clip(1.0e-16)
    rho = np.where(v[:, None], rho.clip(0.0, 0.995), 0.0)
    analytic = Moments(log(temporal), rho)
    lp = log(level)
    motion_level = lp - np.percentile(lp, 90.0)
    gate = np.clip((motion_level[:, 0] + 45.0) / 15.0, 0.0, 1.0)

    def tile(value):
        if value.ndim == 1:
            value = value[:, None]
        return np.broadcast_to(value, integrated.shape)

    def stack(values):
        return np.stack([tile(x) for x in values], axis=2)

    def context(x):
        return [
            x[:, np.arange(x.shape[1]).clip(1) - 1],
            x[:, np.minimum(np.arange(x.shape[1]) + 1, x.shape[1] - 1)],
        ]

    def shift(x, i):
        return x[np.clip(np.arange(len(x)) + i, 0, len(x) - 1)]

    def motion(x, d=2):
        return (shift(x, d) - shift(x, -d)) * 0.5

    def spread(x):
        return np.sqrt(np.maximum(0.0, convolve(x * x) - convolve(x) ** 2))

    # Each channel uses its own linear model. None of these descriptors depend
    # on a clean utterance, target timing, transcript or generated phase.
    sp = log(integrated) - lp
    geo = (c.log_env @ BANDS) / BANDS.sum(0) * (20 / np.log(10.0))
    fine = log(integrated) - 10.0 * np.log10(INTEGRAL.sum(0)) - geo
    fs = np.log2(f[:, None] / 160.0) * v[:, None]
    diff = (log(sampled) - log(integrated)).clip(-14.0, 10.0) * v[:, None]
    mismatch = (instant_db - log(integrated)).clip(-14.0, 10.0)
    ap = c.bap @ AP_TO_BAND.T
    vscale = np.where(v[:, None], w, 0.0)
    frequency = CENTERS / f[:, None]
    base = stack(
        [
            np.ones(len(f)),
            v,
            fs,
            fs**2,
            vscale,
            sp.clip(-75.0),
            np.minimum(sp + 35.0, 0.0),
            *context(sp.clip(-75.0)),
            fine.clip(-5.0, 15.0),
            diff,
            diff * ap,
            coverage.clip(0.0, 4.0),
            mismatch,
            ap,
            ap**2,
            air,
            fraction,
            instant_rho,
            np.cos(2.0 * np.pi * frequency) * v[:, None],
            (ap * sp).clip(-65.0),
            fs * ap,
            *(c.bap[:, i] for i in range(6)),
        ]
    )
    delta_p = (instant_db - log(temporal)).clip(-12.0, 12.0)
    smoothness = spread(sp).clip(0.0, 12.0)
    local = convolve(v.astype(float)[:, None])
    extra = stack(
        [
            delta_p,
            abs(delta_p),
            delta_p * fs,
            (lp - log(convolve(level))).clip(-12.0, 10.0),
            spread(lp).clip(0.0, 12.0),
            smoothness,
            (sp - convolve(sp)).clip(-12.0, 12.0),
            motion(sp).clip(-12.0, 12.0),
            abs(motion(sp)).clip(0.0, 12.0),
            motion(lp).clip(-12.0, 12.0),
            motion(ap),
            abs(motion(ap)),
            ap - convolve(ap),
            spread(ap),
            convolve(ap),
            convolve(fraction),
            rho,
            instant_rho - rho,
            local,
            local * ap,
            motion(v.astype(float)),
            spread(fs).clip(0.0, 0.16),
            abs(motion(fs)).clip(0.0, 0.2),
            motion(fs).clip(-0.2, 0.2),
            np.cos(2.0 * np.pi * frequency) * spread(fs).clip(0, 0.16),
            np.tanh(motion(lp) / 4) * np.tanh(motion(sp) / 4),
        ]
    )
    return Basis(analytic, base, extra, gate, v)
