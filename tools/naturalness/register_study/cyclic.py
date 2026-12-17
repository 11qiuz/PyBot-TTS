"""W30b. Directional moments of a periodic train plus stationary Gaussian turbulence.

No microphone angle is estimated. The model only alters the analytic synthesis law.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
from functools import lru_cache
import numpy as np
from scipy.fft import rfft, irfft
from ..c0_dynamics.control import DB, SR
from ..c0_dynamics.corpus import read
from ..c0_dynamics.excitation import HZ
from . import pulse_form as pf, channels, arrow, corpus

N = 256
K = np.arange(1 + N // 2)
LAGS = 2 * arrow.FRACTIONS
SINE = np.sin(2 * np.pi * K[:, None] * LAGS[None, :] / N)
COSINE = np.cos(2 * np.pi * K[:, None] * LAGS[None, :] / N)
NC = 4
NF = 3
D = len(LAGS)
PROFILE = corpus.DOCS / "directional.json"
MODES = ("constant", "pitch", "context", "third", "direction")
BASE = pf.BASE.params
# Relative prior scales. Keep the minimum-phase response near the starting value.
SCALE = np.array([0.74, 1.0, 0.36, 0.73])


@dataclass(frozen=True)
class Train:
    amplitude: np.ndarray
    air_power: np.ndarray
    increment: np.ndarray
    basis: np.ndarray
    context: np.ndarray


def components(engine):
    return np.stack(
        [engine.delta - np.pi, np.ones_like(engine.delta), engine.minimum, engine.pole_shift],
        axis=2,
    )


def evaluate(knots, f):
    if len(knots) != len(f):
        raise ValueError("Mismatched frequency grid")
    x = (f / (SR / 1024.0)).clip(0.0, 511.9999999)
    i = x.astype(int)
    a = x - i
    j = np.arange(len(f))[:, None]
    if knots.ndim == 3:
        a = a[:, :, None]
    return (1.0 - a) * knots[j, i] + a * knots[j, i + 1]


def context(engine, hz):
    f = engine.f
    knots = evaluate(engine.gain, np.column_stack([f, 2.0 * f, 3.0 * f]))
    contrast = np.log((knots[:, 0] + 1.0e-12) / (knots[:, 1] + 1.0e-12)) / DB
    return np.column_stack(
        (np.ones(len(f)), np.tanh(4.0 * np.log2(f / hz)), np.tanh(contrast / 8.0))
    )


def observation(engine, ids, hz):
    """Sample only synthetic pulse filters at integer multiples of command pitch."""
    import pybot_cyber_larynx._cycles as cyc

    f = engine.f[ids]
    harmonics = f[:, None] * K[None, :]
    phi = evaluate(components(engine)[ids], harmonics)
    band = np.exp(-DB * channels.loss(engine.src, HZ.clip(1.0, SR / 2 - 0.1)))
    band[0] = 0.0
    gain = evaluate(engine.gain[ids] * band, harmonics)
    gain[(harmonics >= SR / 2) | (harmonics == 0.0)] = 0.0
    gain[:, -1] = 0.0
    gain *= np.sqrt(f / SR)[:, None]
    power = 2.0 * gain**2
    mag = cyc._sample(engine.src.magnitude_n, engine.at[ids]) * band
    air = (2.0 / 1024.0) * mag**2
    air[:, [0, -1]] *= 0.5
    total = power.sum(1) + air.sum(1)
    if np.any(total < 1.0e-16):
        raise ValueError("Empty pulse")
    # The expectation of the autocorrelation of the noise is a cosine transform.
    wave = np.cos(2 * np.pi * f[:, None, None] ** -1 * HZ[None, :, None] * LAGS[None, None, :] / N)
    r = power @ COSINE + np.einsum("ij,ijk->ik", air, wave)
    difference = (2.0 - 2.0 * r / total[:, None]).clip(1.0e-6)
    x = context(engine, hz)[ids]
    return Train(N * gain / np.sqrt(total[:, None]), air.sum(1) / total, difference, phi, x)


def harmonic(weights, z):
    """The imaginary cross-spectrum of powers of the *generated* periodic function."""
    return (-4.0 / (N * N)) * ((weights.conj() * z).imag @ SINE)


def cyclic_moments(z, m, increment):
    x = irfft(z, axis=1)
    x2 = x * x
    x3 = x * x2
    u = rfft(x2, axis=1)
    v = rfft(x3, axis=1)
    third = x3.mean(1)
    fourth = (x2 * x2).mean(1) + 6.0 * (1.0 - m) * m + 3.0 * m * m
    d4 = harmonic(v, z) / fourth[:, None]
    d3 = 3.0 * harmonic(u, z) * increment ** (-1.5)
    features = np.column_stack((d4, third[:, None] * d3, np.log(fourth), third**2))

    def back(gradient):
        # d/dx mean(x**p * A x) = [p x**(p-1) * A x - A(x**p)] / N,
        # with A a real antisymmetric circulant lag operator.
        g4 = gradient[:, :D] / fourth[:, None]
        g3 = 3.0 * (gradient[:, D : 2 * D] * third[:, None]) * increment ** (-1.5)
        gm4 = (gradient[:, -2] - (gradient[:, :D] * d4).sum(1)) / fourth
        gm3 = 2.0 * gradient[:, -1] * third + (gradient[:, D : 2 * D] * d3).sum(1)
        a4 = 2j * (g4 @ SINE.T)
        a3 = 2j * (g3 @ SINE.T)
        grad = 3.0 * x2 * irfft(a4 * z, axis=1) + 2.0 * x * irfft(a3 * z, axis=1)
        grad -= irfft(a4 * v + a3 * u, axis=1)
        grad += 4.0 * x3 * gm4[:, None] + 3.0 * x2 * gm3[:, None]
        return (-2.0 / (N * N)) * (rfft(grad, axis=1).conj() * z).imag

    return features, back


def evaluate_form(batch, theta):
    angles = np.pi + np.einsum("if,ikf->ik", batch.context @ theta, batch.basis)
    z = batch.amplitude * np.exp(1j * angles)
    features, back = cyclic_moments(z, batch.air_power, batch.increment)

    def backward(g):
        return batch.context.T @ np.einsum("ik,ikf->if", back(g), batch.basis)

    return features, backward


def target(y, sites):
    q = arrow.observe(y, sites, True, False)
    return np.column_stack((q["orientation"], q["cubic"], q["sharpness"], q["asymmetry"] ** 2))


def join(items):
    return Train(
        **{k: np.concatenate([getattr(x, k) for x in items]) for k in Train.__annotations__}
    )


def material(sp, mode):
    if mode not in MODES:
        raise ValueError("Unknown profile")
    p = load()[sp]
    return p["hz"], np.asarray(p["models"][mode]["parameters"])


@lru_cache(maxsize=1)
def load():
    d = read(PROFILE)
    if set(d) != set(corpus.VOICES[:3]):
        raise ValueError("Unexpected profile set")
    for v in d.values():
        if not 65.0 <= v["hz"] <= 350.0 or set(v["models"]) != set(MODES):
            raise ValueError("Invalid calibration")
        for m in v["models"].values():
            b = np.asarray(m["parameters"])
            if b.shape != (NF, NC) or not np.isfinite(b).all() or np.max(abs(b)) > 5.0:
                raise ValueError("Wrong orientation parameters")
    return d


def render(engine, hz, theta, arrangement="keep"):
    z = context(engine, hz)
    if arrangement == "invert":
        z[:, 1:] *= -1.0
    elif arrangement == "shuffle":
        z = np.roll(z, len(z) // 2, axis=0)
    elif arrangement == "mean":
        z[:] = z.mean(axis=0)
    elif arrangement != "keep":
        raise ValueError(arrangement)
    change = z @ theta
    phi = np.pi + np.einsum("ij,ikj->ik", change, components(engine))
    return pf.render(replace(engine, delta=phi), pf.Form(offset=0.0, tract=0.0, poles=0.0))
