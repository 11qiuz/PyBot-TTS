"""Amplitude concentration within a cycle, with no measured phase in the code."""

from __future__ import annotations

import numpy as np
from scipy.signal import firwin, butter, sosfiltfilt
from scipy.fft import rfft, irfft
from .control import HOP, SR
from .aperture import WIDTH, add, frame

FIR = firwin(121, (2600.0, 8150.0), pass_zero=False, fs=SR)
SHAPING = firwin(107, (2180.0, 9780.0), pass_zero=False, fs=SR)


def example(pulsed, period=160):
    """Deterministic harmonic probes with the same magnitudes and different concentration."""
    j = np.arange(25)
    frequency = j + 19
    if period <= 2 * max(frequency):
        raise ValueError("Test harmonics must be below Nyquist")
    angle = (np.pi * j * (j - 1) / (len(j) - 1)) if not pulsed else np.zeros(len(j))
    theta = 2 * np.pi * np.arange(period) / period
    return np.cos(theta[:, None] * frequency + angle).sum(axis=1)


def identity():
    a, b = example(True), example(False)
    ca, cb = abs(rfft(a)) ** 2, abs(rfft(b)) ** 2

    def info(x):
        p = x * x
        return dict(
            mod=float(abs(rfft(p)[1]) / p.sum()), kurtosis=float(np.mean(x**4) / p.mean() ** 2)
        )

    return dict(
        max_psd=float(np.max(abs(ca - cb)) / ca.max()),
        max_acf=float(np.max(abs(irfft(ca) - irfft(cb))) / irfft(ca)[0]),
        together=info(a),
        spread=info(b),
    )


def loud_gate(a, x):
    """Squared aperture. Normalize its expected power over a whole cycle."""
    z = 1.0 + a * x
    m = 1.0 + 3.0 * a**2 + 0.375 * a**4
    g = z**2 / np.sqrt(m)
    derivative = 2.0 * x * z / np.sqrt(m) - g * ((3.0 * a + 0.75 * a**3) / m)
    return g, derivative


def theoretical(a):
    """Modulation of the expected pressure squared for independent white excitation."""
    return (2.0 * a + 1.5 * a**3) / (1.0 + 3.0 * a**2 + 0.375 * a**4)


class Meter:
    """One real magnitude per frame. The angle of the reference is discarded."""

    def __init__(self, pitch, analysis):
        self.pos = analysis.pos
        self.win = analysis.window / analysis.window.sum(axis=1, keepdims=True)
        phase = (
            (2 * np.pi / SR)
            * np.asarray(pitch)[analysis.rows, None]
            * (np.arange(WIDTH) - WIDTH // 2)
        )
        self.c = np.cos(phase) * analysis.voiced[:, None]
        self.s = np.sin(phase) * analysis.voiced[:, None]

    def calculate(self, y):
        z = frame(np.convolve(y, FIR, mode="same"), self.pos, 1.0, WIDTH)
        q = (z * z) * self.win
        e = q.sum(axis=1) + 1.0e-13
        a = (q * self.c).sum(axis=1) / e
        b = (q * self.s).sum(axis=1) / e
        return z, e, a, b, np.sqrt(a * a + b * b + 1.0e-14)

    def encode(self, y):
        return self.calculate(y)[-1]

    def evaluate(self, y, target, weight):
        z, e, a, b, v = self.calculate(y)
        err = v - target
        w = weight * err
        direction = (
            self.c * (a / v)[:, None]
            + self.s * (b / v)[:, None]
            - v[:, None]
            + (1.0e-14 / v)[:, None]
        )
        g = 2 * self.win * z * direction * (w / e)[:, None]
        return float(err @ w / 2), np.convolve(add(g, self.pos, len(y), WIDTH), FIR, mode="same")


def pulse_observations(wave, pitch, ix, origin):
    """Independent readouts on different passbands with a shorter integration window.

    The synchrony statistic is a real cross-moment between high and low
    band power. It is invariant to a common rotation of cycle origin.
    """
    t = ix * HOP + origin
    k = np.arange(-840, 840)
    x = pitch[ix, None] * k / SR
    kernel = 1.0 + np.cos(np.pi * np.clip(x / 2.25, -1.0, 1.0))
    e = np.exp(2j * np.pi * x)
    values = {}
    terms = []
    for name, band in (("body", (380.0, 2300.0)), ("high", (3200.0, 9000.0))):
        p = sosfiltfilt(butter(4, band, fs=SR, btype="bandpass", output="sos"), wave) ** 2
        q = kernel * np.pad(p, 840)[t[:, None] + k + 840]
        q /= q.sum(1, keepdims=True).clip(1.0e-16)
        u = (q * e).sum(1)
        values[name + "_mod"] = abs(u)
        values[name + "_two"] = abs((q * (e**2)).sum(1))
        terms.append(u)
    values["sync"] = (terms[0] * terms[1].conj()).real
    values["separation"] = abs(terms[0] - terms[1])
    return values
