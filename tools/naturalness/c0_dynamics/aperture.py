"""Real band energies and temporal moments at two multiples of the local period.

Analysis emits three scalars per band, every ten milliseconds. There is
no phase, excitation trace or maximizing delay in this representation.
"""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from scipy.fft import rfft, irfft

from .control import HOP, SR, DB
from .moments import CENTERS, partition

STRIDE = 2
WIDTH = 1536
NFFT = 2304
FREQUENCY = np.fft.rfftfreq(NFFT, 1 / SR)
BASIS = partition(FREQUENCY)
TAPER = BASIS * (2.0 / NFFT)
TAPER[[0, -1]] *= 0.5
FLOOR = 1.0e-14


@dataclass(frozen=True)
class Target:
    db: np.ndarray
    first: np.ndarray
    second: np.ndarray

    def __post_init__(self):
        d = self.db
        if d.ndim != 2 or d.shape[1] != len(CENTERS) or not np.isfinite(d).all():
            raise ValueError("Invalid band power")
        for z in (self.first, self.second):
            if z.shape != d.shape or not np.isfinite(z).all() or np.max(abs(z)) > 1.000000001:
                raise ValueError("Invalid normalized temporal moment")


def frame(x, where, window, width):
    return np.pad(np.asarray(x, float), (width, width))[where] * window


def add(block, where, samples, width):
    y = np.bincount(where.ravel(), weights=block.ravel(), minlength=samples + 2 * width)
    return y[width : width + samples]


class Analysis:
    """Hann window and its transpose in sample time. Period estimates are provided by control."""

    def __init__(self, pitch, origin=0):
        self.rows = np.arange(0, len(pitch), STRIDE)
        f = np.asarray(pitch, float)[self.rows]
        if not len(f) or not np.isfinite(f).all() or ((f > 0) & (f < 60)).any():
            raise ValueError("Invalid speech pitch")
        self.voiced = f >= 60
        period = SR / np.maximum(f, 60)
        width = np.where(self.voiced, (5.5 * period).clip(768, WIDTH), 768)
        samples = np.arange(WIDTH) - WIDTH // 2
        self.window = 1 + np.cos(2 * np.pi * (samples[None, :] / width[:, None]).clip(-0.5, 0.5))
        self.window /= np.linalg.norm(self.window, axis=1, keepdims=True)
        self.pos = origin + HOP * self.rows[:, None] + samples + WIDTH
        c = np.cos(2 * np.pi / SR * period[:, None] * FREQUENCY)
        self.cos_a = c * self.voiced[:, None]
        self.cos_b = (2 * c**2 - 1.0) * self.voiced[:, None]

    def spectrum(self, wave):
        if wave.ndim != 1 or self.pos.max() >= len(wave) + 2 * WIDTH or self.pos.min() < 0:
            raise ValueError("Unknown measurement clock")
        return rfft(frame(wave, self.pos, self.window, WIDTH), n=NFFT, axis=1)

    def integrals(self, power):
        return np.stack(
            (power @ TAPER, (power * self.cos_a) @ TAPER, (power * self.cos_b) @ TAPER), axis=-1
        )

    def encode(self, wave):
        z = self.integrals(abs(self.spectrum(wave)) ** 2)
        e = z[:, :, 0].clip(FLOOR)
        return Target(10 * np.log10(e), z[:, :, 1] / e, z[:, :, 2] / e)

    def evaluate(self, wave, target, weight):
        """Return 1/2 weighted squared error and exact derivative with respect to output samples.

        The derivative is computed on generated signals exclusively. Physical
        power and both normalized moments share a denominator.
        """
        spec = self.spectrum(wave)
        p = spec.real**2 + spec.imag**2
        z = self.integrals(p)
        e = z[:, :, 0] + FLOOR
        r = z[:, :, 1] / e
        s = z[:, :, 2] / e
        err0 = 0.5 * np.log(e) - DB * target.db
        err1 = r - target.first
        err2 = s - target.second
        w0, w1, w2 = weight
        d0 = err0 * w0
        d1 = err1 * w1
        d2 = err2 * w2
        loss = 0.5 * (np.sum(err0 * d0) + np.sum(err1 * d1) + np.sum(err2 * d2))
        # TAPER includes the real-FFT endpoints. irfft supplies the same
        # weights, so the transpose uses twice the unweighted basis here.
        base = ((0.5 * d0 - r * d1 - s * d2) / e) @ BASIS.T
        base += ((d1 / e) @ BASIS.T) * self.cos_a
        base += ((d2 / e) @ BASIS.T) * self.cos_b
        derivative = irfft(2.0 * spec * base, n=NFFT, axis=1)[:, :WIDTH]
        dx = add(derivative * self.window, self.pos, len(wave), WIDTH)
        return float(loss), dx


def ellipse(q, r, s, floor=1.0e-12):
    """For 2D real gains, each feasible (r1,r2) belongs to a parametrized ellipse.

    Q positive definite; R and S symmetric. Degenerate ellipses are allowed.
    Linear map on a unit circle after whitening the power form.
    """
    if q.shape != r.shape or r.shape != s.shape or q.shape[-2:] != (2, 2):
        raise ValueError("Expected three 2x2 matrices")
    e, U = np.linalg.eigh(q)
    if np.any(e[..., 0] <= floor):
        raise ValueError("Power form must be positive definite")
    P = U / np.sqrt(e)[..., None, :]
    a = np.swapaxes(P, -1, -2)[..., None, :, :] @ np.stack([r, s], axis=-3) @ P[..., None, :, :]
    center = (a[..., 0, 0] + a[..., 1, 1]) / 2.0
    matrix = np.stack([(a[..., 0, 0] - a[..., 1, 1]) / 2.0, a[..., 0, 1]], axis=-1)
    return center, matrix, P


def reach(analysis, h, n, target):
    """Grid distance for local scalar gain ratios. Include the two pure channels."""
    H = analysis.spectrum(h)
    N = analysis.spectrum(n)
    A = analysis.integrals(abs(H) ** 2)
    B = analysis.integrals((H * N.conjugate()).real)
    C = analysis.integrals(abs(N) ** 2)
    desired = np.stack((target.first, target.second), axis=-1)

    def norm(u):
        return u[..., 1:] / u[..., :1].clip(FLOOR)

    ref = norm(A + 2 * B + C)
    delta = np.linalg.norm(ref - desired, axis=2)
    best = delta.copy()
    free = delta.copy()
    line = ref.copy()
    u = norm(A) - norm(C)
    proj = np.sum((desired - norm(C)) * u, axis=-1) / np.sum(u * u, axis=-1).clip(1.0e-18)
    line = norm(C) + proj.clip(0.0, 1.0)[:, :, None] * u
    for theta in np.arange(0, 180) * np.pi / 180:
        # Homogeneous coordinates with equal expected contributions at pi/4.
        a = np.cos(theta) / np.sqrt(A[:, :, :1].clip(FLOOR))
        b = np.sin(theta) / np.sqrt(C[:, :, :1].clip(FLOOR))
        trial = norm(a * a * A + 2 * a * b * B + b * b * C)
        error = np.linalg.norm(trial - desired, axis=2)
        free = np.minimum(free, error)
        if theta <= np.pi / 2:
            best = np.minimum(best, error)
    return dict(
        start=delta,
        positive=best,
        unrestricted=free,
        incoherent=np.linalg.norm(line - desired, axis=-1),
    )
