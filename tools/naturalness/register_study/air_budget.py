"""Restore a local variance budget on synthetic airflow without recording phases."""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.fft import irfft, rfft
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import HOP
from ..c0_dynamics.excitation import HZ
from . import innovations as pulse

WIN = 6 * HOP
WINDOW = np.hanning(WIN + 1)[:-1]
SHIFTS = np.arange(-WIN // 2, WIN // 2)
STEPS = np.arange(-WIN // (2 * HOP), WIN // (2 * HOP))
KERNEL = (WINDOW**2).reshape(-1, HOP).sum(1)
NFFT = (len(HZ) - 1) * 2


@lru_cache(maxsize=10)
def split(count):
    if count == 1:
        return np.ones((len(HZ), 1))
    if count < 4 or count > 96:
        raise ValueError("Invalid grid")
    s = np.log1p(HZ / 330.0)
    j = (count - 1) * s / s[-1]
    bank = np.maximum(0.0, 1.0 - abs(j[:, None] - np.arange(count)[None, :]))
    if not np.allclose(bank.sum(1), 1.0):
        raise ValueError("Spectral coverage")
    return bank


@dataclass(frozen=True)
class Frame:
    idx: np.ndarray
    valid: np.ndarray
    n: int

    @classmethod
    def make(cls, n):
        if n <= 0 or n % HOP:
            raise ValueError("Missing source frames")
        grid = np.arange(0, n + 1, HOP)[:, None] + SHIFTS
        ok = (grid >= 0) & (grid < n)
        return cls(grid.clip(0, n - 1), ok, n)

    def analyze(self, x):
        if x.shape != (self.n,):
            raise ValueError("Wrong noise length")
        seg = x[self.idx] * self.valid * WINDOW
        return rfft(seg, n=NFFT, axis=1)

    def add(self, f):
        u = irfft(f, n=NFFT, axis=1)[:, :WIN] * WINDOW
        a = np.bincount(self.idx.ravel(), (u * self.valid).ravel(), minlength=self.n)
        b = np.bincount(self.idx.ravel(), (self.valid * WINDOW**2).ravel(), minlength=self.n)
        if min(b) < 0.01:
            raise ValueError("Missing support")
        return a / b


def budget(src, bank):
    # Diagonal approximation for a white carrier and a slowly varying tract.
    # Smooth the predicted squared magnitude by the main lobe of the Hann window.
    p = (
        gaussian_filter1d(src.magnitude_n**2, NFFT / (WIN * np.sqrt(3.0)), axis=1, mode="reflect")
        @ bank
    )
    center = np.arange(len(p) + 1)[:, None] + STEPS
    return np.einsum("ijk,j->ik", np.pad(p, ((3, 3), (0, 0)))[center + 3], KERNEL)


def adjust(src, n, mode="expected", count=26, passes=1, depth=1.0, gate=None):
    if mode == "none":
        return n
    if passes not in (1, 2, 3, 4) or not 0.0 <= depth <= 1.5:
        raise ValueError("Unsupported correction")
    bank = split(count)
    frame = Frame.make(len(n))
    if mode == "expected":
        match = budget(src, bank)
    elif mode == "control":
        if gate is None:
            raise ValueError("No generated aperture")
        carrier = pulse.air(src, gate, pulse.Settings())
        match = abs(frame.analyze(carrier)) ** 2 @ bank
    else:
        raise ValueError("Unknown budget")
    floor = max(float(np.mean(match)) * 1e-9, 1e-22)
    # Mainly at unvoiced sites. The fade crosses both types of boundary.
    p = gaussian_filter1d((~src.control.voiced).astype(float), 1.25, mode="nearest")
    w = 0.5 * (np.r_[p[0], p] + np.r_[p, p[-1]])
    for _ in range(passes):
        f = frame.analyze(n)
        obs = abs(f) ** 2 @ bank
        db = 0.5 * np.log((match + floor) / (obs + floor))
        g = depth * w[:, None] * np.tanh(db)
        n = frame.add(f * np.exp(g @ bank.T))
    if not np.all(np.isfinite(n)):
        raise ValueError("Unstable aspiration")
    return n


def render(src, opts, **kwargs):
    h, g = pulse.pulses(src, opts)
    n = pulse.air(src, g, opts)
    n = adjust(src, n, gate=g, **kwargs)
    return pulse.finish(src, h, n)
