"""Keep coloured synthetic aspiration from favouring alternate glottal cycles.

A bounded exponential tilt toward two predicted autocorrelation moments.
Only the program's newly generated noise is processed. No measured pitch
track, audio file, recorded phase or target waveform is accepted.
"""

from __future__ import annotations
from dataclasses import replace, dataclass
import numpy as np
from scipy.fft import rfft, irfft
from scipy.ndimage import gaussian_filter1d, distance_transform_edt
from ..c0_dynamics.control import HOP, SR
from ..c0_dynamics.excitation import HZ
from ..register_study import channels, pressure
from ..harmonic_study import mixture as m

NFFT = 2048
F = np.fft.rfftfreq(NFFT, 1.0 / SR)
N = int(np.searchsorted(F, 4280.0))
BAND = channels.fade((F[:N] - 96.0) / 120.0) * channels.fade((4280.0 - F[:N]) / 540.0)
WIDTH = HOP * 6
WINDOW = np.hanning(WIDTH + 1)[:-1]
OFFSETS = np.arange(-WIDTH // 2, WIDTH // 2)


def average(x, y):
    return np.einsum("ij,ij->i", x, y)


def normalized(x):
    power = x * BAND
    return power / np.maximum(np.sum(power, axis=1, keepdims=True), 1.0e-30)


def moments(x, cosine):
    a, b = cosine
    p = normalized(x)
    return np.column_stack((average(p, a), average(p, b)))


def tilt(x, cosine, target, strength):
    """One damped dual step. The original per-window energy is conserved."""
    if not -1.5 <= strength <= 1.5 or x.shape[1] != N:
        raise ValueError("Invalid correction")
    a, b = cosine
    p = normalized(x)
    u, v = average(p, a), average(p, b)
    aa = average(p, a * a) - u * u + 0.036
    ab = average(p, a * b) - u * v
    bb = average(p, b * b) - v * v + 0.036
    det = aa * bb - ab * ab
    if np.min(det) <= 0.0:
        raise ValueError("Singular covariance")
    du, dv = target[:, 0] - u, target[:, 1] - v
    alpha = (bb * du - ab * dv) / det
    beta = (aa * dv - ab * du) / det
    field = strength * (a * alpha[:, None] + b * beta[:, None])
    odds = np.exp(0.70 * np.tanh(field / 0.70))
    scale = np.maximum(average(p, odds), 1.0e-12)
    odds = np.where((p.sum(1) > 0.99)[:, None], odds / scale[:, None], 1.0)
    gain = 1.0 + BAND * (odds - 1.0)
    if (
        np.min(gain) < 0.24
        or np.max(gain) > 4.06
        or not np.allclose((x * gain).sum(1), x.sum(1), rtol=1.0e-10, atol=1.0e-12)
    ):
        raise ValueError("Changed spectral budget")
    return gain


@dataclass(frozen=True)
class Layout:
    pos: np.ndarray
    cells: np.ndarray
    envelope: np.ndarray
    dose: np.ndarray
    n: int
    denominator: np.ndarray
    pitch: np.ndarray
    expected: np.ndarray

    def cosine(self, ratio=1.0):
        if not 0.60 <= ratio <= 1.55:
            raise ValueError("Unknown control pitch ratio")
        a = np.cos((2 * np.pi / ratio) * F[None, :N] / self.pitch[:, None])
        return a, 2 * a * a - 1.0

    def analyze(self, y):
        return rfft(y[self.cells] * WINDOW, n=NFFT, axis=1)[:, :N]

    def update(self, delta):
        diff = irfft(delta, n=NFFT, axis=1)[:, :WIDTH] * WINDOW
        diff *= self.dose[:, None]
        x = np.bincount(self.cells.ravel(), diff.ravel(), minlength=self.n)
        return self.envelope * x / self.denominator


def prepare(src):
    c = src.control
    v = c.voiced
    n = len(v) * HOP
    db = pressure.db(m.power(src))
    strength = channels.fade((db - np.percentile(db, 90.0) + 33.0) / 17.0)
    depth = distance_transform_edt(np.r_[False, v, False])[1:-1]
    dose = channels.fade((depth - 1.0) / 2.5) * strength
    pos = np.flatnonzero(dose > 0)
    ok = (pos * HOP + HOP // 2 >= WIDTH // 2) & (pos * HOP + HOP // 2 <= n - WIDTH // 2)
    pos = pos[ok]
    if not len(pos):
        return None
    # Spectrum expected for a locally frozen tract under a unit-variance drive.
    # Include smoothing from the time and frequency resolution of the window.
    spec = gaussian_filter1d(src.magnitude_n[:, : N // 2 + 6] ** 2, 1.27, axis=0, mode="nearest")[
        pos
    ]
    spec = gaussian_filter1d(spec, 1024.0 / WIDTH / np.sqrt(3.0), axis=1)
    expected = np.empty((len(pos), N))
    k = np.arange(N) // 2
    expected[:] = spec[:, k] + (np.arange(N) % 2) * 0.5 * (spec[:, k + 1] - spec[:, k])
    if HZ[1] != 2 * F[1]:
        raise ValueError("Unexpected grid")
    cells = HOP * pos[:, None] + HOP // 2 + OFFSETS
    # Sixfold Hann overlap in interior. Keep its full denominator also at an
    # edge so missing windows fade the adjustment out.
    den = np.sum(WINDOW.reshape(-1, HOP) ** 2, axis=0)
    env = channels.fade((depth - 0.50) / 2.0)
    taper = np.interp((np.arange(n) + 0.5) / HOP - 0.5, np.arange(len(v)), env)
    taper *= np.repeat(v, HOP)
    return Layout(pos, cells, taper, dose[pos], n, np.tile(den, len(v)), c.f0_hz[pos], expected)


def adjust(engine, *, layout=None, ratio=1.0, strength=0.94, passes=3):
    if not 1 <= passes <= 5:
        raise ValueError("Invalid number of updates")
    if strength == 0:
        return engine
    g = prepare(engine.src) if layout is None else layout
    if g is None:
        return engine
    if g.n != len(engine.air) or not np.array_equal(g.pitch, engine.src.control.f0_hz[g.pos]):
        raise ValueError("Clock differs")
    cos = g.cosine(ratio)
    target = moments(g.expected, cos)
    y = engine.air
    for _ in range(passes):
        f = g.analyze(y)
        gain = tilt(abs(f) ** 2, cos, target, strength)
        y = y + g.update((np.sqrt(gain) - 1.0) * f)
    inactive = np.repeat(~engine.src.control.voiced, HOP)
    if not np.isfinite(y).all() or not np.array_equal(y[inactive], engine.air[inactive]):
        raise ValueError("Altered unvoiced excitation")
    return replace(engine, air=y)
