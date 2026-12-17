"""A conditional distribution of exhalation envelopes after a level crossing.

The model contains regression coefficients and a few smooth directions of
variation. No individual contours, microphone samples, residuals or phases.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import HOP, SR
from ..c0_dynamics.corpus import read
from ..c0_dynamics.excitation import HZ
from . import channels, corpus, quiet as q

N = 32
K = 24
D = K + 1
F = 2048
HANN = np.hanning(672)
BAND = np.geomspace(60 + 470.0, 8620 + 470.0, K + 1) - 470.0
BIN = np.searchsorted(np.fft.rfftfreq(F, 1 / SR), BAND)
MID = np.sqrt(BAND[:-1] * BAND[1:])
GRID = np.stack([np.interp(np.log1p(HZ / 450.0), np.log1p(MID / 450.0), a) for a in np.eye(K)])
CUTOFF = channels.fade((HZ - 60.0) / 205.0) * channels.fade((10700.0 - HZ) / 2380.0)
BASIS = 12
FILE = corpus.DOCS / "exhalation-model.json"


@dataclass(frozen=True)
class Original:
    power: float
    level: np.ndarray
    color: np.ndarray


def observe(y, n, real=False):
    t = np.arange(n) * HOP + (0 if real else HOP // 2)
    pos = np.minimum(t, len(y) - 1)
    parts = np.pad(y, len(HANN) // 2)[pos[:, None] + np.arange(len(HANN))]
    energy = np.abs(rfft(parts * HANN, n=F, axis=1)) ** 2
    band = np.add.reduceat(energy, BIN, axis=1)[:, :-1]
    total = band.sum(1)
    scale = float(np.percentile(total, 90.0))
    if not np.isfinite(scale) or scale <= 1e-14:
        raise ValueError("No audible speech")
    level = 10 * np.log10(total / scale + 10**-4.8)
    log = 10 * np.log10(band / total[:, None].clip(1e-16) + 0.00032)
    return Original(scale, level, log - log.mean(1, keepdims=True))


def input_vector(obs, i):
    a = obs.color[i - 5 : i].mean(0)
    b = obs.color[i : i + 5].mean(0)
    lev = obs.level[i - 5 : i + 5].reshape(2, -1).mean(1)
    if i < 5 or i + 5 > len(obs.level):
        raise ValueError("Expected ten frames")
    return np.r_[a, b, lev]


def output_vector(obs, i):
    p = slice(i, i + N)
    return np.column_stack([obs.level[p], obs.color[p]])


def extracted(obs):
    ix = q.intervals(obs.level)
    return [
        (input_vector(obs, i), output_vector(obs, i))
        for i, j in ix
        if i >= 10 and j <= len(obs.level) - 10 and j - i >= q.BASE.length
    ]


@dataclass(frozen=True)
class Model:
    mean: np.ndarray
    start: np.ndarray
    filters: np.ndarray
    axes: np.ndarray

    def as_dict(self):
        return {k: getattr(self, k).tolist() for k in self.__annotations__}

    def validate(self):
        dims = (N, D)
        for key, shape in [
            ("mean", dims),
            ("start", (2 * D,)),
            ("filters", (2 * D, *dims)),
            ("axes", (BASIS, *dims)),
        ]:
            q = getattr(self, key)
            if q.shape != shape or not np.isfinite(q).all():
                raise ValueError("Invalid emission profile")
        return self

    def predict(self, x, mode="fit"):
        d = x - self.start
        if mode == "mean":
            return self.mean
        if mode == "carry":
            y = self.mean.copy()
            y[:, 1:] += d[K : 2 * K]
            return y
        if mode == "static":
            y = self.mean.copy()
            y[:, 1:] = np.mean(self.mean[7:24, 1:], axis=0)
            return y
        if mode not in ("fit", "reverse", "both", "level", "shape"):
            raise ValueError("Unknown trajectory")
        sign = -1.0 if mode == "reverse" else 1.0
        step = sign * np.einsum("i,itj->tj", d, self.filters)
        if mode == "level":
            step[:, 1:] = 0.0
        if mode == "shape":
            step[:, 0] = 0.0
        return self.mean + step


def fit(x, y):
    if len(x) != len(y) or len(x) < 40:
        raise ValueError("Underpopulated")
    xbar = x.mean(0)
    X = x - xbar
    weight = channels.fade((y[:, :, 0] + 45.0) / 14.0)
    z = y.copy()
    mu = np.einsum("ij,ijk->jk", weight, y[:, :, 1:]) / weight.sum(0)[:, None].clip(1e-5)
    z[:, :, 1:] = mu + (y[:, :, 1:] - mu) * weight[:, :, None]
    z = gaussian_filter1d(z, 1.05, axis=1, mode="nearest")
    mean = z.mean(0)
    s = np.sqrt(np.mean(X**2, axis=0) + 3.5**2)
    f = X / s
    p = len(x) * np.r_[np.full(K, 2.45), np.full(K, 1.6), 0.85, 0.55]
    H = f.T @ f + np.diag(p)
    coeff = np.linalg.solve(H, f.T @ (z - mean).reshape(len(x), -1)) / s[:, None]
    innovations = (z - mean).reshape(len(x), -1) - X @ coeff
    # Correlated sampling. Include the common pressure direction at a comparable scale.
    w = np.tile(np.r_[3.75, np.ones(K)], N)
    B = innovations * w / np.sqrt(len(x) - 1)
    _, V = np.linalg.eigh(B @ B.T)
    axes = V[:, -BASIS:][:, ::-1].T @ B / w
    lead = np.argmax(abs(axes), axis=1)
    axes *= np.sign(axes[np.arange(BASIS), lead, None])
    return Model(mean, xbar, coeff.reshape(2 * D, N, D), axes.reshape(BASIS, N, D)).validate()


@lru_cache(maxsize=1)
def load():
    d = read(FILE)
    return Model(**{k: np.asarray(v) for k, v in d["profile"].items()}).validate()
