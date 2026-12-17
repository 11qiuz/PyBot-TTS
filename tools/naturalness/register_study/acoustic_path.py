"""Continuous log-spectrum coordinates and finite-time changes around phone trajectories."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.fft import dct
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import DB, compose, split, validate
from ..c0_dynamics.excitation import HZ
from . import channels, pronunciation, realign

COUNT = 56
SHAPE = slice(0, COUNT - 1)
LOUD = COUNT - 1
PITCH = COUNT
NOISE = slice(COUNT + 1, COUNT + 7)
WIDTH = COUNT + 7
SCALES = (2.1, 7.6)


def basis():
    # Linear splines on a compressed frequency axis. Keep the level separate.
    f = np.log1p(HZ / 850.0)
    j = (COUNT - 1) * (
        (f - np.log1p(75 / 850.0)) / (np.log1p(9800 / 850.0) - np.log1p(75 / 850.0))
    ).clip(0, 1)
    hats = (1.0 - np.abs(j[:, None] - np.arange(COUNT))).clip(0, 1)
    p = dct(np.eye(COUNT), norm="ortho", axis=0)
    decode = (p @ hats.T) * np.sqrt(COUNT)
    w = (HZ >= 50.0) * (HZ <= 9900.0) / (HZ + 850.0)
    encode = np.linalg.solve((decode * w) @ decode.T, decode * w).T
    if not np.allclose(decode @ encode, np.eye(COUNT), atol=1.0e-10):
        raise ValueError("Grid not invertible")
    return encode[:, 1:], decode[1:]


ENCODE, DECODE = basis()


def vectors(c):
    lev, sh = split(c.log_env)
    e = lev / DB
    loud = (e - np.percentile(e, 90.0)).clip(-46.0, 9.0)
    f = 12.0 * np.log2(c.f0_hz.clip(60.0) / 105.0)
    return np.column_stack(
        (
            sh / DB @ ENCODE,
            0.66 * loud,
            0.82 * np.where(c.voiced, f.clip(-10.0, 12.0), 0.0),
            3.2 * np.where(c.voiced[:, None], c.bap - 0.5, 0.0),
        )
    )


def bands(x, v):
    if x.ndim != 2 or len(x) != len(v) or len(v) == 0:
        raise ValueError("Bad temporal bands")
    fine = np.empty_like(x)
    smooth = np.empty_like(x)
    edges = np.r_[0, np.flatnonzero(np.diff(v)) + 1, len(v)]
    for j, k in zip(edges[:-1], edges[1:]):
        fine[j:k] = gaussian_filter1d(x[j:k], SCALES[0], axis=0, mode="nearest")
        smooth[j:k] = gaussian_filter1d(x[j:k], SCALES[1], axis=0, mode="nearest")
    return np.stack((smooth, fine - smooth, x - fine), axis=1)


@dataclass(frozen=True)
class Utterance:
    z: np.ndarray
    x: np.ndarray
    v: np.ndarray
    y: np.ndarray | None = None
    weight: np.ndarray | None = None


def source(c, w, b):
    return Utterance(pronunciation.features(w, b, c.voiced), vectors(c), c.voiced.copy())


def pair(c, w, b, ref, alignment):
    q = source(c, w, b)
    r = vectors(ref)
    at = alignment.ref_at
    y = realign.sample(r, at)
    both = realign.sample(ref.voiced.astype(float), at)
    agree = np.where(q.v, both, 1.0 - both)
    # Avoid fitting pitch or class statistics to a mixture with missing support.
    q0 = channels.fade((q.x[:, LOUD] / 0.66 + 35.0) / 13.0)
    q1 = channels.fade((y[:, LOUD] / 0.66 + 35.0) / 13.0)
    weight = alignment.confidence * alignment.voicing * agree * np.sqrt(q0 * q1)
    if q.x.shape != y.shape or np.min(weight) < 0 or np.max(weight) > 1.0 + 1e-8:
        raise ValueError("Unmatched enrollment pair")
    return Utterance(q.z, q.x, q.v, y, weight.clip(0, 1))


@dataclass(frozen=True)
class Gains:
    color: float = 0.86
    level: float = 0.0
    pitch: float = 0.0
    air: float = 0.0
    weak: float = 1.0

    def __post_init__(self):
        if not all(
            0.0 <= v <= 1.35 for v in (self.color, self.level, self.pitch, self.air, self.weak)
        ):
            raise ValueError("Invalid path strength")


def realize(c, delta, params=Gains()):
    if delta.shape != (len(c.voiced), WIDTH) or not np.isfinite(delta).all():
        raise ValueError("Unrecognized acoustic map")
    q = c.copy()
    v = c.voiced
    e, shape = split(c.log_env)
    loud = e / DB - np.percentile(e / DB, 90.0)
    a = channels.fade((loud + 42.0) / 18.0)
    w = np.where(v, 1.0, params.weak) * a
    if params.color or params.level:
        color = delta[:, SHAPE] @ DECODE
        # Blend the change, not the spectral surface itself, at a voicing edge.
        bias = gaussian_filter1d(17.0 * np.tanh(color / 17.0), 0.8, axis=0, mode="nearest")
        bias *= params.color * DB * w[:, None]
        pressure = gaussian_filter1d(10.0 * np.tanh(delta[:, LOUD] / 6.6), 0.82, mode="nearest")
        pressure *= params.level * DB * w
        q.log_env = compose(e + pressure, shape + bias)
    if params.pitch and v.any():
        bend = channels.within(delta[:, PITCH] / 0.82, v, 1.35)
        st = params.pitch * 4.0 * np.tanh(bend[v] / 4.0)
        q.f0_hz[v] = np.clip(q.f0_hz[v] * np.exp2(st / 12.0), 59.0, 240.0)
    if params.air and v.any():
        d = gaussian_filter1d(
            np.where(v[:, None], delta[:, NOISE], 0.0), 1.05, axis=0, mode="nearest"
        )
        q.bap[v] = np.clip(
            q.bap[v] + params.air * 0.46 * np.tanh(d[v] / (3.2 * 0.46)), 0.006, 0.985
        )
    return validate(q)
