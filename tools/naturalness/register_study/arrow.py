"""Polarity-invariant time asymmetry, computed from real moments, no phase analysis."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import distance_transform_edt
from ..c0_dynamics.control import SR, HOP, DB, level

STEPS = np.array([1, 3, 6, 10, 15, 20, 26, 32, 40, 48, 60, 68, 81, 94])
FRACTIONS = np.array([2, 4, 7, 10, 13, 17, 22, 26, 32, 40, 48, 57])
NAMES = ("orientation", "cubic", "energy", "sharpness", "asymmetry", "repeat")


@dataclass(frozen=True)
class Sites:
    ix: np.ndarray
    period: np.ndarray
    rms: np.ndarray


def choose(c):
    db = level(c.log_env) / DB
    db = db - np.percentile(db, 92.0)
    valid = (distance_transform_edt(np.r_[False, c.voiced, False])[1:-1] >= 6) & (db > -17.0)
    j = np.flatnonzero(valid & (c.f0_hz >= 62.0) & (c.f0_hz <= 355.0))[::3]
    if len(j) < 3:
        raise ValueError("Insufficient interior voicing")
    return Sites(j, SR / c.f0_hz[j], db[j])


def windows(y, sites, real=False, scale=True):
    mid = sites.ix * HOP + (0.0 if real else HOP / 2.0)
    if scale:
        t = mid[:, None] + (np.arange(512) - 255.5) * sites.period[:, None] / 128.0
        return np.interp(t, np.arange(len(y)), y, left=0.0, right=0.0)
    z = np.pad(y, 480)
    return z[np.minimum(mid.astype(int), len(y) - 1)[:, None] + np.arange(960)]


def standard(z):
    z = z - z.mean(1, keepdims=True)
    rms = np.sqrt(np.mean(z * z, 1, keepdims=True))
    return z / rms.clip(1.0e-12)


def descriptors(z, steps, circular=False):
    x = standard(z)
    n = len(x)
    cube = np.mean(x * x * x, 1)
    fourth = np.mean((x * x) ** 2, 1).clip(1.0e-9)
    d4 = np.empty((n, len(steps)))
    c3 = np.empty_like(d4)
    energy = np.empty_like(d4)

    def skew(y):
        q = y - y.mean(1, keepdims=True)
        h = q * q
        return np.mean(q * h, 1) / np.mean(h, 1).clip(1.0e-10) ** 1.5

    for i, lag in enumerate(steps):
        if circular:
            a, b = x, np.roll(x, -int(lag), axis=1)
        else:
            a, b = x[:, :-lag], x[:, lag:]
        delta = b * b - a * a
        d4[:, i] = -np.mean(a * b * delta, 1) / fourth
        c3[:, i] = cube * skew(b - a)
        energy[:, i] = skew(delta)
    return dict(
        orientation=d4,
        cubic=c3,
        energy=energy,
        sharpness=np.log(fourth)[:, None],
        asymmetry=np.abs(cube)[:, None],
    )


def observe(y, sites, real=False, fixed=True):
    x = windows(y, sites, real, True)
    out = descriptors(x, FRACTIONS)
    z = standard(x)
    a, b = z[:, :-128], z[:, 128:]
    out["repeat"] = np.sum(a * b, 1, keepdims=True) / np.sqrt(
        np.maximum(1.0e-16, np.sum(a * a, 1, keepdims=True) * np.sum(b * b, 1, keepdims=True))
    )
    if fixed:
        other = descriptors(windows(y, sites, real, False), STEPS)
        out.update({"fixed_" + k: v for k, v in other.items()})
    if any(not np.isfinite(q).all() for q in out.values()):
        raise ValueError("Invalid orientation")
    return out


def spectrum(y, sites, real=False):
    from scipy.fft import rfft

    z = windows(y, sites, real, False)
    p = abs(rfft(z * np.hanning(z.shape[1]), n=2048)) ** 2
    a = np.geomspace(270.0, 8550.0, 27) - 220.0
    f = np.fft.rfftfreq(2048, 1.0 / SR)
    v = np.add.reduceat(p, np.searchsorted(f, a), axis=1)[:, :-1]
    # Compare shape separately from local energy.
    e = v.sum(1)
    db = 10.0 * np.log10((e / e.mean()).clip(1.0e-8))
    s = 10.0 * np.log10((v / e[:, None].clip(1.0e-18)).clip(1.0e-6))
    return dict(power=db[:, None], spectral=s)


def compare(a, b):
    out = {}

    def rms(x):
        return float(np.sqrt(np.mean(x * x)))

    for k, v in a.items():
        d = b[k] - v
        out[k] = rms(d)
        out["bias_" + k] = rms(d.mean(0))
        out["signal_" + k] = rms(b[k].mean(0))
        out["amount_" + k] = rms(b[k])
        out["spread_" + k] = rms(b[k].std(0) - v.std(0))
        if v.shape[1] == 1:
            out["mean_" + k] = float(np.mean(b[k]))
    return out


def example():
    t = np.arange(256) / 256.0
    z = (
        np.cos(2 * np.pi * t)
        + 0.76 * np.cos(4 * np.pi * t + 0.45)
        + 0.53 * np.cos(6 * np.pi * t + 1.15)
    )
    x = np.stack([z, z[::-1], -z, np.roll(z, 39)])
    p = abs(np.fft.rfft(x)) ** 2
    lag = np.array([8, 16, 24, 32, 40, 48, 56, 64, 80, 104])
    q = descriptors(x, lag, circular=True)
    if not np.allclose(p, p[:1]) or not np.allclose(np.sort(abs(x)), np.sort(abs(x[:1]))):
        raise ValueError("Stationarity control failed")
    for k, w in q.items():
        odd = k in ("orientation", "cubic", "energy")
        if not np.allclose(w[[2, 3]], w[:1]) or not np.allclose(
            w[1], (-1.0 if odd else 1.0) * w[0]
        ):
            raise ValueError("Orientation property failed")
    if np.max(abs(q["orientation"][0])) < 0.025:
        raise ValueError("Counterexample too weak")
    return dict(
        power_error=float(abs(p - p[:1]).max()),
        lags=lag.tolist(),
        traces={k: d.tolist() for k, d in q.items()},
    )
