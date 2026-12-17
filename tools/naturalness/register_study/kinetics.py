"""W24. Fit spectral spread and the time evolution of that spread separately.
Use a quadratic approximation to the response of emitted auditory coordinates,
not a speaker recognition loss or a per-utterance guide.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

from ..c0_dynamics.control import DB, HOP
from ..c0_dynamics.excitation import HZ
from ..c0_prediction.pitch_readout import alternate
from . import readout, channels, pressure, legato, corpus

N = 24
D = 16
LAGS = (0, 1, 2, 4, 8, 16)
PROFILE = corpus.DOCS / "kinetics-welt.npz"
INDEX = corpus.DOCS / "kinetics-welt.json"
MODES = ("spread", "velocity", "same", "diagonal", "full")
TRIALS = ("unchanged", *MODES, "opposite", "swap")
BANDS = (slice(0, 2), slice(2, 5), slice(5, 10), slice(10, D))


@dataclass(frozen=True)
class Grid:
    wave: np.ndarray
    source: np.ndarray
    encode: np.ndarray
    shape: np.ndarray


@lru_cache(maxsize=2)
def grid(independent=False):
    n = 27 if independent else N
    bias = 765.0 if independent else 550.0
    lo, hi = (295.0, 4510.0) if independent else (340.0, 4250.0)
    hz = np.geomspace(lo + bias, hi + bias, n + 2) - bias

    def bank(f):
        a = np.column_stack(
            [
                np.minimum((f - left) / (m - left), (right - f) / (right - m)).clip(0.0, 1.0)
                for left, m, right in zip(hz, hz[1:], hz[2:])
            ]
        )
        return a / a.sum(0)

    t = np.arange(n) + 0.5
    k = np.arange(1, D + 1)
    H = np.sqrt(2.0) * np.cos(np.pi * t[:, None] * k[None, :] / n)

    def curve(a):
        return np.interp(np.log(HZ + bias), np.log(hz[1:-1] + bias), a)

    decoding = np.stack([curve(u) for u in H.T])
    taper = channels.fade((HZ - 245.0) / 175.0) * (1.0 - channels.fade((HZ - 3900.0) / 780.0))
    shape = decoding * taper
    return Grid(bank(readout.F), bank(HZ), H / n, shape)


def support(y, independent=False):
    from ..c0_dynamics.period_check import estimate

    # Fixed 10-ms lattice, one observation per two synthesis frames.
    t = np.arange(HOP // 2, len(y), 2 * HOP)
    if independent:
        f = estimate(y, t, first_below=0.0, tolerance=0.005)[0]
        span = 1440
        amp = np.pad(y, span // 2)[t[:, None] + np.arange(span)]
        p = abs(np.fft.rfft(amp * np.blackman(span), n=readout.NFFT, axis=1)) ** 2
    else:
        f = alternate(y, t).pitch
        p = readout.power(y, t)
    db = 10.0 * np.log10(readout.band(p, 60.0, 8600.0).clip(1.0e-23))
    use = (db > np.percentile(db, 90.0) - 14.0) & (f > 65.0) & (f < 183.0)
    b = grid(independent)
    x = 10.0 * np.log10((p @ b.wave).clip(1.0e-24)) @ b.encode
    if use.sum() < 8 or not np.isfinite(x).all():
        raise ValueError("Insufficient voiced audio")
    return x, use


def gram(x, m):
    data = []
    for lag in LAGS:
        if lag:
            both = m[:-lag] & m[lag:]
            z = (x[lag:] - x[:-lag])[both] * np.sqrt(0.5)
        else:
            z = x[m] - x[m].mean(0)
        if not len(z):
            raise ValueError("Insufficient pair support")
        data.append(z.T @ z / len(z))
    return np.stack(data)


def surface(y, independent=False):
    return gram(*support(y, independent))


def basis(src):
    """Approximate auditory coordinates carried by both generated sources."""
    b = grid()
    mag = src.magnitude_h**2 + src.magnitude_n**2
    x = 10.0 * np.log10((mag @ b.source).clip(1.0e-24)) @ b.encode
    power = 10.0 * np.log10(mag.sum(1).clip(1.0e-24))
    valid = channels.fade((power - np.percentile(power, 90) + 27.0) / 16.0) * src.control.voiced
    mu = valid @ x / valid.sum().clip(1.0e-6)

    def low(s):
        den = gaussian_filter1d(valid, s, mode="constant")
        num = gaussian_filter1d((x - mu) * valid[:, None], s, axis=0, mode="constant")
        return num / den[:, None].clip(1.0e-6)

    a, b, c = (low(s) for s in (1.15, 4.8, 19.0))
    g = gaussian_filter1d(valid, 1.2) * channels.fade(
        (power - np.percentile(power, 90) + 37.0) / 14.0
    )
    return np.stack((c, b - c, a - b), axis=1) * g[:, None, None]


def training(src, y, ref):
    z = basis(src).reshape(-1, 3 * D)
    x, m = support(y)
    x = np.column_stack((x, z[::2][: len(x)]))
    return gram(x, m), surface(ref)


def mat(a, power, epsilon=0.0):
    e, v = np.linalg.eigh(a)
    e = (e + epsilon).clip(0.0 if power > 0 else 1.0e-9)
    return (v * e[..., None, :] ** power) @ np.swapaxes(v, -1, -2)


def prior(target):
    # Scale by a pooled spatial covariance, with additional lag-specific noise floors.
    h = np.trace(target[0]) / D
    return np.stack([mat(a, -0.5, 0.08 * h + (0.08 if j else 0.0)) for j, a in enumerate(target)])


def table(A, B, mode):
    """Cost and analytic gradient for a common low-order matrix filter."""
    P = prior(B)
    C = A[0, D:, D:]
    weights = np.array([1.25, 0.45, 0.78, 1.0, 0.8, 0.55])
    if mode == "spread":
        weights[1:] = 0.0
    elif mode == "velocity":
        weights[0] = 0.0
    weights /= weights.sum()
    ident = np.eye(D)

    def expand(z):
        if mode == "same":
            return np.tile(z.reshape(D, D), (3, 1))
        if mode == "diagonal":
            return np.vstack([np.diag(x) for x in z.reshape(3, D)])
        return z.reshape(3 * D, D)

    def shrink(g):
        if mode == "same":
            return g.reshape(3, D, D).sum(0).ravel()
        if mode == "diagonal":
            return np.diagonal(g.reshape(3, D, D), axis1=1, axis2=2).ravel()
        return g.ravel()

    def value(z):
        a = expand(z)
        T = np.vstack((ident, a))
        M = A @ T
        R = P @ (T.T @ M - B) @ P
        cost = np.sum(R**2 * weights[:, None, None])
        grad = 4.0 * (M @ P @ R @ P * weights[:, None, None]).sum(0)[D:]
        # Penalize both expected correction power and sensitivity to unseen coordinates.
        q = 0.093 * (C @ a) + 0.135 * a
        return cost + np.sum(q * a), shrink(grad + 2.0 * q)

    return value, expand, shrink(np.zeros((3 * D, D)))


def estimate(A, B, mode):
    if mode not in MODES or A.shape != (len(LAGS), 4 * D, 4 * D) or B.shape != (len(LAGS), D, D):
        raise ValueError("Bad kinetic model")
    f, convert, z = table(A, B, mode)
    r = minimize(
        f, z, jac=True, method="L-BFGS-B", options=dict(maxiter=620, ftol=1.0e-11, gtol=1.0e-7)
    )
    T = convert(r.x)
    if not r.success or not np.isfinite(T).all() or abs(T).max() > 1.8:
        raise ValueError("Ill-conditioned velocity filter " + str(r.message))
    return T.reshape(3, D, D), dict(
        initial=float(f(z)[0]),
        loss=float(r.fun),
        steps=int(r.nit),
        gradient=float(abs(r.jac).max()),
    )


def forecast(A, T):
    r = np.vstack((np.eye(D), T.reshape(3 * D, D)))
    return r.T @ A @ r


@lru_cache(maxsize=1)
def load():
    from ..c0_dynamics.corpus import read, fingerprint
    from . import matching

    z = read(INDEX)
    if z["sha256"] != fingerprint(PROFILE) or z["ids"] != [r["uid"] for r in matching.train_rows()]:
        raise ValueError("Kinetics model changed")
    with np.load(PROFILE, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def coefficients(mode):
    if mode == "unchanged":
        return np.zeros((3, D, D))
    z = load()
    if mode == "opposite":
        return -z["full"]
    if mode == "swap":
        return z["full"][::-1]
    if mode not in MODES:
        raise ValueError(mode)
    return z[mode]


def command(src, mode, amount=1.0, features=None):
    if not 0.0 <= amount <= 2.0:
        raise ValueError("Bad exposure")
    x = basis(src) if features is None else features
    delta = np.einsum("nti,tij->nj", x, coefficients(mode), optimize=True)
    return 7.0 * np.tanh((amount / 7.0) * delta @ grid().shape)


def actuate(src, db):
    if db.shape != src.magnitude_h.shape or abs(db).max() > 8.0 or not np.isfinite(db).all():
        raise ValueError("Unsafe gain")
    if not np.any(db):
        return src
    want = pressure.predict(src)["comb"]
    scale = np.exp(db * DB)
    q = replace(src, magnitude_h=src.magnitude_h * scale, magnitude_n=src.magnitude_n * scale)
    out = legato.power(q, want)
    if not np.allclose(pressure.predict(out)["comb"], want, rtol=1.0e-8, atol=2.0e-14):
        raise ValueError("Level leak")
    return out


def descriptors(R):
    x = np.stack([np.sqrt(np.trace(R[:, s, s], axis1=1, axis2=2).clip(0.0)) for s in BANDS])
    return x[:, 0], x[:, 1:] / x[:, 0, None].clip(1.0e-6)


def distance(R, S):
    # Bures metric on covariance matrices; natural units match log power in dB.
    if np.array_equal(R, S):
        return np.zeros(len(R))
    shared = np.linalg.svd(mat(R, 0.5) @ mat(S, 0.5), compute_uv=False).sum(1)
    d = np.trace(R + S, axis1=1, axis2=2) - 2.0 * shared
    return np.sqrt(d.clip(0.0))


def compare(ref, obs):
    r, v = descriptors(ref)
    s, w = descriptors(obs)
    d = distance(ref, obs)

    def rms(x):
        return float(np.mean(x * x) ** 0.5)

    out = dict(
        spread=rms(s - r),
        rate=rms(w - v),
        space=float(d[0]),
        travel=float(d[1:].mean()),
        total=rms(d),
    )
    for j in range(len(r)):
        out["amp" + str(j)] = float(s[j])
        out["speed" + str(j)] = float(w[j, 1])
    return out
