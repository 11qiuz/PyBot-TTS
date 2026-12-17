"""Learn displacements of spectral mass on the physical frequency axis.

No transport of frames, microphone phase, or recordings. A smooth velocity per
utterance position is integrated as a monotone map of frequency. The same
map acts on the full log-envelope of that position.
"""

from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.excitation import HZ
from . import channels, transport

STEP = HZ[1]
N = 24
LIMIT = np.interp(
    HZ,
    [0.0, 225.0, 700.0, 1500.0, 2600.0, 4800.0, 7000.0, 11000.0, 12000.0],
    [0.0, 128.0, 195.0, 285.0, 465.0, 585.0, 555.0, 200.0, 0.0],
)
# Only these broad velocity coefficients are fit. Endpoints are pinned.
KNOTS = np.array(
    [
        0,
        95,
        163,
        235,
        320,
        430,
        550,
        725,
        915,
        1150,
        1400,
        1680,
        2010,
        2390,
        2800,
        3260,
        3800,
        4400,
        5150,
        6000,
        7000,
        8300,
        9800,
        12000.0,
    ],
    float,
)
INTERPOLATE = np.stack([np.interp(HZ, KNOTS, k) for k in np.eye(N)])


def sample(matrix, coords):
    if matrix.shape != coords.shape or not np.isfinite(coords).all():
        raise ValueError("Wrong frequency map")
    x = np.clip(coords / STEP, 0.0, len(HZ) - 1.0)
    low = x.astype(int)
    high = np.minimum(low + 1, len(HZ) - 1)
    row = np.arange(len(x))[:, None]
    return matrix[row, low] + (x - low) * (matrix[row, high] - matrix[row, low])


def cdf(log_env):
    # Total and absolute tilt are nuisance variables. Retain partial tilt, but
    # temper the largest formants so that upper frequencies still have mass.
    a = gaussian_filter1d(np.asarray(log_env, float), 2.0, axis=1)
    shape = a - 0.35 * gaussian_filter1d(a, 34.0, axis=1)
    power = np.exp(0.85 * (shape - shape.max(1, keepdims=True)))
    density = power + 0.004
    p = np.cumsum(0.5 * (density[:, :-1] + density[:, 1:]), axis=1)
    return np.column_stack([np.zeros(len(p)), p / p[:, [-1]]])


def displacement(a, b):
    src, tgt = cdf(a), cdf(b)
    if src.shape != tgt.shape:
        raise ValueError("Paired spectra required")
    # T_i = F_target_i^{-1} o F_source_i.
    change = np.stack(
        [np.interp(np.interp(KNOTS, HZ, u), v, HZ) - KNOTS for u, v in zip(src, tgt, strict=True)]
    )
    return change


def velocity_map(values):
    if values.ndim != 2 or values.shape[1] != N or not np.isfinite(values).all():
        raise ValueError("Invalid velocity")
    u = gaussian_filter1d(values @ INTERPOLATE, 2.5, axis=1)
    v = LIMIT * np.tanh(u / LIMIT.clip(1.0))
    # Conservative integration of the inverse velocity. Scaling and squaring
    # preserves frequency ordering provided each small step is increasing.
    n = 5
    z = HZ - np.clip(v, -LIMIT, LIMIT) / (2**n)
    if np.min(np.diff(z, axis=1)) <= 0.0:
        raise ValueError("Need more integration steps")
    for _ in range(n):
        z = sample(z, z)
    if np.min(np.diff(z, axis=1)) <= 0.0 or not np.allclose(z[:, [0, -1]], [0.0, 12000.0]):
        raise ValueError("Folded frequency map")
    return z


def predictors(c):
    # Linear cepstral coordinates and their local derivative, all from the same reader.
    x = transport.encode(c.log_env)[:, :14]
    v = c.voiced
    s = channels.within(channels.within(x, v, 2.0), ~v, 2.0)
    dx = np.gradient(s, axis=0) if len(v) > 1 else np.zeros_like(s)
    return np.column_stack([s, dx[:, :6], transport.context(c)])


def fit(a, b, f, w):
    y = displacement(a, b)
    bound = np.interp(KNOTS, HZ, LIMIT)
    center = np.median(y, axis=0)
    y = center + (y - center).clip(-bound, bound)
    w = w / w.sum()
    mu = w @ f
    sd = np.sqrt(w @ ((f - mu) ** 2) + 0.05)
    x = ((f - mu) / sd).clip(-2.5, 2.5)
    mean = w @ y
    reg = 0.50 * np.eye(x.shape[1])
    m = np.linalg.solve((x.T * w) @ x + reg, (x.T * w) @ (y - mean))
    return dict(mu=mu, sd=sd, mean=mean, m=m)


def predict(model, x):
    return ((x - model["mu"]) / model["sd"]).clip(-2.5, 2.5) @ model["m"]
