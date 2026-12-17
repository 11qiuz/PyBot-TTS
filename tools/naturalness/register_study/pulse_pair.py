"""Paired perturbations of a generated pulse with identical positive-frequency covariance.

The pulse's complex mean and Hermitian uncentered second moment are the same
for all constant innovation angles. Its complementary covariance differs.
No reference or observed oscillator is an input to render().
"""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from . import arrow, pulse_form as pf, witness
from ..c0_dynamics.control import HOP
from ..c0_dynamics.excitation import HZ

BANDS = ((60, 810), (440, 1380), (1120, 4520), (1650, 3160), (3640, 7400))
LABELS = ("core", "body", "detail", "mid", "edge")


@dataclass(frozen=True)
class Setting:
    size: float = 0.42
    angle: float = 0.5
    split: bool = False
    style: str = "iid"


ARMS = {
    "base": Setting(0.0),
    "angle": Setting(),
    "gain": Setting(angle=0.0),
    "both": Setting(angle=0.25),
    "flip": Setting(angle=-0.25),
    "cross": Setting(split=True),
    "gain_cross": Setting(angle=0.0, split=True),
    "small": Setting(0.23),
    "large": Setting(0.63),
    "recur": Setting(style="linked"),
    "fixed": Setting(style="constant"),
    "zig": Setting(style="zig"),
}


def signs(n, seed, style):
    rng = np.random.default_rng(seed + 234855)
    z = rng.uniform(size=n)
    if style == "iid":
        x = np.where(z < 0.5, -1.0, 1.0)
    elif style == "linked":
        x = np.cumprod(np.where(z < 0.2, -1.0, 1.0)) * (1 if rng.random() > 0.5 else -1)
    elif style == "constant":
        x = np.full(n, 1.0 if z[0] > 0.5 else -1.0)
    elif style == "zig":
        x = (-1.0) ** np.arange(n) * (1 if z[0] > 0.5 else -1)
    else:
        raise ValueError("Unknown law")
    return x


def smooth(t):
    z = t.clip(0, 1)
    return z * z * (3 - 2 * z)


def parameters(f=HZ):
    return smooth((f - 365.0) / 510.0) * (1.0 - smooth((f - 3080.0) / 1030.0))


def multiplier(z, p, x=None):
    z = np.asarray(z, float)
    if z.ndim != 1 or not np.all(abs(z) == 1):
        raise ValueError("Binary innovations only")
    if not 0.0 <= p.size <= 0.7:
        raise ValueError("Out of range")
    rad = p.size * parameters()
    if x is None:
        x = z[:, None] * np.sin(rad)
    if x.shape != (len(z), len(HZ)):
        raise ValueError("Wrong field")
    # Rotation of the shared variation mode, not of the full response.
    direction = np.pi * (p.angle - (smooth((HZ - 1500) / 460.0) if p.split else 0.0))
    return np.cos(rad) + np.exp(1j * direction) * x


def apply(engine, field):
    if field.shape != engine.gain.shape or not np.isfinite(field).all():
        raise ValueError("Invalid mode")
    return replace(
        engine, gain=engine.gain * abs(field), pole_shift=engine.pole_shift + np.angle(field)
    )


def render(engine, key):
    p = ARMS[key] if isinstance(key, str) else key
    if p.size == 0:
        return pf.render(engine)
    u = signs(len(engine.t), engine.src.seed, p.style)
    return pf.render(apply(engine, multiplier(u, p)))


def witness_moments():
    z = np.array([-1.0, 1.0])
    # Include both passband and taper points while keeping the check small.
    idx = np.arange(1, len(HZ), 7)
    a = multiplier(z, ARMS["angle"])[:, idx]
    g = multiplier(z, ARMS["gain"])[:, idx]

    def moments(x):
        return x.mean(0), x.T @ x.conj() / 2, x.T @ x / 2

    d = [float(abs(i - j).max()) for i, j in zip(moments(a), moments(g), strict=True)]
    if max(d[:2]) > 1e-12 or d[2] < 0.1:
        raise ValueError("Unbalanced constructions")
    return dict(
        mean=d[0],
        power=d[1],
        complement=d[2],
        angle_modulus=float(abs(abs(a) - 1).max()),
        gain_modulus=float(abs(abs(g) - 1).max()),
    )


def cycles(signal, sites, real):
    a = arrow.windows(signal, sites, real)
    # Four measurements with different offsets, each comparing consecutive periods.
    frames = np.lib.stride_tricks.sliding_window_view(a, 128, axis=1)[:, ::32, :]
    rms = 10 * np.log10(np.mean(frames * frames, axis=2).clip(1e-16))
    dy = rms[:, 4:] - rms[:, :-4]
    return np.sqrt(np.mean(dy**2, 1, keepdims=True))


def observe(y, sites, real=False):
    result = {}
    samples = sites.ix * HOP + (0 if real else HOP // 2)
    lag = np.rint(sites.period).astype(int)
    row = np.arange(len(lag))
    radius = round(0.092 * max(lag))
    grid = np.arange(min(lag) - radius - 17, max(lag) + radius + 18)
    if min(grid) < 1 or max(grid) >= 1152:
        grid = np.arange(1, max(lag) + radius + 18)
    if min(lag) < 36 or max(grid) >= 1152:
        raise ValueError("Pitch not supported")
    slot = lag - grid[0]
    for j, (name, (lo, hi)) in enumerate(zip(LABELS, BANDS, strict=True)):
        v = witness.passband(y, lo, hi)
        mat = witness.ncc(witness.windows(v, samples, 1152), grid)
        if not j:
            area = slot[:, None] + np.arange(-radius, radius + 1)
            ok = abs(grid[area] - sites.period[:, None]) <= 0.092 * sites.period[:, None]
            # The unconstrained upper-band maximum is never used to set the clock.
            slot = area[row, np.argmax(np.where(ok, mat[row[:, None], area], -2), axis=1)]
        sample = mat[row[:, None], slot[:, None] + np.arange(-16, 17)]
        best = sample.max(1, keepdims=True)
        tick = sample[:, 16:17]
        fields = dict(
            center=tick,
            best=best,
            lost=best - tick,
            force=np.sqrt(np.mean(sample**2, axis=1, keepdims=True)),
            cycle=cycles(v, sites, real),
            curve=sample,
        )
        result.update({name + "_" + k: x for k, x in fields.items()})
    result.update(arrow.spectrum(y, sites, real))
    return result


def compare(ref, obs):
    out = arrow.compare(ref, obs)
    keys = ("curve", "best", "center", "cycle", "force")
    for k in keys:
        out["inner_" + k] = float(
            np.mean([out[name + "_" + k] for name in ("body", "mid", "detail")])
        )
    return out
