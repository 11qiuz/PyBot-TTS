"""A second, newly generated air source below threshold. Only synthesized inputs."""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import HOP
from . import exhalation as ex, quiet, channels


@dataclass(frozen=True)
class Setting:
    rule: str = "fit"
    draw: float = 0.0
    gain: float = 0.0
    length: float = 1.0
    position: str = "fall"
    scatter: bool = False
    final: bool = True
    cut: float = 0.0

    def __post_init__(self):
        if not (
            0.0 <= self.draw <= 1.6
            and -14.0 <= self.gain <= 6.0
            and 0.5 <= self.length <= 1.8
            and self.position in ("fall", "rise")
            and 0.0 <= self.cut <= 12.0
        ):
            raise ValueError("Unbounded air release")


DEFAULT = Setting()
VARIED = replace(DEFAULT, draw=0.75)
MODES = {
    k: replace(DEFAULT, rule=k)
    for k in ("static", "mean", "carry", "fit", "reverse", "level", "shape")
}
MODES.update(
    base=None,
    draw=VARIED,
    apart=replace(VARIED, scatter=True),
    half=replace(DEFAULT, gain=-6.0),
    late=replace(DEFAULT, position="rise"),
    long=replace(VARIED, gain=1.2, length=1.36),
    internal=replace(DEFAULT, final=False),
    dark=replace(DEFAULT, cut=7.0),
    soft=replace(DEFAULT, cut=6.0, gain=-3.0),
    dim=replace(DEFAULT, gain=-3.0),
)


def windows(obs, p):
    for i, j in quiet.intervals(obs.level):
        if i < 10:
            continue
        if j == len(obs.level):
            if not p.final or j - i < 14:
                continue
        elif j - i < quiet.BASE.length or len(obs.level) - j < 10:
            continue
        yield i, j


def contour(obs, model, i, j, seed, p):
    x = ex.input_vector(obs, i)
    z = model.predict(x, p.rule).copy()
    if p.draw:
        rng = np.random.default_rng(seed + i * 719 + 119977)
        a = rng.normal(size=ex.BASIS).clip(-2.0, 2.0)
        d = np.einsum("i,ijk->jk", a, model.axes)
        if p.scatter:
            d[:, 0] = rng.normal(size=ex.BASIS).clip(-2.0, 2.0) @ model.axes[:, :, 0]
        z += p.draw * d
    # Extend the slope of the weak end. Do not stay at a noise floor.
    pos = np.arange(j - i)
    t = pos / p.length
    knots = np.arange(ex.N)
    raw = np.column_stack([np.interp(t, knots, h) for h in z.T])
    db = raw[:, 0].clip(-47.0, -18.0)
    db -= 1.24 * np.maximum(t - (ex.N - 1), 0.0)
    db = np.minimum(db, -17.5 - 0.32 * t)
    shape = gaussian_filter1d(raw[:, 1:], 0.56, axis=1, mode="nearest")
    span = channels.fade((pos - 1.0) / 4.5) * channels.fade((pos[::-1] - 1.0) / 5.0)
    if p.position == "rise":
        db = db[::-1]
        shape = shape[::-1]
    # Never increase the existing periodic signal. Target an additional,
    # independent pressure variance only where the first pass is weak.
    ratio = 10 ** (0.1 * (obs.level[i:j] - db))
    weight = 1.0 / np.sqrt(1.0 + ratio**3)
    power = obs.power * 10 ** (0.1 * (db + p.gain)) * span**2 * weight
    return power, shape


def spectrum(power, shape):
    if shape.shape != (len(power), ex.K) or np.min(power) < 0.0 or not np.isfinite(power).all():
        raise ValueError("Invalid pressure")
    clr = shape.clip(-30.0, 30.0)
    p = 10 ** (clr * 0.1)
    p /= p.sum(1, keepdims=True)
    per_bin = p / np.diff(ex.BIN)
    density = 10 ** (np.log10(per_bin) @ ex.GRID) * ex.CUTOFF**2
    # One white sample variance yields this many STFT power units.
    band = (ex.HZ >= ex.BAND[0]) & (ex.HZ <= ex.BAND[-1])
    mass = density[:, band].sum(1) * (ex.F / 1024.0) * np.sum(ex.HANN**2)
    return np.sqrt(density * (power / mass)[:, None])


def air(obs, seed, p, m=None):
    from pybot_cyber_larynx._cycles import _aspiration

    n = len(obs.level)
    v = np.zeros(n * HOP)
    if p is None:
        return v
    if m is None:
        m = ex.load()
    for i, j in windows(obs, p):
        power, color = contour(obs, m, i, j, seed, p)
        mag = spectrum(power, color)
        if p.cut:
            mag *= 10.0 ** (-0.05 * p.cut * channels.fade((ex.HZ - 980.0) / 2000.0))
        t = (j - i) * HOP
        val = _aspiration(mag, np.random.default_rng(seed + 163291 + 787 * i), np.ones(t))
        # Keep the visible region outside the release bit-identical.
        a = np.arange(t)
        gate = channels.fade(np.minimum(a, a[::-1]) / (HOP * 1.7))
        v[i * HOP : j * HOP] = gate * val
    return v


def apply(y, obs, s, p=DEFAULT):
    if p is None:
        return y
    add = air(obs, s, p)[: len(y)]
    if not np.isfinite(add).all() or len(add) != len(y):
        raise ValueError("Invalid generated airflow")
    out = y + add
    if np.max(abs(out)) >= 1.0:
        raise ValueError("Clipping")
    return out


def render(y, n, s, mode="fit"):
    return apply(y, ex.observe(y, n), s, MODES[mode])
