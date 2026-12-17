"""Fill an interruption with analytically timed glottal closures.

An integer cycle count is imposed between two untouched synthetic events.
No audio phases, sample clips, recorded residuals or pulse positions are inputs.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from ..c0_dynamics.control import SR, HOP, DB
from ..c0_dynamics.power import HZ, harmonic_sum, integral
from . import interruptions as ig, pressure, channels, pulse_form as pf


@dataclass(frozen=True)
class Filling:
    stop: float = 0.0
    soft: float = 1.0
    depth: float = 1.0
    replace: float = 0.68
    tilt: float = 0.084
    source: str = "locked"
    shape: float = 0.22

    def __post_init__(self):
        if self.source not in ("locked", "shuffle", "air", "straight"):
            raise ValueError("Unknown excitation")
        if not (
            0.0 <= self.tilt <= 0.8
            and all(
                0.0 <= q <= 1.0
                for q in (self.stop, self.soft, self.depth, self.replace, self.shape)
            )
        ):
            raise ValueError("Unbounded bridge")


BOTH = Filling(stop=1.0)
TRIALS = dict(
    base=None,
    soft=Filling(),
    stop=Filling(stop=1.0, soft=0.0),
    both=BOTH,
    constant=replace(BOTH, depth=0.0),
    extra=replace(BOTH, replace=0.0),
    air=replace(BOTH, source="air"),
    shuffle=replace(BOTH, source="shuffle"),
    straight=replace(BOTH, source="straight"),
    ambient=replace(BOTH, shape=1.0),
    source=replace(BOTH, shape=0.0),
    gentle=replace(BOTH, stop=0.42, soft=0.75),
    softer=replace(Filling(), soft=0.55),
)


def lattice(start, stop, f0, f1, mode="locked"):
    """An endpoint-fixed monotone phase spline, in units of cycles."""
    dur = (stop - start) / SR
    if dur <= 0.0 or not (55.0 < min(f0, f1) <= max(f0, f1) < 400.0):
        raise ValueError("Invalid voiced support")
    u = np.linspace(0.0, 1.0, 513)
    f = np.exp((1.0 - u) * np.log(f0) + u * np.log(f1))
    base = np.trapezoid(f, u) * dur
    n = int(np.rint(base))
    if n < 2:
        return None
    # The derivative correction has zero endpoint values and unit mass.
    f += (n - base) / dur * 6.0 * u * (1.0 - u)
    if min(f) < 57.0 or max(f) > 300.0:
        return None
    clock = dur * np.r_[0.0, np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(u))]
    clock *= n / clock[-1]
    y = np.arange(1, n, dtype=float)
    if mode == "shuffle":
        y += 0.20 * np.where(y % 2, 1.0, -1.0)
    if mode == "straight":
        raw = np.exp((1 - u) * np.log(f0) + u * np.log(f1))
        clock = dur * np.r_[0.0, np.cumsum(0.5 * (raw[1:] + raw[:-1]) * np.diff(u))]
        f = raw
    z = np.interp(y, clock, u)
    return start + z * (stop - start), np.interp(z, u, f)


def limits(engine, site):
    n = np.searchsorted(engine.t, site.first * HOP)
    if n == 0 or n >= len(engine.t) or engine.t[n] < site.end * HOP:
        return None
    a, b = engine.t[n - 1 : n + 1]
    if a < site.left * HOP or b >= site.right * HOP:
        return None
    return a, b, *engine.f[n - 1 : n + 1]


def commands(engine, w, t):
    items = []
    for d in ig.classify(w, t, engine.src.control.voiced):
        bounds = limits(engine, d)
        if bounds is not None and lattice(*bounds) is not None:
            items.append(d)
    return items


@dataclass(frozen=True)
class Piece:
    t: np.ndarray
    at: np.ndarray
    f: np.ndarray
    weight: np.ndarray
    gain: np.ndarray
    delta: np.ndarray
    minimum: np.ndarray
    pole_shift: np.ndarray


def samples(x, z):
    index = np.arange(len(x))
    return np.interp(z, index, x)


def elements(engine, d, p, power, poles):
    import pybot_cyber_larynx._cycles as cyc
    from pybot_singer.performance import source
    from pybot_singer.performance.dispersion import differential

    x = engine.src
    c = x.control
    a, b = d.first, d.end
    is_stop = d.family == "stop"
    amount = p.stop if is_stop else p.soft
    bounds = limits(engine, d)
    pts = lattice(*bounds, p.source)
    if pts is None:
        raise ValueError("Unattainable closure timing")
    t, f = pts
    at = (t + 0.5) / HOP - 0.5
    z = (t - bounds[0]) / (bounds[1] - bounds[0])
    u = np.arange(b - a) + 0.5
    edge = channels.fade(np.minimum(u, u[::-1]) / 1.32)
    noise = x.magnitude_n[a:b]
    low = (noise[:, :42] ** 2).sum(1)
    sonority = low / (noise**2).sum(1).clip(1.0e-24)
    m = power[a:b]
    ref = min(np.percentile(power[d.left : a], 88.0), np.percentile(power[b : d.right], 88.0))
    # A low, partially voiced closure for stops. Obstruent bursts are protected.
    target = ref * 10 ** (-0.1 * (17.65 if is_stop else 4.85))
    mask = amount * edge
    rotation = mask * p.replace * channels.fade((sonority - 0.03) / 0.54)
    if is_stop:
        rotation *= 0.56
    short = np.maximum(target - m, 0.0) * p.depth * mask
    additional = short + rotation * m
    outside = np.r_[0.0, rotation, 0.0]
    ids = np.arange((b - a) * HOP)
    take = np.interp((ids + 0.5) / HOP + 0.5, np.arange(len(outside)), outside)
    take *= channels.fade(np.minimum(ids, ids[::-1]) / (0.6 * HOP))

    # Shape is estimated only from the immediate voiced neighbors and the dry
    # command for turbulent pressure. Its overall gain is set below.
    def unit(q):
        return np.log(
            np.maximum(q, 1.0e-11) / np.sqrt(np.mean(q * q, axis=1).clip(1.0e-22))[:, None]
        )

    log = (
        unit(x.magnitude_h[a - 3 : a]).mean(0) * (1.0 - z[:, None])
        + unit(x.magnitude_h[b : b + 3]).mean(0) * z[:, None]
    )
    add = cyc._sample(unit(noise), at - a)
    shade = p.tilt + (1.0 - p.tilt) * channels.fade((1680.0 - HZ) / 1240.0)
    raw = np.exp((1.0 - p.shape) * log + p.shape * add) * shade
    rd = (1.0 - z) * c.rd[a - 1] + z * c.rd[b]
    delta, phi = source._shape(rd, source._MAX_HARM, wide=True)
    part = (HZ[None, :] / f[:, None] - 1.0).clip(0.0, source._MAX_HARM - 1.00001)
    j = part.astype(int)
    row = np.arange(len(f))[:, None]

    def table(q):
        return q[row, j] + (part - j) * (q[row, j + 1] - q[row, j])

    mag = raw * np.exp(table(delta))
    hp = np.exp(-DB * channels.loss(x, HZ.clip(1.0, 11999.0)))
    hp[0] = 0.0
    # Match total commanded pressure integrated over the gap. A short gate
    # can contain just one pulse, so normalize the sum, not the average.
    level = samples(additional, at - a)
    level += 0.05 * additional.mean()
    L = level * (SR / f)
    win = additional.sum() * HOP
    level *= win / L.sum().clip(1e-24)
    budget = harmonic_sum(mag * hp, f)
    gain = mag * np.sqrt(level / budget.clip(1e-22))[:, None]
    pol = (1.0 - z[:, None]) * poles[a - 1] + z[:, None] * poles[b]
    shift = differential(pol, np.broadcast_to(HZ[None, :], mag.shape))
    piece = Piece(t, at, f, np.sqrt(SR / f), gain, table(phi), cyc._minimum_phase(gain), shift)
    air = None
    if p.source == "air":
        # Match the same command with a newly generated turbulent excitation.
        hiss = cyc._sample(mag, np.interp(np.arange(a, b), at, np.arange(len(t))))
        h = integral((hiss * hp) ** 2)
        hiss *= np.sqrt(additional / h.clip(1.0e-22))[:, None]
        white = np.random.default_rng(x.seed + 179021 + int(a) * 41)
        air = cyc._aspiration(hiss, white, np.ones(len(ids)))
        air *= channels.fade(np.minimum(ids, ids[::-1]) / (0.66 * HOP))
    if not np.isclose((level * (SR / f)).sum(), win, rtol=1.0e-9, atol=1.0e-16):
        raise ValueError("Inconsistent pressure target")
    return piece, take, air


@dataclass(frozen=True)
class Context:
    engine: object
    items: tuple
    power: np.ndarray
    poles: np.ndarray


def prepare(engine, w, t):
    from pybot_cyber_larynx._cycles import build_auto_poles

    src = engine.src
    return Context(
        engine,
        tuple(commands(engine, w, t)),
        pressure.predict(src)["comb"],
        build_auto_poles(src.control, weight_gain=0.41),
    )


def apply(context, p=BOTH, index=None):
    a = context.engine
    if p is None:
        return a
    chunks = []
    air = a.air.copy()
    touched = False
    for d in context.items:
        if index is not None and d.index not in index:
            continue
        if not (p.stop if d.family == "stop" else p.soft):
            continue
        item, fade, noise = elements(a, d, p, context.power, context.poles)
        sel = slice(d.first * HOP, d.end * HOP)
        air[sel] *= np.sqrt(1.0 - fade)
        if noise is None:
            chunks.append(item)
        else:
            air[sel] += noise
        touched = True
    if not touched:
        return a
    if not chunks:
        return replace(a, air=air)
    items = [a, *chunks]
    order = np.argsort(np.concatenate([v.t for v in items]))
    parts = {
        key: np.concatenate([getattr(m, key) for m in items], axis=0)[order]
        for key in Piece.__annotations__
    }
    z = pf.Engine(src=a.src, air=air, **parts)
    if np.min(np.diff(z.t)) < 0.4 * SR / 300.0 or not np.isfinite(z.gain).all():
        raise ValueError("Colliding pulse trains")
    return z
