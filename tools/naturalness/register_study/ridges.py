"""W42. Harmonic contrast and its reproducibility under independent generated air.

Everything derived from the mic here is measurement only. No measured complex
quantity, excitation, phase or waveform is passed to a renderer.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from scipy.fft import rfft
from ..c0_dynamics.control import DB, SR, HOP
from ..c0_dynamics.excitation import HZ
from . import pressure, channels, pulse_form as pf, inflection, recital, legato

HI = 85
SLOTS = dict(
    low=(160.0, 780.0), middle=(780.0, 1850.0), high=(1850.0, 3500.0), top=(3500.0, 4700.0)
)


@dataclass(frozen=True)
class Sites:
    row: np.ndarray
    f: np.ndarray
    hz: np.ndarray
    step: np.ndarray


def sites(c):
    index = np.flatnonzero(pressure.active(c))
    f = c.f0_hz[index]
    hz = f[:, None] * np.arange(1, HI + 1)[None, :]
    if len(index) < 5:
        raise ValueError("Too few voiced sites")
    pair = index[2:] - index[:-2] == 2
    if not pair.any():
        raise ValueError("Too few close sites")
    return Sites(index, f, hz, pair)


def center(mag, floor=55.0):
    top = np.maximum(mag.max(1, keepdims=True), 1.0e-14)
    return (20 * np.log10((mag / top).clip(1.0e-10))).clip(-floor, 0.0)


def command(src, d):
    """Pre-render magnitude evaluated on the harmonic grid. No stochastic noise samples."""
    from pybot_singer.performance import source

    g = np.exp(-DB * channels.loss(src, np.clip(HZ, 1.0, SR / 2 - 0.1)))
    tilt = source._shape(src.control.rd[d.row], source._MAX_HARM, wide=True)[0][:, :HI]
    k = (d.hz / HZ[1]).clip(0.0, len(HZ) - 1.00001)
    j = k.astype(int)
    rows = np.arange(len(k))[:, None]

    def pick(x):
        a = x[d.row] * g
        return a[rows, j] * (1.0 - (k - j)) + a[rows, j + 1] * (k - j)

    h = pick(src.magnitude_h) * np.exp(tilt)
    noise = pick(src.magnitude_n)
    # Exclude out-of-range harmonics from the peak convention.
    h[d.hz >= SR / 2] = 0.0
    noise[d.hz >= SR / 2] = 0.0
    return h, noise


def readout(y, d, real=False, other=False):
    width = 5.15 if other else 3.7
    half = int(np.ceil(0.5 * width * SR / 63.0))
    window = np.arange(-half, half + 1)[None, :]
    start = d.row * HOP + (0 if real else HOP // 2)
    outer = np.pad(np.asarray(y, float), (half, half + HOP))
    result = []
    m = 4096
    for lo in range(0, len(start), 192):
        q = slice(lo, lo + 192)
        t = window * d.f[q, None] / (SR * width)
        g = np.cos(np.pi * t) ** 2
        if other:
            g = 0.42 + 0.50 * np.cos(2 * np.pi * t) + 0.08 * np.cos(4 * np.pi * t)
        g[np.abs(t) >= 0.5] = 0.0
        g = g / g.sum(axis=1, keepdims=True)
        x = outer[half + start[q, None] + window]
        a = np.abs(rfft(g * (x - np.sum(g * x, axis=1, keepdims=True)), m, axis=1))

        def pick(freq):
            j = (freq * m / SR).clip(0, m // 2 - 0.00001)
            k = j.astype(int)
            r = np.arange(len(k))[:, None]
            return a[r, k] * (1.0 - (j - k)) + a[r, k + 1] * (j - k)

        knots = d.hz[q]
        if other:
            mag = np.maximum.reduce(
                [pick(knots + delta * d.f[q, None]) for delta in (-0.18, 0.0, 0.18)]
            )
        else:
            mag = pick(knots)
        mag[knots >= SR / 2] = 0.0
        result.append(center(mag, 62.0 if other else 55.0))
    return np.vstack(result)


def curvature(x):
    return 0.5 * np.diff(x, n=2, axis=-1)


def statistics(x, d):
    if x.ndim == 2:
        x = x[None]
    if x.ndim != 3 or x.shape[1:] != d.hz.shape:
        raise ValueError("Wrong harmonic lattice")
    area = curvature(x)
    delta = area[:, 2:] - area[:, :-2]
    out = {}
    for key, (a, b) in SLOTS.items():
        good = (d.hz[:, 1:-1] >= a) & (d.hz[:, 1:-1] < b)
        change = good[2:] & good[:-2] & d.step[:, None]

        def add(k, z):
            if not z.size:
                raise ValueError("No valid harmonic samples")
            out[key + "_" + k] = float(np.sqrt(np.mean(z**2)))

        add("bend", area[:, good])
        add("speed", delta[:, change])
        add("slope", np.diff(x, axis=2)[:, :, :-1][:, good])
        out[key + "_depth"] = float(np.mean(x[:, :, 1:-1][:, good]))
    return out


def latent(x, d):
    """Mean square = reproducible part + independent-air variance.

    Cross products over distinct air draws estimate the square of the
    conditional mean. They are not truncated when slightly negative.
    """
    n = len(x)
    if x.ndim != 3 or n < 2:
        raise ValueError("Need repeated draws")
    b = curvature(x)
    out = {}
    for key, (a, h) in SLOTS.items():
        use = (d.hz[:, 1:-1] >= a) & (d.hz[:, 1:-1] < h)
        change = use[2:] & use[:-2] & d.step[:, None]
        for k, z in (("bend", b[:, use]), ("speed", (b[:, 2:] - b[:, :-2])[:, change])):
            p = np.mean(z * z)
            shared = np.mean(z.sum(0) ** 2 - np.sum(z * z, axis=0)) / (n * (n - 1))
            noise = np.mean(np.var(z, axis=0, ddof=1))
            if not np.isclose(p, shared + noise, rtol=1.0e-9):
                raise ValueError("Cross-product identity")
            out.update(
                {
                    key + "_" + k + "_ms": float(p),
                    key + "_" + k + "_shared": float(shared),
                    key + "_" + k + "_air": float(noise),
                    key + "_" + k + "_fraction": float(noise / p),
                }
            )
    return out


def gain(src, d):
    h, air = command(src, d)
    out = {}
    for prefix, z in (("source_", h), ("budget_", np.hypot(h, air))):
        out.update({prefix + k: v for k, v in statistics(center(z), d).items()})
    for key, (a, b) in SLOTS.items():
        sel = (d.hz >= a) & (d.hz < b)
        out[key + "_balance"] = float(
            np.mean((20 * np.log10(np.maximum(air, 1.0e-15) / np.maximum(h, 1.0e-15)))[sel])
        )
    return out


def replace_air(engine, mode):
    """Hold every generated pulse and the room fixed, changing only generated air."""
    import pybot_cyber_larynx._cycles as cyc

    src = engine.src
    c = src.control
    opening = np.ones(len(c.voiced) * HOP)
    parts = list(cyc._closures(c, np.random.default_rng(src.seed + 89), opening))
    if not np.array_equal(np.concatenate([q[0] for q in parts]), engine.t):
        raise ValueError("Pulse schedule changed")
    key, method, count, passes = pf.budget_test.ARMS[mode]
    cfg = pf.event_test.ARMS[key]

    def draw(i):
        s = replace(src, seed=src.seed + i * 37091)
        noise = pf.iv.air(s, opening, cfg)
        return pf.air_budget.adjust(s, noise, mode=method, count=count, passes=passes, gate=opening)

    if not np.array_equal(draw(0), engine.air):
        raise ValueError("Original air not reproduced")
    yield engine
    for i in range(1, 3):
        yield replace(engine, air=draw(i))


def bases(c, s, w, b):
    a = inflection.initialize(c, s, w, b)
    plan = inflection.adjusted(a, w, inflection.TRIALS["base"])
    _, t, source, _ = recital.prepare(c, s, w, b, p=replace(recital.BASE, exhale=0.0))
    if not np.array_equal(t, a.t):
        raise ValueError("Clock changed")
    dry = inflection.adjusted(replace(a, src=source), w, inflection.TRIALS["base"])
    want = pressure.predict(plan)["comb"]
    dry = legato.power(dry, want)
    if not np.allclose(pressure.predict(dry)["comb"], want, atol=1.0e-14, rtol=1.0e-8):
        raise ValueError("Power changed")
    for k in ("f0_hz", "voiced", "rd", "bap", "log_env"):
        if not np.array_equal(getattr(plan.control, k), getattr(dry.control, k)):
            raise ValueError("Source command changed")
    return a, plan, dry
