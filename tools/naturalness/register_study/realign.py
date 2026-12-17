"""W11. Counterfactuals for abruptness heard on take 10.

These are deliberately privileged controls on the same recorded clock.
Shape, voicing and the time correspondence all need the same utterance.
No input waveform, residual or reference phase enters the renderer.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from ..c0_dynamics.control import DB, split, compose, level, validate
from . import shadows, body, corpus, open_controls, decompose

LABELS = (
    "mean",
    "reverse",
    "slow",
    "0010",
    "unsnap",
    "mono",
    "smooth",
    "near",
    "elsewhere",
    "pitch",
    "air",
    "link",
    "meanfix",
    "reversefix",
    "slowfix",
    "0110",
    "1111",
)


@dataclass(frozen=True)
class Alignment:
    pair: object
    position: np.ndarray
    text: object
    event: np.ndarray
    window: np.ndarray


def make(r, method="bands"):
    if r["part"] == "eval" or r["sp"] != "welt":
        raise ValueError("Only the open set")
    t = open_controls.load(r)
    c = body.control(corpus.load(r), "welt")
    p = shadows.align(t, c, method)
    i, j = shadows.path(shadows.costs(t, c, method))
    pos = np.bincount(i, weights=j) / np.bincount(i)
    if np.min(np.diff(pos)) < 0:
        raise ValueError("Reversed reference clock")
    d = np.diff(p.index)
    jumps = (d > 3) | (d < 0)
    edge = np.r_[False, jumps] | np.r_[jumps, False]
    mask = gaussian_filter1d(maximum_filter1d(edge.astype(float), 5), 0.87, mode="nearest")
    return Alignment(p, pos, c, jumps, mask)


def sample(x, p):
    a = np.floor(p).astype(int)
    b = np.minimum(a + 1, len(x) - 1)
    h = p - a
    if x.ndim == 2:
        h = h[:, None]
    return x[a] + h * (x[b] - x[a])


def replacement(z):
    # The level of an acoustic frame exists in both voicing classes.
    # Use the monotone DTW position directly. Only pitch needs voiced support.
    c = z.text
    a = z.pair.mapped
    raw = level(c.log_env)
    db = raw / DB
    p = z.position
    naive = sample(raw, p)
    # Smooth only the read coordinates and the power at each exposure.
    mid = gaussian_filter1d(p, 1.0, mode="nearest")
    dur = np.clip(np.gradient(mid), 0.5, 4.0)
    taps = np.clip(mid[:, None] + np.linspace(-0.4, 0.4, 5) * dur[:, None], 0, len(db) - 1.0)
    val = sample(np.exp(2.0 * raw), taps)
    area = 0.5 * np.log(gaussian_filter1d(val.mean(1), 0.74, mode="nearest").clip(1.0e-22))
    norm = level(a.log_env)
    # Use the very same global gain convention as the baseline projection.
    offset = float(np.median(norm - raw[z.pair.index]))
    v = np.flatnonzero(c.voiced)
    pitch = np.interp(mid, v, np.log(c.f0_hz[v]))
    noise = sample(c.bap, mid).clip(0.005, 1.0)
    noise[~a.voiced] = 1.0
    return naive + offset, area + offset, np.where(a.voiced, np.exp(pitch), 0.0), noise


def with_level(c, loudness):
    a = c.copy()
    a.log_env = compose(loudness, split(c.log_env)[1])
    return a


def controls(z):
    pair = z.pair
    origin = shadows.splice(pair, "0010")
    dest = decompose.components(pair)
    for name in ("mean", "reverse", "slow"):
        yield name, decompose.add(pair.mapped, dest[name])
    yield "0010", origin
    x, s = split(origin.log_env)
    raw, smoothed, f, b = replacement(z)
    offset = np.median(x - level(z.text.log_env)[z.pair.index])
    yield "unsnap", validate(
        with_level(origin, level(z.text.log_env)[np.rint(z.position).astype(int)] + offset)
    )
    for name in ("mono", "smooth", "near", "elsewhere", "pitch", "air", "link"):
        c = origin.copy()
        if name == "mono":
            c.log_env = compose(raw, s)
        if name in ("smooth", "near", "elsewhere", "link"):
            amount = 1.0
            if name == "near":
                amount = z.window
            if name == "elsewhere":
                amount = np.roll(z.window, 24)
            c.log_env = compose(x + amount * (smoothed - x), s)
        if name in ("pitch", "link"):
            c.f0_hz = f.copy()
        if name in ("air", "link"):
            c.bap = b.copy()
        if not np.allclose(split(c.log_env)[1], s, rtol=0, atol=1.0e-10):
            raise ValueError("Spectral shape changed")
        yield name, validate(c)
    for k in ("mean", "reverse", "slow"):
        yield k + "fix", validate(with_level(decompose.add(pair.mapped, dest[k]), smoothed))
    for k in ("0110", "1111"):
        yield k, shadows.splice(pair, k)
