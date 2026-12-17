"""Reconstruct relative articulation from text, with a separate position in the rime.

The center of each spectral band can be held per vowel or referenced to
the rest of this same synthesized phrase. No labels, audio or validation
features are read by the transformation.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ..articulation_study import bend
from ..harmonic_study import mixture as m, performance as pf
from ..register_study import channels
from ..c0_dynamics.excitation import HZ
from ..c0_dynamics.control import DB

COVER = np.interp(HZ, [0, 122, 260, 3300, 4700, 12000], [0, 0, 1, 1, 0, 0])
LOW = 0.5 + 0.5 * np.cos(np.pi * np.clip((HZ - 850.0) / 450.0, 0, 1))
BASIS = np.stack([np.ones(len(HZ)), np.log(HZ.clip(140) / 760.0)], axis=1)
FIT = np.linalg.solve(BASIS.T @ (BASIS * COVER[:, None]), BASIS.T * COVER)


def detrend(x):
    return x - (x @ FIT.T) @ BASIS.T


def unit(x):
    return (np.cumsum(x) - 0.5 * x) / x.sum()


def segment(src, v, i, j):
    ix = np.flatnonzero(v[i:j]) + i
    p = (ix + 0.5 - i) / (j - i)
    # Integrate a capped estimate of audible pressure only over the voiced interval.
    level = np.sqrt(src[ix].clip(1.0e-20))
    vol = unit(0.50 + 0.50 * np.clip(level / np.median(level), 0.20, 2.0))
    n = np.arange(len(ix))
    win = channels.fade((np.minimum(n, n[::-1]) + 0.6) / 2.65)
    return ix, p, vol, win


@dataclass(frozen=True)
class Path:
    source: np.ndarray
    playing: np.ndarray
    common: np.ndarray
    power: np.ndarray


def prepare(t, delta):
    r = t.src
    x = np.log(np.hypot(r.magnitude_h, r.magnitude_n).clip(1.0e-14))
    y = bend.contrast(bend.blur(x))
    if not np.isfinite(delta).all() or delta.shape != y.shape:
        raise ValueError("Wrong text field")
    q = m.power(r)
    voiced = r.control.voiced
    ids = np.zeros(len(q), bool)
    for _, a, b in t.spans:
        ids[a:b] = voiced[a:b]
    if not ids.any():
        raise ValueError("No vowel support")
    # Equal frames, capped weights: a short release cannot define the entire speaker.
    w = np.sqrt(q[ids].clip(1.0e-20))
    mu = np.average(delta[ids], axis=0, weights=(w / np.median(w)).clip(0.38, 1.6))
    return Path(y + delta, y, mu, q)


def field(
    t,
    path,
    ids,
    *,
    origin="phrase",
    travel=0.0,
    strength=1.0,
    limit=9.0,
    region="both",
    direction=1,
):
    if not (
        origin in ("local", "phrase", "zero", "clock")
        and 0.0 <= strength <= 2.0
        and 0.0 < limit <= 12.0
        and -0.75 <= travel <= 1.0
        and direction in (1, -1)
        and region in ("both", "low", "high")
    ):
        raise ValueError("Wrong gesture setting")
    a = path.playing
    v = t.src.control.voiced
    if (
        a.shape != t.src.magnitude_h.shape
        or np.any(np.diff(t.spans.ravel()) < 0)
        or t.spans[0, 0] < 0
        or t.spans[-1, -1] > len(v)
    ):
        raise ValueError("Nonmonotone clock")
    ids = tuple(ids)
    if len(set(ids)) != len(ids) or any(
        not isinstance(i, (int, np.integer)) or not 0 <= i < len(t.spans) for i in ids
    ):
        raise ValueError("Unknown or repeated articulation")
    scale = {"both": 1.0, "low": LOW, "high": 1.0 - LOW}[region] * COVER
    cap = limit * DB
    value = np.zeros_like(a)
    report = []
    for k in ids:
        _, i, j = map(int, t.spans[k])
        if v[i:j].sum() < 6:
            continue
        ix, p, vol, w = segment(path.power, v, i, j)
        phase = p + abs(travel) * (vol - p)
        # Negative travel uses the inverse monotone map, a delayed control.
        if travel < 0:
            phase = np.interp(p, np.r_[0, phase, 1], np.r_[0, p, 1])
        pos = (i - 0.5 + phase * (j - i)).clip(i, j - 1)
        if np.any(np.diff(pos) < -1e-8):
            raise ValueError("Time reversal")
        point = path.playing if origin == "clock" else path.source
        d = pf.interp(point, pos) - a[ix]
        if origin == "local":
            d -= np.average(d, axis=0, weights=w)
        if origin == "phrase":
            d -= path.common
        diff = detrend(d)
        amp = cap * np.tanh(strength * diff / cap)
        if origin == "local":
            amp -= np.average(amp, axis=0, weights=w)
            amp /= np.maximum(1.0, np.abs(amp).max(axis=0) / cap)
        value[ix] = direction * amp * scale * w[:, None]
        report.append(
            dict(
                unit=int(k) + 1,
                ms=float(np.mean(pos - ix) * 5),
                peak=float(np.max(abs(value[ix])) / DB),
            )
        )
    return value, report
