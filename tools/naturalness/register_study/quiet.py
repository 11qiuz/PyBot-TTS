"""Acoustic crossing diagnostics. A gap is defined on one line at a time."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Threshold:
    start: float = -15.0
    length: int = 34
    top: float = -18.0
    bottom: float = -42.0


BASE = Threshold()
WIDE = Threshold(-13.0, 30, -19.0, -39.0)


def intervals(v, bound=-15.0):
    if v.ndim != 1 or len(v) < 2 or not np.isfinite(v).all():
        raise ValueError("Invalid level trace")
    return np.flatnonzero(np.diff(np.r_[False, v < bound, False])).reshape(-1, 2)


def segment(x, a, b, cfg):
    if a < 0 or b > len(x) or a >= b:
        raise ValueError("Invalid limits")
    if a == 0:
        return "pre"
    if b == len(x):
        return "post"
    return "internal" if b - a >= cfg.length else "short"


def masks(x, cfg=BASE):
    v = 10 * x[:, 8]
    name = np.full(len(x), "loud", dtype="<U8")
    age = np.full(len(x), np.inf)
    end = age.copy()
    idx = intervals(v, cfg.start)
    if not np.any(v >= cfg.start):
        raise ValueError("No speech")
    for a, b in idx:
        name[a:b] = segment(x, a, b, cfg)
        if a > 0:
            age[a:b] = np.arange(b - a)
        if b < len(v):
            end[a:b] = np.arange(b - a)[::-1]
    return v, name, age, end


def measure(x, words, cfg=BASE):
    v, role, age, end = masks(x, cfg)
    weak = (v < cfg.top) & (v >= cfg.bottom)
    slope = np.abs(np.gradient(v))

    def amount(m):
        return float(5 * np.count_nonzero(m) / words)

    def avg(x, m):
        return float(np.mean(x[m])) if m.any() else 0.0

    output = {
        "weak": amount(weak),
        "slope": avg(slope, weak),
        "pause": amount(v < cfg.start),
        "floor": amount(v < cfg.bottom),
        "voice": amount(v >= cfg.start),
    }
    for name, m in [
        ("pre", role == "pre"),
        ("post", role == "post"),
        ("internal", role == "internal"),
        ("short", role == "short"),
        ("fall", (role == "internal") & (age < 22) & (age < end)),
        ("rise", (role == "internal") & (end < 22) & (age >= end)),
        ("middle", (role == "internal") & (age >= 22) & (end >= 22)),
        ("dry", (role == "loud") & (v >= -12.0)),
        ("over", (v >= -24.0) & (v < -18.0)),
        ("under", (v >= -36.0) & (v < -24.0)),
    ]:
        take = m if name in ("dry", "over", "under") else m & weak
        output[name] = amount(take)
        output[name + "_slope"] = avg(slope, take)
        output[name + "_count"] = int(np.sum(take))
    if abs(output["weak"] - sum(output[k] for k in ("pre", "post", "internal", "short"))) > 1e-6:
        raise ValueError("Unaccounted frames")
    return output


def cuts(x, cfg=BASE):
    v = x[:, 8] * 10
    pairs = intervals(v, cfg.start)
    return [(a, b) for a, b in pairs if a >= 10 and b <= len(x) - 10 and b - a >= cfg.length]


def moment(x, pairs):
    """The first and last 125 ms of independently detected interior pauses."""
    if not pairs:
        raise ValueError("No complete pauses")
    d = np.arange(25)
    a, b = np.array(pairs).T

    def one(index):
        z = 10 * x[index]
        y = z[..., 8]
        out = {}
        for j in (3, 6, 9, 12, 15, 18, 21, 24):
            out["p" + str(j * 5)] = float(y[:, j].mean())
        out["early"] = float(y[:, 3:9].mean())
        out["late"] = float(y[:, 12:21].mean())
        out["mid"] = float(np.mean((y[:, 3:20] < -18.0) & (y[:, 3:20] >= -39.0)) * 85)
        return out

    left = one(a[:, None] + d)
    right = one(b[:, None] - d - 1)
    out = dict(n=len(pairs), length=5.0 * np.mean(b - a))
    for k in left:
        out.update(
            {
                "release_" + k: left[k],
                "attack_" + k: right[k],
                "difference_" + k: left[k] - right[k],
            }
        )
    return out


def shape(x):
    # CLR of band powers. The integral floor is inverted before the relative floor.
    v = (10 ** x[:, :8] - 10**-4.8).clip(0.0)
    total = v.sum(1, keepdims=True)
    u = 10 * np.log10(v / total.clip(1e-13) + 0.0008)
    return u - u.mean(1, keepdims=True)
