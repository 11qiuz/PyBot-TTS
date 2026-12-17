"""Synchronized envelope contrasts at constant commanded per-frame power."""

from __future__ import annotations
from itertools import product, permutations
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import split, compose, validate
from ..c0_dynamics.excitation import HZ
from . import channels, shadows

BITS = tuple("".join(p) for p in product("01", repeat=4))
FACTORS = ("pitch", "power", "shape", "noise")
SPECTRAL = (
    "below",
    "vowel",
    "upper",
    "friction",
    "voiced",
    "mean",
    "slow",
    "fast",
    "reverse",
    "smooth",
    "detail",
)


def components(pair):
    a, b = pair.expected, pair.mapped
    v = a.voiced
    true = split(a.log_env)[1]
    source = split(b.log_env)[1]
    change = true - source
    # The normalized shapes are defined up to an irrelevant frame gain.
    change -= change.mean(1, keepdims=True)
    lo = 1.0 - channels.fade((HZ - 300.0) / 200.0)
    hi = channels.fade((HZ - 2350.0) / 900.0)
    mean = np.zeros_like(change)
    slow = change.copy()
    reverse = change.copy()
    for mask in (v, ~v):
        if mask.any():
            mean[mask] = change[mask].mean(0)
        for i, j in np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2):
            part = change[i:j]
            if j - i >= 2:
                slow[i:j] = gaussian_filter1d(part, 4.0, axis=0, mode="reflect")
                reverse[i:j] = part[::-1]
    smooth = gaussian_filter1d(change, 5.1, axis=1, mode="reflect")
    voiced = v[:, None] * change
    out = dict(
        below=lo * voiced,
        vowel=(1 - lo - hi) * voiced,
        upper=hi * voiced,
        friction=(~v[:, None]) * change,
        voiced=voiced,
        mean=mean,
        slow=slow,
        fast=change - slow,
        reverse=reverse,
        smooth=smooth,
        detail=change - smooth,
    )
    if tuple(out) != SPECTRAL or not np.allclose(
        sum(out[k] for k in SPECTRAL[:4]), change, atol=1.0e-10
    ):
        raise ValueError("Broken decomposition")
    return out


def add(c, g):
    a = c.copy()
    lv, s = split(c.log_env)
    a.log_env = compose(lv, s + g)
    if not np.allclose(split(a.log_env)[0], lv, rtol=0.0, atol=2.0e-12):
        raise ValueError("Level changed in shape substitution")
    return validate(a)


def interventions(p):
    for k in BITS:
        yield k, shadows.splice(p, k)
    for k, g in components(p).items():
        yield k, add(p.mapped, g)


def credits(scores):
    keys = list(scores["0000"])
    arr = {k: np.array([scores[k][m] for m in keys], float) for k in BITS}
    x = np.zeros((4, len(keys)))
    for seq in permutations(range(4)):
        src = "0000"
        for k in seq:
            dst = src[:k] + "1" + src[k + 1 :]
            x[k] += (arr[src] - arr[dst]) / 24.0
            src = dst
    if not np.allclose(x.sum(0), arr["0000"] - arr["1111"], rtol=0.0, atol=1e-11):
        raise ValueError("Invalid decomposition sum")
    return {
        name: dict(zip(keys, row.tolist(), strict=True))
        for name, row in zip(FACTORS, x, strict=True)
    }
