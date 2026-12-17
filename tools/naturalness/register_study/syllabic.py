"""Levels on two clocks. No analysis or storage of audio phase."""

from __future__ import annotations
import numpy as np
from scipy.fft import rfft, irfft, next_fast_len
from . import loops, channels

BANDS = ("whole", "low", "mid", "high")
INDEX = (0, 2, 4, 7, 12, 20, 30, 50, 85)
TERMS = ("slow", "group", "rate", "fast", "flow", "onset", "rapid", "fine")
STEP = 200.0


def curves(x, alpha=0.38):
    z = (10 ** x[:, :8] - 10**-4.8).clip(0.0)
    energy = np.column_stack((z.sum(1), z[:, :2].sum(1), z[:, 1:5].sum(1), z[:, 5:].sum(1)))
    return (energy + 1.0e-5) ** alpha


def mass(x, edges=INDEX):
    """Integrate the continuous-frequency periodogram exactly on several intervals."""
    n = len(x)
    if n < 12 or x.ndim != 2 or edges[0] < 0 or edges[-1] > STEP / 2:
        raise ValueError("Invalid periodogram")
    u = np.arange(n)
    w = channels.fade((0.5 + np.minimum(u, u[::-1])) / min(n / 4.0, 21.0))
    v = (x - np.average(x, axis=0, weights=w)) * w[:, None]
    p = next_fast_len(2 * n - 1)
    a = irfft(abs(rfft(v, n=p, axis=0)) ** 2, n=p, axis=0)[:n] / (w @ w)
    a[1:] *= 2.0
    f = np.asarray(edges)[:, None] * (2.0 / STEP)
    totals = (f * np.sinc(f * u)) @ a
    d = np.diff(totals, axis=0)
    if not np.isfinite(d).all() or np.any(d < -1.0e-9):
        raise ValueError("Invalid modulation energy")
    return np.maximum(d, 0.0)


def levels(y):
    energy = mass(y)
    main = energy[2]
    z = dict(zip(TERMS, energy, strict=True))
    z["relative"] = main / (energy[1] + energy[3] + 1.0e-10)
    z["broad"] = np.sum(energy[1:4], axis=0)
    z["share"] = main / (energy.sum(0) + 1.0e-10)
    return {
        k + "_" + m: float(10 * np.log10(d[i] + 1.0e-10))
        for i, k in enumerate(BANDS)
        for m, d in z.items()
    }


def anchors(w, p):
    return loops.runs(w, p.span, len(p.curve))


def align(w, x, y):
    """Match internal nucleus times, with explicit clip endpoints."""
    a, b = anchors(w, x)[1], anchors(w, y)[1]
    left, right = [0], [0]
    for i, j in zip(a, b, strict=True):
        if (
            min(i - left[-1], j - right[-1]) >= 3
            and min(len(x.curve) - 1 - i, len(y.curve) - 1 - j) >= 3
        ):
            left.append(int(i))
            right.append(int(j))
    left.append(len(x.curve) - 1)
    right.append(len(y.curve) - 1)
    return np.array(left), np.array(right)


def remap(x, src, dst):
    if (
        len(src) != len(dst)
        or src[0] != 0
        or dst[0] != 0
        or src[-1] != len(x) - 1
        or min(np.diff(src)) < 1
        or min(np.diff(dst)) < 1
    ):
        raise ValueError("Required strictly increasing correspondence")
    at = np.arange(dst[-1] + 1)
    j = np.interp(at, dst, src)
    return np.column_stack([np.interp(j, np.arange(len(x)), q) for q in x.T])


def scatter(mark, n, rms, rng):
    mins = np.minimum(np.diff(np.r_[0, mark]), np.diff(np.r_[mark, n - 1])).clip(0.0)
    z = rng.normal(0.0, rms / 5.0, size=len(mark))
    return mark + np.clip(z, -0.38 * mins, 0.38 * mins)


def components(y, knot, ids):
    u = np.arange(32) / 32.0
    idx = knot[ids, None] * (1.0 - u) + knot[ids + 1, None] * u
    ph = np.exp(-2.0j * np.pi * u) / 32.0
    trace = np.stack([np.interp(idx, np.arange(len(y)), e) for e in y.T], axis=-1)
    return np.einsum("j,ijk->ik", ph, trace)


def timing(x):
    if len(x) < 1:
        raise ValueError("No transitions")
    mean = x.mean(0)
    val = dict(
        lock=np.abs((x / (abs(x) + 1.0e-8)).mean(0)),
        coherent=abs(mean),
        cos=mean.real,
        sine=mean.imag,
        amp=abs(x).mean(0),
        rms=np.sqrt((abs(x) ** 2).mean(0)),
        var=np.sqrt((abs(x - mean) ** 2).mean(0)),
    )
    return {k + "_" + m: float(d[i]) for i, k in enumerate(BANDS) for m, d in val.items()}


def eligible(w, v):
    steps = anchors(w, v[0])[0]
    return steps[np.all([np.diff(anchors(w, p)[1])[steps] >= 6 for p in v], axis=0)]
