"""Short-time coincidences of band energy, with disjoint filters and lag controls.

All measurements are applied to finished speech. No target signal or
measured modulation sequence is an input to the excitation model.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import distance_transform_edt, uniform_filter1d
from scipy.signal import butter, sosfiltfilt, firwin, fftconvolve
from ..c0_dynamics.control import DB, HOP, level, SR
from .voicing import brightness

AREAS = ("v", "on", "off", "dim", "uv")
PAIRS = ((0, 1), (0, 2), (1, 2))
LABELS = ("low_mid", "low_high", "mid_high")
BANDS = ((410.0, 1400.0), (1680.0, 3350.0), (3800.0, 7550.0))
OTHER = ((470.0, 1280.0), (1950.0, 3290.0), (4260.0, 7650.0))
IIR = tuple(butter(4, (lo, hi), btype="bandpass", fs=SR, output="sos") for lo, hi in BANDS)
FIR = tuple(
    firwin(193, [lo, hi], pass_zero=False, fs=SR, window=("kaiser", 7.8)) for lo, hi in OTHER
)


@dataclass(frozen=True)
class Sites:
    centers: np.ndarray
    groups: dict


def sites(c):
    # Disjoint groups except 'uv', the interior pool with no brightness condition.
    db = level(c.log_env) / DB
    t = HOP * np.arange(len(db))
    good = (db >= np.percentile(db, 90.0) - 28.0) & (t > 600) & (t < c.n_samples - 600)
    v, u = distance_transform_edt(c.voiced), distance_transform_edt(~c.voiced)
    b = brightness(c)
    groups = dict(
        v=v > 4,
        on=(v > 0) & (v <= 4),
        off=(u > 0) & (u <= 4),
        dim=(u > 4) & ~b,
        uv=u > 4,
        bright=(u > 4) & b,
    )
    return Sites(t[good], {k: g[good] for k, g in groups.items()})


def ratios(y, variant="short"):
    x = np.asarray(y, float)
    if variant not in ("short", "wide"):
        raise ValueError("Unknown readout")
    fields = []
    for filt in (IIR if variant == "short" else FIR):
        if variant == "short":
            h = sosfiltfilt(filt, x)
            n, w = 24, 480
        else:
            h = fftconvolve(x, filt, mode="same")
            n, w = 36, 720
        e = h * h
        loc = uniform_filter1d(e, n, mode="nearest")
        side = uniform_filter1d(e, w, mode="nearest")
        floor = max(1.0e-20, float(np.mean(e)) * 1.0e-9)
        fields.append((loc / side.clip(floor)).clip(0.0, 10.0) - 1.0)
    return np.column_stack(fields)


def correlate(a, b):
    x = a - a.mean(0)
    y = b - b.mean(0)
    d = np.sqrt((x * x).sum(0) * (y * y).sum(0)).clip(1.0e-20)
    return ((x * y).sum(0) / d).clip(-1, 1)


def describe(x, t):
    a = x[t]
    left = np.column_stack([a[:, i] for i, j in PAIRS])
    right = np.column_stack([a[:, j] for i, j in PAIRS])
    cor = correlate(left, right)
    # Shift the higher member by 5 ms in either direction.
    moved = np.mean([correlate(left, x[t + q, 1:][:, [0, 1, 1]]) for q in (-120, 120)], axis=0)
    d = np.std(a, axis=0)
    high = a > np.quantile(a, 0.85, axis=0)
    jointly = high[:, 1] & high[:, 2]
    return dict(
        **dict(zip(LABELS, map(float, cor), strict=True)),
        corr=float(cor.mean()),
        shift=float(moved.mean()),
        delay=float(np.mean(cor - moved)),
        sd_low=float(d[0]),
        sd_mid=float(d[1]),
        sd_high=float(d[2]),
        peaks=float(np.mean(jointly) / 0.15),
        common=float(np.mean(high.all(1)) / 0.15),
    )


def evaluate(y, z, origin, variant="short", areas=AREAS):
    x = ratios(y, variant)
    points = z.centers[:, None] + origin + np.arange(-60, 60, 12)
    out = {}
    for k in areas:
        t = points[z.groups[k]].reshape(-1)
        if len(t) < 40:
            raise ValueError("Too few selected samples for " + k)
        if t.min() <= 120 or t.max() >= len(y) - 120:
            raise ValueError("Guard interval")
        out.update({k + "_" + a: b for a, b in describe(x, t).items()})
    return out


def error(target, measured):
    out = dict(measured)
    out.update({"err_" + k: abs(x - target[k]) for k, x in measured.items()})
    for group in AREAS:

        def v(k):
            return measured[group + "_" + k] - target[group + "_" + k]

        for metric, cols in (
            ("coherence", LABELS),
            ("dispersion", ("sd_low", "sd_mid", "sd_high")),
        ):
            out[group + "_" + metric] = float(np.mean([v(k) ** 2 for k in cols]) ** 0.5)
    return out
