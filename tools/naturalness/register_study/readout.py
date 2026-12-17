"""Additional measurements not used for parameter fitting.

A fixed bank of energy filters has no pitch inputs. A second view uses
an independent lag-selection rule and spectral ridges vs their valleys.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.fft import rfft
from scipy.signal import butter, sosfiltfilt
from ..c0_dynamics.control import SR
from ..c0_prediction.pitch_readout import alternate
from .meter import db
from . import inspection

NFFT = 4096
F = np.fft.rfftfreq(NFFT, 1 / SR)
WIDTH = 1200
HOP = 240
Q = np.linspace(0.1, 0.9, 9)
EDGES = np.geomspace(43.0 + 220.0, 8700.0 + 220.0, 34) - 220.0
MIDS = EDGES[1:-1]
BANK = np.stack(
    [
        np.maximum(0, np.minimum((F - a) / (b - a), (c - F) / (c - b)))
        for a, b, c in zip(EDGES, EDGES[1:], EDGES[2:])
    ],
    axis=1,
)
HP = butter(2, 38, fs=SR, btype="highpass", output="sos")


def rms(x):
    return float(np.mean(np.square(x)) ** 0.5)


def power(y, t):
    z = np.pad(y, WIDTH // 2)[t[:, None] + np.arange(WIDTH)]
    return abs(rfft(z * np.hanning(WIDTH), n=NFFT, axis=1)) ** 2


def band(spec, lo, hi):
    return spec[:, (F >= lo) & (F < hi)].sum(1)


def whole(y):
    """Long term spectrum, level distribution, and local low/broad ratios."""
    x = sosfiltfilt(HP, np.asarray(y, dtype=float))
    t = np.arange(HOP // 2, len(x), HOP)
    p = power(x, t)
    e = db(band(p, 50, 8500))
    level = e - np.percentile(e, 92)
    active = level >= -22.0
    if not active.any():
        raise ValueError("Silent input")
    a, b = np.flatnonzero(active)[[0, -1]]
    v = level[a : b + 1]
    spec = p.sum(0) @ BANK
    spec = db(spec) - db(spec.sum())
    ratio = db(band(p, 60, 330)) - db(band(p, 360, 2800))
    articulation = db(band(p, 3000, 8150)) - db(band(p, 290, 2800))
    dims = (np.quantile(v, Q), np.quantile(ratio[active], Q), np.quantile(articulation[active], Q))
    features = inspection.broad(y)
    features.update(
        activity=float(np.mean(v >= -22.0)),
        swing=float(np.ptp(np.quantile(v, [0.20, 0.85]))),
        high=float(db(band(p, 2900, 7800).sum()) - db(band(p, 350, 2800).sum())),
    )
    return features, spec, dims


@dataclass(frozen=True)
class Track:
    t: np.ndarray
    f: np.ndarray
    deep: np.ndarray
    accepted: float


def track(y, hz):
    # Different from the two-detector agreement mask used during calibration.
    t = np.arange(180, len(y), HOP)
    a = alternate(y, t)
    x = np.cumsum(np.r_[0.0, np.asarray(y, float) ** 2])
    e = db(x[np.minimum(len(y), t + 480)] - x[np.maximum(0, t - 480)])
    v = e > np.percentile(e, 90) - 20.0
    keep = v & (a.pitch >= max(61.0, 0.60 * hz)) & (a.pitch <= 1.70 * hz)
    f = a.pitch[keep]
    if len(f) < 5:
        raise ValueError("Too few voiced measurement sites")
    # Bottom 30% within each line. Split any ties by membership, never by time.
    deep = f <= np.quantile(f, 0.30)
    return Track(t[keep], f, deep, float(keep.sum() / v.sum()))


def locked(y, tr):
    """Independent, pitch-scaled 5.5-period spectral aperture and soft comb masks."""
    n = 2256
    u = np.arange(-n // 2, n // 2)
    r = u[None, :] * tr.f[:, None] / (5.5 * SR)
    win = 0.5 + 0.5 * np.cos(2 * np.pi * np.clip(r, -0.5, 0.5))
    x = sosfiltfilt(HP, np.asarray(y, float))
    seg = np.pad(x, n // 2)[tr.t[:, None] + np.arange(n)]
    p = abs(rfft(seg * win, n=NFFT, axis=1)) ** 2
    hz = F[: np.searchsorted(F, 3300)]
    spec = p[:, : len(hz)]
    partial = hz[None, :] / tr.f[:, None]
    crest = 0.5 + 0.5 * np.cos(2 * np.pi * partial)

    def contrast(lo, hi):
        i = (hz >= lo) & (hz < hi)
        top = (spec[:, i] * crest[:, i] ** 2).sum(1)
        floor = (spec[:, i] * (1.0 - crest[:, i]) ** 2).sum(1)
        return db(top) - db(floor)

    body = band(p, 360, 2800)
    h = [db((spec * (abs(partial - j) < 0.44)).sum(1)) - db(body) for j in (1, 2, 3)]

    def avg(x):
        return float(np.mean(np.clip(x, -28, 24)))

    d = tr.deep
    # In the rare case of a single tied pitch use a zero conditional difference.
    rest = ~d if (~d).any() else d
    return dict(
        ridge_mid=avg(contrast(425, 1375)),
        ridge_high=avg(contrast(1500, 3200)),
        first=avg(h[0]),
        second=avg(h[1]),
        third=avg(h[2]),
        first_second=avg(h[0] - h[1]),
        first_third=avg(h[0] - h[2]),
        dip=avg(h[0][d]),
        dip_second=avg(h[1][d]),
        difference=avg(h[0][d]) - avg(h[0][rest]),
    )


def observe(y, hz, fixed=None):
    own = track(y, hz)
    feat, spec, dims = whole(y)
    feat.update(locked(y, own))
    if fixed is None:
        fixed = own
    feat.update({"fixed_" + k: v for k, v in locked(y, fixed).items()})
    lo, f, hi = np.quantile(own.f, [0.1, 0.5, 0.9])
    feat.update(
        centers=len(own.t),
        dip_centers=int(own.deep.sum()),
        accepted=own.accepted,
        f50=float(f),
        span=float(12 * np.log2(hi / lo)),
        f10=float(lo),
        f90=float(hi),
        duration=len(y) / SR,
    )
    return feat, spec, dims, own


def compare(ref, obs):
    target, spec, shapes, _ = ref
    measured, other, changes, _ = obs
    values = dict(measured)
    for k, v in target.items():
        if k not in ("centers", "dip_centers"):
            values["err_" + k] = abs(float(measured[k]) - v)
    for k, mask in (
        ("spectrum", MIDS < 8200.0),
        ("sub400", MIDS < 400.0),
        ("body_shape", (MIDS >= 400.0) & (MIDS < 4200.0)),
    ):
        delta = (other - spec)[mask]
        values[k] = rms(delta - delta.mean()) if k == "body_shape" else rms(delta)
    for k, x, y in zip(("level_dist", "low_dist", "high_dist"), shapes, changes, strict=True):
        values[k] = rms(x - y)
    for prefix in ("", "fixed_"):
        for name, keys in (
            ("harmonic", ("first", "second", "third")),
            ("periodicity", ("ridge_mid", "ridge_high")),
            ("low_harmonic", ("dip", "dip_second")),
        ):
            values[prefix + name] = rms([values["err_" + prefix + k] for k in keys])
    if not np.isfinite(list(values.values())).all():
        raise ValueError("Invalid acoustic comparison")
    return values
