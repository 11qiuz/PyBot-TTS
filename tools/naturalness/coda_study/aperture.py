"""Broad-band opening, passage and their timing versus active pressure."""

from __future__ import annotations
import numpy as np
from ..articulation_study import meter
from ..c0_dynamics.control import SR, HOP

POS = np.asarray(meter.TIMES)
FREQ = np.fft.rfftfreq(1024, 1 / SR)
MODE = ("low", "back", "joint")


def db(x):
    return 10.0 * np.log10(np.maximum(1e-24, x))


def coordinates(y, span):
    a, b = np.asarray(span[1:], int) * HOP
    if y.ndim != 1 or a < 0 or b > len(y) + HOP:
        raise ValueError("Rime required")
    z = meter.windows(np.asarray(y[a:b], float), SR)
    p = abs(np.fft.rfft(z, n=1024, axis=1)) ** 2

    def band(lo, hi):
        return p[:, (FREQ >= lo) & (FREQ < hi)].mean(1)

    low = db(p[:, 20:36].mean(1)) - db(p[:, 9:19].mean(1))
    back = db(band(1300, 2070)) - db(band(2250, 3400))
    pressure = np.sqrt(np.sum(z**2, axis=1))
    if not pressure.max() > 1e-12:
        raise ValueError("Silent vowel")
    return np.asarray([low, back, (low + back) * 0.5]), pressure / pressure.sum()


def levels(x, vol):
    center = np.average(POS, weights=vol)
    threshold = x[:2].mean()
    gain = x - threshold
    # Stable and smooth position of the most salient shape of this contrast.
    share = np.exp((x - np.max(x)) / 3.0)
    peak = np.average(POS, weights=share)
    mid = x[2:5].mean()
    w = vol / vol.sum()
    e = w * w / (w @ w)
    # Compare same set of shape values under the actual and reflected amplitude schedules.
    return dict(
        first=threshold,
        middle=mid,
        end=x[-2:].mean(),
        mean=x.mean(),
        change=mid - threshold,
        salient=x @ w,
        energy=x @ e,
        rise=gain @ w,
        late=np.mean(gain[4:6]),
        reflected=x @ w[::-1],
        unweighted=x.mean() - x @ w,
        crest=peak,
        center=center,
        lag=peak - center,
    )


def measure(y, span):
    obs, v = coordinates(y, span)
    out = {}
    for key, x in zip(MODE, obs, strict=True):
        out.update({key + "_" + n: float(r) for n, r in levels(x, v).items()})
    return out
