"""Wave-only description. No synthesis commands, microphone phases or neural models."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.fft import rfft
from scipy.signal import butter, sosfiltfilt

from ..c0_dynamics.control import SR
from ..c0_dynamics.period_check import estimate
from ..c0_prediction.pitch_readout import alternate

HOP = 240
WINDOW = 1440
NFFT = 4096
TAPER = np.hanning(WINDOW)
HZ = np.fft.rfftfreq(NFFT, 1 / SR)
EDGES = np.array([55, 150, 250, 400, 650, 1000, 1500, 2300, 3400, 4800, 7000, 9200])
BANDS = tuple("b" + str(k) for k in EDGES[:-1])
TONE = ("h12", "h13", "h1body", "h23body", "h46body", "h18", "hmean")
COLORS = ("bass", "base", "warm", "presence", "edge", "air", "dark", "centroid")
REPEAT = ("corr_low", "corr_mid", "corr_high", "corr_air")
BAND_FILTERS = [
    butter(3, (lo, hi), fs=SR, output="sos", btype="bandpass")
    for lo, hi in [(65, 410), (410, 1400), (1400, 3000), (3000, 7000)]
]


def db(x):
    return 10 * np.log10(np.maximum(x, 1e-20))


def spectrum(y, mid):
    samples = np.pad(y, WINDOW // 2)[mid[:, None] + np.arange(WINDOW)]
    return abs(rfft(samples * TAPER, n=NFFT, axis=1)) ** 2


def power(spec, a, b):
    return spec[:, np.searchsorted(HZ, a) : np.searchsorted(HZ, b)].sum(axis=1)


def harmonics(spec, f, n=10):
    centers = f[:, None] * np.arange(1, n + 1)
    lo = np.maximum(1, np.ceil((centers - f[:, None] * 0.41) * NFFT / SR).astype(int))
    hi = np.minimum(len(HZ), np.ceil((centers + f[:, None] * 0.41) * NFFT / SR).astype(int))
    cum = np.cumsum(np.column_stack([np.zeros(len(f)), spec]), axis=1)
    j = np.arange(len(f))[:, None]
    return db(cum[j, hi] - cum[j, lo])


def correlation(wave, mid, f):
    # Local normalized correlation at the measured pitch over 32 ms of overlap.
    lag = np.rint(SR / f).astype(int)
    a = mid[:, None] + np.arange(-384, 384) + 840 - lag[:, None] // 2
    y = np.pad(wave, 840)
    x, z = y[a], y[a + lag[:, None]]
    return (x * z).sum(1) / np.sqrt((x * x).sum(1) * (z * z).sum(1)).clip(1e-16)


def features(spec, f):
    norm = power(spec, 55, 9200)
    base = db(norm)
    bins = np.stack([db(power(spec, a, b)) - base for a, b in zip(EDGES, EDGES[1:])], axis=1)
    h = harmonics(spec, f)
    body = db(power(spec, 350, 2700))
    out = dict(
        h12=h[:, 0] - h[:, 1],
        h13=h[:, 0] - h[:, 2],
        h1body=h[:, 0] - body,
        h23body=db(np.sum(10 ** (h[:, 1:3] / 10), axis=1)) - body,
        h46body=db(np.sum(10 ** (h[:, 3:6] / 10), axis=1)) - body,
        h18=h[:, 0] - h[:, 7],
        hmean=h[:, 0] - h[:, 1:5].mean(1),
        bass=db(power(spec, 55, 190)) - body,
        base=db(power(spec, 55, 350)) - body,
        warm=db(power(spec, 190, 520)) - body,
        presence=db(power(spec, 1000, 2800)) - body,
        edge=db(power(spec, 2800, 5000)) - body,
        air=db(power(spec, 5000, 9000)) - body,
        dark=db(power(spec, 80, 640)) - db(power(spec, 640, 3200)),
        centroid=np.sum(spec * HZ, axis=1) / spec.sum(1).clip(1e-18),
    )
    out.update(dict(zip(BANDS, bins.T, strict=True)))
    return out


@dataclass(frozen=True)
class Observations:
    frames: np.ndarray
    f: np.ndarray
    level: np.ndarray
    data: dict
    duration: float
    active: float
    pitched: float
    accepted: float
    pitch_cm: float
    pitch_ac: float

    def summary(self):
        lo, med, hi = np.percentile(self.f, [10, 50, 90])
        out = dict(
            duration=self.duration,
            active=self.active,
            pitched=self.pitched,
            accepted=self.accepted,
            pitch_cm=self.pitch_cm,
            pitch_ac=self.pitch_ac,
            f10=float(lo),
            f50=float(med),
            f90=float(hi),
            span=float(12 * np.log2(hi / lo)),
            below110=float(np.mean(self.f < 110)),
            dynamics=float(np.ptp(np.percentile(self.level, [10, 90]))),
        )
        for k, v in self.data.items():
            out[k] = float(np.median(v))
        return out


def observe(wave):
    x = np.asarray(wave, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all() or len(x) < 2 * WINDOW:
        raise ValueError("Invalid 24 kHz measurement waveform")
    y = sosfiltfilt(butter(2, 36, fs=SR, btype="highpass", output="sos"), x)
    t = np.arange(HOP // 2, len(x), HOP)
    energy = np.cumsum(np.r_[0.0, y * y])
    level = db((energy[np.minimum(t + 360, len(y))] - energy[np.maximum(t - 360, 0)]) / 720)
    active = level > np.percentile(level, 90) - 24.0
    cm, loss = estimate(y, t, first_below=0.0, tolerance=0.005)
    ac = alternate(y, t).pitch
    voiced = active & (cm > 0)
    use = voiced & (ac > 0) & (np.abs(12 * np.log2(np.maximum(1, cm) / np.maximum(1, ac))) < 1.25)
    if use.sum() < 6:
        raise ValueError("Insufficient voiced activity for harmonic measurements")
    f = cm[use]
    mid = t[use]
    z = features(spectrum(y, mid), f)
    for k, sos in zip(REPEAT, BAND_FILTERS, strict=True):
        z[k] = correlation(sosfiltfilt(sos, y), mid, f)
    z["strength"] = 1.0 - loss[use]
    if not all(np.isfinite(v).all() for v in z.values()):
        raise ValueError("Bad acoustic observation")
    return Observations(
        mid,
        f,
        level[use],
        z,
        len(x) / SR,
        float(active.mean()),
        float(voiced.sum() / active.sum()),
        float(use.sum() / active.sum()),
        float(np.median(cm[voiced])),
        float(np.median(ac[active & (ac > 0)])),
    )


def pooled(items):
    def stack(k):
        return np.concatenate([r.data[k] for r in items])

    f = np.concatenate([r.f for r in items])
    out = {k: float(np.median(stack(k))) for k in items[0].data}
    out.update(
        sites=len(f),
        f10=float(np.percentile(f, 10)),
        f50=float(np.median(f)),
        f90=float(np.percentile(f, 90)),
        below110=float(np.mean(f < 110)),
    )
    for k in ("active", "pitched", "accepted", "pitch_cm", "pitch_ac"):
        out[k] = float(np.mean([getattr(r, k) for r in items]))
    return out
