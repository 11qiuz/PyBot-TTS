"""Heading and release of an utterance. Measurements never enter the speech generator."""

from __future__ import annotations
import numpy as np
from scipy.fft import rfft, irfft, next_fast_len
from scipy.signal import butter, sosfiltfilt, lfilter
from scipy.ndimage import uniform_filter1d
from ..c0_dynamics.control import HOP, SR
from ..c0_dynamics.period_check import estimate
from ..c0_prediction.pitch_readout import alternate
from . import cadence, meter

LENGTH = 1920
LOW = round(SR / 190)
NORMAL = round(SR / 60)
HIGH = round(SR / 35)
NFFT = next_fast_len(LENGTH + HIGH + 1, real=True)
PRE = butter(3, (100, 3100), btype="bandpass", fs=SR, output="sos")
UPPER = butter(3, (1650, 6100), btype="bandpass", fs=SR, output="sos")
MASK = np.arange(LOW, HIGH + 1)
SPAN = 32


def regularity(x, t):
    """Maximum normalized autocorrelation of an 80 ms pre-emphasized segment.

    Both lagged subsequences have exactly the common overlap. Keep the earliest
    maximum within .045 of the global optimum to limit octave errors.
    """
    y = lfilter([1.0, -0.94], [1.0], sosfiltfilt(PRE, x))
    z = np.pad(y, LENGTH // 2)[t[:, None] + np.arange(LENGTH)]
    z -= z.mean(1, keepdims=True)
    total = np.cumsum(z * z, axis=1)
    dots = irfft(abs(rfft(z, NFFT)) ** 2, NFFT)[:, MASK]
    a = total[:, -1, None] - total[:, MASK - 1]
    b = total[:, LENGTH - 1 - MASK]
    r = dots / np.maximum(1.0e-18, np.sqrt(np.maximum(a * b, 0)))
    if not np.isfinite(r).all() or r.max() > 1.000001:
        raise ValueError("Invalid correlation")
    peaks = (r[:, 1:-1] > r[:, :-2]) & (r[:, 1:-1] >= r[:, 2:])
    m = np.where(peaks, r[:, 1:-1], -1.0)
    best = m.max(1)
    k = np.argmax(m >= best[:, None] - 0.045, axis=1)
    choose = MASK[1:-1][k]
    near = r[:, MASK <= NORMAL].max(1)
    return best.clip(0, 1), near.clip(0, 1), choose


def density(y, t):
    # Local 1 ms high-frequency power divided by the same 20 ms neighbourhood.
    h = sosfiltfilt(UPPER, y)
    p = uniform_filter1d(h * h, size=24, mode="constant").clip(0.0)
    base = uniform_filter1d(p, size=480, mode="constant").clip(1e-14)
    norm = np.clip(p / base, 0.0, 20.0)
    x = np.pad(norm, (480, 480))[t[:, None] + np.arange(0, 960, 12)]
    # 1 for constant power, larger for emissions concentrated in short bursts.
    return np.sqrt((x * x).mean(1)) / (x.mean(1) + 1e-6)


def observations(y):
    level = cadence.level_curve(y)
    # Run the detectors every 10 ms, including silent positions.
    i = np.arange(0, len(level), 2)
    t = i * HOP + HOP // 2
    f, loss = estimate(y, t, first_below=0, tolerance=0.005)
    ac = alternate(y, t)
    rep, near, period = regularity(y, t)
    mass = density(y, t)
    power = meter.spectrum(y, t)

    def db(lo, hi):
        return meter.db(meter.power(power, lo, hi))

    core = db(335, 2680)
    frame = dict(
        level=level[i].clip(-36, 9),
        valid=(f > 0).astype(float),
        other=(ac.pitch > 0).astype(float),
        loss=loss,
        repeat=rep,
        short=near,
        slow=((rep >= 0.45) & (period > NORMAL)).astype(float),
        extended=rep - near,
        concentrated=mass,
        bass=(db(55, 190) - core).clip(-38, 25),
        air=(db(2700, 8500) - core).clip(-38, 25),
        sub=(db(32, 73) - db(73, 155)).clip(-35, 20),
    )
    return level, i, frame


def locations(level, i, threshold):
    use = level >= -threshold
    if not use.any():
        raise ValueError("No active position")
    first, last = np.flatnonzero(use)[[0, -1]]
    d = last - i
    return dict(
        end=(d >= 0) & (d < SPAN),
        before=(d >= SPAN) & (d < SPAN * 2),
        start=(i >= first) & (i < first + SPAN),
        inner=(i >= first + SPAN) & (d >= SPAN) & (level[i] > -24.0),
    )


def describe(obs, threshold=29):
    level, i, f = obs
    groups = locations(level, i, threshold)
    out = {}
    for name, m in groups.items():
        if m.sum() < 2:
            raise ValueError("Too little speech for " + name)
        for k, a in f.items():
            out[name + "_" + k] = float(np.mean(a[m]))
    for k in f:
        out["delta_" + k] = out["end_" + k] - out["inner_" + k]
    return out


def compare(ref, obs):
    out = {}
    for p, th in (("", 29), ("tight_", 23), ("loose_", 35)):
        a, b = describe(ref, th), describe(obs, th)
        for k, val in b.items():
            out[p + k] = val
            out[p + "err_" + k] = abs(val - a[k])
    return out
