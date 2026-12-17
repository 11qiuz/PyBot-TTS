"""Old command to within-cycle predictors. No reference observations enter this module."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.aperture import STRIDE
from ..c0_dynamics.control import SR, DB, level
from ..c0_dynamics.expected import AP, INTEGRAL
from ..c0_dynamics.pulsation import FIR

HZ = np.fft.rfftfreq(1024, 1 / SR)
POWER_FILTER = abs(np.fft.rfft(FIR, 1024)) ** 2
APERIODIC = np.column_stack([np.interp(HZ, AP, e) for e in np.eye(len(AP))])


@dataclass(frozen=True)
class Basis:
    pitch_only: np.ndarray
    static: np.ndarray
    motion: np.ndarray
    voiced: np.ndarray


def potential(c):
    """Adjacent harmonic products for an aligned and an independent-angle excitation.

    The ratio of adjacent products to total squared amplitude bounds the first
    cyclic moment for a periodic high band. The quadrature sum gives its RMS for
    iid uniform phases. These are descriptors, never assumed to be measurements.
    """
    f = c.f0_hz.clip(55.0)
    count = int(np.ceil((SR / 2) / f.min()))
    hz = f[:, None] * np.arange(1, count + 1)
    pos = (hz * 1024 / SR).clip(0, 511.999999)
    k = pos.astype(int)
    i = np.arange(len(f))[:, None]
    rem = pos - k
    h = np.exp((1 - rem) * c.log_env[i, k] + rem * c.log_env[i, k + 1])
    high = np.interp(hz, HZ, POWER_FILTER, right=0)
    amplitude = h * np.sqrt(high)
    pair = amplitude[:, 1:] * amplitude[:, :-1]
    denom = (amplitude**2).sum(1).clip(1e-20)
    together = pair.sum(1) / denom
    scattered = np.sqrt((pair**2).sum(1)) / denom
    ps = np.exp(2 * c.log_env) * POWER_FILTER
    total = ps.sum(1).clip(1e-20)
    aper = np.clip(2 * c.bap, 0, 1) ** 2
    hfrac = 1 - np.sum(ps * (aper @ APERIODIC.T), axis=1) / total
    bw = SR / 1024 * total**2 / (ps**2).sum(1).clip(1e-40)
    span = (5.5 * SR / f).clip(768, 1536) / SR
    noise = np.sqrt(1.5 / (bw * span).clip(1.0))
    centroid = (ps @ HZ) / total
    return np.column_stack(
        (
            together,
            scattered,
            hfrac,
            hfrac * together,
            hfrac * scattered,
            bw,
            noise,
            centroid,
            10 * np.log10(total * 2 / 1024),
        )
    )


def shift(x, n):
    return x[np.clip(np.arange(len(x)) + n, 0, len(x) - 1)]


def design(c):
    v = c.voiced
    lp = level(c.log_env) / DB
    relative = lp - np.percentile(lp, 90)
    high = potential(c)
    high[:, -1] -= lp
    band = 10 * np.log10((np.exp(2 * c.log_env) @ INTEGRAL).clip(1e-18))
    pitch = np.log2(c.f0_hz.clip(55.0) / 160) * v
    # Single-frame descriptors apart from one utterance gain normalization.
    frame = np.column_stack((pitch, relative, c.bap, band - lp[:, None], high))
    # Cover ±5 to ±30 ms. Pitch deltas are evaluated only within voicing.
    stats = np.column_stack(
        (
            v,
            relative,
            high[:, -1],
            pitch,
            c.bap[:, :5],
            band[:, 7:11] - lp[:, None],
            high[:, 0:3],
            high[:, 6],
        )
    )
    dynamic = []
    for d in (2, 5):
        ahead, behind = shift(stats, d), shift(stats, -d)
        dynamic.extend([(ahead - behind) / 2, (ahead + behind) / 2 - stats])
    smooth = gaussian_filter1d(stats, 2, axis=0, mode="nearest")
    spread = np.sqrt(
        np.maximum(gaussian_filter1d(stats**2, 2, axis=0, mode="nearest") - smooth**2, 0.0)
    )
    dynamic.extend([smooth, spread])
    slopes = []
    for d in (1, 3, 6):
        du, dv = shift(v, d), shift(v, -d)
        slopes.extend([du * (shift(pitch, d) - pitch), dv * (pitch - shift(pitch, -d)), du, dv])
    features = np.column_stack((frame, *dynamic, *slopes))
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite old commands")
    return Basis(pitch[::STRIDE, None], frame[::STRIDE], features[::STRIDE], v[::STRIDE])
