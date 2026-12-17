"""Time-domain evidence of pitch loss, with distinct missing and alternate-pitch indicators."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.signal import butter, sosfiltfilt
from ..c0_dynamics.coherence import correlations
from ..c0_dynamics.control import HOP, SR
from ..c0_dynamics.period_check import distance, estimate
from ..c0_dynamics.readout import rms


@dataclass(frozen=True)
class Estimate:
    pitch: np.ndarray
    strength: np.ndarray


def alternate(y, t):
    """48 ms, no pre-emphasis, search the whole normalized correlation curve."""
    wave = sosfiltfilt(butter(3, (95.0, 3650.0), fs=SR, btype="bandpass", output="sos"), y)
    width = 1152
    z = np.pad(wave, width // 2)[t[:, None] + np.arange(width)]
    q = correlations(z, np.full(len(z), width), 421)
    local = (q[:, 1:-1] > q[:, :-2]) & (q[:, 1:-1] >= q[:, 2:])
    local[:, :47] = False
    score = np.where(local, q[:, 1:-1], -1.0)
    top = score.max(1)
    lag = np.argmax(score >= top[:, None] - 0.035, axis=1) + 1
    return Estimate(np.where(top >= 0.55, SR / lag, 0.0), top)


def read(y, ix, origin):
    t = ix * HOP + origin
    pitch, loss = estimate(y, t, first_below=0.0, tolerance=0.005)
    return dict(cm=Estimate(pitch, 1.0 - loss), ac=alternate(y, t))


def quality(u):
    return dict(missing=float(np.mean(u.pitch <= 0)), strength=float(u.strength.mean()))


def diff(actual, out):
    v = actual.pitch > 0
    a = out.pitch > 0
    if not np.any(v):
        raise ValueError("No valid pitch in reference")
    shift = distance(actual.pitch, out.pitch)
    lost = v & ~a
    extra = ~v & a
    other = v & a & (shift > 7.0)
    return dict(
        **quality(out),
        lost=float(lost.mean()),
        extra=float(extra.mean()),
        gross=float(other.mean()),
        mismatch=float((lost | extra | other).mean()),
        far=float((shift[v] > 7.0).mean()),
        strength_error=rms(out.strength - actual.strength),
        strength_bias=float((out.strength - actual.strength).mean()),
    )


def compare(reference, output):
    return {
        k + "_" + name: v for k in reference for name, v in diff(reference[k], output[k]).items()
    }
