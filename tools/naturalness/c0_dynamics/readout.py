"""Independent measurements for testing new representations, never called inside decoding."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .coherence import interior, measure
from .control import HOP
from .features import bands
from .intervention import PAD, pad
from .power_study import measured
from .resolution import detail, fine, specdist, fine_gap
from .period_check import estimate, distance

ORIGIN = PAD * HOP + 60


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


@dataclass(frozen=True)
class Observed:
    energy: np.ndarray
    bank: np.ndarray
    harmonic: np.ndarray
    correlation: np.ndarray
    joint: np.ndarray
    pitch: np.ndarray


def coupling(index, energy, coherence):
    """Time-lagged dependence between 10 ms changes, within contiguous runs.

    Two energy contrasts and two periodicity contrasts are compared across
    five lags. Both normalizations are from the single utterance. Sum of
    cross-products is computed only over pairs from the same voiced run.
    """
    z = energy[index]
    intensity = np.column_stack([z[:, -1], z[:, 2:4].mean(1) - z[:, 4:6].mean(1)])
    periodic = coherence[:, 1:3, 0, 1]
    features = np.column_stack([intensity, periodic])
    changes = features[2:] - features[:-2]
    # Include both endpoints of an interval when testing continuity.
    out = []
    for shift in (-4, -2, 0, 2, 4):
        ix = np.arange(max(0, -shift), len(changes) - max(0, shift))
        ok = index[ix + max(shift, 0) + 2] - index[ix + min(shift, 0)] == abs(shift) + 2
        points = ix[ok]
        if len(points) < 4:
            raise ValueError("Not enough within-run samples to measure cross-correlation")
        both = np.column_stack([changes[points, :2], changes[points + shift, 2:]])
        both -= both.mean(0)
        norm = both / np.linalg.norm(both, axis=0).clip(1.0e-6)
        out.append(norm[:, :2].T @ norm[:, 2:])
    return np.stack(out)


def observe(wav, c, index, origin):
    times = np.arange(len(c.voiced)) * HOP + origin
    t = times[index]
    narrow = detail(wav, t)
    bank = fine(wav, times)
    energy = bands(wav, len(times), origin)
    spectral = measure(wav, t, c.f0_hz[index])
    pitch = estimate(wav, t, first_below=0.0, tolerance=0.005)[0]
    return Observed(energy, bank, narrow, spectral, coupling(index, energy, spectral), pitch)


class Examiner:
    def __init__(self, c, raw):
        self.c = c
        self.padded = pad(c)
        self.index = np.flatnonzero(interior(c))
        self.ref = observe(raw, c, self.index, 0)
        db = self.ref.energy[:, -1]
        self.active = db > np.percentile(db, 90) - 26.0

    def compare(self, wav, origin=ORIGIN):
        p = self.ref
        q = observe(wav, self.c, self.index, origin)
        y = measured(self.padded, p.energy, q.energy)
        y["fine"] = fine_gap(p.bank, q.bank, self.active)
        y["narrow"] = float(np.mean(specdist(p.harmonic, q.harmonic)))
        y["motion"] = rms(p.joint - q.joint)
        d = q.correlation - p.correlation
        for j in (0, 2):
            y["repeat" + str(j + 1)] = rms(d[:, 1:3, j, 1])
            y["guided" + str(j + 1)] = rms(d[:, 1:3, j, 0])
        for ix, label in enumerate(("low", "mid", "upper", "high")):
            y[label + "_bias"] = float(np.mean(d[:, ix, 0, 1]))
            y[label + "_error"] = rms(d[:, ix, 0, 1])
        ok = p.pitch > 0
        if not ok.any():
            raise ValueError("No usable independent pitch estimates")
        delta = distance(p.pitch, q.pitch)[ok]
        y["pitch_far"] = float(np.mean(delta > 7.0))
        y["pitch_median"] = float(np.median(delta))
        gap = q.energy[:, :8] - p.energy[:, :8]
        for step in (2, 6):
            mask = self.active[step:] & self.active[:-step]
            y["band_delta" + str(5 * step)] = rms((gap[step:] - gap[:-step])[mask])
        return y
