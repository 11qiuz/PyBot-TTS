"""Five-clip registration. Perf."""

from __future__ import annotations
from decoder import DF, LN, gauss, logpower, words
from speaker import toshape, support

from common import *

from dataclasses import dataclass

from scipy.ndimage import gaussian_filter1d as gf

from scipy.ndimage import label

@dataclass
class Performer:
    period: float
    pause: float
    register: float
    range: float
    power: float
    attack: float
    release: float
    emotion: float
    dynamic: np.ndarray
    noise: np.ndarray

def characterize(s, k):
    l, h, v, u = support(s)
    core = logpower(np.exp(s.db[:, 1:26] * LN).sum(1) * DF)
    z = gauss(core, 2.85)
    z = (z - np.percentile(z, 94)).clip(-51, 14)
    peaks = signal.find_peaks(z, prominence=2.75, height=-17, distance=14)[0]
    period = np.diff(peaks) * 0.005
    period = period[(period > 0.077) & (period < 0.36)]
    hz = s.f0[v]
    mid = np.median(hz)
    q = 12 * np.log2(np.percentile(hz, [9, 30, 70, 91]) / mid)
    r = (q[-1] - q[0]) / 10.4
    emotion = np.clip((r - 0.77) / 0.72, 0.0, 1.0)
    confidence = min(1, len(period) / 10)
    center = 0.158 + 0.012 * emotion
    if len(period):
        obs = np.percentile(period, 42)
        center += 0.64 * confidence * np.clip(obs - center, -0.043, 0.06)
    m, n = label(z < -32)
    gap = np.bincount(m)[1:] * 0.005
    gap = gap[(gap > 0.19) & (gap < 1.35)]
    long = np.median(gap) if len(gap) else 0.365
    pause = np.clip(0.63 * long + 0.124, 0.305, 0.61)
    offset = np.clip(12 * np.log2(mid / k.hz), -1.1, 3.6)
    excursion = np.clip((0.72 * r + 0.28) * 1.18, 0.77, 1.62)
    power = np.clip((np.percentile(l[v], 90) - np.percentile(l[v], 50)) / 4.25, 0.65, 1.5)
    features = np.column_stack([l[v], 12 * np.log2(hz / mid)])
    E = features - features.mean(0)
    db = toshape(s.db[v])
    db -= db.mean(0)
    U = np.linalg.solve(E.T @ E + np.eye(2) * len(E) * 7.5, E.T @ db)
    U = gf(U, 2.82, axis=1).clip(-0.9, 0.9)
    return Performer(float(center), float(pause), float(offset * 0.78), float(excursion), float(power), 0.84 + 0.44 * emotion, 1.12 - 0.31 * emotion, float(emotion), U, np.mean(s.noise[v], 0))

@dataclass
class Score:
    plan: words.Plan
    goals: np.ndarray
    prominences: np.ndarray
    support: np.ndarray
    attitude: np.ndarray
    release: np.ndarray
    foot: np.ndarray
