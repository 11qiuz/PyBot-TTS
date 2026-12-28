"""Five-clip registration. Release."""

from __future__ import annotations
from cells import DF, filled, logpower
from speaker import toshape

from common import *

from pressure import *

from dataclasses import dataclass

from scipy.special import expit

@dataclass
class End:
    breath: float
    length: float
    level: float
    drop: float
    fade: float
    tilt: np.ndarray
    urgency: float
    counts: int

def estimate(s):
    l, h, v, u = support(s)
    z = l - h
    shape = toshape(s.db)
    high = levelof(shape[:, 53:]) + logpower(DF)
    low = levelof(shape[:, :25]) + logpower(DF)
    voiced = s.f0 > 0
    pos = np.flatnonzero((z > -31) & ((low > -8) | (high > -6)))
    segments = np.split(pos, np.flatnonzero(np.diff(pos) > 25) + 1)
    th = 12 * np.log2(filled(s.f0) / np.median(s.f0[voiced]))
    ends = []
    tail = np.zeros(len(s), bool)
    for span in segments:
        if len(span) < 28 or v[span].sum() < 13:
            continue
        b = span[-1] + 1
        t = np.arange(max(span[0], b - 46), b)
        rime = t[(low[t] > -6) & (z[t] > -29)]
        if len(rime) < 8:
            continue
        confidence = expit((z[rime] + 21) / 2.5)
        frac = 1 - np.sum(voiced[rime] * confidence) / confidence.sum()
        out = np.mean(~voiced[rime[-16:]])
        final = np.median(z[rime[-12:]])
        init = np.median(z[rime[:10]])
        pitch = th[rime][voiced[rime]]
        fall = np.percentile(pitch, 67) - np.median(pitch[-8:]) if len(pitch) > 6 else 2.85
        tail[rime[-18:]] = True
        ends.append([frac, out, final, init, fall])
    if not ends:
        ends = [[0.15, 0.18, -16.0, -7.0, 2.0]]
    a, b, c, d, e = np.mean(ends, 0)
    pr = np.clip(a * 0.55 + b * 0.58, 0.0, 1.0)
    strength = np.clip(pr * 1.45, 0.0, 1.0)
    length = np.clip(8 + 30 * strength, 7.0, 39.0)
    mask = ~voiced & (low > -5.0) & (z > -28) | tail
    if mask.sum() >= 8:
        tilt = gf(np.mean(shape[mask], 0) - np.mean(shape[v], 0), 2.85).clip(-16, 16)
    else:
        tilt = np.zeros(s.db.shape[1])
    return End(float(strength), float(length), float(np.clip(c, -21, -8)), float(np.clip(e, 1.35, 6.0)), float(np.clip(d - c, 6, 16)), tilt, float(pr), len(ends))
