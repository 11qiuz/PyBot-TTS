"""Two complementary segmentations. A lag detector and a pitch-free spectral split."""

from __future__ import annotations
import numpy as np
from scipy.fft import rfft
from scipy.signal import sosfiltfilt
from ..c0_dynamics.control import SR, HOP
from ..c0_prediction.pitch_readout import alternate
from .meter import db
from .readout import HP

EDGES = np.array([55, 190, 340, 650, 850, 1210, 1800, 2650, 3500, 4600, 5800, 7500, 9200])
CENTERS = (EDGES[1:] + EDGES[:-1]) / 2
BANDS = tuple(str(k) for k in EDGES[:-1])


def spectrum(y):
    x = sosfiltfilt(HP, np.asarray(y, float))
    t = np.arange(HOP // 2, len(y), HOP)
    z = np.pad(x, 240)[t[:, None] + np.arange(480)] * np.hanning(480)
    s = abs(rfft(z, 1024)) ** 2
    f = np.fft.rfftfreq(1024, 1 / SR)
    edge = np.searchsorted(f, EDGES)
    p = np.stack([s[:, a:b].sum(1) for a, b in zip(edge, edge[1:])], axis=1)
    return p, t


def summarize(y):
    p, t = spectrum(y)
    lev = db(p.sum(1))
    live = lev >= np.percentile(lev, 92) - 28
    voiced = alternate(y, t).pitch > 0
    bright = p[:, 8:].sum(1) > p[:, :7].sum(1)
    out = {}
    for label, selected in (("v", voiced), ("uv", ~voiced), ("high", bright), ("low", ~bright)):
        m = selected & live
        total = p[m].sum(0) / np.sum(p).clip(1e-18)
        out[label + "_time"] = float(m.sum() * HOP / SR)
        out[label + "_share"] = float(m.sum() / live.sum())
        out[label + "_energy"] = float(total.sum())
        out[label + "_hf"] = float(p[m, 7:].sum() / p[:, 7:].sum().clip(1e-18))
        # Floor prevents silent clips from implicitly driving an infinite gain.
        for k, u in zip(BANDS, db(total.clip(1e-8)), strict=True):
            out[label + "_" + k] = float(u)
    return out


def vector(row, k):
    return np.array([row[k + "_" + j] for j in BANDS])


def compare(a, b):
    out = dict(b)
    for name in ("v", "uv", "low", "high"):
        for key in ("time", "share", "energy", "hf"):
            k = name + "_" + key
            out["err_" + k] = abs(a[k] - b[k])
        ix = slice(2, 9) if name in ("low", "v") else slice(6, 12)
        delta = vector(a, name)[ix] - vector(b, name)[ix]
        out[name + "_bands"] = float(np.mean(delta**2) ** 0.5)
    for k in ("low_850", "high_3500", "v_850", "uv_3500"):
        out["err_" + k] = abs(a[k] - b[k])
    out["exposure"] = out["err_low_time"] + out["err_high_time"]
    out["voicing"] = out["err_v_time"] + out["err_uv_time"]
    return out
