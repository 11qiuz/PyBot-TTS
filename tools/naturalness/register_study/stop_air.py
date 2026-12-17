"""Acoustic release cues from waveform energy alone. No supplied release/voicing landmarks."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.special import expit
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import SR

BANDS = ((65, 550), (1450, 7950), (3870, 9240), (65, 9260))
CHECK = ((85, 720), (1800, 8700), (4620, 8600), (90, 8680))
LABELS = ("air", "hiss", "long", "delay", "depth", "peak", "power", "lift", "high")
BASIC = ("air", "hiss", "long", "delay")
NONE = ("depth", "peak", "power", "lift", "high")


@dataclass(frozen=True)
class Frame:
    x: np.ndarray
    changed: bool


def bands(y, other=False):
    def series(lo, hi, j):
        t = butter(4, [lo, hi], btype="bandpass", fs=SR, output="sos")
        z = sosfiltfilt(t, y)
        p = np.pad(z * z, (0, -len(y) % 24)).reshape(-1, 24).mean(1)
        a = gaussian_filter1d(p, (5.1 if j == 0 else 2.7) if other else (3.3 if j == 0 else 1.8))
        return 10 * np.log10(a.clip(1e-17))

    x = np.stack([series(lo, hi, i) for i, (lo, hi) in enumerate(CHECK if other else BANDS)], 1)
    return Frame(x - np.percentile(x[:, 3], 90.0), other)


def support(spans):
    (p, a, k), (i, m, b) = np.asarray(spans, int)
    # Never give the split m, onset length, tone, or pitch to the classifier.
    if b < i or i < k or k < a or a < p:
        raise ValueError("Unordered onset")
    left = max(int(round((a + k) * 2.5)), 5 * i - 35)
    right = max(left + 12, 5 * b - min(24, max(0, 5 * (b - i) // 5)))
    return left, right, 5 * i, 5 * m


def measure(table, spans):
    left, right, at, m = support(spans)
    axis = np.arange(left, right)
    ix = axis.clip(0, len(table.x) - 1)
    low, top, hiss, whole = table.x[ix].T
    base = np.percentile(whole, 92)
    # Include the vowel in the reference even if the voiced part is very short.
    end = min(len(table.x), 5 * int(spans[-1][-1]))
    if end > max(0, at):
        base = max(base, np.percentile(table.x[max(0, at) : end, 3], 90))
    base = float(max(base, -24.0))
    z = expit((top - base + 28.0) / 3.0) * expit((top - low + 3.0) / 3.0)
    s = expit((hiss - base + 29.0) / 3.0) * expit((hiss - low + 1.0) / 3.0)
    t = z > 0.45
    steps = np.flatnonzero(np.diff(np.r_[False, t, False])).reshape(-1, 2)
    longest = max([int(b - a) for a, b in steps], default=0)
    # Peak spectral emergence within the valley. Search backwards for release,
    # forwards for the recovery of the base. This is a waveform proxy for VOT.
    q = (top - low).clip(-35.0, 20.0) + 0.35 * (top - base).clip(-38, 8)
    pivot = int(np.argmax(gaussian_filter1d(q, 3.8)))
    near = np.arange(max(0, pivot - 80), min(len(top), pivot + 45))
    start = near[near <= pivot]
    condition = (top[start] < max(base - 33, np.max(top[near]) - 16)) | (
        (low[start] > base - 12) & (top[start] < low[start] - 8)
    )
    burst = int(start[condition][-1] + 1 if condition.any() else start[0])
    burst = min(pivot, burst)
    anchor = min(base - 8.0, max(float(np.min(low)) + 6.0, base - 16.0))
    back = (low > anchor) & (low > top + 3.0)
    release = np.flatnonzero(back & (np.arange(len(back)) >= pivot))
    stop = int(release[0] if release.size else len(top))
    before = np.arange(max(0, burst - 30), min(burst + 2, len(whole)))
    patch = top[burst : max(stop, burst + 1)]
    note = dict(
        air=float(z.sum()),
        hiss=float(s.sum()),
        long=float(longest),
        delay=float(stop - burst),
        depth=float((base - min(whole[before])).clip(-3.0, 50.0)),
        peak=float((top.max() - base).clip(-52.0, 12.0)),
        power=float(10 * np.log10(np.sum(10 ** ((patch - base) / 10))).clip(-52.0, 30.0)),
        lift=float(np.max(np.minimum(top - low, 23.0))),
        high=float(max(hiss) - base),
    )
    detail = dict(
        start=left + burst,
        pivot=left + pivot,
        stop=left + stop,
        lo=left,
        hi=right,
        anchor=at,
        split=m,
        bottom=float(min(whole)),
        low=float(low.min()),
        upper=float(max(top)),
        ref=base,
    )
    if not np.isfinite(list(note.values())).all():
        raise ValueError("Invalid measurements")
    return note, detail


def matrix(records, keys=LABELS):
    return np.array([[r["stats"][k] for k in keys] for r in records])


def fit(records, keys=LABELS):
    # Two equally weighted classes in each shared rime in a training speaker.
    # Never use a whole sentence containing /tian/ or /dian/ to fit.
    x = matrix(records, keys)
    labels = np.array([r["onset"] == "t" for r in records], int)
    groups = np.array([r["sp"] + "_" + r["rime"] for r in records])
    w = np.zeros(len(x))
    for name in sorted(set(groups)):
        m = groups == name
        n = np.bincount(labels[m], minlength=2)
        if min(n) < 2:
            continue
        w[m] = np.sqrt(min(n)) / n[labels[m]]
    if np.count_nonzero(w) < 10:
        raise ValueError("Unmatched t/d corpus")
    w /= w.sum()
    cen = np.stack([2 * (w * (labels == k)) @ x for k in (0, 1)])
    delta = cen[1] - cen[0]
    a = x - cen[labels]
    cov = a.T @ (w[:, None] * a)
    b = np.linalg.solve(0.68 * cov + 0.32 * np.diag(cov.diagonal().clip(1e-6)), delta)
    b /= b @ delta
    return dict(
        keys=list(keys),
        mean=cen.mean(0).tolist(),
        coeff=b.tolist(),
        used=int(np.count_nonzero(w)),
        class_centers=cen.tolist(),
    )


def output(data, model):
    return (matrix(data, model["keys"]) - model["mean"]) @ np.asarray(model["coeff"])


def score(note, model):
    return float(output([dict(stats=note)], model)[0])
