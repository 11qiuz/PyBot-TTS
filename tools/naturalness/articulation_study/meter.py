"""Within-rime observations. No onset, metadata, phone duration or absolute gain as features."""

from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy import linalg, signal
from scipy.stats import rankdata
from ..c0_dynamics.control import SR, HOP

TIMES = (0.08, 0.22, 0.36, 0.50, 0.64, 0.78, 0.92)
MID = np.array(
    [
        180,
        340,
        520,
        710,
        930,
        1180,
        1450,
        1730,
        2020,
        2320,
        2650,
        3030,
        3450,
        3950,
        4500,
        5200,
        6050,
    ]
)
MODES = ("path", "motion", "still", "early", "center", "late", "pole")


@lru_cache(maxsize=1)
def filters():
    f = np.fft.rfftfreq(1024, 1 / SR)
    # Cover adjacent harmonics even for higher fundamentals.
    q = (f[None, :] - MID[:, None]) / (112 + 0.058 * MID[:, None])
    w = np.exp(-0.5 * q * q)
    w[:, f < 65] = 0
    w /= w.sum(axis=1, keepdims=True)
    return w


def windows(x, rate):
    # All samples are strictly inside the declared rime.
    n = len(x)
    h = min(round(0.017 * rate), n // 2)
    if h < 0.007 * rate:
        raise ValueError("Rime too short to measure")
    pos = np.clip(np.rint(n * np.array(TIMES)).astype(int), h, n - h)
    return x[pos[:, None] + np.arange(-h, h)] * np.hanning(2 * h)


def observe(y, span):
    a, b = np.asarray(span, dtype=np.int64)[1:] * HOP
    if a < 0 or b <= a or b > len(y) + HOP or y.ndim != 1:
        raise ValueError("Bad rime interval")
    x = y[a:b].astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Invalid audio")
    x = x / max(float(abs(x).max()), 1e-12)
    table = windows(x, SR)
    e = abs(np.fft.rfft(table, n=1024, axis=1)) ** 2
    power = e @ filters().T
    mag = 10 * np.log10(power.clip(1e-10))
    level = 10 * np.log10(np.mean(table * table, axis=1).clip(1e-12))
    mag -= mag.mean(axis=1, keepdims=True)
    # Independent all-pole view. Whiten only within the measured portion.
    p = signal.resample_poly(x, 1, 2)
    wt = windows(np.r_[p[0] * 0.05, p[1:] - 0.96 * p[:-1]], SR // 2)
    r = np.fft.irfft(abs(np.fft.rfft(wt, n=1024, axis=1)) ** 2, axis=1)[:, :13]
    r /= r[:, 0:1].clip(1e-14)
    r[:, 0] = 1.015
    coef = np.stack([linalg.solve_toeplitz(v[:-1], v[1:], check_finite=False) for v in r])
    pole = -20 * np.log10(
        abs(np.fft.rfft(np.c_[np.ones(len(r)), -coef], n=64, axis=1)[:, 1:29]).clip(0.001)
    )
    pole -= pole.mean(axis=1, keepdims=True)
    return dict(bands=mag.tolist(), poles=pole.tolist(), level=(level - level.mean()).tolist())


def vector(X, mode):
    if mode not in MODES:
        raise ValueError(mode)
    mean = X.mean(axis=-2, keepdims=True)
    table = dict(
        path=X,
        motion=X - mean,
        still=mean,
        early=X[..., :2, :],
        center=X[..., 2:5, :],
        late=X[..., 5:, :],
        pole=X,
    )
    return table[mode].reshape((*X.shape[:-2], -1))


def fit(data, mode):
    # [pair, (ian, ie), time, band]. Fixed diagonal shrinkage in dB units.
    x = vector(np.asarray(data), mode)
    if x.ndim != 3 or x.shape[1] != 2 or x.shape[0] < 40 or not np.isfinite(x).all():
        raise ValueError("Bad matched sample")
    cen = x.mean(axis=0)
    delta = cen[0] - cen[1]
    w = (x - cen).reshape((-1, len(delta)))
    cov = w.T @ w / len(w)
    v = np.linalg.solve(0.65 * cov + 0.35 * np.diag(cov.diagonal().clip(0.05)), delta)
    v /= v @ delta
    return dict(mode=mode, center=cen.mean(axis=0).tolist(), slope=v.tolist())


def apply(data, model):
    x = vector(np.asarray(data), model["mode"])
    return (x - np.asarray(model["center"])) @ np.asarray(model["slope"])


def score(q, models):
    return {k: float(apply(q["poles" if k == "pole" else "bands"], m)) for k, m in models.items()}


def wilson(rate, n):
    # Paired sign proportion, 95 percent. Counts the pair as one unit.
    z = 1.96
    den = 1 + z * z / n
    mid = (rate + z * z / (2 * n)) / den
    h = z * np.sqrt((rate * (1 - rate) + z * z / (4 * n)) / n) / den
    return [float(mid - h), float(mid + h)]


def accuracy(s):
    n = len(s)
    if not n or s.shape != (n, 2) or not np.isfinite(s).all():
        raise ValueError("Bad pair scores")
    ranks = rankdata(s, axis=None).reshape(s.shape)
    auc = float((ranks[:, 0].sum() - n * (n + 1) * 0.5) / (n * n))
    order = float(np.mean(s[:, 0] > s[:, 1]) + 0.5 * np.mean(s[:, 0] == s[:, 1]))
    ba = float((np.mean(s[:, 0] > 0) + np.mean(s[:, 1] <= 0)) * 0.5)
    return dict(
        n=n,
        auc=auc,
        balanced=ba,
        order=order,
        interval=wilson(order, n),
        means=s.mean(axis=0).tolist(),
        sd=s.std(axis=0).tolist(),
    )
