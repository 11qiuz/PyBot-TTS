"""W21. Estimate a positive time change from intervals between vowel energy centroids.
Features and the clock are expressed on R5.2, so the excitation is retimed only once.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import solve

from ..c0_dynamics.control import DB
from ..c0_dynamics.corpus import read, save
from . import cadence, coherent, channels, lingual, pronunciation, retime, corpus, matching

FILE = corpus.DOCS / "rhythm-welt.json"
KINDS = ("rate", "sound", "local", "events", "direct")
MODES = ("old", "rate", "sound", "local", "direct", "uniform", "swap", "events", "pause", "ease")


def centers(db, span):
    """Acoustic centroids. Return time in frames relative to the start of frame zero."""
    if np.min(span) < 0 or np.max(span) > len(db):
        raise ValueError("Bad vowel range")
    points = []
    for a, m, b in span:
        j = np.arange(m, b)
        if not len(j):
            points.append(float(m))
            continue
        z = np.exp(0.78 * DB * (db[j] - np.max(db[j])))
        points.append(float(np.sum(z * (j + 0.5)) / z.sum()))
    return np.asarray(points)


def intervals(w):
    flags = np.array([bool(d["punctuation"]) for d in w])
    count = np.r_[0, np.cumsum(flags)]
    for k in (1, 2, 4, 7):
        for i in range(len(w) - k):
            n = int(count[i + k] - count[i])
            if n == 0 or k == 1:
                yield i, i + k, n


def pause_mask(c, w, b):
    """Classify quiet articulatory closures separately from breaks at real punctuation."""
    db = coherent.pressure_at(c)
    mask = np.zeros(len(db))
    kind = np.zeros_like(mask)
    for i, (a, m, e) in enumerate(b[:-1]):
        if not w[i]["punctuation"]:
            continue
        end = b[i + 1, 0]
        lo = max(m, e - 7)
        hi = min(b[i + 1, 1], end + 16)
        if hi <= lo:
            continue
        part = (~c.voiced[lo:hi]) * channels.fade((-32.0 - db[lo:hi]) / 22.0)
        if part.sum() < 9:
            continue
        mask[lo:hi] = part
        kind[lo:hi] = float(
            w[i]["punctuation"] in ("！", "!", "。", ".", "？", "?", "；", ";", "……", "…")
        )
    return mask, kind


@dataclass(frozen=True)
class Clock:
    prior: np.ndarray
    pause: np.ndarray
    matrix: np.ndarray
    interior: np.ndarray


def design(c, w, b):
    if not len(w) or np.shape(b) != (len(w), 3) or min(np.diff(b.ravel())) < 0:
        raise ValueError("Invalid clock input")
    scale = lingual.base_clock(c)
    p = np.arange(len(c.voiced)) + 0.5
    active = (p >= b[0, 0]) & (p < b[-1, 2])
    idx = np.searchsorted(0.5 * (b[:-1, 2] + b[1:, 0]), p)
    a, h, e = b[idx].T
    pre, post = coherent.numbering(w)
    db = coherent.pressure_at(c)
    v = c.voiced.astype(float)
    mask, kind = pause_mask(c, w, b)
    on = (p < h).astype(float)
    pressure = ((db + 10.0) / 10.0).clip(-1.8, 1.4)
    length = np.r_[0.0, np.cumsum(scale)]
    size = length[b[:, 2]] - length[b[:, 0]]
    s = np.log(size.clip(12.0, 68.0) / 32.0).clip(-0.9, 0.8)
    known = np.array(
        [
            [u["strength"], u["light"], u["word_end"], u["boundary"] >= 2, u["pause"] >= 35]
            for u in w
        ],
        float,
    )
    manner = np.array(
        [pronunciation.INITIAL_LOOKUP.get(u["onset"] or "_", len(pronunciation.MANNERS)) for u in w]
    )
    tone = np.eye(5)[[min(5, max(1, int(u["tone"]))) - 1 for u in w]]
    stop = np.column_stack(
        (np.exp(-post / 2.0), np.exp(-pre / 2.0), post == 0, post == 1, pre == 0)
    )
    context = np.column_stack((known, stop, 0.6 * tone, s, s**2))
    basic = np.column_stack(
        (
            v,
            pressure,
            on,
            (p >= e) | (p < a),
            0.65 * np.log(((length[h] - length[a] + 3.0) / 15.0).clip(0.25, 3.0)) * on,
            (1.0 - on) * 0.65 * np.log(((length[e] - length[h] + 4.0) / 22.0).clip(0.25, 3.0)),
        )
    )
    left = np.vstack((np.zeros(context.shape[1]), context[:-1]))
    right = np.vstack((context[1:], np.zeros(context.shape[1])))
    routine = np.column_stack((basic, context[idx]))
    flexible = np.column_stack(
        (
            0.60 * left[idx],
            0.60 * right[idx],
            0.60 * pronunciation.onehot(len(pronunciation.MANNERS), manner[idx]),
            0.57 * context[idx] * on[:, None],
            0.57 * stop[idx] * pressure[:, None],
            0.7 * stop[idx] * s[idx, None],
        )
    )
    parts = np.column_stack(
        (
            np.ones(len(p)),
            mask,
            mask * kind,
            np.column_stack((routine, flexible)) * (1.0 - mask[:, None]),
        )
    )
    X = gaussian_filter1d(parts * active[:, None], 1.5, axis=0, mode="nearest")
    if not np.isfinite(X).all():
        raise ValueError("Invalid rate features")
    return Clock(scale, mask, X, active)


@dataclass(frozen=True)
class Pairs:
    X: np.ndarray
    y: np.ndarray
    weight: np.ndarray
    steps: np.ndarray
    pause: np.ndarray
    file: str


def integral(x, at):
    limits = np.vstack((np.zeros(x.shape[1]), np.cumsum(x, axis=0)))
    i = np.asarray(at, int).clip(0, len(x))
    return limits[i] + (at - i)[:, None] * x[np.minimum(i, len(x) - 1)]


def example(r):
    from . import extended, path_fit, body

    if r not in matching.train_rows():
        raise ValueError("Not enrollment")
    w, b = extended.plan(r)
    c = corpus.load(r)
    clock = design(c, w, b)
    tl = lingual.project(b, c)
    u = body.control(c, "welt")
    ref = extended.labels(r)
    data = path_fit.load(r)
    loc = centers(coherent.pressure_at(u), tl)
    p = cadence.grid(clock.prior, c.voiced)
    at = np.interp(loc, np.arange(len(p)) + 0.5, p + 0.5)
    labels = np.rint(np.r_[0.0, np.cumsum(data.ref_mass)][tl]).astype(int)
    observed = centers(coherent.pressure_at(ref), labels)
    confidence = np.interp(loc, np.arange(len(p)) + 0.5, data.confidence)
    A = integral(clock.matrix * clock.prior[:, None], at)
    i, j, n = np.asarray(list(intervals(w)), int).T
    k = j - i
    delta = (observed[j] - observed[i]) - (loc[j] - loc[i])
    # Tolerance expressed in 5-ms frames. Breaths have much higher duration dispersion.
    error = np.where(n > 0, 47.0, 5.8 * np.sqrt(k))
    weight = (0.42 + 0.58 * np.sqrt(confidence[i] * confidence[j])) * np.where(
        n > 0, 1.8, 1.0 / np.sqrt(k)
    )
    return Pairs((A[j] - A[i]) / error[:, None], delta / error, weight, k, n, r["uid"])


def fit(parts, kind):
    if kind not in KINDS:
        raise ValueError(kind)
    A = np.vstack([r.X for r in parts])
    y = np.concatenate([r.y for r in parts])
    w = np.concatenate([r.weight for r in parts])
    steps = np.concatenate([r.steps for r in parts])
    if kind == "direct":
        w = w * (steps == 1)
    d = {"rate": 1, "sound": 3, "local": 3 + 6 + 17}.get(kind, A.shape[1])
    X = A[:, :d]
    precision = np.full(d, 105.0)
    precision[0] = 2.0
    precision[1:3] = 8.0
    precision[3:9] = 56.0
    penalty = np.diag(precision)
    beta = np.zeros(d)
    for _ in range(72):
        score = X @ beta - y
        j = w / np.hypot(1.0, score)
        b = solve((X.T * j) @ X + penalty, X.T @ (y * j), assume_a="pos")
        if np.max(abs(beta - b)) < 2.0e-8:
            break
        beta = b
    else:
        raise ValueError("Rate did not converge")
    return np.pad(b, (0, A.shape[1] - d))


def prepare():
    rows = matching.train_rows()
    obs = [example(r) for r in rows]
    models = {k: fit(obs, k).tolist() for k in KINDS}
    result = dict(version=1, ids=[r["uid"] for r in rows], models=models)
    if not FILE.exists():
        save(FILE, result)
    if read(FILE) != result:
        raise ValueError("Different slope estimates")
    return result


@lru_cache(maxsize=1)
def load():
    z = read(FILE)
    if z["ids"] != [r["uid"] for r in matching.train_rows()] or z["version"] != 1:
        raise ValueError("Different registration")
    return {k: np.array(v) for k, v in z["models"].items()}


def rescale(z, target):
    if not len(z) or not 0.31 * len(z) <= target <= 2.99 * len(z):
        raise ValueError("Infeasible time allocation")
    low, high = 0.0, 2.99 / min(z)
    for _ in range(52):
        f = 0.5 * (low + high)
        if np.sum((f * z).clip(0.31, 2.99)) < target:
            low = f
        else:
            high = f
    a = (0.5 * (low + high) * z).clip(0.31, 2.99)
    if abs(a.sum() - target) > 1e-8:
        raise ValueError("Timing budget changed")
    return a


def slope(clock, mode="events", model=None):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "old":
        return clock.prior.copy()
    which = mode if mode in KINDS else "events"
    beta = load()[which] if model is None else model
    rate = clock.matrix @ beta
    p = clock.pause
    change = np.clip(rate, -0.185 - 0.04 * p, 0.265 + 0.32 * p)
    voiced = clock.interior * (1.0 - p)
    if mode == "pause":
        change *= p
    if mode == "ease":
        # A preference mode: trade extra breath for active speech, with a gentler speed limit.
        change = (
            np.maximum(change, -0.055 * voiced) + 0.10 * voiced - 0.56 * np.maximum(change, 0.0) * p
        )
    target = (clock.prior * (1.0 + change)).clip(0.31, 2.99)
    if mode == "swap":
        for select in (p >= 0.5, (p < 0.5) & clock.interior):
            if np.any(select):
                x = clock.prior[select] * (1.0 + np.roll(change[select], int(select.sum() // 2)))
                target[select] = rescale(x, target[select].sum())
    if mode == "uniform":
        target = rescale(clock.prior, target.sum())
    return target


def place(c, w, b, mode="events"):
    h = design(c, w, b)
    ratio = slope(h, mode)
    return retime.apply(c, ratio), lingual.project(b, c, ratio)


if __name__ == "__main__":
    z = prepare()
    for k, a in z["models"].items():
        print(k, len(a), np.round(a[:9], 4))
