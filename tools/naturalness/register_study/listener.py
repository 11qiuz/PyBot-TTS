"""Non-neural audit sensors. Each returns a position relative to two groups of male voices.
No predicted speaker labels or scores are synthesis inputs.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve
from ..c0_dynamics import corpus as base, control
from ..c0_prediction.pitch_readout import alternate
from ..c0_dynamics.control import SR
from . import readout, meter, corpus, open_controls


SPEAKERS = ("welt", "ssb0073", *base.SPEAKERS[1:])
UNITS = ("pitch", "bass", "color", "detail", "motion", "spread")
RANGES = ("all", "head", "tail")
HOP = 240


def rows(split):
    if split not in ("train", "check"):
        raise ValueError(split)
    part, subset = ("enroll", "fit") if split == "train" else ("probe", "test")
    out = [r for sp in SPEAKERS[:2] for r in corpus.rows(part, sp)]
    out.extend(r for r in control.select((subset,)) if r["sp"] in SPEAKERS[2:])
    return out


def inputs(r):
    if r["sp"] in SPEAKERS[:2]:
        return open_controls.load(r)
    return control.load(r)


def reference(r):
    if r["sp"] in SPEAKERS[:2]:
        return corpus.reference(r)
    return base.reference(r)


def design(a, b, n, remove):
    """Log-spaced overlapping filters. Nullspace removes constant and optionally slope."""
    hz = readout.F
    knots = np.geomspace(a + 360.0, b + 360.0, n + 2) - 360.0
    bank = np.column_stack(
        [
            np.minimum((hz - lo) / (m - lo), (r - hz) / (r - m)).clip(0.0, 1.0)
            for lo, m, r in zip(knots, knots[1:], knots[2:])
        ]
    )
    bank /= bank.sum(0)
    j = np.arange(n) + 0.5
    cols = np.cos(np.pi * j[:, None] * np.arange(n)[None, :] / n)
    if remove == 2:
        cols[:, 1] = j - j.mean()
    Q = np.linalg.qr(cols)[0]
    return bank, Q[:, remove:]


FILTER, COLOR = design(58.0, 4600.0, 25, 1)
NARROW, DETAIL = design(375.0, 3660.0, 16, 2)


def triangle(c):
    q = c.copy()
    j = np.diag_indices_from(q)
    q[j] *= np.sqrt(0.5)
    return q[np.triu_indices(len(q))]


def spread(x):
    z = x - x.mean(0)
    return triangle(z.T @ z / len(z))


def motion(t, x):
    # Pairwise time differences remove any constant offset per log-power band.
    # Counts are based on physical time, including unvoiced consonants.
    n = len(x)
    dt = t[:, None] - t[None, :]
    z = []
    for lo, hi in ((2, 6), (8, 14)):
        ia, ib = np.where((dt >= lo) & (dt <= hi))
        if len(ia) < 4:
            ia = np.arange(1, n)
            ib = ia - 1
        d = x[ia] - x[ib]
        z.append(triangle(d.T @ d / (2.0 * len(d))))
    return np.mean(z, 0)


@dataclass(frozen=True)
class Observation:
    times: np.ndarray
    pitch: np.ndarray
    strong: np.ndarray
    bass: np.ndarray
    color: np.ndarray
    detail: np.ndarray


def read(y):
    t = np.arange(HOP // 2, len(y), HOP)
    if len(t) < 10 or not np.isfinite(y).all():
        raise ValueError("Insufficient speech")
    p = readout.power(y, t)
    f = alternate(y, t).pitch

    def band(a, b):
        return meter.db(readout.band(p, a, b))

    level = band(55.0, 7400.0)
    sel = (level > np.percentile(level, 90.0) - 15.0) & (f > 59.0) & (f < 285.0)
    # A fallback with no pitch test still requires a prominent lower speech band.
    low = band(140.0, 1400.0)
    fallback = (level > np.percentile(level, 90.0) - 12.0) & (low > np.percentile(low, 90.0) - 16.0)
    mid = band(375.0, 2500.0)
    bass = np.column_stack(
        (band(55.0, 180.0) - mid, band(180.0, 350.0) - mid, band(375.0, 620.0) - mid)
    )
    return Observation(
        t,
        f,
        np.where(sel, 2, np.where(fallback, 1, 0)),
        bass,
        meter.db(p @ FILTER) @ COLOR[:, :19],
        meter.db(p @ NARROW) @ DETAIL[:, :12],
    )


def select(d, start=0, stop=None):
    h = d.times >= start
    if stop is not None:
        h &= d.times < stop
    good = h & (d.strong == 2)
    if np.sum(good) < 5:
        good = h & (d.strong >= 1)
    return good


def vector(d, mask):
    f = d.pitch[mask]
    if np.sum(mask) < 4:
        raise ValueError("No audible speech")
    q = 12.0 * np.log2(f[(f > 59.0) & (f < 285.0)] / 105.0)
    if not len(q):
        raise ValueError("No estimated pitch")
    v = d.detail[mask]
    return dict(
        pitch=np.array([np.median(q), np.std(q)]),
        bass=d.bass[mask].mean(0),
        color=d.color[mask].mean(0),
        detail=v.mean(0),
        motion=motion(d.times[mask] // HOP, v),
        spread=spread(v),
    )


def split(d):
    mask = select(d)
    where = np.flatnonzero(mask)
    if len(where) < 10:
        raise ValueError("Not enough frames for halves")
    pos = np.zeros(len(mask), bool)
    pos[: where[len(where) // 2]] = True
    return {"all": mask, "head": mask & pos, "tail": mask & ~pos}


@dataclass(frozen=True)
class Judge:
    centers: np.ndarray
    precision: np.ndarray
    scale: float
    direction: np.ndarray
    origin: np.ndarray

    def score(self, x):
        d = x - self.centers
        dist = np.sum((d @ self.precision) * d, axis=1) / self.scale
        z = float((x - self.origin) @ self.direction)
        return z, float(np.sqrt(dist[0].clip(0.0))), int(np.argmin(dist))


def train(items):
    grouped = {s: [item for label, item in items if s == label] for s in SPEAKERS}
    judges = {}
    for k in UNITS:
        x = [np.stack([r[k] for r in grouped[s]]) for s in SPEAKERS]
        means = np.stack([a.mean(0) for a in x])
        noise = np.mean([np.atleast_2d(np.cov(a.T)) for a in x], 0)
        d = len(noise)
        eye = np.eye(d)
        reg = 0.60 * noise + 0.40 * np.trace(noise) * eye / d
        inv = solve(reg, eye, assume_a="pos")
        origin = means[1:].mean(0)
        axis = means[0] - origin
        direction = inv @ axis
        direction /= axis @ direction
        if not np.isclose((means[0] - origin) @ direction, 1.0) or not np.isfinite(inv).all():
            raise ValueError("Classifier calibration failed")
        judges[k] = Judge(means, inv, np.trace(inv @ noise), direction, origin)
    return judges


def evaluate(v, models):
    out = {}
    for k, model in models.items():
        score, d, label = model.score(v[k])
        out[k] = score
        out[k + "_distance"] = d
        out[k + "_nearest"] = label
        out[k + "_error"] = abs(score - 1.0)
    return out


def full(y, models):
    d = read(y)
    masks = split(d)
    obs = {k: evaluate(vector(d, m), models) for k, m in masks.items()}
    out = obs["all"].copy()
    out["positions"] = int(masks["all"].sum())
    for k in UNITS:
        a = obs["head"][k]
        b = obs["tail"][k]
        out[k + "_between"] = abs(b - a)
        out[k + "_weak"] = min(a, b)
        out[k + "_front"] = a
        out[k + "_rear"] = b
        out[k + "_parts"] = 0.5 * (abs(1.0 - a) + abs(1.0 - b))
    return out


def local(y, models, borders):
    x = read(y)
    return [evaluate(vector(x, select(x, lo, hi)), models) for lo, hi in borders]


def shelf(y):
    """A static, smooth +4 dB low shelf used for the channel sensitivity check."""
    from scipy.fft import rfft, irfft

    t = np.fft.rfftfreq(len(y), 1.0 / SR)
    gain = 10.0 ** ((4.0 / (1.0 + (t / 298.0) ** 6)) / 20.0)
    return irfft(rfft(np.asarray(y, float)) * gain, n=len(y))
