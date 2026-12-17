"""W29. Conditional rank transport between distributions of syllable gestures.

Samples consist of three scalars per vowel. The context controls smoothing of a
mixture of product CDFs. An inverse code is evaluated for a synthetic gesture,
without finding or replaying a source utterance.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.special import ndtr, softmax
from scipy.spatial.distance import cdist
from . import gestures as gs, coherent, corpus

PROFILE = corpus.DOCS / "gestures-welt.npz"
INDEX = corpus.DOCS / "gestures-welt.json"
SCATTER = np.array([2.45, 3.1, 1.95])
WIDTH = np.array([0.70, 0.93, 0.68])
HISTORY = np.array([1.35, 2.1, 1.8])
LIMIT = np.array([3.6, 4.85, 2.3])
CODES = ("marginal", "independent", "ordered", "reverse", "pair", "linear", "center", "all", "lag")
MOMENTS = ("pitch", "strength", "fall")


@dataclass(frozen=True)
class Events:
    x: np.ndarray
    values: np.ndarray
    ok: np.ndarray
    prev: np.ndarray


@dataclass(frozen=True)
class Bank:
    context: np.ndarray
    values: np.ndarray
    log_mass: np.ndarray
    previous: np.ndarray
    pairs: np.ndarray


def positions(w):
    pre, post = coherent.numbering(w)
    c = gs.design(w)
    tone = c["tone"]
    before = np.vstack((np.zeros((1, tone.shape[1])), tone[:-1]))
    after = np.vstack((tone[1:], np.zeros((1, tone.shape[1]))))
    before[pre == 0] = 0.0
    after[post == 0] = 0.0
    term = np.array([d["punctuation"] in ("？", "?", "!", "！") for d in w])[
        np.arange(len(w)) + post
    ]
    return np.column_stack(
        (
            1.48 * tone,
            0.63 * before,
            0.74 * after,
            1.7 * (post == 0),
            1.4 * (post == 1),
            0.94 * (post == 2),
            1.08 * (pre == 0),
            0.77 * (pre == 1),
            2.10 * np.exp(-post / 2.7),
            1.09 * np.exp(-pre / 2.6),
            0.6 * term,
            np.array(
                [
                    [
                        0.87 * d["light"],
                        0.58 * d["word_end"],
                        0.65 * d["strength"],
                        0.66 * (d["pause"] >= 35.0),
                    ]
                    for d in w
                ]
            ),
        )
    )


def extract(w, q):
    values = np.column_stack((q.note, q.voice()[:, 0], q.curve[:, 2] - q.curve[:, 0]))
    mask = q.trusted & q.valid[1::2]
    pre, _ = coherent.numbering(w)
    pair = mask & np.r_[False, mask[:-1]] & (pre > 0)
    return Events(positions(w), values, mask, pair)


def collect(sets):
    ctx, val, weight, prev, pairs = [], [], [], [], []
    for a in sets:
        u = a.ok
        ctx.append(a.x[u])
        val.append(a.values[u])
        weight.append(np.full(u.sum(), 1.0 / np.sqrt(max(u.sum(), 8))))
        p = np.roll(a.values, 1, axis=0)
        prev.append(np.where(a.prev[:, None], p, 0.0)[u])
        pairs.append(a.prev[u])
    return Bank(
        np.vstack(ctx),
        np.vstack(val),
        np.log(np.concatenate(weight)),
        np.vstack(prev),
        np.concatenate(pairs),
    )


@lru_cache(maxsize=1)
def load():
    from ..c0_dynamics.corpus import read, fingerprint

    if fingerprint(PROFILE) != read(INDEX)["sha256"]:
        raise ValueError("Rank calibration changed")
    with np.load(PROFILE, allow_pickle=False) as data:
        return tuple(
            Bank(**{key: data[name + "_" + key] for key in Bank.__annotations__})
            for name in ("local", "mic")
        )


def guarded(logits, base, nmin):
    """Shrink sparse local posteriors until they have enough effective support."""
    raw = softmax(logits, axis=1)
    base = np.broadcast_to(base, raw.shape)
    d = raw - base
    # Largest t with ||base + t*(raw-base)||^2 <= 1/nmin.
    a = np.sum(d * d, 1)
    b = np.sum(base * d, 1)
    c = np.sum(base * base, 1) - 1.0 / nmin
    if max(c) > 1.0e-10:
        raise ValueError("Inadequate support for conditional smoothing")
    root = (np.sqrt((b * b - a * c).clip(0.0)) - b) / a.clip(1.0e-24)
    take = np.where(a < 1.0e-20, 1.0, np.clip(root, 0.0, 1.0))
    return raw * take[:, None] + base * (1.0 - take[:, None])


def prior(data, b, mode):
    base = softmax(b.log_mass)
    if mode == "marginal":
        return np.broadcast_to(base, (len(data.x), len(base))).copy()
    log_p = b.log_mass[None, :] - 0.5 * cdist(data.x, b.context, metric="sqeuclidean")
    return guarded(log_p, base, 18.0)


def marginal(domain, knots, width, mass):
    return np.einsum("ij,ij->i", ndtr((domain[:, None] - knots[None, :]) / width), mass)


def solve(prob, knots, width, mass):
    left = np.full_like(prob, float(knots.min() - 9.0 * width))
    right = np.full_like(prob, float(knots.max() + 9.0 * width))
    for _ in range(37):
        mid = 0.5 * (left + right)
        lower = marginal(mid, knots, width, mass) < prob
        left = np.where(lower, mid, left)
        right = np.where(lower, right, mid)
    return 0.5 * (left + right)


def update(mass, domain, knots, scale):
    logits = np.log(mass.clip(1.0e-300)) - 0.5 * ((domain[:, None] - knots[None, :]) / scale) ** 2
    return guarded(logits, mass, 8.0)


def triangle(x, banks, weights, order, independent=False):
    a, b = banks
    left, right = weights
    result = np.zeros_like(x)
    for k in order:
        u = marginal(x[:, k], a.values[:, k], WIDTH[k], left)
        q = solve(u.clip(5.0e-6, 1.0 - 5.0e-6), b.values[:, k], WIDTH[k], right)
        result[:, k] = q
        if not independent and k != order[-1]:
            # Temper the conditioning likelihood for small groups.
            left = update(left, x[:, k], a.values[:, k], 1.55 * WIDTH[k])
            right = update(right, q, b.values[:, k], 1.55 * WIDTH[k])
    return result


def with_lag(data, banks, weights, start):
    inputs = (data.values, start)
    adjusted = []
    for b, m, v in zip(banks, weights, inputs, strict=True):
        prev = np.roll(v, 1, axis=0)
        dist = cdist(prev / HISTORY, b.previous / HISTORY, metric="sqeuclidean")
        smooth = np.log(m.clip(1.0e-300)) - 0.5 * dist
        smooth[:, ~b.pairs] = -1.0e6
        p = guarded(smooth, softmax(b.log_mass), 12.0)
        adjusted.append(np.where(data.prev[:, None], 0.35 * m + 0.65 * p, m))
    return triangle(data.values, banks, adjusted, (0, 1, 2))


def transfer(data, mode="ordered", banks=None):
    if mode not in CODES:
        raise ValueError(mode)
    if banks is None:
        banks = load()
    weights = [prior(data, b, mode) for b in banks]
    x = data.values
    if mode in ("linear", "center"):
        mu = [m @ b.values for m, b in zip(weights, banks, strict=True)]
        z = x - mu[0]
        if mode == "linear":
            sd = [
                np.sqrt((m @ (b.values**2) - u * u).clip(0.0) + WIDTH**2)
                for b, m, u in zip(banks, weights, mu, strict=True)
            ]
            z = z * sd[1] / sd[0]
        y = mu[1] + z
    elif mode == "all":
        from itertools import permutations

        y = np.mean([triangle(x, banks, weights, p) for p in permutations(range(3))], axis=0)
    else:
        order = (2, 1, 0) if mode == "reverse" else (1, 0, 2) if mode == "pair" else (0, 1, 2)
        y = triangle(x, banks, weights, order, independent=mode == "independent")
        if mode == "lag":
            y = with_lag(data, banks, weights, y)
    return np.where(data.ok[:, None], y, x)


def command(d, mode, banks=None):
    if mode == "base":
        return np.zeros_like(d.values)
    y = transfer(d, mode, banks)
    return LIMIT * np.tanh((y - d.values) / LIMIT)
