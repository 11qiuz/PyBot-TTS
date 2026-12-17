"""Estimate alignment evidence by swapping two *real* windows within one vowel-like run.

Positive (A,A), (B,B) and negative (A,B), (B,A) have identical marginal
sample counts. Neither displacement warps nor trained neural features appear
in the fit. This is a diagnostic classifier, not a waveform generator.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.special import expit

from .control import clean, load, pack, select, stream
from .coordinates import levels, VERSION
from .corpus import CACHE, SPEAKERS, fingerprint, digest
from .intervention import runs

TAG = digest(VERSION + fingerprint(Path(__file__)))
ROOT = CACHE / ("coincide-" + TAG[:12])
VOICES = (*SPEAKERS, "transfer")


def descriptor(x):
    """Changes of RMS vs. changes and curvature of *normalized* spectral levels."""
    e = x[:, 0]
    s = x[:, 1:] - e[:, None]
    shape = np.column_stack((s, s[:, 2:5].mean(1), s[:, 5:9].mean(1), s[:, 9:].mean(1)))
    z = np.column_stack((e, shape))
    n = len(z)

    def at(k):
        return z[(np.arange(n) + k).clip(0, n - 1)]

    return np.stack(
        [
            at(1) - at(-1),
            at(1) + at(-1) - 2 * z,
            at(2) - at(-2),
            at(4) - at(-4),
            at(3) + at(-3) - 2 * z,
        ],
        axis=1,
    )


def cross(desc, ei, si):
    a = desc[ei, :, 0]
    b = desc[si, :, 1:]
    # Every coordinate below uses both streams, with balanced margins.
    u = a[:, :, None]
    prod = np.sign(u * b) * np.sqrt(np.abs(u * b))
    ratio = (u * b) / (1.0 + u * u + b * b)
    scale = np.sqrt((np.mean(b * b, axis=2) + 0.25) * (a * a + 0.25))
    return np.column_stack((prod.reshape(len(a), -1), ratio[:, :2].reshape(len(a), -1), scale))


def sample(r):
    c = load(r)
    d = descriptor(levels(c.log_env))
    rng = np.random.default_rng(r["seed"] + 12804)
    pairs = []
    for a, b in runs(c.voiced):
        a += 4
        b -= 4
        if b - a < 6:
            continue
        for t in range(a, b - 1, 2):
            other = [j for j in range(max(t - 7, a), min(t + 8, b)) if j != t]
            pairs.append((t, rng.choice(other)))
    if not pairs:
        raise ValueError("No usable within-run pairs")
    i, j = np.array(pairs).T
    return cross(d, np.r_[i, j, i, j], np.r_[i, j, j, i]).astype(np.float32), np.repeat(
        [1, 0], 2 * len(i)
    )


def predict(packed, x):
    feat, thresh, lft, rgt, values = packed
    # Safe numeric arrays only. Verify against sklearn when fitting.
    n = len(x)
    i = np.arange(n)
    score = np.zeros(n)
    for k in range(len(values)):
        node = np.zeros(n, int)
        for _ in range(5):
            f = feat[k, node]
            node = np.where(x[i, f] <= thresh[k, node], lft[k, node], rgt[k, node])
        score += values[k, node]
    return score


def fit_one(sp):
    if sp not in VOICES:
        raise ValueError(sp)
    from sklearn.ensemble import HistGradientBoostingClassifier

    t = time.monotonic()
    path = ROOT / (sp + ".npz")
    if path.is_file():
        return sp, "exists"
    data = [sample(r) for r in select(["fit"]) if r["sp"] != sp]
    x, y = map(np.concatenate, zip(*data, strict=True))
    if y.mean() != 0.5:
        raise ValueError("Unbalanced classes")
    model = HistGradientBoostingClassifier(
        max_iter=88,
        max_depth=5,
        max_leaf_nodes=20,
        min_samples_leaf=90,
        learning_rate=0.095,
        l2_regularization=2.0,
        early_stopping=False,
        random_state=9464,
    ).fit(x, y)
    dim = (len(model._predictors), 40)
    feat, left, right = (np.zeros(dim, dtype=np.int16) for _ in range(3))
    threshold, value = np.zeros(dim), np.zeros(dim)
    for k, trees in enumerate(model._predictors):
        for i, n in enumerate(trees[0].nodes):
            if n["is_leaf"]:
                value[k, i] = n["value"]
                left[k, i] = right[k, i] = i
            else:
                feat[k, i] = n["feature_idx"]
                threshold[k, i] = n["num_threshold"]
                left[k, i], right[k, i] = n["left"], n["right"]
    part = x[::5]
    score = predict((feat, threshold, left, right, value), part)
    if not np.allclose(score, model.decision_function(part), atol=1.0e-10, rtol=1.0e-10):
        raise ValueError("Tree export mismatch")
    pack(path, feat=feat, threshold=threshold, left=left, right=right, value=value, version=TAG)
    clean()
    return (
        sp,
        len(x),
        round(float(np.mean((expit(score) > 0.5) == y[::5])), 4),
        round(time.monotonic() - t, 1),
    )


@lru_cache(maxsize=8)
def trees(sp):
    if sp not in VOICES:
        raise ValueError(sp)
    with np.load(ROOT / (sp + ".npz"), allow_pickle=False) as z:
        if str(z["version"]) != TAG:
            raise ValueError("Stale timing classifier")
        return tuple(z[k] for k in ("feat", "threshold", "left", "right", "value"))


def field(x, v, sp, radius=5):
    # No path prior in the values, only a table of signed log odds.
    lag = np.arange(-radius, radius + 1)
    t = np.flatnonzero(distance_transform_edt(v) > 4)
    dest = np.zeros((len(x), len(lag)))
    if len(t):
        ei = (t[:, None] + lag[None, :]).clip(0, len(x) - 1)
        si = np.repeat(t, len(lag))
        a = cross(descriptor(x), ei.ravel(), si).astype(np.float32)
        z = predict(trees(sp), a).reshape(ei.shape)
        dest[t] = np.where(distance_transform_edt(v)[ei] > 4, z, 0.0)
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--speakers", nargs="+", choices=VOICES, default=VOICES)
    a = p.parse_args()
    print(TAG, flush=True)
    for row in stream(fit_one, a.speakers, a.workers):
        print(*row, flush=True)
