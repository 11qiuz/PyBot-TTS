"""Estimate a varying delay with a linear filter on signed cross-products.

Only the odd (in lag) part of the energy / shape interaction is retained.
A signal with constant energy or constant shape gives identically zero
features. Fit second moments of simulated changes on other speakers.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

from .control import select, load, pack
from .coordinates import levels, VERSION
from .corpus import CACHE, SPEAKERS, fingerprint, digest
from .intervention import runs
from .lesion import lesion

FILES = ("lag_filter", "lesion", "timing")
FILTER_ID = digest(
    VERSION + "".join(fingerprint(Path(__file__).with_name(f + ".py")) for f in FILES)
)
PATH = CACHE / ("lf-" + FILTER_ID[:14] + ".npz")


def features(x, voice):
    L = x[:, 0]
    S = x[:, 1:] - L[:, None]
    i = np.arange(len(x))
    safe = distance_transform_edt(voice)

    def at(delta):
        return np.clip(i + delta, 0, len(i) - 1)

    groups = []
    for h, m in ((1, 2.5), (2, 4.5)):
        dl = np.tanh((L[at(h)] - L[at(-h)]) / m) * (safe > h)
        ds = np.tanh((S[at(h)] - S[at(-h)]) / (m * 1.5)) * (safe > h)[:, None]
        for k in (1, 2, 4, 6):
            f = (dl[at(k)] - dl[at(-k)])[:, None] * ds
            g = dl[:, None] * (ds[at(-k)] - ds[at(k)])
            groups.extend([f, g])
    return gaussian_filter1d(np.column_stack(groups), 2.3, axis=0, mode="constant")


def training():
    """One clean example and two unrelated sets of simulated delays per fit utterance."""
    if not PATH.exists():
        sums = []
        for sp in SPEAKERS:
            gram = []
            for r in (q for q in select(["fit"]) if q["sp"] == sp):
                c = load(r)
                v = distance_transform_edt(c.voiced) > 3
                g = []
                for j in (0, 1, 2):
                    if j:
                        q = lesion(c, r["seed"] + 3917 * j)
                        x = levels(q.broken.log_env)
                        target = q.inverse
                    else:
                        x = levels(c.log_env)
                        target = np.zeros(len(x))
                    design = np.column_stack([features(x, c.voiced), target])[v]
                    g.append((design.T @ design) / max(len(design), 1))
                gram.append(np.mean(g, axis=0))
            sums.append(np.mean(gram, axis=0))
            print("cross-products", sp, len(gram), flush=True)
        pack(PATH, version=FILTER_ID, gram=np.stack(sums))
    with np.load(PATH, allow_pickle=False) as z:
        if str(z["version"]) != FILTER_ID:
            raise ValueError("Changed timing fit")
        return z["gram"]


@lru_cache(maxsize=80)
def weights_lag(speaker, reg=0.10):
    if speaker not in (*SPEAKERS, "transfer") or reg <= 0:
        raise ValueError("Unknown group or invalid shrinkage")
    gram = training()[[i for i, s in enumerate(SPEAKERS) if s != speaker]].mean(axis=0)
    cov = gram[:-1, :-1]
    ridge = reg * cov.trace() / len(cov)
    return np.linalg.solve(cov + ridge * np.eye(len(cov)), gram[:-1, -1])


def project(y, voice, *, dead=0.0, slope=0.68):
    """Keep anchors fixed and guarantee a nonfolding output-to-input map."""
    if not 0 < slope < 1 or dead < 0:
        raise ValueError("Invalid displacement constraints")
    active = distance_transform_edt(voice) > 3
    d = np.where(active, np.sign(y) * np.maximum(np.abs(y) - dead, 0.0), 0.0).clip(-5.0, 5.0)
    for a, b in runs(active):
        bound = slope * np.minimum(1 + np.arange(b - a), np.arange(b - a, 0, -1))
        d[a:b] = np.clip(d[a:b], -bound, bound)
        for i in range(a + 1, b):
            d[i] = d[i - 1] + np.clip(d[i] - d[i - 1], -slope, slope)
    return d


def estimate_lag(c, speaker, *, reg=0.10, dead=0.0, gain=1.0):
    signal = features(levels(c.log_env), c.voiced) @ weights_lag(speaker, reg)
    return project(gain * signal, c.voiced, dead=dead)


if __name__ == "__main__":
    print(FILTER_ID, training().shape)
