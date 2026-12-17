"""Invertible level coordinates. None of the coordinates drops the spectral shape.

We estimate a scalar homogeneous with respect to log gain, using inverse
covariance of *changes* in several band measurements on other TRAIN speakers.
This does not perform spectral whitening or color transfer.
"""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import numpy as np

from .control import DB, select, load, level, pack, ANALYSIS
from .corpus import CACHE, SPEAKERS, fingerprint
from .intervention import interp

EDGES = (0, 180, 380, 650, 900, 1200, 1550, 1950, 2500, 3200, 4000, 5200, 6600, 8500, 10500, 12001)
HZ = np.linspace(0.0, 12000.0, 513)
START = np.searchsorted(HZ, EDGES[:-1])
WIDTH = np.diff(np.r_[START, len(HZ)])
VERSION = sha256((fingerprint(Path(__file__)) + ANALYSIS).encode()).hexdigest()
STORE = CACHE / ("cov-" + VERSION[:12] + ".npz")


def levels(env):
    """Columns are RMS, mean log amplitude, and subband levels, all in dB."""
    x = env / DB
    rms = level(env) / DB
    geom = x.mean(axis=1)
    power = np.add.reduceat(np.exp(2 * env), START, axis=1) / WIDTH
    return np.column_stack([rms, geom, 10 * np.log10(power.clip(1.0e-25))])


def differences(x, voiced):
    active = x[:, 0] > np.percentile(x[:, 0], 90) - 36
    groups = (active, active & voiced)
    covs = []
    for ok in groups:
        mats = []
        for lag in (1, 2, 4, 8):
            count = np.r_[0, np.cumsum(~ok)]
            valid = count[lag + 1 :] == count[: -(lag + 1)]
            dx = (x[lag:] - x[:-lag])[valid]
            if len(dx) < 5:
                raise ValueError("Not enough active differences")
            mats.append(dx.T @ dx / len(dx))
        covs.append(np.mean(mats, axis=0))
    return np.stack(covs)


def fit():
    if not STORE.exists():
        groups = {sp: [] for sp in SPEAKERS}
        for r in select(["fit"]):
            c = load(r)
            groups[r["sp"]].append(differences(levels(c.log_env), c.voiced))
        cov = np.stack([np.mean(groups[s], axis=0) for s in SPEAKERS])
        pack(STORE, cov=cov, version=VERSION)
    with np.load(STORE, allow_pickle=False) as z:
        if str(z["version"]) != VERSION:
            raise ValueError("Changed coordinate definition")
        return z["cov"]


def minimum(cov, regularizer=0.04):
    """Minimum expected change under a unit response to broadband gain."""
    h = cov + np.eye(len(cov)) * (regularizer * np.trace(cov) / len(cov))
    vector = np.linalg.solve(h, np.ones(len(cov)))
    return vector / vector.sum()


@lru_cache(maxsize=20)
def weights(speaker, *, voiced=False):
    data = fit()
    if speaker not in (*SPEAKERS, "transfer"):
        raise ValueError(f"Unknown corpus {speaker}")
    train = [j for j, s in enumerate(SPEAKERS) if s != speaker]
    cov = data[train, int(voiced)].mean(axis=0)
    unit = np.eye(len(cov))
    pair = minimum(cov[:2, :2], regularizer=0.0)
    return {
        "level": unit[0],
        "geometric": unit[1],
        "half": 0.5 * (unit[0] + unit[1]),
        "pair": unit[:2].T @ pair,
        "pooled": minimum(cov),
    }


def decompose(x, w):
    """The second output is invariant to arbitrary framewise gain changes."""
    if not np.isclose(w.sum(), 1.0):
        raise ValueError("Non-unit gain response")
    slow = x @ w
    return slow, x[:, 0] - slow


def move(c, coord, t):
    """Retiming of one scalar coordinate while keeping the normalized shape fixed."""
    if np.shape(t) != (len(c.voiced),) or np.shape(coord) != np.shape(t):
        raise ValueError("Mismatched clock")
    diff = interp(coord, t) - coord
    out = c.copy()
    out.log_env += (DB * diff)[:, None]
    return out


if __name__ == "__main__":
    print(VERSION, fit().shape)
    for s in (*SPEAKERS, "transfer"):
        print(s, "pair", weights(s)["pair"][:2].round(3), "pooled", weights(s)["pooled"].round(3))
