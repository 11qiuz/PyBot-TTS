"""Five-clip registration. Flowpath."""

from __future__ import annotations


from common import *

from scipy.ndimage import gaussian_filter1d as gf

from scipy.special import expit

from scipy.fft import dct

from pressure import f_grid

from dataclasses import dataclass

from cover import Store

from cover import sq

@dataclass
class Keys:
    anchor: np.ndarray
    adjust: np.ndarray
    sign: np.ndarray
    grip: np.ndarray

def describe(obs):
    y = obs.shape.clip(-68, 0)
    w = expit((obs.context[:, 0] * 6 + 28) / 3.2)
    a = obs.context[:, 2] / 2.25
    c = gf(y, 0.78, axis=1)
    c = c - 0.58 * c.mean(1, keepdims=True)
    wt = np.interp(f_grid(), [0, 140, 750, 2500, 3600, 5200, 12000], [0.33, 0.88, 1.21, 1.27, 1.0, 0.79, 0.33])
    f = c * (0.16 + 0.84 * w[:, None]) * wt / (7.25 * np.linalg.norm(wt))
    speed = gf(f, 0.94, axis=0, order=1)
    z = obs.context
    hz = np.log2(obs.hz / 160.0)
    x = np.column_stack([f, 1.19 * speed, z[:, 0] * 0.68, z[:, 1] * 0.73, a * 2.1])
    adjust = np.column_stack([dct(f, axis=1, norm='ortho')[:, :7] * 1.18, z[:, 0] * 1.18, z[:, 1], a * 1.9, hz * 5.9])
    return Keys(x, adjust, np.column_stack([a, hz]), w)

def contig(idx):
    return np.r_[False, np.diff(idx) == 0]

def predecessors(links, keys, k=40):
    z = keys.adjust
    n = len(z)
    prev = np.arange(n) - contig(links)
    ans = np.empty((n, min(n, k)), np.int32)
    for i in range(0, n, 256):
        ix = np.arange(i, min(i + 256, n))
        d = sq(z[prev[ix]], z)
        d[np.abs(ix[:, None] - np.arange(n)) < 4] = 1000000.0
        ans[ix] = np.argpartition(d, ans.shape[1] - 1, axis=1)[:, :ans.shape[1]]
    return ans

@dataclass
class Lattice:
    db: Store
    keys: Keys
    links: np.ndarray

    @staticmethod
    def prepare(db, k=40):
        a = describe(db.obs)
        return Lattice(db, a, predecessors(db.ids, a, k))
