"""Five-clip registration. Phonetics."""

from __future__ import annotations


from common import *

from powerfit import M

from scipy.fft import dct

from dataclasses import dataclass

from functools import lru_cache

RANK = 24

COEFF = dct(np.eye(M.bands), axis=1, norm='ortho')[:, 1:RANK + 1]

PHASES = (np.array([0.22, 0.59, 0.89]), np.array([0.056, 0.185, 0.36, 0.55, 0.72, 0.89]))

T = sum((len(a) for a in PHASES))

STEPS = np.array([-1.0, 0, 1])

TAPER = np.array([0.2, 0.6, 0.2])

CLASSES = ['onset', 'final']

def ticks(spans):
    a, b, c = np.asarray(spans, dtype=float).T
    t = np.column_stack([a[:, None] + PHASES[0] * (b - a)[:, None], b[:, None] + PHASES[1] * (c - b)[:, None]])
    return t * 0.5

def readpoints(u, n):
    x = (u[:, :, None] + STEPS).clip(0, n - 1)
    i = np.minimum(x.astype(int), n - 2)
    p = x - i
    return (np.concatenate([i, i + 1], axis=2), np.concatenate([TAPER * (1.0 - p), TAPER * p], axis=2))

def features(obs):
    return (obs @ COEFF).reshape(len(obs), -1)

@dataclass
class LDA:
    head: str
    tags: np.ndarray
    count: np.ndarray
    intercept: np.ndarray
    beta: np.ndarray
    mean: np.ndarray
    averages: np.ndarray

    @property
    def filters(self):
        return self.beta.reshape(-1, T, RANK) @ COEFF.T

    def predict(self, x):
        return x @ self.beta.T + self.intercept[None, :]

    def label(self, labels):
        ids = {str(n): i for i, n in enumerate(self.tags)}
        return np.array([ids.get(str(z), -1) for z in labels])

@lru_cache(None)
def models(group):
    out = []
    for k in CLASSES:
        with np.load(ASSETS / f'{group}-{k}.npz', allow_pickle=False) as d:
            m = LDA(**{k: v if v.ndim else str(v) for k, v in d.items()})
            out.append(m)
    return out
