"""Five-clip registration. Cover."""

from __future__ import annotations


from common import *

from dataclasses import dataclass

import tiles

@dataclass
class Store:
    obs: tiles.Reading
    ids: np.ndarray

def table(pairs):
    xs = [tiles.readout(z.medium, z.ref) for z in pairs]
    obs = tiles.Reading(*(np.concatenate([getattr(x, k) for x in xs]) for k in vars(xs[0])))
    ids = np.concatenate([np.full(len(x.level), i) for i, x in enumerate(xs)])
    return Store(obs, ids)

def sq(x, y):
    x = np.require(x, dtype=np.float32, requirements=['C'])
    y = np.require(y, dtype=np.float32, requirements=['C'])
    z = x @ y.T
    z *= -2
    z += (x * x).sum(1)[:, None]
    z += (y * y).sum(1)[None, :]
    return np.maximum(0, z, out=z)
