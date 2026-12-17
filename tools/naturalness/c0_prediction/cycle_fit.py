"""Two scalar regressions, both using only the old acoustic context."""

from __future__ import annotations
import argparse
from functools import lru_cache
import numpy as np

from ..c0_dynamics.control import load, stream, clean
from ..c0_dynamics.corpus import digest, fingerprint
from . import cycle_labels, depth, features, trees
from .corpus import CACHE

VERSION = digest(cycle_labels.VERSION + depth.VERSION + fingerprint(__file__))
ROOT = CACHE / ("cycle-fit-" + VERSION[:14])


def path(key, j):
    if key not in depth.VOICES or j not in (0, 1):
        raise ValueError("Unexpected calibration")
    return ROOT / f"{key}-{j}.npz"


def files():
    return [path(key, j) for key in depth.VOICES for j in range(2)]


def design(c):
    return features.design(c).motion[cycle_labels.locations(c) // 2]


def train(key):
    if not all(path(key, j).is_file() for j in range(2)):
        data = []
        for r in depth.training(key):
            c = load(r)
            x = design(c)
            u = cycle_labels.fetch(r, c)
            data.append((x, u, np.full(len(u), 1.0 / len(u))))
        xx, yy, ww = zip(*data, strict=True)
        x, y, w = np.vstack(xx), np.vstack(yy), np.concatenate(ww)
        for j in (0, 1):
            if not path(key, j).exists():
                trees.fit(x, y[:, j], w).write(path(key, j), VERSION)
    for j in (0, 1):
        model(key, j)
    clean()
    return key


@lru_cache(maxsize=14)
def model(key, j):
    return trees.read(path(key, j), VERSION)


def estimate(c, key):
    x = design(c)
    u = np.column_stack([model(key, j)(x) for j in (0, 1)]).clip(0.0, 1.0)
    return u / np.linalg.norm(u, axis=1, keepdims=True).clip(1.0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    for v in stream(train, depth.VOICES, args.workers):
        print(v, VERSION[:14], flush=True)
