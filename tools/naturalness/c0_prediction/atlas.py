"""Readout-only neighborhood of real high-band statistics on the prior TRAIN test block."""

from __future__ import annotations
import argparse
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree
from ..c0_dynamics import domain, source_code, pulsation
from ..c0_dynamics.coherence import interior
from ..c0_dynamics.control import ANALYSIS, clean, load, pack, select, stream
from ..c0_dynamics.corpus import digest, fingerprint, reference
from .corpus import CACHE

BUILD = digest(
    ANALYSIS
    + "".join(
        fingerprint(f)
        for f in (__file__, domain.__file__, source_code.__file__, pulsation.__file__)
    )
)
ROOT = CACHE / ("atlas-" + BUILD[:14])
METRICS = ("pulse", "kurtosis", "sync", "high_two")


def describe(c, y, ix, origin):
    q = source_code.concentration(y, c, ix, origin)
    z = pulsation.pulse_observations(y, c.f0_hz, ix, origin)
    return np.column_stack([q[:, 1], q[:, 0], z["sync"], z["high_two"]])


def path(r):
    if r["fold"] != "test":
        raise ValueError("Proxy bank must be independent of fit and validation")
    return ROOT / (r["uid"] + ".npz")


def read(r):
    with np.load(path(r), allow_pickle=False) as z:
        if set(z.files) != {"version", "source", "x", "y"} or (
            str(z["version"]),
            str(z["source"]),
        ) != (BUILD, r["source"]):
            raise ValueError("Unknown proxy observations")
        x, y = z["x"], z["y"]
    if not np.isfinite(x).all() or not np.isfinite(y).all() or y.shape != (len(x), len(METRICS)):
        raise ValueError("Invalid proxy bank")
    return x, y


def prepare(r):
    if not path(r).exists():
        c = load(r)
        ix = np.flatnonzero(interior(c))
        x = domain.descriptor(c, ix)
        y = describe(c, reference(r), ix, 0)
        pack(path(r), version=BUILD, source=r["source"], x=x, y=y)
    clean()
    return len(read(r)[0])


@lru_cache(maxsize=1)
def bank():
    x, y = map(np.vstack, zip(*(read(r) for r in select(["test"])), strict=True))
    scale = x.std(axis=0).clip(0.01)
    return cKDTree(x / scale, leafsize=32), scale, y


def expect(c, ix):
    tree, scale, y = bank()
    d, j = tree.query(domain.descriptor(c, ix) / scale, k=domain.K, workers=1)
    return d[:, -1], y[j].mean(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    print(BUILD, sum(stream(prepare, select(["test"]), a.workers)))
