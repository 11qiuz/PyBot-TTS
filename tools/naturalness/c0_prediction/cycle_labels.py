"""A pair of rotation-invariant scalars per 10 ms internal location. No reference timing events."""

from __future__ import annotations
import argparse
import numpy as np

from ..c0_dynamics.coherence import interior
from ..c0_dynamics.control import ANALYSIS, clean, load, pack, select, stream
from ..c0_dynamics.corpus import digest, fingerprint, reference
from . import cycle_space
from .corpus import CACHE

VERSION = digest(ANALYSIS + fingerprint(__file__) + fingerprint(cycle_space.__file__))
ROOT = CACHE / ("cycle-labels-" + VERSION[:14])


def locations(c):
    return 2 * np.flatnonzero(interior(c)[::2])


def path(r):
    return ROOT / (r["uid"] + ".npz")


def fetch(r, c):
    with np.load(path(r), allow_pickle=False) as z:
        if set(z.files) != {"source", "version", "values"} or (
            str(z["version"]),
            str(z["source"]),
        ) != (VERSION, r["source"]):
            raise ValueError("Changed variation labels")
        u = z["values"]
    if (
        u.shape != (len(locations(c)), 2)
        or not np.isfinite(u).all()
        or u.min() < 0.0
        or np.any(np.sum(u * u, axis=1) > 1.0000001)
    ):
        raise ValueError("Infeasible pair")
    return u


def analyze(r):
    c = load(r)
    if not path(r).exists():
        probe = cycle_space.Projection(c, locations(c), 0, c.n_samples)
        m = probe.encode(reference(r))
        pack(
            path(r),
            version=VERSION,
            source=r["source"],
            values=np.column_stack([m.concentration, m.variation]),
        )
    clean()
    return len(fetch(r, c))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    print(VERSION, sum(stream(analyze, select(["fit", "pilot"]), a.workers)))
