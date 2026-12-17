"""TRAIN observation boundary. Keep only power and two real lags per band plus depth."""

from __future__ import annotations
import argparse

import numpy as np

from ..c0_dynamics import aperture, pulsation
from ..c0_dynamics.aperture import Analysis, Target
from ..c0_dynamics.control import ANALYSIS, clean, load, pack, select, stream
from ..c0_dynamics.corpus import digest, fingerprint, reference
from .corpus import CACHE

VERSION = digest(
    ANALYSIS + "".join(fingerprint(x) for x in (__file__, aperture.__file__, pulsation.__file__))
)
ROOT = CACHE / ("observations-" + VERSION[:14])


def path(r):
    return ROOT / (r["uid"] + ".npz")


def fetch(r):
    with np.load(path(r), allow_pickle=False) as z:
        if set(z.files) != {"version", "source", "db", "first", "second", "depth"} or (
            str(z["version"]),
            str(z["source"]),
        ) != (VERSION, r["source"]):
            raise ValueError("Invalid reference cache")
        t = Target(z["db"], z["first"], z["second"])
        m = z["depth"]
    if m.shape != (len(t.db),) or not np.isfinite(m).all() or m.min() < 0 or m.max() > 1.000001:
        raise ValueError("Invalid modulation")
    return t, m


def analyze(r):
    if not path(r).exists():
        c = load(r)
        a = Analysis(c.f0_hz)
        y = reference(r)
        t = a.encode(y)
        m = pulsation.Meter(c.f0_hz, a).encode(y)
        pack(
            path(r),
            version=VERSION,
            source=r["source"],
            db=t.db,
            first=t.first,
            second=t.second,
            depth=m,
        )
    clean()
    return len(fetch(r)[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    items = select(["fit", "pilot"])
    print(VERSION, len(items), sum(stream(analyze, items, args.workers)))
