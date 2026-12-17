"""Phase-free extension of C0, separated from synthesis by a numeric-only cache."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
from scipy.fft import dct, idct

from . import peak
from .control import ANALYSIS, select, load, stream, pack, level, compose, validate
from .corpus import CACHE, digest, fingerprint, reference
from .moments import IDENT, Moments
from .octave import adjust, choose, recalc, ridges

MODULES = ("encoding", "octave", "peak")
VERSION = digest(
    IDENT + ANALYSIS + "".join(fingerprint(Path(__file__).with_name(k + ".py")) for k in MODULES)
)
ROOT = CACHE / ("extended-" + VERSION[:12])


def read(r, *, alternate=False):
    path = ROOT / (r["uid"] + ("-alt" if alternate else "") + ".npz")
    c = load(r)
    with np.load(path, allow_pickle=False) as z:
        spec = {"db", "rho", "version", "source"}
        if alternate:
            spec.update(("selected", "spectrum", "air"))
        if set(z.files) != spec or (str(z["version"]), str(z["source"])) != (VERSION, r["source"]):
            raise ValueError("Unknown C0 extension")
        result = Moments(z["db"], z["rho"])
        if len(result.db) != len(c.voiced):
            raise ValueError("Expected one statistic per control frame")
        if alternate:
            ix = z["selected"]
            c = adjust(c, ix)
            c.log_env[ix] = z["spectrum"]
            c.bap[ix] = z["air"]
    return validate(c), result


def prepare(job):
    r, alt = job
    path = ROOT / (r["uid"] + ("-alt" if alt else "") + ".npz")
    if not path.exists():
        c = load(r)
        x = reference(r)
        extra = {}
        if alt:
            ix = choose(c, ridges(x, c))
            c = recalc(x, adjust(c, ix), ix)
            extra = dict(selected=ix, spectrum=c.log_env[ix], air=c.bap[ix])
        info = peak.describe(x, c.f0_hz)
        pack(path, db=info.db, rho=info.rho, source=r["source"], version=VERSION, **extra)
    return len(read(r, alternate=alt)[0].voiced)


def truncate(c, keep):
    """Keep 'keep' real coordinates including physical level in the envelope."""
    if not 2 <= keep <= 513:
        raise ValueError("Invalid representation size")
    q = c.copy()
    cep = dct(c.log_env, type=2, norm="ortho", axis=1)
    cep[:, 0] = 0.0
    cep[:, keep:] = 0.0
    env = idct(cep, type=2, norm="ortho", axis=1)
    q.log_env = compose(level(c.log_env), env)
    return q


def thin(m, stride):
    """Keep every stride-th observation. Linear interpolation has no holdout access."""
    if stride < 1:
        raise ValueError("Positive stride required")

    def decode(x):
        ix = np.arange(0, len(x), stride)
        t = np.arange(len(x))
        return np.column_stack([np.interp(t, ix, y[ix]) for y in x.T])

    return Moments(decode(m.db), decode(m.rho))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fold", nargs="+", choices=("fit", "test", "pilot", "restore", "reserve"))
    p.add_argument("--alternate", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    print(VERSION, flush=True)
    jobs = [(r, a.alternate) for r in select(a.fold)]
    start = time.monotonic()
    for j, n in enumerate(stream(prepare, jobs, a.workers), 1):
        if j % 30 == 0 or j == len(jobs):
            print(j, n, round(time.monotonic() - start, 1), flush=True)
