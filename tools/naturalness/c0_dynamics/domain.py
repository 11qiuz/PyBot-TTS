"""Measure text-domain transfer without claiming a matching human target.

A bank from test is independent of the moment fit. Another C0 group
(restore) checks whether the proxy even agrees with a same-sentence
reference. The same controls select neighbors for every output arm.
"""

from __future__ import annotations

from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree

from .control import HOP, DB, level, load, pack, select
from .corpus import CACHE, reference
from .coherence import interior, measure
from .features import bands, context
from .period_check import estimate, distance
from .readout import rms

ROOT = CACHE / "domain"
K = 32


def descriptor(c, index):
    """Control-space support. Include pitch, relative power, shape, periodicity proxy and change."""
    x = c.log_env
    p = level(x) / DB
    relative = p - np.percentile(p, 90.0)
    h = np.linspace(0.0, 12000.0, x.shape[1])
    E = np.exp(2.0 * x)
    shape = []
    for a, b in ((90.0, 500.0), (500.0, 1400.0), (1400.0, 3200.0), (3200.0, 7000.0)):
        q = E[:, (h >= a) & (h < b)].mean(1)
        shape.append((10.0 * np.log10(q.clip(1.0e-16)) - p).clip(-60.0, 20.0))
    z = np.column_stack(
        [
            np.log2(np.maximum(c.f0_hz, 55.0)),
            relative,
            *shape,
            c.bap[:, :3],
            np.roll(p, -2) - np.roll(p, 2),
        ]
    )
    return z[index]


def per_frame(wav, c, index, origin):
    t = index * HOP + origin
    y = measure(wav, t, c.f0_hz[index])
    return np.column_stack([y[:, 1:3, 0, 1], y[:, 1:3, 2, 1]])


def create(item):
    r, tag = item
    path = ROOT / "bank" / (r["uid"] + ".npz")
    if r["fold"] != "test":
        raise ValueError("Unexpected domain atlas source")
    if not path.exists():
        c = load(r)
        ix = np.flatnonzero(interior(c))
        x = reference(r)
        z = descriptor(c, ix)
        y = per_frame(x, c, ix, 0)
        u = context(bands(x, len(c.voiced), 0))[ix]
        pack(path, version=tag, source=r["source"], keys=z, cycles=y, trajectory=u)
    with np.load(path, allow_pickle=False) as q:
        if (str(q["version"]), str(q["source"])) != (tag, r["source"]):
            raise ValueError("Stale domain bank")
        return len(q["keys"])


@lru_cache(maxsize=1)
def bank(tag):
    zs = []
    ys = []
    us = []
    for r in select(["test"]):
        path = ROOT / "bank" / (r["uid"] + ".npz")
        with np.load(path, allow_pickle=False) as q:
            if (str(q["version"]), str(q["source"])) != (tag, r["source"]):
                raise ValueError("Changed domain bank")
            zs.append(q["keys"])
            ys.append(q["cycles"])
            us.append(q["trajectory"])
    x = np.vstack(zs)
    z = x.std(axis=0).clip(0.01)
    u = np.vstack(us)
    scale = u.std(axis=0).clip(2.0)
    return cKDTree(x / z, leafsize=32), z, np.vstack(ys), cKDTree(u / scale, leafsize=32), scale


def neighborhood(c, tag):
    ix = np.flatnonzero(interior(c))
    tree, z, y, _, _ = bank(tag)
    d, j = tree.query(descriptor(c, ix) / z, k=K, workers=1)
    return ix, d[:, -1], y[j].mean(axis=1)


def observe(c, wav, origin, tag, ix, expected):
    _, _, _, tree, scale = bank(tag)
    f = c.f0_hz[ix]
    t = ix * HOP + origin
    cycles = per_frame(wav, c, ix, origin)
    b = bands(wav, len(c.voiced), origin)
    delta = b[ix, -1] - level(c.log_env)[ix] / DB
    z = cycles - expected
    distance_band = tree.query(context(b)[ix] / scale, k=[5], workers=1)[0].ravel()
    values = {
        "command": float(np.std(delta)),
        "neighbors": rms(z),
        "one": rms(z[:, :2]),
        "three": rms(z[:, 2:]),
        "mid_bias": float(z[:, 0].mean()),
        "upper_bias": float(z[:, 1].mean()),
        "trajectory": float(np.mean(np.log((distance_band / 4.0).clip(1.0e-6)))),
        "mid": float(cycles[:, 0].mean()),
        "upper": float(cycles[:, 1].mean()),
    }
    for mode, first, tol in (("first", 0.16, 0.0), ("minimum", 0.0, 0.005)):
        q = estimate(wav, t, first_below=first, tolerance=tol)[0]
        valid = q > 0.0
        delta_f = distance(q, f)
        values[mode + "_far"] = float((delta_f > 7.0).mean())
        values[mode + "_missing"] = float((~valid).mean())
        values[mode + "_median"] = float(np.median(delta_f))
        # Treat detection failures distinctly from confident alternate pitch.
        values[mode + "_octave"] = float(((delta_f > 7.0) & valid).mean())
    return values, cycles, b[ix, -1]
