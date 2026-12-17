"""W22b. Predict the lag-dependent color and level response to text pitch changes.
Estimate a regularized four-output filter in three time bands from grouped moments.
"""

from __future__ import annotations
from dataclasses import replace
from functools import lru_cache
import argparse
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import DB, clean, stream
from ..c0_dynamics.excitation import HZ
from ..c0_dynamics.corpus import read, save, fingerprint
from ..c0_dynamics.public import pcm_hash
from . import (
    covariation as cv,
    coherent,
    corpus,
    pressure,
    matching,
    channels,
    legato,
    budget_test,
    delivery,
    spoken,
    coupling_fit,
)

FILE = corpus.DOCS / "cross-rate-welt.json"
PREV = corpus.DOCS / "covariation_test.json"
CLOCKS = ("ac", "cm")
BANDS = (1, 2, 3, 4)
SHAPES = np.stack(
    (
        1.0 - channels.fade((HZ - 285.0) / 145.0),
        channels.fade((HZ - 1260.0) / 480.0) * (1.0 - channels.fade((HZ - 3250.0) / 650.0)),
        channels.fade((HZ - 3200.0) / 730.0) * (1.0 - channels.fade((HZ - 8100.0) / 1600.0)),
    )
)
CAP = np.array([2.8, 4.0, 3.4, 4.0])
MODES = (
    "linked",
    "global_rate",
    "level",
    "low",
    "upper",
    "color",
    "aware",
    "opposite",
    "shift",
    "instant",
    "fast",
    "slow",
)


def inputs(u, c):
    """Three overlapping modulation ranges, restricted to audible neighborhoods."""
    pitch = 12.0 * np.log2(c.f0_hz.clip(56.0) / 102.0)
    n = len(pitch)
    if n != len(u.voiced):
        raise ValueError("Missing W3 timing reference")
    m = c.voiced * channels.fade((coherent.pressure_at(u) + 24.0) / 17.0)
    if m.sum() < 1.0:
        return np.zeros((n, 3))

    def low(sigma):
        a = gaussian_filter1d(m * pitch, sigma, mode="constant")
        b = gaussian_filter1d(m, sigma, mode="constant")
        return a / b.clip(1.0e-9)

    a, b, d = (low(s) for s in (3.0, 16.0, 58.0))
    raw = np.column_stack((a - b, b - d, d))
    raw -= m @ raw / m.sum()
    use = channels.fade(gaussian_filter1d(m, 4.5) / 0.42)
    return np.clip(raw, -6.0, 6.0) * use[:, None]


def measure(q, inp):
    """Linear response of cross moments, conditional on the measured support."""
    item = []
    for name in CLOCKS:
        x = q[name]
        m = x.valid.astype(float)
        z = np.column_stack((x.values, inp[: len(m)] if inp is not None else np.zeros((len(m), 3))))
        item.append([cv.moment(cv.blur(z, m, w / 10.0), m)[0] for w in cv.WINDOWS])
    return np.stack(item)


def example(r):
    from . import extended, acoustic_path

    if r not in matching.train_rows():
        raise ValueError("Cannot learn from this utterance")
    u, w, t = coupling_fit.inputs(r)
    q = acoustic_path.source(u, w, t)
    opt = delivery.TRIALS["linked"]
    src = delivery.signals(u, q, w, t, r["seed"], opt)
    y = budget_test.render(src, opt.engine)
    if pcm_hash(y) != read(PREV)["pcm"][r["uid"]]["linked"]:
        raise ValueError("Different enrollment rendering")
    p = inputs(u, src.control)[::2]
    a = measure(cv.feature(y, u, src.control), p)
    z = extended.labels(r)
    b = measure(cv.feature(corpus.reference(r), z, z, True), None)
    clean()
    return a, b


def solve(data):
    # Divide ensemble covariance by ensemble pitch variance to avoid unstable ratios on short lines.
    obs, ref = np.mean(np.array(data), axis=0)
    ref /= ref[:, :, 0, None].copy()
    obs /= obs[:, :, 0, None].copy()
    basis = obs[:, :, 6:]
    f = obs[:, :, BANDS]
    goal = ref[:, :, BANDS]
    x = basis.reshape(-1, 3)
    y = (goal - f).reshape(-1, 4)
    z = x.sum(1, keepdims=True)
    beta = np.linalg.solve(x.T @ x + np.diag([0.145, 0.09, 0.12]), x.T @ y)
    constant = (z.T @ y) / (z.T @ z + 0.15)
    if not np.isfinite(beta).all() or abs(beta).max() > 3.0:
        raise ValueError("Ill-conditioned modulation fit")
    return dict(
        observed=f.tolist(),
        target=goal.tolist(),
        response=basis.tolist(),
        gains=beta.tolist(),
        fastened=constant.tolist(),
        forecast=(f + basis @ beta).tolist(),
        static=(f + basis.sum(2, keepdims=True) * constant).tolist(),
    )


def train(n):
    rows = matching.train_rows()
    d = solve(list(stream(example, rows, n)))
    d.update(utts=[r["uid"] for r in rows], diagnosis=fingerprint(PREV))
    if not FILE.exists():
        save(FILE, d)
    if read(FILE) != d:
        raise ValueError("Changed filter")
    return d


@lru_cache(maxsize=1)
def load():
    z = read(FILE)
    if z["utts"] != [r["uid"] for r in matching.train_rows()] or z["diagnosis"] != fingerprint(
        PREV
    ):
        raise ValueError("Invalid modulation model")
    return np.array(z["gains"]), np.array(z["fastened"])


def command(u, c, k):
    if k not in MODES:
        raise ValueError(k)
    a = inputs(u, c)
    if k == "linked":
        return np.zeros((len(u.voiced), 4))
    beta, flat = load()
    if k == "instant":
        raw = a.sum(1, keepdims=True) @ beta[2:]
    elif k == "global_rate":
        raw = a.sum(1, keepdims=True) @ flat
    elif k == "fast":
        raw = a[:, :2] @ beta[:2]
    elif k == "slow":
        raw = a[:, 2:] @ beta[2:]
    else:
        raw = a @ beta
    g = CAP * np.tanh(raw / CAP)
    if k == "opposite":
        g = -g
    if k == "shift":
        # Preserve the distribution of each correction within both source classes.
        for m in (c.voiced, ~c.voiced):
            g[m] = np.roll(g[m], int(m.sum() // 2), axis=0)
    if k == "level":
        g[:, 1:] = 0.0
    if k == "low":
        g[:, [0, 2, 3]] = 0.0
    if k == "upper":
        g[:, :2] = 0.0
    if k == "color":
        g[:, 0] = 0.0
    return g


def apply(src, g):
    if g.shape != (len(src.control.voiced), 4) or not np.isfinite(g).all() or np.max(abs(g)) > 8.0:
        raise ValueError("Invalid relative gain")
    a = src
    if np.any(g[:, 1:]):
        factors = np.exp(DB * (g[:, 1:] @ SHAPES))
        a = replace(
            src, magnitude_h=src.magnitude_h * factors, magnitude_n=src.magnitude_n * factors
        )
        want = pressure.predict(src)["comb"]
        a = legato.power(a, want)
        if not np.allclose(pressure.predict(a)["comb"], want, rtol=1.0e-8, atol=2.0e-14):
            raise ValueError("Leaked modeled power")
    if np.any(g[:, 0]):
        a = coherent.change(a, g[:, 0])
    return a


def prepare(c, s, w, b):
    from . import lingual

    u, q = spoken.prepare(c, w, b)
    t = lingual.project(b, c)
    src = delivery.signals(u, q, w, t, s, delivery.TRIALS["linked"])
    return u, t, src


def infer(c, s, w, b, k="aware"):
    u, _, src = prepare(c, s, w, b)
    return budget_test.render(apply(src, command(u, src.control, k)), "bands")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    z = train(p.parse_args().workers)
    for k in ("gains", "fastened", "observed", "target", "forecast"):
        print(k, np.round(z[k], 3))
