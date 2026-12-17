"""W10. Transfer variation at multiple elapsed times, with explicit tone constraints."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from ..c0_dynamics.control import DB, level, validate
from ..c0_dynamics.corpus import read, save
from . import corpus, lingual, legato, open_controls, source

FILE = corpus.DOCS / "prosody-welt.json"
MODES = ("w9", "center", "uniform", "vary", "guard")
LAGS = (6, 14, 28, 52, 84, 140)


def valid(c):
    db = level(c.log_env) / DB
    v = c.voiced & (db > np.percentile(db, 92) - 20.0)
    if not v.any():
        raise ValueError("Missing speech")
    f = c.f0_hz
    at = np.median(f[v])
    return v & (f > 0.615 * at) & (f < 1.634 * at)


def st(f):
    return 12 * np.log2(np.maximum(f, 55) / 100)


def pairs(v, lag):
    # Wall-time lags, without assuming consecutive estimates.
    ids = []
    for j in sorted(set(round(lag * f) for f in (0.86, 1.0, 1.14))):
        i = np.flatnonzero(v[j:] & v[:-j])
        ids.append(np.column_stack([i, i + j]))
    u = np.vstack(ids)
    if len(u) == 0:
        return np.array([], int), np.array([], int)
    return u[:, 0], u[:, 1]


def distance(x, a, b):
    if len(a) == 0:
        return np.nan
    d = x[a] - x[b]
    return np.sqrt(np.mean(np.minimum(d * d, 8.0**2)))


def profile(x, v):
    return np.asarray([distance(x, *pairs(v, lag)) for lag in LAGS])


def bands(x, spans, w, voiced):
    # Do not borrow register across prescribed phrase breaks.
    out = np.zeros((len(x), 4))
    start = 0
    for i, q in enumerate(w):
        if q["pause"] < 35 and i + 1 < len(w):
            continue
        end = len(x) if i + 1 == len(w) else int((spans[i, 2] + spans[i + 1, 0]) // 2)
        use = slice(start, end)
        m = voiced[use].astype(float)
        y = x[use]

        def low(s):
            return gaussian_filter1d(m * y, s, mode="constant") / gaussian_filter1d(
                m, s, mode="constant"
            ).clip(1.0e-8)

        a, b, c = low(5.0), low(17.0), low(45.0)
        out[use] = np.column_stack([y - a, a - b, b - c, c])
        start = end
    return out


def constraints(v, spans):
    rows = []
    for _, m, b in spans:
        ix = np.flatnonzero(v[m:b]) + m
        if len(ix) < 6:
            continue
        z = np.array_split(ix, 3)
        for j in (0, 2):
            row = np.zeros(len(v))
            row[z[j]] = 1.0 / len(z[j])
            row[z[1]] = -1.0 / len(z[1])
            rows.append(row)
    return np.stack(rows) if rows else np.empty((0, len(v)))


def project(d, a):
    """Nearest correction in a Gaussian kernel metric with A d = 0.

    The added diagonal also conditions closely spaced constraints. This
    preserves differences of all three rime-third means in semitones.
    """
    if not len(a):
        return d
    ka = gaussian_filter1d(a.T, 4.6, axis=0, mode="constant") + 0.035 * a.T
    out = d - ka @ np.linalg.solve(a @ ka, a @ d)
    if np.max(abs(a @ out)) > 1.0e-7:
        raise ValueError("Lexical constraints failed")
    return out


def center(x, v):
    return x - np.median(x[v])


def choose(c, w, sp):
    v = valid(c)
    x = st(c.f0_hz)
    b = bands(center(x, v), sp, w, c.voiced)
    a = constraints(c.voiced, sp)
    return x, v, b, a


def base(c, s, w, t):
    u, sp, arms = legato.branches(c, s, w, t, ("joint",))
    return u, sp, arms["joint"]


def fit():
    pack = []
    cases = corpus.rows("enroll", "welt")
    for r in cases:
        w, t = lingual.load(r)
        _, sp, b = base(corpus.load(r), r["seed"], w, t)
        x, v, u, a = choose(b.control, w, sp)
        target = open_controls.load(r)
        z = valid(target)
        pack.append((u, v, profile(st(target.f0_hz), z), np.median(target.f0_hz[z])))
    goal = np.nanmedian([g[2] for g in pack], axis=0)

    def forecast(p):
        return np.nanmedian([profile(u @ p, v) for u, v, y, m in pack], axis=0)

    def loss(p):
        return np.r_[(forecast(p) - goal) / goal, 0.19 * (p - 1.0)]

    unit = np.ones(4)
    sol = least_squares(loss, unit, bounds=([0.80, 0.65, 0.48, 0.70], [1.12, 1.17, 1.20, 1.32]))
    if not sol.success:
        raise ValueError("Prosody calibration failure")
    return dict(
        enrollment=[r["source"] for r in cases],
        hz=float(np.median([g[3] for g in pack])),
        goal=goal.tolist(),
        initial=forecast(unit).tolist(),
        prediction=forecast(sol.x).tolist(),
        scales=sol.x.tolist(),
    )


def load():
    d = read(FILE)
    if d["enrollment"] != [r["source"] for r in corpus.rows("enroll", "welt")]:
        raise ValueError("Changed registration")
    return d


def alter(src, w, sp, k):
    if k not in MODES:
        raise ValueError(k)
    if k == "w9":
        return src
    model = load()
    c = src.control.copy()
    f = c.f0_hz
    use = c.voiced
    x, v, u, a = choose(c, w, sp)
    direct = u @ (np.asarray(model["scales"]) - 1.0)
    delta = project(direct, a)
    if k == "center":
        delta *= 0.0
    if k == "vary":
        delta = direct
    if k == "uniform":
        target = np.std((x + delta)[v])
        change = target / max(1e-6, np.std(x[v]))
        delta = center(x, v) * (change - 1.0)
    # One scalar bound for the entire correction preserves the null space.
    full = center(x + delta, v) + st(model["hz"])
    diff = full[use] - x[use]
    available = np.where(diff > 0, st(208.0) - x[use], x[use] - st(60.0))
    factor = np.clip(np.min(available / abs(diff).clip(1e-7)), 0.0, 1.0)
    f[use] = 100 * np.exp2((x[use] + factor * diff) / 12.0)
    return replace(src, control=validate(c))


def infer(c, seed, w, t, mode="guard"):
    _, sp, s = base(c, seed, w, t)
    return source.render(alter(s, w, sp, mode)).normalized


if __name__ == "__main__":
    q = fit()
    if not FILE.exists():
        save(FILE, q)
    if read(FILE) != q:
        raise ValueError("Changed pitch fit")
    print(q["hz"], q["scales"])
    print(*[np.round(q[k], 3) for k in ("initial", "prediction", "goal")])
