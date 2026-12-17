"""Same-transcript numerical controls in a common clock for source diagnostics.

A path uses broad articulation features or only activity and voicing. Both
maps use privileged information. Only the open/calibration branches may call
these functions. No phase, sample arrays, or fine structure enter the path.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from ..c0_dynamics.control import validate, split, compose
from ..c0_dynamics.coordinates import levels
from . import body, corpus, open_controls


def evidence(c):
    x = levels(c.log_env)
    db = x[:, 0] - np.percentile(x[:, 0], 90.0)
    p = x[:, 3:15] - x[:, 0, None]
    p = gaussian_filter1d(p, 1.1, axis=0)
    active = db > -32.0
    bias = np.median(p[active], axis=0) if active.any() else np.zeros(p.shape[1])
    shapes = np.clip((p - bias) / 7.0, -2.0, 2.0) * np.clip((db + 37.0) / 19.0, 0.0, 1.0)[:, None]
    return np.clip(db, -44.0, 6.0), shapes


def costs(a, b, method):
    if method not in ("bands", "events"):
        raise ValueError("Unknown alignment")
    x, p = evidence(a)
    y, q = evidence(b)
    v = a.voiced[:, None] != b.voiced[None, :]
    d = 1.5 * v + np.minimum(((x[:, None] - y[None, :]) / 13.0) ** 2, 4.0)
    if method == "bands":
        d += np.minimum(cdist(p, q, "sqeuclidean") / p.shape[1], 3.0)
    position = np.linspace(0.0, 1.0, len(x))[:, None] - np.linspace(0.0, 1.0, len(y))[None, :]
    d += np.minimum((position / 0.18) ** 2, 6.0)
    return d


def path(d):
    """Exact minimum-cost monotone walk, vectorized by anti-diagonal."""
    n, m = d.shape
    if n < 1 or m < 1 or not np.isfinite(d).all() or np.min(d) < 0:
        raise ValueError("Invalid distances")
    v = np.full((n + 1, m + 1), np.inf)
    at = np.zeros((n, m), np.int8)
    v[0, 0] = 0.0
    for k in range(n + m - 1):
        i = np.arange(max(0, k - m + 1), min(n, k + 1))
        j = k - i
        choices = np.stack([v[i, j], v[i, j + 1] + 0.55, v[i + 1, j] + 0.55])
        at[i, j] = np.argmin(choices, axis=0)
        v[i + 1, j + 1] = d[i, j] + np.min(choices, axis=0)
    points = []
    i, j = n - 1, m - 1
    while True:
        points.append((i, j))
        if not i and not j:
            break
        direction = at[i, j]
        if direction != 2:
            i -= 1
        if direction != 1:
            j -= 1
        if i < 0 or j < 0:
            raise ValueError("Invalid alignment path")
    return np.array(points[::-1], int).T


def nearest(frames, query):
    if len(frames) == 0:
        raise ValueError("Empty voicing class")
    j = np.searchsorted(frames, query)
    lo = frames[(j - 1).clip(0, len(frames) - 1)]
    hi = frames[j.clip(0, len(frames) - 1)]
    return np.where(query - lo <= hi - query, lo, hi)


@dataclass(frozen=True)
class Pair:
    expected: object
    mapped: object
    index: np.ndarray
    valid: np.ndarray
    info: dict


def align(target, text, method="bands"):
    d = costs(target, text, method)
    i, j = path(d)
    count = np.bincount(i)
    u = np.rint(np.bincount(i, weights=j) / count).astype(int)
    same = text.voiced[u] == target.voiced
    # A clock with target voicing is common to all arms, including the all-text projection.
    # When class mismatch occurs choose the closest source center in the same class.
    loc = u.copy()
    for flag in (True, False):
        use = (~same) & (target.voiced == flag)
        if use.any():
            loc[use] = nearest(np.flatnonzero(text.voiced == flag), u[use])
    if not np.array_equal(text.voiced[loc], target.voiced):
        raise ValueError("V/UV mismatch")
    idx = np.arange(len(loc))
    distances = d[idx, loc]
    valid = same & (distances < 2.5) & (count <= 3)
    c = target.copy()
    for k in ("bap", "log_env", "f0_hz"):
        setattr(c, k, getattr(text, k)[loc].copy())
    c.f0_hz[~c.voiced] = 0.0
    a = split(target.log_env)[0]
    b = split(c.log_env)[0]
    c.log_env += np.percentile(a, 90.0) - np.percentile(b, 90.0)
    validate(c)
    metrics = dict(
        count=len(loc),
        same=float(same.mean()),
        trusted=float(valid.mean()),
        moved=float(np.mean(abs(loc - u) > 6)),
        backtrack=float(np.mean(np.diff(loc) < 0)),
        cost=float(np.mean(distances)),
        overlap=float(np.mean(count > 1)),
    )
    return Pair(target, c, loc, valid, metrics)


def pair(r, method="bands"):
    if r["part"] not in ("enroll", "probe") or r["sp"] != "welt":
        raise ValueError("Not in open study")
    text = body.control(corpus.load(r), r["sp"])
    return align(open_controls.load(r), text, method)


def splice(p, code):
    """Bits from left to right are pitch, energy, normalized shape, noise."""
    if len(code) != 4 or not set(code) <= {"0", "1"}:
        raise ValueError("Expected four switches")
    f, e, s, n = [k == "1" for k in code]
    a, b = p.expected, p.mapped
    c = (a if f else b).copy()
    if e == s:
        c.log_env = (a if e else b).log_env.copy()
    else:
        lev, _ = split((a if e else b).log_env)
        _, shape = split((a if s else b).log_env)
        c.log_env = compose(lev, shape)
    c.bap = (a if n else b).bap.copy()
    return validate(c)
