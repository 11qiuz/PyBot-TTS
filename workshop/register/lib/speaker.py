"""Five-clip registration. Speaker."""

from __future__ import annotations


from common import *

from cells import GRID

from cells import DF

from cells import LN

from cells import Stream

from cells import analyse

from cells import pitch

from cells import rowinterp

from cells import logpower

from decoder import env_level

from decoder import replace

from decoder import gauss

from scipy.spatial.distance import cdist

from scipy.ndimage import gaussian_filter1d as filt

from scipy.special import softmax

from functools import lru_cache

from dataclasses import dataclass

from dataclasses import asdict

def vshift(x, width=1.0):
    return filt(x, width, axis=-1, mode='nearest')

def zero(db):
    return db - env_level(db)[:, None]

def warp(db, alpha):
    if alpha == 1.0:
        return db.copy()
    q = GRID / alpha
    if alpha < 1.0:
        q = q - (q[-1] - GRID[-1]) * (GRID / GRID[-1]) ** 4
    return rowinterp(db, (q / DF)[None, :])

def toshape(db):
    a = zero(db)
    return np.maximum(a, -90)

BANDS = np.array([4, 6, 8, 10, 12, 14, 16, 18, 21, 24, 27, 30, 33, 36, 40, 44, 48, 52, 56, 61, 66, 71, 76, 81, 87, 94, 101, 110])

B_WEIGHT = np.where(BANDS < 47, 1.0, np.where(BANDS < 72, 0.8, 0.4))

def shape_coords(x):
    x = vshift(x, 1.5)[:, BANDS]
    return x - x.mean(1, keepdims=True) * 0.55

def support(s):
    lev = env_level(s.db)
    hi = np.percentile(lev, 90)
    v = (s.f0 > 0) & (lev > hi - 20)
    h = logpower(np.sum(np.exp(s.db[:, 62:] * LN), axis=1) * DF)
    uv = (s.f0 == 0) & (lev > hi - 28) & (h - lev > -4.8)
    return (lev, hi, v, uv)

@lru_cache(None)
def source():
    from types import SimpleNamespace
    with np.load(PRIORS / 'reference.npz', allow_pickle=False) as z:
        body = SimpleNamespace(db=z['body'] * 0.5 - 144.0, noise=z['noise'][None, :])
        air = SimpleNamespace(db=z['air'] * 0.5 - 144.0)
        return (body, air, float(z['level']))

def reference(x):
    f = pitch(x)
    if np.sum(f > 0) < 18:
        raise ValueError('need more voiced speech')
    base = np.median(f[f > 0])
    a = np.clip(0.49 * base, 55, 136)
    b = np.clip(1.93 * base, 195, 700)
    if base > 300:
        b = 710
    s = analyse(x, floor=a, ceiling=b)
    return s

def templates(X, y, scale, prior):
    xx = toshape(warp(X.db, scale))
    yy = toshape(y.db)
    A = shape_coords(xx)
    B = shape_coords(yy)
    A -= np.mean(A, 0)
    B -= np.mean(B, 0)
    d = cdist(B * B_WEIGHT, A * B_WEIGHT, 'sqeuclidean') / len(BANDS)
    k = 24
    idx = np.argpartition(d, k - 1, axis=1)[:, :k]
    val = np.take_along_axis(d, idx, axis=1)
    w = softmax(-val / 3.0, axis=1)
    loss = np.mean(np.sum(val * w, axis=1))
    support_loss = np.mean(np.percentile(d, 2, axis=1))
    return (loss + 0.08 * support_loss + 240 * (scale - prior) ** 2, xx, yy, idx, w)

@dataclass
class Profile:
    hz: float
    width: float
    alpha: float
    body: np.ndarray
    air: np.ndarray
    hiss: np.ndarray
    center: np.ndarray
    mapping: np.ndarray
    noise: np.ndarray
    dynamic: float

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **asdict(self))

    @staticmethod
    def load(path):
        with np.load(path, allow_pickle=False) as z:
            return Profile(**{k: x if x.ndim else float(x) for k, x in z.items()})

def enrol(x, *, base=None, prior_scale=1.0):
    s = reference(x)
    lev, peak, v, uv = support(s)
    if v.sum() < 20:
        raise ValueError('insufficient stable voicing')
    src, hiss, slevel = source() if base is None else base
    ix = np.flatnonzero(v)
    if len(ix) > 300:
        ix = ix[np.rint(np.linspace(0, len(ix) - 1, 300)).astype(int)]
    y = s[ix]
    q = np.percentile(y.f0, [10, 25, 50, 75, 90])
    hz = 2 ** (0.62 * np.log2(q[2]) + 0.38 * np.log2(q[1] / 0.86))
    hz = hz * (1.0 / max(1.0, hz / 295.0)) ** 0.64
    width = np.clip(12 * np.log2(q[4] / q[0]) / 10.7, 0.62, 1.26)
    width = 0.8 * width + 0.2
    prior = np.interp(np.log(hz), np.log([90, 110, 160, 210, 245, 320, 415]), [0.8, 0.82, 0.87, 0.96, 1.0, 1.045, 1.075])
    prior = prior * prior_scale
    tests = np.round(np.linspace(prior - 0.07, prior + 0.07, 7), 4)
    fits = [templates(src, y, k, prior) for k in tests]
    best = int(np.argmin([a[0] for a in fits]))
    loss, xx, yy, index, w = fits[best]
    alpha = float(tests[best])
    xd = xx[index]
    local = np.sum(xd * w[:, :, None], axis=1)
    mu = xx.mean(0)
    bias = yy - ((1 - 0.46) * local + 0.46 * mu)
    body = vshift(np.median(bias, axis=0), 1.4)
    body = np.clip(body, -17, 16)
    cx = shape_coords(local)
    center = shape_coords(xx).mean(0)
    dx = cx - cx.mean(0)
    dy = vshift(yy - local, 1.45)
    dy -= np.mean(dy, 0)
    mapping = np.linalg.solve(dx.T @ dx + len(dx) * 60 * np.eye(dx.shape[1]), dx.T @ dy)
    noise = vshift(np.mean(y.noise, 0) - np.mean(src.noise, 0), 4.0)
    noise = np.clip(noise, -0.15, 0.36)
    high = uv.sum()
    if high >= 6:
        hisscolor = np.median(toshape(s.db[uv]), 0) - np.median(toshape(warp(hiss.db, alpha)), 0)
        hgain = np.clip(np.median(lev[uv]) - peak - slevel, -5.0, 4.0)
        hisscolor = vshift(hisscolor, 3.0)
    else:
        hisscolor = 0.45 * body
        hgain = 0.0
    air = np.clip(hisscolor, -11.0, 11.0)
    dynamic = np.clip(np.std(lev[v]) / 4.2, 0.8, 1.25)
    return Profile(float(hz), float(width), alpha, body, air, np.array([hgain]), center, mapping, noise, float(dynamic))

def colour(track, profile, *, tone=1.0, response=0.87, local=0.72, hiss=0.65, noise=0.68, range_scale=1.0, alpha=None, offset=0.0, contour=None):
    s = track.s
    v = s.f0 > 0
    if not v.any():
        raise ValueError('no voice')
    k = profile
    clock = 12 * np.log2(np.maximum(s.f0, 1) / 246.0)
    if contour is not None:
        clock += contour
    c = clock[v]
    shift = float(np.clip(np.median(c), -2.0, 2.0)) * min(1.0, len(track.labels) / 8) * 0.75
    hz = k.hz * np.exp2(((clock - shift) * k.width * range_scale + offset) / 12.0)
    f0 = np.where(v, np.clip(hz, 56.0, 696.0), 0.0)
    a = k.alpha if alpha is None else alpha
    db = warp(s.db, 1 + (a - 1.0) * tone)
    x = shape_coords(toshape(db)) - k.center
    tangent = vshift(np.clip(x @ k.mapping, -6, 6), 0.75)
    shape = gauss(tangent, 1.5)
    fraction = logpower(np.sum(np.exp(s.db[:, 62:] * LN), axis=1) * DF) - env_level(s.db)
    fric = gauss(~v * np.clip((fraction + 10) / 8, 0, 1), 1.15)
    son = gauss(v.astype(float), 1.45)
    gain = (k.body[None, :] * response + local * shape) * (0.44 + 0.56 * son[:, None]) * (1 - fric[:, None])
    gain += k.air[None, :] * hiss * fric[:, None]
    tinted = db + tone * gain
    level = track.level + k.hiss[0] * hiss * fric
    level += np.clip((level + 22) * 0.54 * (k.dynamic - 1), -2.0, 2.0)
    tinted += np.clip(level - env_level(tinted), -14, 14)[:, None]
    ratio = np.clip(warp(s.noise, a) + noise * k.noise[None, :], 0.0005, 1)
    ratio[~v] = 1
    return replace(track, s=Stream(f0, tinted, ratio), level=level)
