"""Five-clip registration. Segmental."""

from __future__ import annotations


from common import *

from pressure import f_grid

from scipy.fft import dct

from scipy.ndimage import gaussian_filter1d as gf

from scipy.special import expit

from functools import lru_cache

from dataclasses import dataclass

KNOTS = np.unique(np.rint(f_grid()[3:-6] / 60).astype(int))

COS = dct(np.eye(len(KNOTS)), axis=1, norm='ortho')[:, 1:16] / np.sqrt(len(KNOTS))

STATES = {'onset': 3, 'final': 5}

D = COS.shape[1] + 2

def observation(db, f0, level, packed=False):
    x = db[:, KNOTS].astype(float)
    if packed:
        x = x * 0.5 - 144.0
    x = x @ COS
    L = level.astype(float)
    z = L - np.percentile(L, 90.0)
    voice = (f0 > 0).astype(float)
    w = expit((z + 25.0) / 3.0) * (0.4 + 0.6 * voice)
    x -= w @ x / max(1.0, w.sum())
    u = gf(x, 1.05, axis=0, mode='nearest')
    h = gf(z, 0.75, mode='nearest')
    v = gf(voice, 1.15, mode='nearest')
    val = np.column_stack([u, h.clip(-38, 8) / 6.0, v * 2.2])
    return (val, h, v)

def key(part, symbol, j):
    return f'{part}/{symbol}/{j}'

@dataclass
class Model:
    names: np.ndarray
    mean: np.ndarray
    precision: np.ndarray
    logdet: np.ndarray
    count: np.ndarray
    expected: np.ndarray
    shared: np.ndarray

    def __post_init__(self):
        self.ids = {q: i for i, q in enumerate(self.names)}

    def get(self, part, ph, j):
        q = key(part, ph, j)
        if q in self.ids:
            return self.ids[q]
        other = {'ueng': 'ong', 'van': 'uan', 'vn': 'in', 'g': 'eng', 've': 'ie'}
        return self.ids.get(key(part, other.get(ph, ph), j), self.ids[key(part, 'e' if part == 'final' else 'd', j)])

@lru_cache(None)
def model(corpus):
    with np.load(PRIORS / f'align-{corpus}.npz', allow_pickle=False) as d:
        return Model(**d)

def sequence(m, words):
    ids = [-1]
    duration = [0.0]
    fee = [0.0]
    idx = []
    for w in words:
        a = len(ids)
        for part, n in STATES.items():
            if part == 'final':
                b = len(ids)
            ph = w[part]
            if not ph:
                continue
            for j in range(n):
                k = m.get(part, ph, j)
                ids.append(k)
                duration.append(m.expected[k])
                fee.append(0.0)
        idx.append([a, b, len(ids)])
        ids.append(-1)
        duration.append(0.0)
        fee.append(1.8 if w.get('punct_after') or w.get('pause_after_ms', 0) > 35 else 8.7)
    fee[-1] = 0.0
    return (np.array(ids), np.array(duration), np.array(fee), np.array(idx))

def scores(m, X, h, v):
    A = m.precision
    g = np.einsum('aij,aj->ai', A, m.mean)
    c = np.sum(m.mean * g, 1)
    x = np.einsum('ti,tj->tij', X, X)
    dist = A.reshape(len(A), -1) @ x.reshape(len(x), -1).T - 2.0 * g @ X.T + c[:, None]
    e = 1.9 * np.log1p(np.maximum(0.0, dist) / (D * 1.16)) + 0.19 * m.logdet[:, None] / D
    e -= e.min(0)
    e += np.maximum(0.0, -h - 27.0) * 0.037
    gap = 0.035 * np.maximum(h + 29.0, 0.0) + 0.64 * v ** 1.1 + 0.003
    return (e, gap)

def path(cost, gap, ids, center, fee, reg, beam):
    n = len(gap)
    m = len(ids)
    back = np.zeros((m, n + 1), np.int32)
    before = np.full(n + 1, np.inf)
    before[0] = 0.0
    cs = np.zeros(n + 1)
    after = np.empty_like(before)
    for i in range(m):
        state = ids[i]
        if state < 0:
            current = np.inf
            start = 0
            for j in range(n + 1):
                if j > 0:
                    current += gap[j - 1]
                if current < before[j]:
                    after[j] = current
                    back[i, j] = start
                else:
                    after[j] = before[j]
                    back[i, j] = j
                if before[j] + fee[i] < current:
                    current = before[j] + fee[i]
                    start = j
        else:
            ref = center[i]
            size = min(n, max(14, int(np.ceil(ref * beam))))
            price = np.zeros(size + 1)
            for j in range(1, size + 1):
                price[j] = reg * (np.log((j + 0.55) / (ref + 0.55)) / 0.63) ** 2
            for j in range(n):
                cs[j + 1] = cs[j] + cost[state, j]
            after[0] = np.inf
            for j in range(1, n + 1):
                best = np.inf
                loc = j - 1
                for t in range(1, min(j, size) + 1):
                    val = before[j - t] - cs[j - t] + price[t]
                    if val < best:
                        best = val
                        loc = j - t
                after[j] = best + cs[j]
                back[i, j] = loc
        before, after = (after, before)
    out = np.empty(m + 1, dtype=np.int32)
    out[-1] = n
    for j in range(m - 1, -1, -1):
        out[j] = back[j, out[j + 1]]
    return (out, before[n])

def locate(m, data, words, *, strength=0.58, speed=None, beam=6.0, amount=1.0, gaps=1.0):
    X, h, v = data
    D0, B = scores(m, X, h, v)
    ids, expect, fee, index = sequence(m, words)
    if speed is None:
        activity = expit((h + 29.0) / 3.0)
        available = activity.sum() + 0.42 * sum((u['onset'] in ('p', 'b', 't', 'd', 'g', 'k', 'c', 'z', 'zh', 'ch', 'j', 'q') for u in words)) * 9
        speed = np.clip(available / expect.sum(), 0.52, 1.5)
    cost = D0 * amount + np.maximum(0.0, -h - 27.0) * 0.037 * (1.0 - amount)
    centers = np.maximum(1.0, expect * speed)
    bound, value = path(cost, B, ids, centers, fee * gaps, strength, beam)
    if not np.isfinite(value) or bound[0] != 0:
        raise ValueError('insufficient support for reference text')
    intervals = bound[index]
    assert (np.diff(intervals, axis=1) >= 0).all()
    return (intervals, dict(cost=value / len(h), speed=float(speed), boundaries=bound))

def transcribe(s, level, words, group, **kw):
    return locate(model(group), observation(s.db, s.f0, level), words, **kw)
