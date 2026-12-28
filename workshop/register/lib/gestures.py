"""Five-clip registration. Gestures."""

from __future__ import annotations


from common import *

from cells import logpower

from cells import LN

from decoder import st

from dataclasses import dataclass

import bank

HOME = ASSETS

F = slice(0, 9)

L = slice(9, 18)

H = slice(18, 23)

Q = slice(23, 28)

R = slice(28, 33)

D = 33

C = 34

VOX = 35

U = np.arange(9) * 0.108 + 0.068

def landmarks(hz, level, valid):
    peak = np.max(np.where(valid, level, -300), axis=1)
    weight = (0.115 + 0.885 * np.exp(0.32 * LN * np.minimum(0, level - peak[:, None])).clip(0.0, 1.0)) * valid
    k = np.cumsum(weight, axis=1)
    progress = (k - 0.5 * weight) / k[:, [-1]]
    ix = np.sum(progress[:, :, None] < U[None, None, :], axis=1)
    end = valid.sum(1)[:, None]
    lo = np.maximum(0, ix - 1)
    hi = np.minimum(end - 1, ix)
    row = np.arange(len(ix))[:, None]
    q = (U - progress[row, lo]) / np.maximum(progress[row, hi] - progress[row, lo], 1e-10)
    at = lo + (hi - lo) * np.clip(q, 0, 1)
    return (at, weight, progress)

def interpolate(x, u):
    l = np.minimum(np.floor(u).astype(int), x.shape[1] - 1)
    h = np.minimum(l + 1, x.shape[1] - 1)
    r = np.arange(len(x))[:, None]
    return x[r, l] + (x[r, h] - x[r, l]) * (u - l)

def sample(packed, begin, split, end):
    nr = end - split
    assert np.min(nr) > 0
    ix = np.arange(np.max(nr))
    valid = ix < nr[:, None]
    pos = split[:, None] + np.minimum(ix, nr[:, None] - 1)
    t = packed[pos]
    z = t['level'].astype(float)
    hz = t['hz'].astype(float)
    at, w, progress = landmarks(hz, z, valid)
    live = (hz > 0) & valid
    k = np.where(live, ix, -1)
    prev = np.maximum.accumulate(k, axis=1)
    nex = np.minimum.accumulate(np.where(live, ix, 999)[:, ::-1], axis=1)[:, ::-1]
    prev = np.where(prev < 0, np.minimum(nex, len(ix) - 1), prev)
    nex = np.where(nex >= len(ix), prev, nex)
    row = np.arange(len(t))[:, None]
    theta = ((ix - prev) / np.maximum(nex - prev, 1.0)).clip(0, 1)
    p = st(hz)
    freq = (1 - theta) * p[row, prev] + theta * p[row, nex]
    freq[~live.any(1)] = 0.0
    db = t['db'][:, :, :80].astype(float) * 0.5 - 144.0
    low = logpower(np.sum(np.exp(db[:, :, :19] * LN), 2))
    high = logpower(np.sum(np.exp(db[:, :, 23:76] * LN), 2))
    h = (high - low).clip(-43, 12.0)
    q = t['noise'].astype(float) / 255.0
    b = q[:, :, 1:5].mean(2)
    r = q[:, :, 6:13].mean(2)
    vox = (w * live).sum(1) / w.sum(1)
    res = np.column_stack([interpolate(freq, at), interpolate(z, at), interpolate(h, at[:, ::2]), interpolate(b, at[:, ::2]), interpolate(r, at[:, ::2]), np.log(nr), np.log(np.maximum(1, split - begin)), vox])
    return (res, at)

def measure(tr):
    t = bank.pack(tr.s, tr.level)
    a, b, c = tr.spans.T.copy()
    b = np.clip(b, 0, len(t) - 1)
    c = np.clip(c, b + 1, len(t))
    return sample(t, a, b, c)

def annotations(t):
    n = len(t)
    start = t['initial'] | (t['prev_pause'] >= 35) | np.r_[True, t['uid'][1:] != t['uid'][:-1]]
    stop = t['last'] | (t['pause'] >= 35) | np.r_[t['uid'][1:] != t['uid'][:-1], True]
    start[1:] |= stop[:-1]
    stop[:-1] |= start[1:]
    assert np.array_equal(np.flatnonzero(start)[1:], np.flatnonzero(stop)[:-1] + 1)
    x = np.arange(n)
    left = x - np.maximum.accumulate(np.where(start, x, -1))
    right = np.minimum.accumulate(np.where(stop, x, n)[::-1])[::-1] - x
    tone = t['tone'].astype(int)
    tail = t['punct'][x + right]
    emo = (tail == '？').astype(int) + 2 * (tail == '！').astype(int) + 3 * (tail == '，').astype(int)
    out = dict(ton=tone, a=np.where(start, 0, np.roll(tone, 1)), b=np.where(stop, 0, np.roll(tone, -1)), last=stop.astype(int), first=start.astype(int), left=left, right=right, br=t['break'].astype(int), pre=np.where(start, 3, np.roll(t['break'], 1)).astype(int), cap=np.minimum(left, 4), end=np.minimum(right, 4), fractional=np.floor(5 * (left + 0.5) / (left + right + 1)).astype(int), length=np.minimum((left + right) // 3, 5), emo=emo, on=t['onset'], final=t['final'], name=t['hanzi'], post=np.where(stop, 'SIL', np.roll(t['onset'], -1)))
    return out

def project(p, t):
    z = np.zeros(len(p.words), t.dtype)
    for i, x in enumerate(p.words):
        z['tone'][i] = x['tone']
        z['onset'][i] = x['onset']
        z['final'][i] = x['final']
        z['hanzi'][i] = x['hanzi']
        z['punct'][i] = x['punct_after']
        z['pause'][i] = x['pause_after_ms']
        z['break'][i] = x['prosodic_break']
        z['initial'][i] = i == 0
        z['last'][i] = i == len(z) - 1
    return annotations(z)

CUES = [('ton', 0.2), ('on', 0.5), ('final', 0.5), ('br', 0.3), ('pre', 0.7), ('post', 0.5), ('a+ton', 1.0), ('ton+b', 1.0), ('ton+on', 2.0), ('ton+final', 1.0), ('on+final', 2.5), ('final+post', 12.0), ('ton+post', 3.0), ('a+ton+b', 5.0), ('name', 18.0), ('left', 28.0), ('right', 18.0), ('ton+end', 7.0), ('ton+cap', 7.0), ('ton+br', 6.0), ('fractional', 5.0), ('length', 5.0), ('emo+end', 11.0), ('emo+ton+last', 12.0), ('on+first', 6.0), ('final+last', 6.0), ('post+br', 8.0), ('br+pre', 4.0)]

def encode(a, table):
    keys = {}
    for name, q in a.items():
        if name in table:
            names = table[name]
            code = np.searchsorted(names, q)
            valid = (code < len(names)) & (names[code.clip(max=len(names) - 1)] == q)
            keys[name] = np.where(valid, code + 1, 0).astype(np.int64)
        else:
            keys[name] = q.astype(np.int64) + 1
    out = []
    for label, reg in CUES:
        u = np.zeros(len(a['ton']), np.int64)
        for name in label.split('+'):
            assert keys[name].max() < 65536
            u = u * 65536 + keys[name]
        out.append(u)
    return out

@dataclass
class Base:
    names: dict
    mean: np.ndarray
    tables: list

    def predict(self, a):
        Y = np.tile(self.mean, (len(a['ton']), 1))
        for codes, (ix, k) in zip(encode(a, self.names), self.tables):
            j = np.searchsorted(ix, codes).clip(max=len(ix) - 1)
            Y += (codes == ix[j])[:, None] * k[j]
        return Y

    @staticmethod
    def load(path):
        with np.load(path, allow_pickle=False) as z:
            return Base({k: z[k] for k in ['on', 'final', 'post', 'name']}, z['mean'], [(z[f'i{j}'], z[f'v{j}']) for j in range(len(CUES))])
