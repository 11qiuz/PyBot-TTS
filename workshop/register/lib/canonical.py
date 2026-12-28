"""Five-clip registration. Canonical."""

from __future__ import annotations


from lab import *

from corpus import STORE

import words

import bank

import legacy as L

from decoder import trace_path

from scipy.ndimage import gaussian_filter1d as gf

from scipy.special import expit

PAIR = CACHE / 'paired1'

FREQUENCIES = np.geomspace(80.0 + 920.0, 7800.0 + 920.0, 40) - 920.0

def features(db, level, f0, alpha=1.0):
    from cells import rowinterp
    z = (level - np.percentile(level, 90.0)).clip(-34.0, 6.0)
    v = (f0 > 0.0).astype(float)
    live = expit((z + 25) / 3.0)
    w = live * (0.55 + 0.45 * v)
    w /= max(0.001, w.sum())
    u = rowinterp(db, (FREQUENCIES / 60.0 * alpha)[None, :])
    u = (u - u.max(1, keepdims=True)).clip(-61.0, 0.0)
    u -= w @ u
    u -= 0.86 * u.mean(1, keepdims=True)
    spec = gf(gf(u, 1.0, axis=0), 0.86, axis=1)
    weight = np.interp(FREQUENCIES, [0, 300, 1500, 2500, 3800, 7800], [0.32, 1.06, 1.2, 1.16, 0.88, 0.38])
    norm = weight / np.linalg.norm(weight)
    return np.column_stack([spec * norm * (0.09 + 0.91 * live[:, None]) / 7.2, gf(z, 1.15) / 12.5, gf(v, 1.12) * 1.25])

def shortest(a, b, expected, window):
    n, m = (len(a), len(b))
    back = np.zeros((n + 1, m + 1), np.int8)
    prior = np.full(m + 1, np.inf)
    prior[0] = 0.0
    dist = np.full(m + 1, np.inf)
    for i in range(1, n + 1):
        dist[:] = np.inf
        for j in range(max(1, int(expected[i - 1] - window)), min(m + 1, int(expected[i - 1] + window + 2))):
            v0 = prior[j - 1]
            direction = 0
            if prior[j] + 0.43 < v0:
                v0 = prior[j] + 0.43
                direction = 1
            if dist[j - 1] + 0.43 < v0:
                v0 = dist[j - 1] + 0.43
                direction = 2
            cost = 0.33 * ((j - 1 - expected[i - 1]) / 19.0) ** 2
            for k in range(a.shape[1]):
                cost += (a[i - 1, k] - b[j - 1, k]) ** 2
            dist[j] = cost + v0
            back[i, j] = direction
        prior, dist = (dist, prior)
    if not np.isfinite(prior[m]):
        raise ValueError('No valid registration')
    i = n
    j = m
    f = np.zeros(n)
    x = np.zeros(n)
    r = np.zeros(m)
    y = np.zeros(m)
    while i > 0 and j > 0:
        f[i - 1] += j - 1
        x[i - 1] += 1
        r[j - 1] += i - 1
        y[j - 1] += 1
        k = back[i, j]
        if k != 2:
            i -= 1
        if k != 1:
            j -= 1
    return (f / x, r / y, prior[m] / (n + m))

def align(A, B, pa, pb):
    x = np.r_[0.0, np.maximum.accumulate(pa.ravel()), len(A) - 1]
    y = np.r_[0.0, np.maximum.accumulate(pb.ravel()), len(B) - 1]
    prior = np.interp(np.arange(len(A)), x, y)
    w = int(max(78, np.ceil(np.max(np.diff(prior))) + 9))
    f, r, d = shortest(A, B, prior, w)
    return (gf(f, 1.0, mode='nearest'), gf(r, 1.0, mode='nearest'), d)

def one(row):
    sp = row['sp']
    uid = row['uid']
    dest = PAIR / sp / (uid + '.npz')
    if dest.is_file():
        with np.load(dest, allow_pickle=False) as z:
            if str(z['parent']) == row['control_sha']:
                return (uid, digest(dest), float(z['cost']))
    p = words.predict(row['text'])
    if [w['pinyin'] for w in p.words] != [w['py'] for w in row['words']]:
        raise ValueError('Front end changed: ' + uid)
    g = L.graph()
    t = trace_path(g, p, g.select(p))
    src = STORE / sp / (uid + '.npz')
    assert digest(src) == row['control_sha']
    with np.load(src, allow_pickle=False) as z:
        raw = z['stream']
    alpha = np.clip((row['hz'] / 246.0) ** 0.28, 0.8, 1.13)
    target = features(raw['db'].astype(float) * 0.5 - 144.0, raw['level'].astype(float), raw['hz'], alpha)
    guide = features(t.s.db, t.level, t.s.f0)
    f, r, value = align(target, guide, np.array(row['spans']), t.spans)
    assert np.isfinite(f).all() and np.isfinite(r).all()
    clean()
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dest, clock=f.astype('f4'), inverse=r.astype('f4'), cost=value, parent=row['control_sha'], spans=t.spans, control=bank.pack(t.s, t.level), sources=t.trace['ids'])
    return (uid, digest(dest), value)
