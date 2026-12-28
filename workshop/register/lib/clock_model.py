"""Five-clip registration. Clock model."""

from __future__ import annotations


from lab import *

from canonical import PAIR

from cells import filled

from cells import take

from atlas import Atlas

from atlas import attack

from pairspace import feature

from scipy.ndimage import gaussian_filter1d as gf

from scipy.special import expit

from dataclasses import dataclass

import time

import bank

def store(mode):
    return CACHE / ('flow1-' + mode)

def observe(s, level, spans, on, fin, tone, width):
    n = len(s)
    at = np.arange(0, n, 2)
    h = 12.0 * width * np.log2(filled(s.f0, 246.0) / 246.0)
    v = (s.f0 > 0.0).astype(float)
    l = (level - np.percentile(level, 90.0)).clip(-35.0, 7.0)
    z = np.column_stack([h, v, l])
    q = gf(z, 2.0, axis=0, mode='nearest')
    parts = [z[at], q[at]]
    for d in (6, 16):
        a = q[(at - d).clip(0)]
        b = q[(at + d).clip(max=n - 1)]
        parts.extend([a, b, b - a, q[at] - 0.5 * (a + b)])
    x = feature(s.db[at], l[at], v[at])[:, :10]
    group = np.searchsorted((spans[:-1, 2] + spans[1:, 0]) * 0.5, at, side='right')
    lo, mid, end = spans[group].T
    head = np.r_[True, spans[1:, 0] - spans[:-1, 2] > 7]
    tail = np.r_[head[1:], True]
    previous = np.roll(tone, 1)
    previous[head] = 0
    following = np.roll(tone, -1)
    following[tail] = 0
    mark = np.column_stack([np.clip((at - mid) / np.maximum(1, end - mid), -1.0, 1.0), (at - lo) / np.maximum(1, end - lo), at - mid, at - lo, at - end, mid - lo, end - mid, head[group], tail[group], group, len(on) - 1 - group, np.array([attack(c) for c in on])[group], np.array(['aoeiuv'.find(c[:1]) for c in fin])[group], np.array([int(c.endswith('n') or c.endswith('ng')) for c in fin])[group], tone[group], previous[group], following[group]])
    out = np.column_stack([*parts, x, mark]).astype('f4')
    return (out, at, h, v, l)

def training(a, k):
    r = a.rows[k]
    with np.load(PAIR / a.sp / (a.uids[k] + '.npz'), allow_pickle=False) as z:
        assert str(z['parent']) == r['control_sha']
        raw = z['control']
        spans = z['spans']
        inverse = z['inverse'].astype(float)
    words = r['words']
    s = bank.unpack(raw)
    X, at, h0, v0, l0 = observe(s, raw['level'].astype(float), spans, [w['on'] for w in words], [w['fin'] for w in words], np.array([w['tone'] for w in words]), a.width)
    t = a.tracks[k]
    pos = inverse[at]
    v = take((t['hz'] > 0.0).astype(float), pos)
    h = 12.0 * np.log2(take(filled(t['hz'].astype(float), a.hz), pos) / a.hz)
    l = take(t['level'].astype(float) - r['peak'], pos)
    dt = np.gradient(gf(inverse, 4.3, mode='nearest'))[at].clip(0.33, 2.75)
    Y = np.column_stack([(dt - 1.0) / 0.51, (v - v0[at]) * 2.0, (h - h0[at]).clip(-9.0, 9.0) / 4.0, (l - l0[at]).clip(-15.0, 12.0) / 8.0])
    live = (at >= spans[0, 0] - 2) & (at <= spans[-1, -1] + 2)
    w = (0.22 + 0.78 * expit((l0[at] + 26.0) / 3.0)) * live
    keep = w > 0.05
    return (X[keep], Y[keep], w[keep])

@dataclass
class Forest:
    roots: np.ndarray
    left: np.ndarray
    right: np.ndarray
    feature: np.ndarray
    threshold: np.ndarray
    output: np.ndarray

    def __call__(self, X):
        x = np.asarray(X, np.float32)
        state = np.broadcast_to(self.roots, (len(x), len(self.roots)))
        index = np.arange(len(x))[:, None]
        for i in range(31):
            k = self.feature[state]
            if np.all(k < 0):
                break
            step = x[index, np.maximum(0, k)] <= self.threshold[state]
            state = np.where(k < 0, state, np.where(step, self.left[state], self.right[state]))
        if np.any(self.feature[state] >= 0):
            raise RuntimeError('Nonterminal forest node')
        return self.output[state].mean(1)

def fit(x, y, w):
    from sklearn.ensemble import ExtraTreesRegressor
    rng = np.random.default_rng(2048)
    if len(x) > 78000:
        use = rng.choice(len(x), 78000, replace=False)
        x, y, w = (x[use], y[use], w[use])
    reg = ExtraTreesRegressor(n_estimators=36, max_depth=14, min_samples_leaf=18, max_features=0.39, n_jobs=1, random_state=31052)
    reg.fit(x, y, sample_weight=w)
    trees = [a.tree_ for a in reg.estimators_]
    roots = np.cumsum([0] + [t.node_count for t in trees[:-1]]).astype('i4')
    L = np.concatenate([i + t.children_left for i, t in zip(roots, trees)]).astype('i4')
    R = np.concatenate([i + t.children_right for i, t in zip(roots, trees)]).astype('i4')
    k = np.concatenate([t.feature for t in trees]).astype('i2')
    threshold = np.concatenate([t.threshold for t in trees])
    y = np.concatenate([t.value[:, :, 0] for t in trees])
    model = Forest(roots, L, R, k, threshold, y)
    check = x[::max(1, len(x) // 96)]
    assert np.max(abs(model(check) - reg.predict(check))) < 1e-10
    return model

def train(job):
    sp, mode = job
    start = time.monotonic()
    a = Atlas(sp, mode)
    if len(a.rows) < 4:
        return
    pairs = [training(a, k) for k in range(len(a.rows))]
    x, y, w = map(np.concatenate, zip(*pairs))
    fold = np.concatenate([np.full(len(t[0]), k % 7 == 0) for k, t in enumerate(pairs)])
    validation = fit(x[~fold], y[~fold], w[~fold])
    v = validation(x[fold])

    def rmse(pred):
        return np.sqrt(np.average((pred - y[fold]) ** 2, weights=w[fold], axis=0)) * np.array([0.51, 0.5, 4.0, 8.0])
    before = rmse(0.0)
    after = rmse(v)
    model = fit(x, y, w)
    f = store(mode) / (sp + '.npz')
    f.parent.mkdir(exist_ok=True, parents=True)
    np.savez(f, **vars(model))
    dump(f.with_suffix('.json'), dict(source=a.digest, sha=digest(f), n=len(x), validation=int(fold.sum()), before=before, after=after, seconds=time.monotonic() - start))
    print(sp, len(x), before.round(3), after.round(3), round(time.monotonic() - start, 1), flush=True)
    clean()

def load_forest(a):
    f = store(a.mode) / (a.sp + '.npz')
    info = read(f.with_suffix('.json'))
    assert info['source'] == a.digest and info['sha'] == digest(f)
    with np.load(f, allow_pickle=False) as d:
        return Forest(**{k: d[k] for k in Forest.__annotations__})
