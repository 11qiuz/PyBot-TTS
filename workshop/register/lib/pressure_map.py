"""Five-clip registration. Pressure map."""

from __future__ import annotations


from lab import *

from surrogate import getprofile

from surrogate import location

from relay_pair import PairedVoice

from anchor import normalize

from scipy.fft import dct

from scipy.ndimage import gaussian_filter1d as gf

from scipy.special import expit

from pressure import centerdb

from dataclasses import dataclass

import time

def home(mode):
    return CACHE / ('transfer1-' + mode)

COS = dct(np.eye(72), axis=1, norm='ortho')[:, 1:]

def design(source, ling, phys, hz):
    h, v, l = phys.T
    h = (12 * np.log2(h / hz) / 5.0).clip(-2.1, 2.1) * v
    l = (l / 12.0).clip(-2.7, 0.5)
    x = normalize(source) @ COS
    i = np.arange(len(h))
    z = gf(np.column_stack([x[:, :14], l * 14.0, v * 14.0]), 1.4, axis=0, mode='nearest')
    past = z[(i - 3).clip(0)]
    future = z[(i + 3).clip(max=len(h) - 1)]
    a = np.eye(72)[ling[:, 0].astype(int).clip(0, 71)]
    tags = gf(a, 0.96, axis=0, mode='nearest')
    phase = ling[:, 3].clip(0.0, 1.0) - 0.5
    contrast = np.column_stack([v, h, h * h, l, l * l, l * v, l * h, (1.0 - v) * l * l])
    X = np.column_stack([x, future - past, z - 0.5 * (past + future), contrast, tags, tags * phase[:, None], x[:, :10] * h[:, None], x[:, :10] * l[:, None], x[:, :10] * v[:, None]])
    prior = np.r_[np.full(36, 0.092), np.full(35, 0.36), np.full(32, 0.24), np.full(8, 0.048), np.full(72, 0.066), np.full(72, 0.22), np.full(30, 0.18)]
    minimum = np.r_[np.full(103, 3.0), np.full(8, 0.27), np.full(72, 0.115), np.full(72, 0.062), np.full(30, 8.0)]
    return (X, prior, minimum)

@dataclass
class Response:
    mean: np.ndarray
    bias: np.ndarray
    coef: np.ndarray

    def predict(self, X, A):
        change = (X - self.mean) @ self.coef + self.bias
        return centerdb(normalize(A) + change.clip(-24.0, 24.0))

def fit(x, y, w, prior, minimum):
    n = w.sum()
    w = w / max(1.0, n)
    mx = w @ x
    my = w @ y
    G = x.T * w @ x - np.outer(mx, mx)
    C = x.T * w @ y - np.outer(mx, my)
    shrink = np.diag((prior + 80.0 / n) * (G.diagonal() + minimum ** 2))
    coef = np.linalg.solve(G + shrink, C)
    return Response(mx, my, coef)

def power(a):
    root = location(a.mode)
    src = root / (a.sp + '-power.npz')
    info = read(root / (a.sp + '.json'))
    assert digest(src) == info['sha']
    with np.load(src, allow_pickle=False) as z:
        lengths = z['length']
        data = z['x2']
    assert a.uids == info['uid'][:len(a.uids)]
    n = len(a.row)
    assert np.array_equal(np.bincount(a.row), lengths[:len(a.rows)])
    return data[:n].astype(float) * 0.5

def learn(job):
    sp, mode = job
    t = time.time()
    a = PairedVoice(sp, mode)
    if len(a.rows) < 4:
        return
    src = power(a)
    truth = np.concatenate([v[:(len(u) + 1) // 2] for u, v in zip(a.tracks, a.powers)]).astype(float) * 0.5
    begin = np.searchsorted(a.row, np.arange(len(a.rows)))
    values = []
    for lo, hi in zip(begin, np.r_[begin[1:], len(a.row)]):
        ix = slice(lo, hi)
        X, prior, minimum = design(src[ix], a.ling[ix], a.phys[ix], a.hz)
        values.append(X.astype('f4'))
    x = np.concatenate(values).astype(float)
    del values
    y = normalize(truth) - normalize(src)
    weights = expit((a.phys[:, 2] + 33.0) / 4.0)
    check = a.row % 8 == 0
    test = fit(x, y, weights * ~check, prior, minimum)
    live = check & (a.phys[:, 2] > -25.0)
    real = normalize(truth[live])

    def assess(pred):
        new = normalize(pred)
        err = gf(real - new, 0.85, axis=1)
        return dict(rmse=np.sqrt(np.mean((real - new) ** 2)), coarse=np.sqrt(np.mean(err ** 2)), change=np.sqrt(np.mean((err - err.mean(0)) ** 2)), spread=np.std(new, axis=0).mean())
    bias = normalize(src[live]) + test.bias
    summary = dict(n=int(live.sum()), observed=assess(real), raw=assess(src[live]), constant=assess(bias), response=assess(test.predict(x[live], src[live])))
    model = fit(x, y, weights, prior, minimum)
    predicted = model.predict(x, src)
    dest = home(mode)
    dest.mkdir(exist_ok=True, parents=True)
    output = dest / (sp + '.npz')
    np.savez(output, **vars(model), estimate=np.rint(4.0 * predicted).astype('i2'))
    dump(dest / (sp + '.json'), dict(source=a.digest, pressure=digest(location(mode) / (sp + '.json')), sha=digest(output), validation=summary))
    clean()
    print(sp, len(x), [round(float(summary[key]['coarse']), 2) for key in ('raw', 'constant', 'response')], round(time.time() - t, 2), flush=True)

def reader(a):
    d = home(a.mode)
    p = d / (a.sp + '.npz')
    info = read(d / (a.sp + '.json'))
    assert info['source'] == a.digest and digest(p) == info['sha']
    with np.load(p, allow_pickle=False) as z:
        return (Response(**{k: z[k] for k in Response.__annotations__}), z['estimate'].astype('f4') * 0.25)
