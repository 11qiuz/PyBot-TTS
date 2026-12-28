"""Five-clip registration. Segments."""

from __future__ import annotations


from start import *

from pressure import centerdb

from pressure import levelof

from scipy.fft import dct

from scipy.special import logsumexp

from scipy.optimize import minimize_scalar

from scipy.ndimage import gaussian_filter1d as gf

from dataclasses import dataclass

import localart

import time

FOLDER = CACHE / 'phonePhase2'

RANK = 19

COEFF = dct(np.eye(72), axis=1, norm='ortho')[:, 1:RANK + 1]

K0, K1 = (3, 4)

STATES = 1 + K0 * 21 + K1 * (len(localart.RIM) - 1)

ROLES = np.r_[0, np.repeat(np.arange(1, 22), K0), np.repeat(np.arange(31, 30 + len(localart.RIM)), K1)]

def state(ids, t):
    ids = np.rint(ids).astype(np.int32)
    v = np.maximum(0.0, np.minimum(0.999999, t))
    return np.where((ids > 0) & (ids < 22), 1 + (ids - 1) * K0 + np.floor(v * K0), np.where(ids > 30, 1 + 21 * K0 + (ids - 31) * K1 + np.floor(v * K1), 0)).astype(np.int32)

def static(m):
    x = m.astype(float)
    d = (levelof(x) - np.percentile(levelof(x), 90.0)).clip(-40.0, 6.0)
    c = np.maximum(-70.0, centerdb(x)) @ COEFF
    return np.column_stack([c, d]).astype('f4')

def design(raw, avg):
    t = np.arange(len(raw))
    x = gf(raw, 0.69, axis=0, mode='nearest') - avg

    def sides(l, n):
        low = x[np.maximum(t - l, 0), :n]
        high = x[np.minimum(t + l, len(raw) - 1), :n]
        return ((high - low) * 0.5, (high + low) * 0.5 - x[:, :n])
    d, e = sides(2, 20)
    u, w = sides(5, 10)
    a, b = sides(5, 20)
    return np.column_stack([x, d, e, u, w, a[:, -1], b[:, -1]]).astype('f4')

def mean(raw):
    x = np.concatenate(raw)
    return x[x[:, -1] > -22.0].mean(0, dtype=np.float64).astype('f4')

@dataclass
class Sample:
    uid: int
    family: str
    x: np.ndarray
    y: np.ndarray

def sufficient(x, y, c, m):
    for i in range(len(y)):
        r = y[i]
        c[r] += 1.0
        for j in range(x.shape[1]):
            m[r, j] += x[i, j]

@dataclass
class Summary:
    count: np.ndarray
    sums: np.ndarray
    second: np.ndarray

    def as_params(self):
        u = self.sums / np.maximum(self.count[:, None], 1.0)
        v = (self.second - u.T @ self.sums) / self.count.sum()
        return (u, (v + v.T) * 0.5)

    def add(self, x, y):
        for i in range(0, len(y), 50000):
            ix = slice(i, i + 50000)
            a = x[ix].astype(float)
            self.second += a.T @ a
            sufficient(a, y[ix], self.count, self.sums)
        return self

    @classmethod
    def empty(cls, d):
        return cls(np.zeros(STATES), np.zeros((STATES, d)), np.zeros((d, d)))

@dataclass
class Reader:
    w: np.ndarray
    intercept: np.ndarray
    active: np.ndarray
    scale: float = 1.0

    def logits(self, x):
        return (x @ self.w.T + self.intercept) / self.scale

    def arrays(self):
        return dict(w=self.w, intercept=self.intercept, active=self.active, scale=self.scale)

    @classmethod
    def fit(cls, summary, prior=None):
        u, v = summary.as_params()
        n = summary.count
        enabled = n >= 10
        if prior is not None:
            center, cov = prior.as_params()
            prior_n = np.minimum(90.0, prior.count * 0.13)
            u = (summary.sums + prior_n[:, None] * center) / np.maximum(1.0, (n + prior_n)[:, None])
            rho = 20000.0 / (20000.0 + n.sum())
            v = (1.0 - rho) * v + rho * cov
            enabled |= prior.count >= 30
        floor = 0.082 * np.diag(v) + 0.009 * np.trace(v) / len(v)
        w = np.linalg.solve(v + np.diag(floor), u.T).T
        b = -0.5 * (u * w).sum(1)
        w[~enabled] = 0.0
        b[~enabled] = -700.0
        return cls(w.astype('f4'), b.astype('f4'), enabled)

    def calibrate(self, x, y):
        a = self.logits(x)
        ok = self.active[y] & (y != 0)
        a = a[ok].astype(float)
        labels = y[ok]
        if not len(a):
            return dict(n=0)
        s = a - a[np.arange(len(a)), labels, None]
        opt = minimize_scalar(lambda t: np.mean(logsumexp(s / t, axis=1)), bounds=(0.35, 7.0), method='bounded')
        self.scale = float(opt.x)
        return check(a / self.scale, labels)

def check(z, labels):
    pred = z.argmax(1)
    return dict(n=len(z), exact=float(np.mean(labels == pred)), role=float(np.mean(ROLES[pred] == ROLES[labels])), nll=float(np.mean(logsumexp(z, axis=1) - z[np.arange(len(z)), labels])))

def align(z, y):
    """Monotone phase sequence. Only subphone boundaries can move."""
    n = len(y)
    width = 5
    stride = width * 2 + 1
    prev = np.full(stride, 10000000000.0)
    curr = np.full(stride, 10000000000.0)
    pred = np.full((n, stride), -1, np.int32)
    prev[width] = 0.0
    for i in range(n):
        curr[:] = 10000000000.0
        for k in range(stride):
            j = i + k - width
            if j < 0 or j >= n:
                continue
            if (i == 0 or i == n - 1) and i != j:
                continue
            best = prev[k]
            choice = k
            if k < stride - 1 and prev[k + 1] + 0.37 < best:
                best = prev[k + 1] + 0.37
                choice = k + 1
            if k and j >= 2 and (ROLES[y[j]] == ROLES[y[j - 1]] or ROLES[y[j - 1]] == ROLES[y[j - 2]]):
                if prev[k - 1] + 0.37 < best:
                    best = prev[k - 1] + 0.37
                    choice = k - 1
            curr[k] = best + 0.16 * (i - j) ** 2 - z[i, y[j]]
            pred[i, k] = choice
        prev, curr = (curr, prev)
    out = np.empty(n, np.int32)
    k = width
    for i in range(n - 1, -1, -1):
        out[i] = i + k - width
        k = pred[i, k]
    return out

def estimate(data, prior=None):
    base = Summary.empty(data[0].x.shape[1])
    for row in data:
        base.add(row.x, row.y)
    model = Reader.fit(base, prior)
    nxt = Summary.empty(data[0].x.shape[1])
    changed = 0.0
    for row in data:
        ids = align(model.logits(row.x) * 0.54, row.y)
        assert ids.min() >= 0 and ids.max() < len(row.y) and np.all(np.diff(ids) >= 0)
        labels = row.y[ids]
        changed += np.sum(labels != row.y)
        nxt.add(row.x, labels)
    return (nxt, float(changed / nxt.count.sum()))

def target_data(a):
    raw = []
    y = []
    for k, (p, tr) in enumerate(zip(a.powers, a.tracks)):
        n = (len(tr) + 1) // 2
        raw.append(static(p[:n] * 0.5))
    roles = state(a.ling[:, 0], a.ling[:, 3])
    pos = 0
    for k, unit in enumerate(raw):
        assert a.row[pos] == a.row[pos + len(unit) - 1] == k
        y.append(roles[pos:pos + len(unit)])
        pos += len(unit)
    assert pos == len(roles)
    return (raw, y)

def prior_for(a):
    family = 'male' if a.hz < 175 else 'bz'
    with np.load(PRIORS / ('phonePhase2-' + family + '.npz'), allow_pickle=False) as z:
        return Summary(**{k: z[k] for k in z.files})

def fit_target(job):
    from context_voice import ContextVoice
    sp, mode = job
    a = ContextVoice(sp, mode)
    if a.scarce:
        return
    t = time.time()
    p = prior_for(a)
    raw, y = target_data(a)
    hold = np.arange(len(y)) % 7 == 0
    mu = mean([x for i, x in enumerate(raw) if not hold[i]])
    train = [Sample(i, sp, design(x, mu), q) for i, (x, q) in enumerate(zip(raw, y)) if not hold[i]]
    valx = np.concatenate([design(x, mu) for i, x in enumerate(raw) if hold[i]])
    valy = np.concatenate([r for i, r in enumerate(y) if hold[i]])
    baseline = Reader.fit(p)
    unaligned = Summary.empty(train[0].x.shape[1])
    for r in train:
        unaligned.add(r.x, r.y)
    before = Reader.fit(unaligned, p)
    summ, _ = estimate(train, p)
    dev = Reader.fit(summ, p)
    ok = (valy > 0) & baseline.active[valy]
    if not ok.any():
        ok = valy > 0
    measures = {k: r.calibrate(valx[ok], valy[ok]) for k, r in [('prior', baseline), ('plain', before), ('time', dev)]}
    mu = mean(raw)
    full = [Sample(i, sp, design(x, mu), q) for i, (x, q) in enumerate(zip(raw, y))]
    stats, changed = estimate(full, p)
    head = Reader.fit(stats, p)
    head.scale = dev.scale
    dst = FOLDER / mode / (sp + '.npz')
    dst.parent.mkdir(exist_ok=True, parents=True)
    np.savez(dst, avg=mu, **head.arrays())
    record = dict(sha=digest(dst), source=a.digest, code=digest(Path(__file__)), moved=changed, temp=dev.scale, validation=measures)
    dump(dst.with_suffix('.json'), record)
    clean()
    print(sp, [(k, round(v['role'], 3), round(v['nll'], 2)) for k, v in measures.items()], round(changed, 2), round(time.time() - t, 2), flush=True)

def load_target(a):
    dst = FOLDER / a.mode / (a.sp + '.npz')
    auth = read(dst.with_suffix('.json'))
    assert digest(dst) == auth['sha'] and a.digest == auth['source']
    with np.load(dst, allow_pickle=False) as z:
        return (Reader(z['w'], z['intercept'], z['active'], float(z['scale'])), z['avg'])
