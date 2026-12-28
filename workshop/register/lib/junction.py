"""Five-clip registration. Junction."""

from __future__ import annotations


from base2 import *

from pressure import centerdb

from pressure import levelof

from scipy.fft import dct

from scipy.linalg import solve

from scipy.optimize import minimize_scalar

from scipy.special import logsumexp

from scipy.special import expit

from canonical import PAIR

import localart

from atlas import Atlas

MODEL = STORE2 / 'boundary'

RANK = 19

BASIS = dct(np.eye(72), norm='ortho', axis=1)[:, 1:RANK + 1]

ON = tuple(localart.ONS)

FI = tuple(localart.RIM)

NO, NF = (len(ON), len(FI))

SIZES = (NO, NF, NF + 1, NO + 1, 6, 1)

OFFSET = np.cumsum([0, *SIZES])

D = 11 * (RANK + 1)

def sampling(spans, n):
    a, b, c = spans.T * 0.5

    def body(u, v, q):
        return u[:, None] + (v - u)[:, None] * np.asarray(q)
    t = np.column_stack([a - 2.25, body(a, b, [0.18, 0.54, 0.88]), body(b, c, [0.06, 0.21, 0.4, 0.61, 0.8, 0.95]), c + 1.75])
    u = (t[:, :, None] + np.arange(-1, 2)).clip(0, n - 1)
    left = u.astype(int)
    mix = u - left
    taper = np.array([0.19, 0.62, 0.19])
    ix = np.concatenate([left, np.minimum(left + 1, n - 1)], axis=2)
    w = np.concatenate([taper * (1.0 - mix), taper * mix], axis=2)
    return (ix, w)

def readout(m, span):
    l = levelof(m)
    u = centerdb(m).clip(-74.0, 0.0) @ BASIS
    d = (l - np.percentile(l, 90.0)).clip(-41.0, 7.0)
    wt = expit((d + 22.0) / 4.0)
    wt /= wt.sum()
    x = np.column_stack([u - wt @ u, d])
    ix, w = sampling(span, len(m))
    out = np.einsum('ntu,ntuk->ntk', w, x[ix])
    return (out.reshape(len(span), -1), wt)

def terms(span, on, fi, tones):
    h = localart.ids(on, ON)
    f = localart.ids(fi, FI)
    tone = np.asarray(tones, dtype=int).clip(0, 5)
    gap = span[1:, 0] - span[:-1, 2] > 8
    stop = np.r_[gap, True]
    start = np.r_[True, gap]
    prev = np.where(start, NF, np.roll(f, 1))
    foll = np.where(stop, NO, np.roll(h, -1))
    X = np.column_stack([h, f, prev, foll, tone, np.zeros(len(h), int)])
    assert np.all(X >= 0) and np.all(X < np.array(SIZES))
    return X

def datarow(m, spans, on, fi, tone):
    u, _ = readout(m, spans)
    x = terms(spans, on, fi, tone)
    return dict(x=x, y=u)

def target_rows(a):
    for k, r in enumerate(a.rows):
        uid = r['uid']
        with np.load(PAIR / a.sp / (uid + '.npz'), allow_pickle=False) as z:
            assert str(z['parent']) == r['control_sha']
            spans = np.interp(z['spans'].ravel(), np.arange(len(z['inverse'])), z['inverse']).reshape(-1, 3)
        labels = [[w[u] for w in r['words']] for u in ('on', 'fin', 'tone')]
        yield datarow(a.powers[k].astype(float) * 0.5, spans, *labels)

def expand(x):
    return np.eye(OFFSET[-1])[x + OFFSET[:-1]].sum(axis=1)

def subtract(x, y, beta):
    return y - np.sum(beta[x + OFFSET[:-1]], axis=1)

def estimate(data, parent=None):
    N = len(data['x'])
    xx = np.zeros((OFFSET[-1], OFFSET[-1]))
    xy = np.zeros((len(xx), D))
    for j in range(0, N, 4096):
        x = expand(data['x'][j:j + 4096])
        xx += x.T @ x
        xy += x.T @ data['y'][j:j + len(x)]
    ridge = np.repeat([12.0, 12.0, 35.0, 35.0, 70.0, 0.01], SIZES)
    if parent is not None:
        ridge = np.repeat([45.0, 45.0, 80.0, 80.0, 120.0, 0.25], SIZES)
        xy += ridge[:, None] * parent['effects']
    beta = solve(xx + np.diag(ridge), xy, assume_a='pos')
    residual = subtract(data['x'], data['y'], beta)
    cov = residual.T @ residual / len(residual)
    if parent is not None:
        alpha = 1200.0 / (1200.0 + N)
        cov = alpha * parent['cov'] + (1.0 - alpha) * cov
    return dict(effects=beta, cov=cov, counts=np.diag(xx).copy())

class Counterfactual:

    def __init__(self, beta, cov, counts):
        var = np.diag(cov)
        C = cov + np.diag(0.16 * var + 0.018 * var.mean())
        self.beta = beta
        self.read = solve(C, beta.T, assume_a='pos').T
        self.inner = self.read @ beta.T
        self.counts = counts

    def partial(self, category):
        q = slice(OFFSET[category], OFFSET[category + 1])
        return (self.read[q], self.inner[q, q])

    def operation(self, x, h, joint=True):
        idx = x[:, h]
        side = 3 - h
        valid = x[:, 2 + h] < SIZES[2 + h] - 1
        shift = -1 if h == 0 else 1
        nbr = np.where(valid, np.arange(len(x)) + shift, 0)
        if joint:
            assert np.all((x[nbr, side] == idx) | ~valid)
        else:
            valid = np.zeros(len(x), bool)
        rows = np.arange(len(x))
        c, u = self.partial(h)
        d, v = self.partial(side)
        d = d[:len(c)]
        v = v[:len(c), :len(c)]

        def constant(g):
            return g[idx] - 0.5 * np.diag(g)[None, :] - 0.5 * np.diag(g)[idx, None]
        bias = constant(u) + valid[:, None] * constant(v)
        support = self.counts[OFFSET[h]:OFFSET[h + 1]]
        ok = support[idx] > 0.0
        bias[:, support <= 0.0] -= 500.0

        def cost(r):
            s = r @ c.T + valid[:, None] * (r[nbr] @ d.T)
            logits = s - s[rows, idx, None] + bias
            logits[~ok] = 0.0
            return logits

        def adjoint(w):
            weights = w.copy()
            weights[~ok] = 0.0
            weights[rows, idx] -= weights.sum(1)
            grad = weights @ c
            grad[nbr[valid]] += weights[valid] @ d
            return grad
        return (idx, cost, adjoint, ok)

def calibrate(fit, hold):
    m = Counterfactual(fit['effects'], fit['cov'], fit['counts'])
    x = hold['x']
    y = hold['y']
    r = subtract(x, y, m.beta)
    out = {}
    for h in range(2):
        for use in [False, True]:
            idx, cost, _, ok = m.operation(x, h, use)
            data = cost(r)[ok]
            if len(data):
                val = minimize_scalar(lambda t: float(np.mean(logsumexp(data / t, axis=1))), method='bounded', bounds=(0.4, 8.0))
                out[str(h) + str(int(use))] = dict(count=len(data), temperature=val.x, nll=val.fun, correct=float(np.mean(data.argmax(1) == idx[ok])))
            else:
                out[str(h) + str(int(use))] = dict(count=0, temperature=3.0, correct=0.0)
    return out

def read_npz(path):
    if path.name in ('prior-bz.npz', 'prior-male.npz'):
        with np.load(PRIORS / path.name.replace('prior-', 'boundary-'), allow_pickle=False) as z:
            return ({'sha': digest(PRIORS / path.name.replace('prior-', 'boundary-'))}, dict(z))
    rec = read(path.with_suffix('.json'))
    assert digest(path) == rec['sha']
    with np.load(path, allow_pickle=False) as f:
        return (rec, dict(f))

def product(sp, mode='rich'):
    return MODEL / mode / (sp + '.npz')

def train(sp):
    t = time.time()
    a = Atlas(sp, 'rich')
    if len(a.rows) < 4:
        return
    group = 'male' if a.hz < 175.0 else 'bz'
    info, parent = read_npz(MODEL / ('prior-' + group + '.npz'))
    rows = list(target_rows(a))
    fit = estimate(combine([r for j, r in enumerate(rows) if j % 7]), parent)
    held = combine([r for j, r in enumerate(rows) if not j % 7])
    fit['counts'] = parent['counts'] + fit['counts']
    audit = calibrate(fit, held)
    all_data = combine(rows)
    model = estimate(all_data, parent)
    model['counts'] += parent['counts']
    temps = np.array([[audit[str(h) + str(j)]['temperature'] for j in range(2)] for h in range(2)])
    dest = product(sp)
    dest.parent.mkdir(exist_ok=True, parents=True)
    np.savez(dest, **model, temp=temps)
    dump(dest.with_suffix('.json'), dict(source=a.digest, group=group, prior=info['sha'], n=len(all_data['x']), stats=audit, code=digest(Path(__file__)), sha=digest(dest)))
    progress(sp, len(all_data['x']), [round(s['correct'], 3) for s in audit.values()], np.round(temps, 2), round(time.time() - t, 2))
    clean()
