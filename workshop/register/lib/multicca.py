"""Five-clip registration. Multicca."""

from __future__ import annotations


from lab import *

from scipy.ndimage import gaussian_filter1d as gf

from scipy.special import expit

from canonical import PAIR

from pairspace import material

from pairspace import Canonical

from pairspace import BASIS

from atlas import Atlas

from pressure import centerdb

import time

def home(mode):
    return CACHE / ('gestures1-' + mode)

DIMS = 32

TAGS = 72

def context(z):
    y = np.column_stack([z[:, :24], z[:, -2:]])
    u = np.column_stack([z[:, :13], z[:, -2:]])
    a = gf(u, 1.5, axis=0, mode='nearest')
    i = np.arange(len(a))
    past = a[(i - 3).clip(0)]
    future = a[(i + 3).clip(max=len(a) - 1)]
    return np.column_stack([y, 0.91 * (future - past), 0.86 * (a - 0.5 * (future + past))])

def encode(x, c):
    category = np.eye(TAGS)[c[:, 0].astype(int).clip(0, TAGS - 1)]
    lexical = gf(category * 19.0, 0.88, axis=0, mode='nearest')
    return np.column_stack([context(x), lexical])

def observable(y, m):
    u = centerdb(m).clip(-74.0, 0.0)
    pressure = u @ BASIS[:, :24]
    spectral = np.column_stack([pressure, y[:, -2:]])
    return np.column_stack([context(spectral), y[:, :19]])

def material2(a, k, entry):
    x, y, z, c, i, j = material(a, k, entry)
    m = a.powers[k][j // 2].astype(float) * 0.5
    u = encode(x, c)
    v = observable(y, m)
    hz, vv, l, g, gl = z.T
    effort = (l / 12.0).clip(-2.9, 0.6)
    h = (12 * np.log2(hz / a.hz) / 5.0).clip(-2.0, 2.0) * vv
    nuisance = np.column_stack([vv, effort, vv * effort, h, h * h])
    priority = expit((l + 30.0) / 3.0) * expit((gl + 30.0) / 3.0)
    priority *= 1.0 - 0.68 * abs(vv - g)
    return (u, v, centerdb(m).clip(-78.0, 0.0), nuisance, priority, c)

class Moments:

    def __init__(self):
        self.total = 0.0
        self.c = 0.0
        self.mean = 0.0

    def add(self, x, w):
        self.total += w.sum()
        self.mean += w @ x
        self.c += x.T * w @ x

    def summary(self):
        m = self.mean / self.total
        return (m, self.c / self.total - np.outer(m, m))

def whiten(C, reg):
    d = np.diag(C)
    theta = C + np.diag(reg * (d + 0.17 * np.mean(d)))
    r, t = np.linalg.eigh(theta)
    return t / np.sqrt(r.clip(1e-07)) @ t.T

def build(m, dx, dy, reg):
    mu, c = m.summary()
    Y = slice(dx, dx + dy)
    X = slice(0, dx)
    P = slice(dx + dy, dx + dy + 72)
    R = slice(dx + dy + 72, None)
    wx = whiten(c[X, X], reg)
    wy = whiten(c[Y, Y], reg)
    u, rho, vt = np.linalg.svd(wx @ c[X, Y] @ wy, full_matrices=False)
    sx = wx @ u[:, :DIMS]
    sy = wy @ vt[:DIMS].T
    sx /= np.sqrt(np.diag(sx.T @ c[X, X] @ sx).clip(0.02))
    sy /= np.sqrt(np.diag(sy.T @ c[Y, Y] @ sy).clip(0.02))
    cf = c[Y, P] - c[Y, R] @ np.linalg.solve(c[R, R] + 0.016 * np.eye(5), c[R, P])
    cov = sy.T @ c[Y, Y] @ sy
    restore = np.linalg.solve(cov + 0.06 * np.eye(DIMS), sy.T @ cf)
    return Canonical(mu[X], mu[Y], sx, sy, restore, rho[:DIMS])

def score(model, m, dx, dy):
    _, c = m.summary()
    Y = slice(dx, dx + dy)
    X = slice(0, dx)
    a = model.sx
    b = model.sy
    xvar = np.diag(a.T @ c[X, X] @ a)
    yvar = np.diag(b.T @ c[Y, Y] @ b)
    cross = np.diag(a.T @ c[X, Y] @ b)
    return cross / np.sqrt((xvar * yvar).clip(1e-09))

def calibrate(job):
    sp, mode = job
    t = time.time()
    a = Atlas(sp, mode)
    if len(a.rows) < 4:
        return
    pairs = read(PAIR / (sp + '.json'))['pairs']
    pairs = {row[0]: row for row in pairs}
    entries = [pairs[r['uid']] for r in a.rows]
    median = np.median([q[2] for q in entries])
    train = Moments()
    test = Moments()
    full = Moments()
    noise = Moments()
    arrays = []
    for k, row in enumerate(entries):
        u, v, m, r, w, c = material2(a, k, row)
        w *= min(1.0, max(0.16, (median / row[2]) ** 2))
        X = np.column_stack([u, v, m, r])
        full.add(X, w)
        if k % 8 == 0:
            test.add(X, w)
        else:
            train.add(X, w)
            X[:, :u.shape[1]] = np.roll(u, len(X) // 2, axis=0)
            noise.add(X, w)
        arrays.append((u.astype('f4'), v.astype('f4')))
    dx = u.shape[1]
    dy = v.shape[1]
    reg = 0.068 + 0.26 * np.sqrt(4000.0 / (full.total + 4000.0))
    heldout = build(train, dx, dy, reg)
    displaced = build(noise, dx, dy, reg)
    corr = score(heldout, test, dx, dy)
    null = score(displaced, test, dx, dy)
    fit = build(full, dx, dy, reg)
    U, V = map(np.concatenate, zip(*(fit.project(u, v) for u, v in arrays)))
    location = home(mode)
    location.mkdir(exist_ok=True, parents=True)
    dest = location / (sp + '.npz')
    np.savez(dest, **vars(fit), U=U.astype('f4'), V=V.astype('f4'))
    clean()
    dump(location / (sp + '.json'), dict(source=a.digest, sha=digest(dest), n=len(U), reg=reg, heldout=corr, displaced=null, in_sample=score(fit, full, dx, dy), dims=[dx, dy]))
    print(sp, len(U), np.round(corr[:10], 2), np.round(null[:5], 2), round(time.time() - t, 1), flush=True)
