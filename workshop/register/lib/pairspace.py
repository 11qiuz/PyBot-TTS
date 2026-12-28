"""Five-clip registration. Pairspace."""

from __future__ import annotations


from lab import *

from canonical import PAIR

from atlas import Atlas

from scipy.fft import dct

from cells import filled

from cells import take

from cells import rowinterp

from pressure import f_grid

from dataclasses import dataclass

import localart

import time

SPACE = CACHE / 'coords1'

def location(mode):
    return SPACE if mode == 'rich' else CACHE / ('coords1-' + mode)

FREQ = f_grid().copy()

N = 34

BASIS = dct(np.eye(72), axis=1, norm='ortho')[:, 1:N + 1]

def feature(db, rel, v):
    d = rowinterp(db, (FREQ / 60.0)[None, :])
    d = (d - d.max(1, keepdims=True)).clip(-69.0, 0.0)
    z = d @ BASIS
    return np.column_stack([z, rel.clip(-39.0, 7.0) * 1.75, 13.0 * v])

def labels(spans, onset, rime, tone, at):
    i = np.searchsorted(0.5 * (spans[1:, 0] + spans[:-1, 2]), at, side='right')
    a, b, c = spans[i].T
    attack = (at < b) & (b > a)
    u = localart.ids(onset, localart.ONS)[i]
    v = localart.ids(rime, localart.RIM)[i] + 30
    role = np.where(attack, u, v)
    phase = np.clip((at - np.where(attack, a, b)) / np.maximum(1.0, np.where(attack, b - a, c - b)), 0.0, 1.0)
    active = (at >= a - 2) & (at < c + 2)
    return np.column_stack([np.where(active, role, 0), np.where(active, u * 100 + v, 0), tone[i], phase]).astype('f4')

def material(a, k, entry):
    uid, parent, cost = entry
    r = a.rows[k]
    dest = PAIR / a.sp / (uid + '.npz')
    assert uid == r['uid'] and digest(dest) == parent
    with np.load(dest, allow_pickle=False) as pair:
        assert str(pair['parent']) == r['control_sha']
        src = pair['control']
        clock = pair['clock']
        spans = pair['spans']
    tt = a.tracks[k]
    at = np.arange(0, len(tt), 2)
    pos = clock[at].astype(float)
    gdb = take(src['db'].astype(float) * 0.5 - 144.0, pos)
    gl = src['level'].astype(float)
    glevel = take(gl, pos) - np.percentile(gl, 90.0)
    gv = take((src['hz'] > 0).astype(float), pos)
    x = feature(gdb, glevel, gv)
    h = tt['hz'].astype(float)
    freq = filled(h, a.hz)[at]
    v = (h[at] > 0).astype(float)
    level = tt['level'][at].astype(float) - r['peak']
    db = tt['db'][at].astype(float) * 0.5 - 144.0
    y = feature(db, level, v)
    w = r['words']
    code = labels(spans, [b['on'] for b in w], [b['fin'] for b in w], np.array([b['tone'] for b in w]), pos)
    return (x, y, np.column_stack([freq, v, level, gv, glevel]), code, np.full(len(x), k, dtype=np.int32), at)

def whitener(c):
    var = np.diag(c)
    c = c + np.diag(0.036 * var + 0.009 * var.mean())
    d, R = np.linalg.eigh(c)
    return R / np.sqrt(np.maximum(d, 1e-09)) @ R.T

@dataclass
class Canonical:
    mx: np.ndarray
    my: np.ndarray
    sx: np.ndarray
    sy: np.ndarray
    restore: np.ndarray
    rho: np.ndarray

    def project(self, x, y):
        return ((x - self.mx) @ self.sx, (y - self.my) @ self.sy)

    @classmethod
    def fit(cls, X, Y, weights):
        w = weights / weights.sum()
        mx = w @ X
        my = w @ Y
        x = X - mx
        y = Y - my
        left = whitener(x.T * w @ x)
        right = whitener(y.T * w @ y)
        cross = x.T * w @ y
        u, rho, vt = np.linalg.svd(left.T @ cross @ right)
        sx = left @ u
        sy = right @ vt.T
        return cls(mx, my, sx, sy, np.linalg.inv(sy), rho)

def assemble(a, ref):
    values = [material(a, k, r) for k, r in enumerate(ref['pairs'])]
    x, y, z, c, i, j = map(np.concatenate, zip(*values))
    return (x, y, z, c, i, j)

def learn(sp, mode='rich'):
    t = time.time()
    p = PAIR / (sp + '.json')
    raw = read(p)
    a = Atlas(sp, mode)
    if mode == 'rich':
        assert a.digest == raw['source']
    else:
        lookup = {q[0]: q for q in raw['pairs']}
        raw = {**raw, 'pairs': [lookup[r['uid']] for r in a.rows]}
    x, y, z, c, i, j = assemble(a, raw)
    n = len(i)
    cost = np.array([r[2] for r in raw['pairs']])
    weights = np.clip((z[:, 2] + 38.0) / 20.0, 0.0, 1.0) * np.clip((z[:, 4] + 40.0) / 21.0, 0.0, 1.0)
    weights *= np.clip((np.median(cost) / cost[i]) ** 2, 0.16, 1.0)
    weights *= 1.0 - 0.52 * abs(z[:, 1] - z[:, 3])
    valid = i % 8 == 0 if len(a.rows) > 4 else np.arange(n) % 5 == 0
    model = Canonical.fit(x, y, weights * ~valid)

    def corr(model):
        keep = valid & (weights > 0.32)
        u, v = model.project(x[keep], y[keep])
        return np.diag(np.corrcoef(u.T, v.T)[:len(model.rho), len(model.rho):])
    check = corr(model)
    broken = Canonical.fit(np.roll(x, 137, axis=0), y, weights * ~valid)
    null = corr(broken)
    final = Canonical.fit(x, y, weights)
    U, V = final.project(x, y)
    home = location(mode)
    home.mkdir(exist_ok=True, parents=True)
    fn = home / (sp + '.npz')
    np.savez(fn, **vars(final), U=U.astype('f4'), V=V.astype('f4'), phys=z[:, :3].astype('f4'), ling=c, index=i.astype('i4'), at=j.astype('i4'), speaker_hz=a.hz, width=a.width, pace=a.tempo)
    dump(home / (sp + '.json'), dict(source=a.digest, paired=sha_file(p), n=n, voices=1, observed_check=check, displaced_check=null, training=final.rho, coords=sha_file(fn), clipped=int((weights == 0).sum()), seconds=time.time() - t))
    clean()
    print(sp, n, check[:9].round(2), null[:4].round(2), round(time.time() - t, 2), flush=True)

def sha_file(f):
    return digest(f)
