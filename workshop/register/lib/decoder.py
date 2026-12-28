"""Five-clip registration. Decoder."""

from __future__ import annotations
from weave import Track, st, gauss, env_level, limits, DF, LN, Stream, filled, logpower, take, bank, ndi
from dataclasses import replace
from cells import GRID
import words

from common import *

from cells import rowinterp

def bridge(x, at, margin, first, last):
    lo, hi = (first, last)
    l = max(lo, at - margin)
    r = min(hi, at + margin)
    if r <= l + 2 or l == at or at == r:
        return
    left = x[at - 1].copy()
    right = x[at].copy()
    drift = 0.25 * (left - x[max(lo, at - 2)] + (x[min(hi - 1, at + 1)] - right))
    delta = right - left - drift
    pos = (np.arange(l, r) + 0.5 - l) / (r - l)
    k = pos * pos * (3 - 2 * pos) - (np.arange(l, r) >= at)
    x[l:r] += k.reshape((-1,) + (1,) * (x.ndim - 1)) * delta

def active_cross(x, v, at, radius):
    if at <= 0 or at >= len(x) or (not (v[at - 1] and v[at])):
        return
    bridge(x, at, radius, max(0, at - radius), min(len(x), at + radius))

def shape_clock(g, p, rows, rate):
    t = g.t[rows]
    c = t['split'].astype(float)
    r = g.ri[rows].astype(float)
    alpha = g.opt.duration
    dur = np.maximum(p.dur, 10)
    creq = np.clip(dur - p.rime, 0.67 * c, 1.4 * c)
    cr = np.rint((c * (1 - 0.5 * alpha) + creq * 0.5 * alpha) / rate ** 0.52).astype(int)
    cr = np.where(c > 0, np.maximum(cr, 2), 0)
    rreq = np.clip(p.rime, 0.62 * r, 1.65 * r)
    rr = np.exp((1 - alpha) * np.log(r) + alpha * np.log(rreq)) - (cr - c / rate ** 0.52) * 0.3
    rr = np.maximum(6, np.rint(rr / rate ** 1.1)).astype(int)
    return (cr, rr)

def trace_path(g, p, selection, rate=1.0, express=1.0, pitch_add=0.0, strength=None):
    blocks, path, rows, cuts, meta = selection
    t = g.t[rows]
    n = len(rows)
    strength = np.zeros(n) if strength is None else np.broadcast_to(strength, (n,))
    c1, r1 = shape_clock(g, p, rows, rate)
    data = []
    spans = []
    seams = []
    length = 0
    num = len(g.db)
    coordinates = []
    for i, w in enumerate(p.words):
        block = blocks[i]
        j = path[i]
        a, b = (t['start'][i], t['end'][i])
        c = int(t['split'][i])
        mid = a + c
        left = a + cuts[i]
        right = b + cuts[i + 1]
        c2 = c1[i]
        r2 = r1[i]
        xs = np.array([a, mid, b] if c else [a, b])
        ys = np.array([0, c2, c2 + r2] if c else [0, r2])
        L = int(np.rint(np.interp(left, xs, ys))) if left >= a else int(left - a)
        R = int(np.rint(np.interp(right, xs, ys))) if right <= b else int(c2 + r2 + right - b)
        if L >= R:
            raise ValueError('no support for cut')
        if i == 0 or limits(p.words[i - 1]):
            before = min(6, max(0, int(t['prev_pause'][i] / 5))) if not t['initial'][i] else 6
            if i == 0:
                before = min(8, before)
            L -= before
        if i == n - 1 or limits(w):
            after = min(7, max(0, int(t['pause'][i] / 5))) if not t['last'][i] else 9
            R += after
        ps = np.arange(L, R)
        coords = np.interp(ps, ys, xs)
        coords = np.where(ps < 0, a + ps, np.where(ps > c2 + r2, b + ps - c2 - r2, coords))
        lo = g.lower[rows[i]]
        hi = g.upper[rows[i]]
        coords = np.clip(coords, lo, hi - 1)
        i0 = max(lo, int(np.floor(coords.min())) - 1)
        i1 = min(hi, int(np.ceil(coords.max())) + 2)
        rec = g.db[i0:i1]
        cell = bank.unpack(rec)
        at = coords - i0
        freq = take(filled(cell.f0), at)
        v = cell.f0[np.rint(at).astype(int)] > 0
        z = st(freq) - st(g.register[rows[i]])
        db = take(cell.db, at)
        q = take(cell.noise, at)
        power = take(rec['level'].astype(float), at)
        u = np.clip((ps + 0.5 - c2) / r2, 0, 1)
        target = p.tone[i] * g.opt.contour * express
        change = target - block.f0[j]
        change = gauss(change, 1.0)
        delta = np.interp(u, np.linspace(0.1, 0.9, 9), change)
        z += np.clip(g.opt.pitch * delta, -6.5, 6.5) + pitch_add + 1.7 * strength[i]
        boost = block.gain[j] + (express - 1) * p.stress[i] + 2.5 * strength[i]
        delta_lev = np.clip(boost, -6.0, 6.0)
        db += delta_lev
        power += delta_lev
        if i == 0 or limits(p.words[i - 1]):
            ns = 9 if i == 0 else max(2, int(round(p.words[i - 1]['pause_after_ms'] / 5 / rate)) - 9)
            data.append((np.zeros(ns), np.zeros(ns, bool), np.full((ns, len(GRID)), -145.0), np.ones((ns, len(GRID))), np.full(ns, -102.0)))
            ramp = np.linspace(-32, 0, min(5, len(db)))
            db[:len(ramp)] += ramp[:, None]
            power[:len(ramp)] += ramp
            length += ns
            coordinates.extend([-1.0] * ns)
        if i == n - 1 or limits(w):
            ramp = np.linspace(0, -35, min(6, len(db)))
            db[-len(ramp):] += ramp[:, None]
            power[-len(ramp):] += ramp
        spans.append([length - L, length - L + c2, length - L + c2 + r2])
        if i > 0 and (not limits(p.words[i - 1])):
            seams.append((length, i))
        data.append((z, v, db, q, power))
        coordinates.extend(coords.tolist())
        length += len(db)
    z, v, db, q, power = [np.concatenate(a) for a in zip(*data)]
    for loc, i in seams:
        same = meta['same'][i - 1]
        if same:
            active_cross(z, v, loc, 4)
            bridge(power, loc, 3, 0, len(z))
            continue
        width = 4 if v[loc - 1] and v[loc] else 2
        active_cross(z, v, loc, 6)
        bridge(db, loc, width, 0, len(z))
        bridge(power, loc, width, 0, len(z))
        bridge(q, loc, width, 0, len(z))
    if v.any():
        z = np.interp(np.arange(len(v)), np.flatnonzero(v), z[v])
        z = gauss(z, 0.84)
        z = np.clip(z, -14, 13)
    freq = np.where(v, 246 * np.exp2(z / 12.0), 0)
    q = np.where(v[:, None], np.clip(q, 0, 1), 1.0)
    s = Stream(freq, np.clip(db, -160, -10), q)
    out = Track(s, power, np.array(spans), [w['pinyin'] for w in p.words], rows, cuts, meta)
    out.coordinates = np.array(coordinates)
    out.seams = seams
    return out

def physical_level(s):
    p = np.exp(np.clip(s.db, -180, 0) * LN)
    q = s.noise
    f = np.where(s.f0 > 0, s.f0, 200.0)
    fidx = f[:, None] * np.arange(1, int(12000 / f.min()) + 1)[None, :]
    sn = rowinterp(p * (1 - q), fidx / DF)
    return logpower(np.sum(p * q, axis=1) * DF + np.sum(sn * (fidx < 12000), axis=1) * f)

def norm_cells(s, level, breath=0.48, edge=0.9, recover=1.0):
    db = s.db
    v = s.f0 > 0
    q = np.where(v[:, None], np.clip(s.noise * breath, 0, 1), 1.0)
    db = db + edge * 0.18 * (db - ndi.gaussian_filter1d(db, 2.1, axis=1))
    out = Stream(s.f0, db, q)
    correction = np.clip(level - physical_level(out), -8.0, 8.0)
    correction = gauss(correction, 0.82)
    return Stream(s.f0, db + recover * correction[:, None], q)
