"""Five-clip registration. Localart."""

from __future__ import annotations


from common import *

from dataclasses import dataclass

from functools import lru_cache

from scipy import sparse

from cells import rowinterp

from cells import logpower

from pressure import f_grid

from pressure import centerdb

from decoder import gauss

from decoder import env_level

HOME = ASSETS

ONS = ('', *'b p m f d t n l g k h j q x zh ch sh r z c s'.split())

RIM = ('', 'a', 'ai', 'an', 'ang', 'ao', 'e', 'ei', 'en', 'eng', 'er', 'g', 'i', 'ia', 'ian', 'iang', 'iao', 'ie', 'in', 'ing', 'iong', 'iou', 'ir', 'iz', 'o', 'ong', 'ou', 'u', 'ua', 'uai', 'uan', 'uang', 'uei', 'uen', 'ueng', 'uo', 'v', 'van', 've', 'vn')

def coda(f):
    if not f:
        return 0
    if f.endswith('ng'):
        return 1
    if f.endswith('n'):
        return 2
    if f.endswith(('i', 'ei')):
        return 3
    if f.endswith(('u', 'ao', 'ou')):
        return 4
    if f in ('iz', 'ir', 'er'):
        return 5
    return {'a': 6, 'e': 7, 'o': 8, 'v': 9}.get(f[-1], 0)

def attack(f):
    if not f:
        return 0
    return {'a': 1, 'e': 2, 'i': 3, 'o': 4, 'u': 5, 'v': 6}.get(f[0], 0) if f not in ['iz', 'ir'] else 7

def classon(s):
    if s == 'SIL':
        return 0
    return next((j + 1 for j, gs in enumerate([[''], ['b', 'p', 'f'], ['m'], ['d', 't'], ['n', 'l'], ['g', 'k', 'h'], ['j', 'q', 'x'], ['zh', 'ch', 'sh', 'r'], ['z', 'c', 's']]) if s in gs))

def ids(names, keys):
    idx = {k: i for i, k in enumerate(keys)}
    return np.array([idx.get(k, 0) for k in names])

def gather(onset, final, tone, prev, after, spans, person=None):
    n = len(onset)
    if person is None:
        person = np.zeros(n, dtype=int)
    return dict(on=ids(onset, ONS), fin=ids(final, RIM), tone=np.asarray(tone).astype(int).clip(0, 5), left=np.array([coda(f) for f in prev]), right=ids(after, ('SIL',) + ONS), prev_blank=np.array([q == 'SIL' for q in prev]), next_blank=np.array([q == 'SIL' for q in after]), head=np.array([attack(f) for f in final]), tail=np.array([coda(f) for f in final]), onset=np.array([classon(o) for o in onset]), after=np.array([classon(o) for o in after]), spans=np.asarray(spans), person=person.astype(int))

def for_text(words, spans):
    ons = [w['onset'] for w in words]
    fin = [w['final'] for w in words]
    blocks = [w['pause_after_ms'] >= 35.0 for w in words]
    last = ['SIL' if cut else f for cut, f in zip(blocks, fin)]
    after = ['SIL' if cut else o for cut, o in zip(blocks, ons[1:])]
    return gather(ons, fin, [w['tone'] for w in words], ['SIL'] + last[:-1], after + ['SIL'], spans)

def density(db):
    x = db - env_level(db)[:, None]
    f = f_grid()
    target = rowinterp(x, np.clip(f[None, :] / 60.0, 0.0, 200.0)) + logpower(np.gradient(f))
    return centerdb(target).clip(-74.0, 0.0)

def relative(f0, level, hz, peak):
    v = f0 > 0
    h = 12 * np.log2(np.maximum(f0, 45.0) / hz)
    x = np.where(v, h, 0.0)
    return np.column_stack([v, x.clip(-10.0, 11.0) / 5.0, (level - peak).clip(-30.0, 7.0) / 8.0])

def design(t, i, at, drive, *, speaker=True):
    n = len(i)
    start, border, stop = t['spans'][i].T
    o = t['on'][i]
    f = t['fin'][i]
    prev = t['left'][i]
    after = t['right'][i]
    head = t['head'][i]
    tail = t['tail'][i]
    oa = t['onset'][i]
    ob = t['after'][i]
    flag = (at < border) & (border > start) & (o > 0)
    den = np.maximum(1.0, np.where(flag, border - start, stop - border))
    age = ((at - np.where(flag, start, border) + 0.5) / den).clip(0.0, 1.0)
    part = flag.astype(int)
    iv = 1 - part
    progress = np.where(flag, age - 1.0, age)
    vo, dz, dl = drive.T
    quiet = 1 - vo
    pos = np.where(flag, age * 4, age * 8)
    begin = np.minimum(np.floor(pos).astype(int), np.where(flag, 3, 7))
    r = pos - begin
    slot = np.where(flag, 0, 5) + begin
    full = np.where(flag, o * 5, 5 * len(ONS) + f * 9) + begin
    cols = []
    weights = []
    indices = []
    p = 0
    sections = {}
    rows = np.arange(n)

    def add(label, index, count, value, subset=None, advance=True):
        nonlocal p
        if subset is not None:
            a = rows[subset]
            if not np.isscalar(value):
                value = np.asarray(value)[subset]
        else:
            a = rows
        if np.isscalar(index):
            b = np.full(len(a), p + index, int)
        else:
            b = index[a] + p

        def append(x):
            indices.append(a)
            cols.append(b)
            weights.append(x)
        append(np.full(len(a), value, float) if np.isscalar(value) else value)
        if advance:
            sections[label] = [p, p + count]
            p += count
    add('all', 0, 1, 14.0)
    for name, x, dim, size in [('state', slot, 14, 3.5), ('phone', full, 5 * len(ONS) + 9 * len(RIM), 2.75)]:
        add(name, x, dim, (1 - r) * size, advance=False)
        add(name, x + 1, dim, r * size)
    left = np.exp(-np.maximum(0.0, at - start) / 9.0)
    right = np.exp(-np.maximum(0.0, stop - 1 - at) / 10.0)
    carry = np.exp(-np.maximum(0.0, at - border) / 6.5)
    anticipate = np.exp(-np.maximum(0.0, border - at) / 7.5)
    rel = np.exp(-abs(at - border + 0.5) / 9.0)
    add('prev', prev, 10, 1.76 * left)
    add('next', after, len(ONS) + 1, 1.65 * right)
    add('into', head + oa * 8, 80, 1.32 * anticipate, flag)
    add('from', o + len(ONS) * head, 8 * len(ONS), 1.43 * carry, ~flag)
    add('leftpair', prev + 10 * o, 10 * len(ONS), 0.87 * left)
    add('rightpair', tail + 10 * ob, 100, 0.93 * right)
    add('rightclass', f + len(RIM) * ob, 10 * len(RIM), 0.57 * right)
    add('joint', f * len(ONS) + o, len(ONS) * len(RIM), 0.57 * (0.54 + 0.46 * rel))
    add('release', f * len(ONS) + o, len(ONS) * len(RIM), 0.52 * progress)
    add('tone', part + 2 * t['tone'][i], 12, 0.78)
    add('incline', t['tone'][i], 6, (age - 0.5) * 0.98, ~flag)
    add('blank', slot, 14, 0.96 * t['prev_blank'][i])
    add('close', slot, 14, 1.05 * t['next_blank'][i])
    add('phonation', 0, 1, 6.4 * vo)
    add('dynamic', 0, 1, 3.3 * dl)
    add('register', 0, 1, 2.55 * dz)
    add('tension', 0, 1, 1.58 * dz * dl)
    add('pressure', 0, 1, 0.74 * dl * dl)
    add('devoice', 0, 1, 0.93 * quiet * dl)
    phone = np.where(flag, o, f + len(ONS))
    duration = np.log(den / np.where(flag, 13.0, 27.0)).clip(-1.0, 1.45)
    for a, b, s in [('amplitude', dl, 0.76), ('pitch', dz, 0.63), ('unvoiced', quiet, 1.32), ('duration', duration, 0.88)]:
        add(a, phone, len(ONS) + len(RIM), s * b)
    add('aperture', slot, 14, quiet * 1.13)
    h = t['person'][i]
    for j, act in enumerate([1.0, vo, dl, dz]):
        add('person' + str(j), h, 5, act * (2.4 if j == 0 else 0.84))
    A = sparse.csr_matrix((np.concatenate(weights), (np.concatenate(indices), np.concatenate(cols))), shape=(n, p))
    if not speaker:
        A.data[A.indices >= sections['person0'][0]] = 0.0
    return (A, sections)

def frame_ids(t, at):
    spans = t['spans']
    i = np.searchsorted((spans[1:, 0] + spans[:-1, 2]) * 0.5, at, side='right')
    a, b, c = spans[i].T
    exposure = np.minimum(1.0, np.exp(-np.maximum(0.0, np.maximum(a - at, at - c + 1)) / 5.0))
    return (i, exposure)

@lru_cache(None)
def weights(g):
    with np.load(HOME / (g + '.npz'), allow_pickle=False) as d:
        return d['coef']

@dataclass
class Expectation:
    center: np.ndarray
    shape: np.ndarray
    active: np.ndarray
    event: np.ndarray
    drive: np.ndarray

def predict(tr, p, g, *, hz=None, n=None, with_drive=True, pulse=0.0, coeff=None):
    if n is None:
        n = len(tr.s) // 2 + 1
    at = np.minimum(2 * np.arange(n), len(tr.s) - 1)
    ctx = for_text(p.words, tr.spans)
    i, a = frame_ids(ctx, at)
    if hz is None:
        voiced = tr.s.f0 > 0
        hz = np.median(tr.s.f0[voiced]) if voiced.any() else 170.0
    f = relative(tr.s.f0[at], tr.level[at], hz, np.percentile(tr.level, 90.0))
    if not with_drive:
        f[:, 1] = 0.0
        f[:, 2] = -1.0 + 0.43 * f[:, 0]
    H, sections = design(ctx, i, at, f, speaker=False)
    if coeff is None:
        coeff = weights(g)
    y = H @ coeff
    if pulse:
        y = gauss(y, pulse)
    return Expectation(y, centerdb(y), a, i, f)
