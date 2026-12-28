"""Five-clip registration. Atlas."""

from __future__ import annotations


from lab import *

from corpus import STORE

import bank

from dataclasses import dataclass

from cells import take

from cells import filled

def attack(o):
    for i, g in enumerate(['', ('m', 'n', 'l', 'r'), ('b', 'd', 'g'), ('p', 't', 'k'), ('j', 'zh', 'z'), ('q', 'ch', 'c'), ('f', 's', 'sh', 'h', 'x')]):
        if o in g:
            return i
    return 0

def vowel(f):
    if f in ('ir', 'iz'):
        return f
    return f[:1]

def ending(f):
    if f.endswith('ng'):
        return 'ng'
    return f[-1:]

def speaker_hz(f0):
    v = f0[f0 > 0.0]
    q = np.percentile(v, [10, 50, 90])
    return (float(q[1]), float(np.clip(12 * np.log2(q[2] / q[0]) / 10.5, 0.44, 1.42)))

@dataclass
class Arc:
    i: int
    part: int
    ids: np.ndarray
    cost: np.ndarray
    duration: float
    contour: np.ndarray
    starts: bool
    stops: bool
    missing: bool

@dataclass
class PathPlan:
    parts: list
    chosen: np.ndarray
    offsets: np.ndarray
    natural: np.ndarray
    cost: float

class Atlas:

    def __init__(self, sp, mode='rich', records=None):
        source = STORE / f'{mode}-{sp}.json'
        self.mode = mode
        rows = read(source)['rows'] if records is None else records
        self.digest = digest(source) if records is None else None
        self.sp = sp
        self.rows = rows
        self.uids = [r['uid'] for r in rows]
        self.tracks = []
        self.powers = []
        labels = []
        segs = []
        src = []
        frame = []
        before = []
        after = []
        quality = []
        for uid, r in enumerate(rows):
            assert re.fullmatch('[a-f0-9]{64}', r['sha256'])
            path = STORE / sp / (r['uid'] + '.npz')
            assert digest(path) == r['control_sha']
            with np.load(path, allow_pickle=False) as z:
                tr = z['stream']
                band = z['band_x2']
            assert tr.dtype == bank.KINDS and len(band) == len(tr) // 2 + 1
            self.tracks.append(tr)
            self.powers.append(band)
            n = len(tr)
            seg = np.array(r['spans'], int)
            assert seg.min() >= 0 and seg.max() <= n
            a, b, c = seg.T
            gaps = a[1:] - c[:-1]
            labels.extend(r['words'])
            src.extend([uid] * len(seg))
            before.extend([True, *(gaps >= 13)])
            after.extend([*(gaps >= 13), True])
            segs.extend(seg)
            quality.extend([r['align_cost']] * len(seg))
        self.src = np.array(src)
        self.S = np.array(segs)
        self.pre = np.array(before, bool)
        self.post = np.array(after, bool)
        self.words = labels
        self.on, self.fi, self.tone, self.char = [np.array([w[k] for w in labels]) for k in ('on', 'fin', 'tone', 'char')]
        self.oc = np.array([attack(o) for o in self.on])
        self.head = np.array([vowel(fi) for fi in self.fi])
        self.tail = np.array([ending(fi) for fi in self.fi])
        self.nxt = np.where(self.post, '#', np.roll(self.on, -1))
        self.prv = np.where(self.pre, '#', np.roll(self.fi, 1))
        cost = np.array(quality)
        self.risk = np.clip(cost / np.median(cost) - 1.0, 0.0, 3.0)
        self.ampl = np.array([-19.5 - r['peak'] for r in rows])
        self.hz, self.width = speaker_hz(np.concatenate([a['hz'].astype(float) for a in self.tracks]))
        self.register = np.array([r['hz'] for r in rows])
        self.length = np.diff(self.S, axis=1)
        lens = np.median(self.length[:, 1])
        self.tempo = float(np.clip(lens / 28.0, 0.68, 1.7))
        self.coverage = len(set(self.fi))
        self._features()

    def _features(self):
        n = len(self.S)
        self.vfrac = np.empty(n)
        self.strength = np.empty(n)
        self.fcurve = np.empty((n, 9))
        self.dyn = np.empty((n, 9))
        self.B = np.empty((n, 3, 9, 29), np.float32)
        self.Bv = np.empty((n, 3, 9), bool)
        start = 0
        for k, t in enumerate(self.tracks):
            end = start + len(self.rows[k]['spans'])
            ix = slice(start, end)
            a, b, c = self.S[ix].T
            lev = t['level'].astype(float) + self.ampl[k]
            hz = t['hz'].astype(float)
            v = hz > 0.0
            h = 12 * np.log2(filled(hz, self.hz) / self.hz)
            at = b[:, None] + (c - b)[:, None] * (np.arange(9) + 0.5) / 9
            self.fcurve[ix] = take(h, at.ravel()).reshape(at.shape)
            self.dyn[ix] = take(lev, at.ravel()).reshape(at.shape)
            self.strength[ix] = np.percentile(self.dyn[ix], 75, axis=1)
            self.vfrac[ix] = np.mean(take(v.astype(float), at.ravel()).reshape(at.shape), axis=1)
            steps = np.arange(-4, 5)
            points = (self.S[ix, :, None] + steps).clip(0, len(t) - 1)
            fgrid = np.array([2, 4, 6, 8, 10, 12, 14, 16, 18, 21, 24, 27, 30, 33, 36, 39, 43, 47, 51, 56, 62, 69, 76, 85, 97, 112])
            db = t['db'][points][..., fgrid].astype(float) * 0.5 - 144.0
            z = lev[points]
            spec = db + self.ampl[k] - z[..., None]
            gain = np.clip((z + 52) / 19.0, 0.15, 1.0)
            spec = (np.maximum(-80.0, spec) + 48.0) * gain[..., None]
            self.B[ix, :, :, :26] = spec / (8.0 * np.sqrt(26.0))
            self.B[ix, :, :, 26] = np.clip(z + 21.0, -30.0, 9.0) / 10.0
            self.B[ix, :, :, 27] = v[points] * 1.1
            self.B[ix, :, :, 28] = h[points] / 4.0
            self.Bv[ix] = v[points]
            start = end
