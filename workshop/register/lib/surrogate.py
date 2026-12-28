"""Five-clip registration. Surrogate."""

from __future__ import annotations


from lab import *

from canonical import PAIR

from corpus import STORE

from anchor import audible

from decoder import Track

from decoder import env_level

from cells import Stream

from cells import take

from powerfit import M

from powerfit import measure

import hashlib

import bank

import speaker

HOME = CACHE / 'pairedPressure1'

def location(mode):
    return HOME if mode in ('rich', 'tier') else CACHE / ('pairedPressure1-' + mode)

def getprofile(sp, mode='rich'):
    root = location(mode)
    r = read(root / (sp + '.json'))
    f = root / (sp + '-profile.npz')
    assert digest(f) == r['profile']
    return speaker.Profile.load(f)

def train_one(r, k):
    sp = r['sp']
    key = r['uid']
    fg = PAIR / sp / (key + '.npz')
    parent = digest(fg)
    with np.load(fg, allow_pickle=False) as z:
        assert str(z['parent']) == r['control_sha']
        g = bank.unpack(z['control'])
        l = z['control']['level'].astype(float)
        pos = z['clock'].astype(float)
        span = z['spans']
    f = STORE / sp / (key + '.npz')
    assert digest(f) == r['control_sha']
    with np.load(f, allow_pickle=False) as z:
        h = z['stream']['hz'].astype(float)
        power = z['stream']['level'].astype(float) - r['peak'] - 19.5
    assert len(h) == len(pos)
    tr = Track(g, l, span, [w['py'] for w in r['words']], [], [], {})
    base = speaker.colour(tr, k)
    filter_db = take(base.s.db, pos)
    noise = take(base.s.noise, pos)
    noise[h == 0] = 1.0
    filter_db += (power - env_level(filter_db))[:, None]
    new = Track(Stream(h, filter_db, noise), power, np.array(r['spans']), tr.labels, [], [], {})
    seed = int(hashlib.sha256(('neutral:' + key).encode()).hexdigest()[:8], 16)
    synthetic = audible(k, new, seed)
    spec = measure(synthetic, M)
    assert np.isfinite(spec).all() and len(spec) == len(h) // 2 + 1
    return (np.rint(spec[:(len(h) + 1) // 2] * 2).astype('i2'), parent)
