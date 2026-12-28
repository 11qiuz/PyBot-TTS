"""Five-clip registration. Anchor."""

from __future__ import annotations


from lab import *

from pressure import centerdb

import radiate

import available

def audible(a, tr, seed):
    return radiate.voice(tr, seed, **available.method(a, mode='disperse'))

def normalize(db):
    return np.maximum(-81.0, centerdb(db))
