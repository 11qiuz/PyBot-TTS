"""Five-clip registration. Bank."""

from __future__ import annotations


from common import *

import cells as c

KINDS = np.dtype([('hz', '<f2'), ('level', '<f2'), ('db', 'u1', 201), ('noise', 'u1', 41)])

def pack(s, level):
    a = np.empty(len(s), KINDS)
    a['hz'] = s.f0
    a['db'] = np.clip(np.rint((s.db + 144) * 2), 0, 255)
    a['noise'] = np.clip(np.rint(np.sqrt(s.noise[:, ::5]) * 255), 0, 255)
    a['level'] = np.clip(level, -144, 0)
    return a

def unpack(a):
    noise = c.rowinterp((a['noise'].astype(float) / 255) ** 2, np.arange(201)[None, :] / 5)
    return c.Stream(a['hz'].astype(float), a['db'] * 0.5 - 144, noise)
