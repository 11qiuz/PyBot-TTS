"""Five-clip registration. Profiles."""

from __future__ import annotations


import json

import struct

import numpy as np

import zstandard as zstd

def pack(model, bias, factors, precision='exact'):
    v, s, c = model
    spec = dict(version=1, group=v.group, precision=precision, layout={})
    a = {}

    def store(tag, obj, keys=None):
        for k in keys or vars(obj):
            a[tag + '.' + k] = getattr(obj, k)
    store('profile', v.profile)
    store('end', v.end)
    store('breath', s.actor.air)
    store('performer', s.actor, ('active_period', 'pause', 'register'))
    store('score', s, ('strength', 'width', 'center', 'delta', 'duration', 'pause'))
    store('program', c.program, ('active', 'center'))
    net = v.states.network
    obs = net.db.obs
    store('obs', obs)
    a['groups'] = np.asarray(s.groups, np.int32)
    a['tones'] = np.asarray([w['tone'] for w in s.plan.words], np.uint8)
    a['mean'] = c.mean
    a['bias'] = bias
    a['factors'] = factors
    if len(net.db.ids) > 32767:
        raise ValueError('too many reference frames')
    a['ids'] = net.db.ids.astype(np.int32)
    a['links'] = net.links.astype(np.int16)
    a['ratios'] = v.states.ratios
    q = np.rint(2 * (obs.shape + obs.level[:, None])).astype('<i2')
    q[obs.shape == -77.0] = -32768
    back = q * 0.5 - obs.level[:, None]
    back[q == -32768] = -77.0
    if back.tobytes() == obs.shape.tobytes():
        a['obs.shape'] = q
    if precision == 'small':
        a['program.center'] = np.rint(c.program.center * 2.0).astype('<i2')
        a['ratios'] = np.rint(255 * np.sqrt(np.clip(a['ratios'][:, ::5], 0.0, 1.0))).astype('u1')
        a['factors'] = factors.astype('<f2')
    elif precision != 'exact':
        raise ValueError('unknown precision')
    blocks = []
    for k, x in a.items():
        x = np.asarray(x)
        if x.dtype.kind not in 'fiub' or not np.isfinite(x).all():
            raise ValueError('non-real control ' + k)
        spec['layout'][k] = [x.dtype.str, x.shape]
        blocks.append(x.tobytes())
    meta = json.dumps(spec, allow_nan=False, separators=(',', ':')).encode()
    return zstd.ZstdCompressor(level=11, write_checksum=True).compress(struct.pack('<I', len(meta)) + meta + b''.join(blocks))
