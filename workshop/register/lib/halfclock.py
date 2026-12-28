"""Five-clip registration. Halfclock."""

from __future__ import annotations


from base2 import *

FOLDER = STORE2 / 'midpoints'

def joint_power(a):
    f = FOLDER / (a.sp + '.npz')
    info = read(f.with_suffix('.json'))
    assert info['bank'] == a.digest and info['sha'] == digest(f)
    with np.load(f, allow_pickle=False) as g:
        odd = g['odd']
        size = g['size']
    assert len(size) == len(a.powers) == info['clips'] and odd.dtype == np.int16
    series = []
    pos = 0
    for t, p, m in zip(a.tracks, a.powers, size):
        y = np.empty((len(t) + 1, 72), np.int16)
        y[::2] = p
        y[1::2] = odd[pos:pos + m]
        pos += m
        series.append(y)
    assert pos == len(odd)
    return series
