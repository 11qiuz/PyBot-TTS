"""Five-clip registration. Analogy."""

from __future__ import annotations


from common import *

import localart as T

from dataclasses import dataclass

from dataclasses import replace

from scipy.ndimage import gaussian_filter1d as gf

from pressure import levelof

from pressure import f_grid

@dataclass
class Counter:
    program: T.Expectation
    tract: np.ndarray
    mean: np.ndarray

def enroll(tr, r, v):
    x = replace(tr, spans=r.spans)
    y = T.predict(x, r.plan, v.group, hz=v.profile.hz, pulse=0.47)
    ix = np.minimum(2 * np.arange(len(y.shape)), len(tr.s) - 1)
    physical = T.density(tr.s.db[ix])
    motion = physical - y.center
    vv = tr.s.f0[ix] > 0
    strength = y.drive[:, 2] * 8
    hf = levelof(physical[:, f_grid() > 3200])
    categories = [vv, ~vv & (hf > -7.0), ~vv & (hf <= -7.0)]
    means = []
    for i, c in enumerate(categories):
        u = (strength > -24) & (y.active > 0.8) & c
        amount = u.sum() / (u.sum() + 6.0)
        bias = np.zeros(72) if not u.any() else np.median(motion[u], axis=0)
        means.append(amount * gf(bias, 1.03))
    return Counter(y, physical, np.array(means))
