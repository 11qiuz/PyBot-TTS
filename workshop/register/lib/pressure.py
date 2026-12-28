"""Five-clip registration. Pressure."""

from __future__ import annotations
from cells import take

from common import *

from speaker import *

from powerfit import M

from scipy.ndimage import gaussian_filter1d as gf

def f_grid(sc=M):
    return np.expm1(np.linspace(0, np.log1p(12000 / sc.offset), sc.bands)) * sc.offset

def levelof(x):
    return logpower(np.exp(x * LN).sum(1))

def centerdb(x):
    return x - levelof(x)[:, None]

def interp_frames(x, n):
    return take(x, np.linspace(0, len(x) - 1, n))
