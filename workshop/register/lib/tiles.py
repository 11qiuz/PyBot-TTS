"""Five-clip registration. Tiles."""

from __future__ import annotations


from common import *

from pressure import levelof

from pressure import interp_frames

from pressure import f_grid

from cells import filled

from dataclasses import dataclass

@dataclass
class Reading:
    shape: np.ndarray
    level: np.ndarray
    context: np.ndarray
    hz: np.ndarray

def readout(raw, s):
    n = len(raw)
    l = levelof(raw)
    relative = (l - np.percentile(l, 90.0)).clip(-40.0, 8.0)
    x = np.maximum(raw - l[:, None], -77.0)
    hf = levelof(x[:, f_grid() > 3200.0]).clip(-29.0, 0.0)
    u = interp_frames((s.f0 > 0).astype(float), n)
    z = interp_frames(filled(s.f0), n)
    return Reading(x, l, np.column_stack([relative / 6.0, hf / 9.0, 2.25 * u]), z)
