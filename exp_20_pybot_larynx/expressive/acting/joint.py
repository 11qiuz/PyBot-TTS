"""Effort-dependent shape corrections, conditioned on the Mandarin lexical tone."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d


@lru_cache(maxsize=1)
def _table():
    data = json.loads(Path(__file__).with_name("bz_joint.json").read_text(encoding="utf-8"))
    curves = {k:np.asarray(v) for k,v in data["curves"].items()}
    if (data["fields"] != ["st","db","low_mid","upper_mid","high"]
            or any(a.shape!=(3,7,5) or not np.isfinite(a).all() for a in curves.values())):
        raise ValueError("Expected paired within-rime coefficients")
    return np.asarray(data["grid"]),curves


def vary_contours(motion,base):
    """Respond to planned changes in pitch, energy and duration, keeping their means."""
    if not base.bz_reference:
        return
    grid,values = _table()
    corr = np.zeros((len(motion.active),5))
    for old,s,b in zip(base.spans,motion.spans,motion.beats):
        if b.truncate or b.target.whisper or not (b.mix or b.focus or b.post):
            continue
        a,z = s.split_fr,s.end_fr
        if z-a<9:
            continue
        t = np.linspace(0.,1.,z-a)
        core = motion.neutral.voiced[a:z] & (t>=.12)&(t<=.88)
        if core.sum()<5:
            continue
        shift = np.mean(motion.pitch_st[a:z][core])
        gain = np.mean(motion.level_db[a:z][core])
        timing = np.log((z-a)/(old.end_fr-old.split_fr))
        x = np.clip([shift,gain,timing],[-5.,-7.5,-.51],[5.,7.5,.51])
        shape = np.tensordot(x,values.get(str(s.tone),values["all"]),axes=1)
        adjust = np.column_stack([np.interp(t,grid,v) for v in shape.T])
        corr[a:z] = adjust-adjust[core].mean(axis=0)
    corr = gaussian_filter1d(corr,1.18,axis=0,mode="nearest")
    corr[~motion.neutral.voiced] = 0.
    limits = np.array([.88,1.8,1.9,1.9,2.1])
    corr = limits*np.tanh(corr/limits)
    motion.pitch_st += corr[:,0]
    motion.level_db += corr[:,1]
    motion.bands_db[:] = corr[:,2:]
