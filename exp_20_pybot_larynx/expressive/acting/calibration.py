"""Small, speaker-specific articulatory corrections for the unmodified Stage 7 voice."""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx.arbiter import classify_final_group, classify_onset_manner
from .base import NeutralLine
from .phonation import DB, HZ, _OCT, log_rms


@lru_cache(maxsize=1)
def _load():
    path = Path(__file__).with_name("bz_contours.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    tags = {k:{value:np.asarray(shape) for value,shape in group.items()}
            for k,group in data["offsets"].items()}
    if data["fields"]!=["st","db","low_mid","upper_mid","high"]:
        raise ValueError("Unknown paired residual table")
    grid,center = np.asarray(data["phase"]),np.asarray(data["center"])
    if grid.shape!=(9,) or center.shape!=(9,5) or not np.all(np.diff(grid)>0):
        raise ValueError("Invalid phase grid")
    return grid,center,tags


def _features(spans,i,unit):
    s = spans[i]
    start = i==0 or spans[i-1].prosodic_break>=3
    boundary = s.prosodic_break>=3
    end = i+1==len(spans) or boundary
    def on(s):
        return classify_onset_manner(s.onset) if s.onset else "vowel"
    return dict(tone=str(s.tone),boundary=str(int(boundary)),
                on=on(s),next="sil" if end else on(spans[i+1]),
                initial=str(int(start)),group=classify_final_group(s.final),final=s.final,
                function=str(int(unit.get("is_func_word",False))),
                word=str(int(unit.get("is_word_final",False))),
                prev_tone=str(0 if start else spans[i-1].tone),
                next_tone=str(0 if end else spans[i+1].tone))


def _profile(base):
    grid,center,tags = _load()
    d = np.zeros((len(base.ctrl.voiced),5))
    for i,(s,u) in enumerate(zip(base.spans,base.units)):
        phone = _features(base.spans,i,u)
        correction = center.copy()
        for k,group in tags.items():
            correction += group.get(phone[k],0.)
        # Interpolate only inside the current vowel. Stop releases remain intact.
        a,b = s.split_fr,s.end_fr
        pos = np.linspace(0.,1.,b-a)
        for j,col in enumerate(correction.T):
            d[a:b,j] = np.interp(pos,grid,col)
        # Preserve weak/strong contrasts. Absolute corrections are reliable at
        # a phrase edge. Inside a connected group favor the shape residual.
        if s.prosodic_break<3 and b-a>=5:
            d[a:b,1] -= .59*np.median(d[a:b,1])
    d = gaussian_filter1d(d,1.38,axis=0,mode="nearest")
    return np.clip(d,[-1.25,-2.8,-2.6,-2.8,-2.8],[1.25,2.8,2.6,2.8,2.8])


# Broad overlapping filters. Protect the fundamental and limit >8 kHz.
_CENTER = [0.,590.,1130.,1780.,2920.,3820.,5650.,7500.,11500.]
_BASIS = np.stack([np.interp(HZ,_CENTER,y) for y in [
    [0,0,1,1,0,0,0,0,0],
    [0,0,0,0,1,1,0,0,0],
    [0,0,0,0,0,0,1,1,.24],
]])


def calibrate(base: NeutralLine) -> NeutralLine:
    """Match residuals in level and three broad bands without reselecting prototypes."""
    if not base.bz_reference:
        return base
    ctrl = base.ctrl.copy()
    d = _profile(base)
    v = ctrl.voiced
    env = ctrl.log_env[v] + DB*ctrl.glottal_tilt_db_per_oct[v,None]*_OCT
    delta = DB*(d[v,2:] @ _BASIS)
    normal = log_rms(env) - log_rms(env+delta)
    ctrl.log_env[v] += delta + (normal+DB*d[v,1])[:,None]
    return replace(base,ctrl=ctrl)
