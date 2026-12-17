"""Stage-7 outlet timing. Use different pressure trajectories for different consonants.

Only the BZ voice has measured adjustments. Never use these curves in another
speaker's voice, including a voice with a similar median F0. The measured
phase coordinates are relative to each adjoining rime and the actual onset.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx.arbiter import classify_onset_manner

from .phonation import DB,HZ,_OCT,log_rms


@lru_cache(maxsize=1)
def _load():
    d = json.loads(Path(__file__).with_name("bz_release.json").read_text(encoding="utf-8"))
    if d["fields"]!=["level_db","low","mid","high","air"]:
        raise ValueError("Wrong consonant release fields")
    arrays = {key:np.asarray(val) for key,val in d["curves"].items()}
    rime,onset = np.asarray(d["rime"]),np.asarray(d["onset"])
    if (not np.all(np.diff(rime)>0.) or not np.all(np.diff(onset)>0.)
            or not all(v.shape==(2*len(rime)+len(onset),5) and np.all(np.isfinite(v))
                       for v in arrays.values())):
        raise ValueError("Invalid onset table")
    return arrays,rime,onset


def _gate(ctrl,a,b,kind):
    """Leave space for a turbulent release during early periodic excitation."""
    h = b.start_fr
    end = b.split_fr
    if end<=h or kind not in ("stop_unasp","stop_asp","affr_unasp","affr_asp","fric"):
        return
    # A short non-aspirated stop may have three or four periodic control
    # frames *inside* the release. Increase noise power there without a
    # discontinuous reset of glottal phase or a change to the lexical F0.
    strength = {"stop_unasp":.96,"stop_asp":.89,"affr_unasp":.82,"affr_asp":.80,"fric":.72}[kind]
    idx = np.arange(max(h,end-6),min(end+5,b.end_fr))
    idx = idx[ctrl.voiced[idx]]
    if not len(idx):
        return
    opening = (idx-end)+.5
    residual = .80 if kind.startswith("stop") else .51
    displacement = .54 if kind=="stop_unasp" else -.03
    jet = strength/(1.+np.exp((opening-displacement)/residual))
    jet *= np.minimum(1.,(idx-h+1.)/2.)
    bands = np.array([.93,1.,1.,.79,.57,.26])
    p = ctrl.bap[idx]**2
    ctrl.bap[idx] = np.sqrt(np.minimum(.995**2,p+jet[:,None]*bands*(1.-p)))


def _dynamics(a,b,curve,rime,onset):
    n1,n2,n3 = a.end_fr-a.split_fr,b.split_fr-b.start_fr,b.end_fr-b.split_fr
    times = np.r_[a.end_fr-.5-n1*rime[::-1],
                  b.start_fr-.5+n2*onset,
                  b.split_fr-.5+n3*rime]
    # Collapse the onset region for a direct vowel-to-vowel join.
    if not n2:
        keep = np.r_[0:len(rime)+1,len(times)-len(rime):len(times)]
        times,curve = times[keep],curve[keep]
    ix = np.arange(int(np.ceil(times[0])),int(np.floor(times[-1]))+1)
    inc = np.column_stack([np.interp(ix,times,k) for k in curve.T])
    return ix,inc


# Overlapping log-power control bands, not brick-wall filters.
_KNOTS = [0.,550.,1030.,1650.,2280.,3630.,5130.,9900.,12000.]
_BASIS = np.stack([np.interp(HZ,_KNOTS,v) for v in (
    [1,1,0,0,0,0,0,0,0],[0,0,1,1,0,0,0,0,0],
    [0,0,0,0,1,1,0,0,0],[0,0,0,0,0,0,1,1,.31])])


def release(ctrl,motion,options):
    """Intervene only across adjacent syllables. Skip pauses and interruptions."""
    gate = options.articulation in ("source","full") and options.source
    contours = options.articulation in ("bands","full") and options.spectral
    if contours:
        table,rime,onset = _load()
    for j,(a,b) in enumerate(zip(motion.spans,motion.spans[1:])):
        if (b.start_fr!=a.end_fr or a.prosodic_break>=3 or motion.beats[j].truncate
                or min(a.end_fr-a.split_fr,b.end_fr-b.split_fr)<9):
            continue
        if motion.beats[j].target.whisper or motion.beats[j+1].target.whisper:
            continue
        kind = classify_onset_manner(b.onset) if b.onset else "vowel"
        if gate:
            _gate(ctrl,a,b,kind)
        if not contours or kind not in table:
            continue
        curve = table.get("/"+b.onset,table[kind])
        idx,d = _dynamics(a,b,curve,rime,onset)
        d = gaussian_filter1d(d,.71,axis=0,mode="constant")
        # Retain the chosen dynamic envelope except for the measured level
        # adjustment. Do not change the emotional tilt or add a second burst.
        delta = np.clip((d[:,1:]-d[:,:1])@_BASIS,-4.5,4.5)*DB
        old = ctrl.log_env[idx]+ctrl.glottal_tilt_db_per_oct[idx,None]*_OCT
        level = np.clip(d[:,0],-4.9,3.5)*DB
        correction = log_rms(old)-log_rms(old+delta)+level
        ctrl.log_env[idx] = np.clip(ctrl.log_env[idx]+delta+correction[:,None],-19.,5.)
