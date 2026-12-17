"""Within-speaker variation of register, slope, turning point and rime duration.

All coordinates are differences from a neutral Mandarin planner. A compact
moment transform, fitted on groups of utterances, requires no example contours.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.fft import dct,idct
from scipy.ndimage import gaussian_filter1d

GRID = np.array([.12,.24,.37,.50,.63,.76,.88])
HZ0 = 247.72
# Orthogonal shape coordinates, roughly scaled to comparable units.
_FACTOR = np.array([1.,-3.2,2.3])/np.sqrt(7.)
SCALE = np.array([2.65,2.1,.88,.24])
FIELDS = ("register_st","slope_st","bend_st","ln_rime")
_LIMIT = np.array([1.56,1.36,.67,.148])


def encode(st,rime_frames):
    c = dct(st,type=2,norm="ortho",axis=-1)[...,:3]*_FACTOR
    return np.concatenate((c,np.log(np.asarray(rime_frames)[...,None]/28.)),axis=-1)


def decode(c):
    return idct(c[...,:3]/_FACTOR,type=2,norm="ortho",n=7,axis=-1)


@lru_cache(maxsize=1)
def _groups():
    data = json.loads(Path(__file__).with_name("bz_inflection.json").read_text(encoding="utf-8"))
    if tuple(data["axes"])!=FIELDS or data["hz"]!=HZ0 or not np.allclose(data["grid"],GRID):
        raise ValueError("Expected a Mandarin inflection table")
    groups = {}
    for key,detail in data["groups"].items():
        center,offset,linear = (np.asarray(detail[k]) for k in ("center","offset","linear"))
        if (center.shape!=(4,) or offset.shape!=(4,) or linear.shape!=(4,4)
                or not all(np.all(np.isfinite(v)) for v in (center,offset,linear))):
            raise ValueError(key)
        groups[key] = (center,offset,linear)
    return groups


def transform(x,mode,tones,ends,bonds,groups=None,amount=1.):
    if mode=="expand":
        z = np.zeros_like(x)
        z[:,:3] = x[:,:3]*.21
        return amount*z
    if mode!="context":
        raise ValueError(mode)
    if groups is None:
        groups = _groups()
    d = np.zeros_like(x)
    for i,(tone,bound) in enumerate(zip(tones,ends)):
        group = groups.get(f"{tone}_{int(bound)}",groups.get(str(tone)))
        if group is None:
            continue
        center,offset,linear = group
        d[i] = np.clip(x[i]-center,-2.6*SCALE,2.6*SCALE)@linear+offset
    # Neighboring pitch registers share subglottal pressure, even when a change
    # of lexical tone causes the two internal slopes to move in opposite ways.
    if len(x)>1:
        diffuse = .19*bonds*(d[1:,0]-d[:-1,0])
        d[1:,0] -= diffuse
        d[:-1,0] += diffuse
    return amount*_LIMIT*np.tanh(d/_LIMIT)


def prepare(base,beats,mode):
    """Estimate timing before interpolation. Leave interjections and false starts alone."""
    if not base.bz_reference or mode=="off":
        return None
    spans = base.spans
    n = len(spans)
    x = np.zeros((n,4))
    tone = np.zeros(n,int)
    ends = np.array([s.prosodic_break>=3 for s in spans])
    weight = np.zeros(n)
    for i,(s,b) in enumerate(zip(spans,beats)):
        if b.truncate or b.target.whisper or (b.head and b.tail and s.hanzi in "啊哦嗯唉哎呃咦噢哼嘘哈"):
            continue
        y = base.ctrl.f0_hz[s.split_fr:s.end_fr]
        v = np.flatnonzero(y>0.)
        if len(v)<9 or v[-1]/(len(y)-1)<.74:
            continue
        hz = np.interp((len(y)-1)*GRID,v,y[v])
        x[i] = encode(12.*np.log2(hz/HZ0),len(y))
        tone[i] = s.tone
        weight[i] = 1./(1.+.27*b.weight("excited","shout","cry","angry","surprised"))
    bonds = (~ends[:-1])&(tone[:-1]!=0)&(tone[1:]!=0)
    d = transform(x,mode,tone,ends,bonds)
    d *= weight[:,None]
    return d


def apply_shape(motion,d):
    """Preserve lexical direction in the shared downstream projection."""
    wave = decode(d)
    delta = np.zeros(len(motion.pitch_st))
    for s,shape in zip(motion.spans,wave):
        a,z = s.split_fr,s.end_fr
        delta[a:z] = np.interp(np.linspace(0.,1.,z-a),GRID,shape)
        if a>s.start_fr:
            delta[s.start_fr:a] = np.linspace(0.,shape[0],a-s.start_fr,endpoint=False)
    delta = gaussian_filter1d(delta,1.23,mode="nearest")
    motion.pitch_st += delta*motion.neutral.voiced
