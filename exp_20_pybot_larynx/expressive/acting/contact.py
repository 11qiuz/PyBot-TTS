"""Mouth closure, sustained shushing and the noise extension of a spoken exhale."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .phonation import DB, HZ, log_rms


def _uv(ctrl,sl):
    ctrl.voiced[sl] = False
    ctrl.f0_hz[sl] = 0.
    ctrl.bap[sl] = .99
    ctrl.jitter_frac[sl] = ctrl.shimmer_frac[sl] = ctrl.glottal_tilt_db_per_oct[sl] = 0.


def articulate(ctrl,motion,voice):
    for b,s in zip(motion.beats,motion.spans):
        if not (b.head and b.tail and b.mix):
            continue
        if s.hanzi in "嗯哼":
            part = slice(s.split_fr,s.end_fr)
            env = ctrl.log_env[part]
            t = np.linspace(0.,1.,len(env))
            # Start with complete oral closure and leave the nasal passage open.
            strength = .86-.25*np.exp(-.5*((t-.55)/.23)**2)
            shape = env*(1.-strength[:,None])+voice.humming*strength[:,None]
            power = log_rms(env)
            # Sustain a quiet hum in the middle, preserving both edges.
            med = np.median(power)
            hold = np.minimum(1.,np.sin(np.pi*t)*1.4)**2
            power += .66*(med-power)*hold-.75*DB
            ctrl.log_env[part] = shape+(power-log_rms(shape))[:,None]
            if b.weight("thinking","hesitant")>.24:
                pitch = ctrl.f0_hz[part]
                v = pitch>0.
                pitch[v] *= np.exp2((-.79+.52*np.sin(np.pi*t[v]))/12.)
        if s.hanzi=="嘘" and b.weight("hush","whisper","low")>.3:
            sl = slice(s.start_fr,s.end_fr)
            t = np.linspace(0.,1.,s.end_fr-s.start_fr)
            _uv(ctrl,sl)
            closeness = .74+.20*np.sin(np.pi*t)+.06*np.sin(5.31*np.pi*t)
            shape = voice.friction[None,:]+DB*(
                -16.*np.clip(1.-HZ/2100.,0.,1.)
                +4.5*closeness[:,None]*np.exp(-.5*((HZ-3700.)/1100.)**2))
            flow = np.sin(.5*np.pi*np.clip(t/.17,0.,1.))**2
            flow *= np.cos(.5*np.pi*np.clip((t-.62)/.38,0.,1.))**1.7
            db = -35.6+1.38*np.sin(3.61*t)+2.2*b.focus+20.*np.log10(np.maximum(1.e-5,flow))
            ctrl.log_env[sl] = np.clip(shape+(db*DB-log_rms(shape))[:,None],-16.,3.)


def extend_exhale(ctrl,s,event):
    """Join an interjection and an immediate automatic exhale in one pressure decay."""
    indices = np.flatnonzero(ctrl.voiced[s.split_fr:s.end_fr])+s.split_fr
    if len(indices)<10 or event.start_fr!=s.end_fr:
        return
    off = indices[-1]+1
    if event.end_fr-off<6:
        return
    sl = slice(off,event.end_fr)
    t = np.linspace(0.,1.,event.end_fr-off)
    prior = ctrl.log_env[indices[-8:]]
    level0 = log_rms(prior)[-3:].mean()
    shape0 = gaussian_filter1d(prior[-4:].mean(axis=0),3.)
    jet = ctrl.log_env[event.start_fr:event.end_fr]
    jet = jet-log_rms(jet)[:,None]
    jet = jet[1:-1].mean(axis=0)
    f = np.sin(.5*np.pi*np.minimum(1.,t*1.35))**2
    shape = shape0+f[:,None]*(jet-shape0)
    shape += DB*np.interp(HZ,[0,240,660,2200,5000,12000],[-15,-8,-2,.5,1.,0.])*(1.-f[:,None])
    level = np.clip(level0,-45.*DB,-31.*DB)
    level -= DB*(.9+9.6*t+32.*t**3)
    ctrl.log_env[sl] = np.clip(shape+(level-log_rms(shape))[:,None],-16.,3.)
    _uv(ctrl,sl)
