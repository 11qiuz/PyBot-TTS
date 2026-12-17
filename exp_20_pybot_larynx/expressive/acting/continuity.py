"""Connect a spoken vowel to a breath, sigh or voiced gesture on the same clock."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .phonation import DB, HZ, log_rms
from .contact import extend_exhale


def _vowel(ctrl,s,enter):
    n = s.end_fr-s.split_fr
    if n<6:
        return None
    p = np.arange(n)/n
    keep = (p>=.12)&(p<.52) if enter else (p>=.35)&(p<.78)
    idx = np.flatnonzero(keep)+s.split_fr
    env = np.median(ctrl.log_env[idx],axis=0,keepdims=True)
    env = gaussian_filter1d(env,4.5,axis=1)
    return env-log_rms(env)[:,None]


def _release(ctrl,indices,amount):
    if not len(indices):
        return
    # More turbulent power during approach to a breath. Concentrate the
    # change around harmonics 2 and up, so that a low voiced core persists.
    v = ctrl.voiced[indices]
    idx = indices[v]
    a = amount[v]
    p = ctrl.bap[idx]**2
    delta = a[:,None]*np.array([.12,.32,.57,.64,.45,.28])
    ctrl.bap[idx] = np.sqrt(np.clip(p+(1-p)*delta,0,.992))
    ctrl.rd[idx] = np.minimum(2.2,ctrl.rd[idx]+.49*a)
    ctrl.log_env[idx] -= DB*1.2*a[:,None]


def _join_laugh(ctrl,e,s):
    """Taper the last jet into the first consonant; leave all spoken timing intact.

    Combine *powers* and transfer aperiodicity with them. This only spans
    an immediate transition. An explicit pause prevents any connection.
    """
    b = e.end_fr
    if b!=s.start_fr or e.end_fr-e.start_fr<18:
        return
    a = b-16
    z = min(b+14,s.end_fr)
    source = ctrl.log_env[e.start_fr:b]
    level = log_rms(source)
    if level.max()<-8.:
        return
    # Infer the jet from the outlet already prepared for the next vowel.
    outlet = gaussian_filter1d(source[-13:-4].mean(axis=0),5.)
    outlet += DB*np.interp(HZ,[0,240,760,2350,6000,12000],[-18.,-12.,-2.,1.7,1.,-4.])
    outlet -= log_rms(outlet[None,:])[0]
    air = np.arange(a,z)-b
    # A low flow continues for about 50 ms into the word. It is strongest
    # *before* articulation, so a stop can still fully close.
    fall = np.where(air< -6,5.3,7.1 if s.onset in ("h","x","s","sh","f") else 3.5)
    pressure = level.max()-DB*(19.1 if e.kind=="chuckle" else 22.5)-.5*((air+6)/fall)**2
    extra = outlet[None,:]+pressure[:,None]
    orig = ctrl.log_env[a:z]
    energy = log_rms(orig)
    gain = 1./(1.+np.exp(np.clip(2.*(energy-pressure),-65.,65.)))
    p = ctrl.bap[a:z]**2
    ctrl.bap[a:z] = np.sqrt(np.minimum(.995**2,p+gain[:,None]*(1.-p)))
    ctrl.log_env[a:z] = .5*np.logaddexp(2.*orig,2.*extra)


def connect(performance):
    """Reflect lip and jaw configurations into neighboring air turbulence."""
    ctrl = performance.ctrl
    spans = performance.spans
    edges = np.asarray([s.end_fr for s in spans])
    starts = np.asarray([s.start_fr for s in spans])
    for e in performance.events:
        if e.kind=="pause":
            continue
        a,b = e.start_fr,e.end_fr
        previous = np.searchsorted(edges,a,side="right")-1
        following = np.searchsorted(starts,b,side="left")
        n = b-a
        t = (np.arange(n)+.5)/n
        env = ctrl.log_env[a:b].copy()
        level = log_rms(env)
        env -= level[:,None]
        quiet = e.kind in ("refill","breath")
        intake = quiet or e.kind in ("gasp","catch","sob")
        if e.automatic:
            level -= DB*{"refill":6.6,"catch":3.6,"exhale":2.7}.get(e.kind,0.)
        for enter,j in ((False,previous),(True,following)):
            if j<0 or j>=len(spans):
                continue
            s = spans[j]
            gap = (s.start_fr-b if enter else a-s.end_fr)*.005
            if gap>.38:
                continue
            adjacent = _vowel(ctrl,s,enter)
            if adjacent is None:
                continue
            tail = (1.-t) if enter else t
            decay = np.exp(-gap/.205)
            weight = ((.48 if quiet or e.kind=="exhale" else .28)
                      *decay*np.exp(-2.15*tail))
            # Blend only the broad tract shape, never a periodic excitation or
            # a recording. Preserve the spectral slope of the passing air jet.
            broad = gaussian_filter1d(env,6.,axis=1)
            diff = adjacent-broad
            tilt = np.clip(np.log2((HZ+240.)/1400.),-2.,2.)
            tilt -= tilt.mean()
            diff -= (diff@tilt)[:,None]*tilt/(tilt@tilt)
            env += weight[:,None]*np.clip(diff,-10.*DB,10.*DB)
            if enter:
                if not intake and e.kind not in ("laugh","chuckle","sigh"):
                    continue
                idx = np.arange(s.split_fr,min(s.end_fr,s.split_fr+12))
                power = .47 if e.kind in ("catch","sob","gasp","sigh") else .27
                strength = power*decay*np.linspace(1.,0.,len(idx))**1.4
            else:
                if e.kind not in ("exhale","sigh","refill","catch","sob"):
                    continue
                idx = np.arange(max(s.split_fr,s.end_fr-19),s.end_fr)
                strength = decay*np.linspace(0.,1.,len(idx))**1.3*(.69 if intake else 1.02)
            _release(ctrl,idx,strength)
        ctrl.log_env[a:b] = np.clip(env+(level-log_rms(env))[:,None],-16.,3.)
        if e.kind in ("laugh","chuckle") and following<len(spans):
            _join_laugh(ctrl,e,spans[following])
        if e.kind=="exhale" and e.automatic and previous>=0:
            extend_exhale(ctrl,spans[previous],e)
