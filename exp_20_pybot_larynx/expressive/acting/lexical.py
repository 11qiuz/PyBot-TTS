"""Project local acting gestures away from well-defined Mandarin tone movements."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .inflection import GRID,decode


def _windows(t,hz):
    """Broad pressure changes, measured using smaller windows at lexical landmarks."""
    x = (t[None,:]-np.array([.19,.475,.76])[:,None])/hz
    return np.exp(-.5*x*x)


def project(base,motion,st,inflections):
    """Limit erosion of rises, falls and supported turning points.

    Use an *independent* linear vowel clock from before expressive retiming.
    A long tail and a local tremor can give a reasonable least-squares slope
    while reversing the audible fall in a shorter interior interval. Preserve
    the mean, free the fine variation and adjust overlapping broad gestures.
    """
    effect = np.zeros(len(st))
    contours = decode(inflections) if inflections is not None else None
    for i,(s,b) in enumerate(zip(motion.spans,motion.beats)):
        if (s.tone not in (1,2,3,4) or b.truncate or b.target.whisper or
                  not (b.mix or b.focus or b.post or b.action.kind)):
            continue
        old = base.spans[i]
        src = base.ctrl.f0_hz[old.split_fr:old.end_fr]
        take = np.flatnonzero(src>0.)
        v = np.flatnonzero(motion.neutral.voiced[s.split_fr:s.end_fr])
        if len(take)<9 or len(v)<9:
            continue
        t = v/(s.end_fr-1-s.split_fr)
        idx = s.split_fr+v
        reference = np.interp(t,take/(len(src)-1),12.*np.log2(src[take]/base.reference_hz))
        if contours is not None:
            reference += np.interp(t,GRID,contours[i])
        target = st[idx]+motion.pitch_st[idx]
        probe = _windows(t,.049)
        probe /= probe.sum(axis=1,keepdims=True)
        change = _windows(t,.168)
        change -= change.mean(axis=1,keepdims=True)
        bounds = []

        def constraint(coeff,threshold,keep):
            w = np.array(coeff)@probe
            movement = float(w@reference)
            if abs(movement)<threshold:
                return
            # A pressure cue is allowed to move the mean and vary between
            # landmarks. Its low-frequency difference has a lower bound.
            direction = (np.array(coeff)@change)*np.sign(movement)
            w = w*np.sign(movement)
            denom = float(w@direction)
            if denom>.02:
                bounds.append((w,direction/denom,keep*abs(movement)))

        constraint([-1.,0.,1.],.25 if s.tone==3 else .68,.86)
        constraint([-1.,1.,0.],.94,.58)
        constraint([0.,-1.,1.],.94,.62)
        # Half-third tones may have falling endpoints and a *positive*
        # curvature, with no upward limb. Protect that curvature separately.
        # Never impose a U on a flat or uniformly falling vowel.
        bend = np.array([.5,-1.,.5])
        if s.tone in (2,3) and bend@probe@reference>0.:
            constraint(bend,.26 if s.tone==3 else .80,.88 if s.tone==3 else .63)
        delta = np.zeros(len(idx))
        for _ in range(9):
            error = 0.
            for w,shape,lower in bounds:
                missing = lower-float(w@(target+delta))
                if missing>.005:
                    delta += shape*missing
                    error = max(error,missing)
            if error<.01:
                break
        effect[idx] = 2.9*np.tanh(delta/2.9)
    motion.pitch_st += gaussian_filter1d(effect,.96,mode="nearest")*motion.neutral.voiced
