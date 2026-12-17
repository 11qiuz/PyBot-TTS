"""Vocal projection separately from anger, pitch and turbulence.

An open call carries a long voiced nucleus. Soft speech can be stable and
voiced, without the friction of a whisper. Control changes are relative to
the chosen voice and leave its absolute spectral envelope in place.
"""
from __future__ import annotations

from dataclasses import replace
import numpy as np
from scipy.ndimage import gaussian_filter1d


def pace(beats):
    """Move the extra effort of a call into the vowel, preserving stop timing."""
    result = []
    for beat in beats:
        far = beat.weight("loud")
        cry = beat.weight("shout")
        if far+cry and not beat.truncate:
            lead = float(beat.head)
            peak = max(beat.accent,beat.focus)
            prominence = .48*peak+.24*lead+.28*float(beat.tail)
            # Extend the projected vowel, while allowing the approach to be
            # faster. Do not apply the clipped cadence of a command twice.
            length = far*(.043+.093*prominence)+cry*(.047+.155*prominence)
            shape = replace(beat.shape,lengthen=beat.shape.lengthen+length)
            beat = replace(beat,shape=shape,pace=beat.pace-.046*cry)
        result.append(beat)
    return result


def effort(m):
    """Develop oral projection and laryngeal support over a syllable."""
    for s,b in zip(m.spans,m.beats):
        if b.truncate or b.target.whisper:
            continue
        far = b.weight("loud")
        shout = b.weight("shout")
        hush = b.weight("hush")
        soft = b.weight("soft")
        if not (far+shout+hush+soft):
            continue
        n = s.end_fr-s.split_fr
        sl = slice(s.split_fr,s.end_fr)
        u = (np.arange(n)+.5)/n
        sustain = np.sin(np.pi*u)**.72
        body = .55+.45*sustain
        release = np.clip((u-.71)/.29,0.,1.)**1.5
        accent = max(b.accent,b.focus)
        ring = (shout+.67*far)*(.89+.31*accent+.09*float(b.head))
        close = soft+.32*hush
        warm = .2+.8*sustain
        m.projection[sl] = (ring-close)*body
        # On a strong projection, a longer firm pulse and the jaw movement
        # lag the initial attack. Near the end they are released separately.
        lag = np.exp(-.5*((u-.55)/.33)**2)
        m.press[sl] += (.25*ring-.16*close)*lag-.16*ring*release
        m.jaw[sl] += (.27*ring-.20*close)*sustain
        m.rough[sl] = np.maximum(0.,m.rough[sl]*(1.-.37*shout*lag))
        m.leak[sl] *= np.clip(1.-(.17*ring+.24*hush+.72*soft)*warm,.21,1.)
        m.leak[sl] += .10*ring*release
        m.support[sl] += (.19*ring+.82*soft+.22*hush)*warm
        m.level_db[sl] += (.92*ring+.69*far)*body-.85*close*sustain
        m.level_db[sl] -= .64*far*release
        # Fricatives must not become louder than a quiet voiced core.
        on = slice(s.start_fr,s.split_fr)
        m.level_db[on] += 1.92*ring-1.40*close
    m.support = np.clip(m.support,0.,1.)
    m.projection = np.clip(gaussian_filter1d(m.projection,1.56),-1.15,1.3)*m.active


def radiation(hz,f0,project,reference,*,source,spectral):
    """Additional dB relative to ordinary speech at the same lexical pitch."""
    v = project[:,None]
    call = np.maximum(0.,v)
    soft = np.minimum(0.,v)
    result = np.zeros((len(project),len(hz)))
    if source:
        # The balance of the first pair depends on the carrier register.
        # Retain the second harmonic on calls at low F0, where both harmonics
        # can lie below F1. Limit the perturbation if H2 crosses a resonance.
        low = np.clip((215.-reference)/95.,0.,1.)
        n = hz/np.maximum(52.,f0[:,None])
        first = np.exp(-.5*((n-1.)/.34)**2)
        second = np.exp(-.5*((n-2.)/.44)**2)
        result -= ((1.28+1.42*low)*call+1.96*soft)*(first-.38*second)
    if spectral:
        # A call carries power above the first two formants. This broad
        # feature has finite support and keeps very high hiss in check.
        points = [0,390,790,1230,1720,2600,3450,5010,7450,10300,12000]
        result += call*np.interp(hz,points,[0.,0.,.36,1.18,2.,4.36,4.08,2.47,1.51,.76,.0])
        result += soft*np.interp(hz,points,[0.,0.,2.3,3.46,3.53,3.04,2.72,2.16,1.76,.48,.0])
    return result
