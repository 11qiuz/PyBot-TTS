"""Expiratory pulse groups with slower jaw, larynx and lung trajectories.

Joyful human laughter pairs a soft, brief /h/ breath onset with warm, smiling,
open modal vowel syllables ("haa-ha-ha-ha") separated by quiet breathy valleys.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def _pulse(x,attack,release):
    return np.exp(-.5*(x/np.where(x<0.,attack,release))**2)


def bout(t,breeze,rng,*,short,air,effort,low_voice=0.):
    span = len(t)*.005
    sec = t*span
    strength = np.clip(effort-.85,-.78,.65)
    # Natural call count (2-3 bubbly pulses for chuckle, 3-5 hearty pulses for laugh).
    target_step = rng.uniform(.150,.185) if short else rng.uniform(.185,.240)
    count = max(2,int(np.rint(span/target_step)))
    count = min(3 if short else 5,count)
    intervals = rng.lognormal(0.,.14,count-1)
    intervals *= np.linspace(.92,rng.uniform(1.04,1.22),count-1)
    start = min(span*.20,rng.uniform(.060,.105))
    end = span-min(span*.24,rng.uniform(.090,.155))
    at = start + (end-start)*np.r_[0.,np.cumsum(intervals)/np.sum(intervals)]
    peak_index = 0 if short else int(rng.integers(0,min(2,count-1)))
    power = np.zeros(len(t))
    jaw = np.zeros(len(t))
    closure = np.zeros(len(t))
    color = np.zeros(len(t))
    arched = np.sin(np.pi*np.clip((sec-start)/max(1e-3,end-start),0.,1.))
    # Bright, natural smiling register stepping gracefully downward across calls.
    register = (rng.uniform(1.1,2.5) if short else rng.uniform(1.2,3.1)) + .65*strength
    pitch = (register+(1.0 if short else rng.uniform(1.2,2.4))*arched
             -rng.uniform(2.6,4.6)*t**1.25 + .35*breeze)
    bed = (1.-np.exp(-sec/.035))*np.minimum(1.,(span-sec)/.065)
    baseline = rng.uniform(.018,.034) if short else rng.uniform(.012,.026)
    level = 0.
    prev_color = rng.uniform(-.3,.3)
    # Natural bout-to-bout variation between crisp breathy laughs and open hearty laughs.
    bout_duty = rng.uniform(.68,1.42)
    for j,center in enumerate(at):
        x = sec-center
        distance = max(0,j-peak_index)/max(1,count-1-peak_index)
        level = .25*level+rng.normal(0.,1.2)
        level_db = level - (1.8 if j<peak_index else 0.)*rng.uniform(.2,.8)
        level_db -= distance**1.25*(rng.uniform(4.5,7.5) if short else rng.uniform(5.8,10.5))
        pressure = np.clip(10**(level_db/20),.18,1.25)
        # Distinct soft /h/ onset (42 ms before vowel peak) -> warm open voiced "aa" -> quiet fade.
        # Give lower-pitched voices slightly fuller vowel hold so low glottal periods do not clip.
        hold_mul = 1. + .28*low_voice
        broad = rng.uniform(.86,1.18) * (1.12 if j==0 else 1.0)
        h_puff = _pulse(x+(.036 if short else .042),.014*broad,.016*broad)
        v_body = _pulse(x-.008,.015*broad,(.036 if short else .040)*broad*bout_duty*hold_mul)
        after = _pulse(x-.062,.020*broad,.032*broad)
        power += pressure*((.54 if short else .36)*h_puff + 1.0*v_body + .14*after)
        call_color = np.clip(.30*prev_color + rng.normal(0.,.45), -1., 1.)
        prev_color = call_color
        envelope = _pulse(x-.006,.042,.062)
        jaw += (.44+.48*pressure)*envelope
        color += call_color*envelope
        # Asymmetric voicing onset: stays unvoiced during h_puff, turns on cleanly for "aa".
        poise = rng.uniform(.84,.98) if short else rng.uniform(.86,1.00)
        if j and rng.random() < (.38 if bout_duty<.95 else .14):
            poise *= rng.uniform(.10,.32)
        core = _pulse(x-.010,.013*broad,.036*broad*bout_duty*hold_mul)
        closure = np.maximum(closure,poise*core)
        call_shift = rng.normal(0.,1.1)
        call_fall = rng.uniform(1.0,1.9) if not short else rng.uniform(.6,1.2)
        pitch += call_shift*_pulse(x,.045,.055)
        pitch += call_fall*(_pulse(x+.022,.024,.030) - _pulse(x-.042,.026,.042))
    airflow = .82+.18*air
    pressure = power/np.maximum(.88,np.max(power)) + baseline*bed
    amplitude = pressure*airflow
    glottis = np.clip(closure,0.,1.)*np.clip(.95+.05*strength+.04*breeze,.78,1.0)
    open_mouth = np.clip(.22*bed+(.60 if short else .82)*jaw,0.,1.)
    smile = np.clip((.86 if short else .60)*bed+.32*jaw+.18*np.maximum(0.,color),0.,.94)
    closed = np.clip((.06 if short else .08)*(1.-.55*open_mouth)+.06*t+.08*np.maximum(0.,-color),0.,.35)
    phase = np.clip(.12+.68*t+.16*(jaw-.35)+.10*color,0.,1.)
    return (amplitude,glottis,open_mouth,closed,smile,
            gaussian_filter1d(pitch,1.25,mode="nearest"),phase,
            np.clip(gaussian_filter1d(color,2.4,mode="nearest"),-1.,1.))
