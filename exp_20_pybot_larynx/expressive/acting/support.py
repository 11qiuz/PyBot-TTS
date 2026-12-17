"""Coordinate steady vibration with air release and the effort of an utterance.

A tight closure can be *unstable*. A softer sound can be highly periodic.
Keep these controls separate to avoid giving every emotion the same noise.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def coordinate(motion,reference_hz):
    stable = motion.support
    _plea(motion)
    for s,b in zip(motion.spans,motion.beats):
        if not b.mix or b.truncate or b.weight("whisper"):
            continue
        sl = slice(s.split_fr,s.end_fr)
        n = s.end_fr-s.split_fr
        t = (np.arange(n)+.5)/n
        middle = np.sin(np.pi*t)**.68
        delay = np.exp(-.5*((t-.18)/.22)**2)
        off = np.clip((t-.68)/.32,0.,1.)**1.4
        # A sustained nucleus has time to settle. Keep turbulence at the
        # ends and during inhalations, particularly near a constriction.
        joy = b.weight("happy","playful")+.51*b.weight("excited","smile")
        inquiry = b.weight("surprised")
        ache = b.weight("aggrieved")
        alarm = b.weight("fearful")
        reject = b.weight("disgust")
        sustained = (.93*joy+.77*inquiry+ache*(.71+.43*np.sin(np.pi*b.phase))+.18*b.weight("gentle"))
        sustained += .24*b.weight("angry","shout")+.13*alarm
        stable[sl] = sustained*(.25+.75*middle)*min(1.,n/16.)
        if ache:
            linger = np.exp(-.5*((t-.69)/.21)**2)
            hesitation = np.clip((.41-b.phase)/.41,0.,1.)
            release = float(b.tail)*off
            motion.press[sl] += ache*(.22*linger-.16*delay*hesitation-.30*release)
            motion.leak[sl] += ache*(.14*delay*hesitation+.21*release-.10*middle)
            motion.level_db[sl] += ache*(.83*linger-1.42*delay*hesitation-3.6*release)
            # The laryngeal lift need not coincide with the delayed pressure
            # peak. Releasing a falling tone requires an earlier lift.
            at = {1:.51,2:.64,3:.30,4:.31}.get(s.tone,.63)
            lift = np.exp(-.5*((t-at)/.22)**2)
            motion.pitch_st[sl] += ache*(.71*(lift-.42)-.61*release)
        if reject:
            early = float(b.head)*delay
            motion.leak[sl] += reject*(.34*early+.28*off)
            motion.jaw[sl] -= reject*(.25*early+.17*middle)
            motion.level_db[sl] -= reject*(1.26*early+2.44*off)
            motion.rough[sl] += reject*.32*early
        if alarm:
            # A watchful voice has a quieter middle. The tremor and escaping air
            # are strongest at a weak recovery, not on every glottal cycle.
            hz = motion.neutral.f0_hz[sl]
            valid = hz>65.
            if valid.sum()>=6:
                st = 12.*np.log2(hz[valid])
                shift = motion.pitch_st[sl]
                # Narrow the high register without flattening local lexical
                # contours. Hushed alarm differs from the rushed tense style.
                relative = np.mean(st)+np.mean(shift[valid])-12.*np.log2(reference_hz)
                shift -= min(1.,alarm)*np.clip(.12*(relative-2.44),-1.0,1.4)
                shift += alarm*(.40*delay-.51*off)
            motion.shake[sl] *= np.maximum(.55,1.-.24*alarm*middle)
            motion.leak[sl] *= np.maximum(.65,1.-.18*alarm*middle)
            motion.level_db[sl] += alarm*(.52*middle-.48*off)
    g = gaussian_filter1d(stable,1.36,mode="constant")
    stable[:] = np.clip(g*(1.-motion.catch),0.,1.)*motion.neutral.voiced


def _plea(motion):
    """One lifted word, an imperfect grip and a delayed breath. No stop or inserted sound."""
    beats,spans = motion.beats,motion.spans
    begin = 0
    for i,beat in enumerate(beats):
        if not (beat.tail or i+1==len(beats) or
                bool(beat.weight("aggrieved"))!=bool(beats[i+1].weight("aggrieved"))):
            continue
        a,z = begin,i+1
        begin = z
        if z-a<2:
            continue
        def score(j):
            b = beats[j]
            return b.weight("aggrieved")*(.38+.81*b.accent+.77*b.focus-.39*abs(b.phase-.48)
                                          -.48*float(spans[j].tone==5))
        j = max(range(a,z),key=score)
        amount = min(1.,beats[j].weight("aggrieved"))
        if amount<.16:
            continue
        s = spans[j]
        width = s.end_fr-s.split_fr
        center = s.split_fr+.56*width
        left = max(spans[a].start_fr,int(center-74))
        right = min(spans[z-1].end_fr,int(center+98))
        indices = np.arange(left,right)
        indices = indices[motion.neutral.voiced[indices]]
        if len(indices)<6:
            continue
        t = indices-center
        # An inhalation is not implied. The drop in pressure is temporary,
        # centred before the effort apex; the tail then loses breath support.
        take = np.exp(-.5*((t+35.)/13.)**2)
        peak = np.exp(-.5*((t+2.)/19.)**2)
        dip = np.exp(-.5*((t-4.)/9.5)**2)
        let_go = np.exp(-.5*((t-33.)/16.)**2)
        bend = np.sin((t-3.)*.125)*np.exp(-.5*((t-16.)/19.)**2)
        motion.pitch_st[indices] += amount*(-1.45*take+.92*peak-.87*let_go+.45*bend)
        motion.level_db[indices] += amount*(-2.65*take+.63*peak-2.10*dip-1.1*let_go)
        motion.press[indices] += amount*(-.19*take+.16*dip-.24*let_go)
        motion.leak[indices] += amount*(.28*take+.22*let_go)
        motion.shake[indices] += amount*(.43*dip+.16*let_go)
