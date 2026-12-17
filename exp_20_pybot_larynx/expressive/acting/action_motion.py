"""Plan an utterance-level action around a particular content word.

All times are in milliseconds. A word gesture flows through a consonant or
a neighbour, while an actual rest separates actions. Targets are additional
to the emotion, and will pass through the same lexical constraints.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def _lobe(t,center,left,right):
    u = (t-center)/np.where(t<center,left,right)
    return np.exp(-.5*u*u)


def centers(m):
    """Non-overlapping action scopes. Never bleed across a scripted change."""
    for i,(beat,span) in enumerate(zip(m.beats,m.spans)):
        q = beat.action
        if q.distance or not q.kind or q.strength<=0. or beat.truncate:
            continue
        def linked(j):
            p = m.beats[j].action
            return p.kind==q.kind and p.distance==j-i and not m.beats[j].truncate
        a,z = i,i
        while (a>0 and linked(a-1) and not m.beats[a].head and
               m.spans[a-1].end_fr==m.spans[a].start_fr):
            a -= 1
        while (z+1<len(m.beats) and linked(z+1) and not m.beats[z].tail and
               m.spans[z].end_fr==m.spans[z+1].start_fr):
            z += 1
        yield q,span,m.spans[a],m.spans[z]


def realize(m):
    proj_touched = False
    for point,s,first,last in centers(m):
        kind = point.kind
        lo,hi = first.start_fr,last.end_fr
        idx = np.arange(lo,hi)
        k = idx[m.neutral.voiced[lo:hi]]
        if len(k)<6:
            continue
        factor = point.strength*(.77 if point.selected else 1.)
        # Aperture, pressure and voice need not reach their extrema together.
        n = s.end_fr-s.split_fr
        time = (k+.5-s.split_fr)*5.
        core = min(112.,.45*n*5.)
        step = time-core
        tail_room = (hi-s.split_fr)*5.-core
        room = float(np.clip((tail_room-120.)/140.,0.,1.))
        prep = _lobe(step,-150.,92.,58.)
        lunge = _lobe(time,24.,31.,75.)
        contact = _lobe(step,0.,66.,94.)
        late = _lobe(step,56.,98.,133.)
        hold = _lobe(step,31.,124.,183.)
        yield_to = _lobe(step,190.,81.,165.)
        after = .5+.5*np.tanh((step-146.)/92.)
        depart = (k+.5-hi)*5.
        ending = _lobe(depart,-49.,109.,63.)
        tail = _lobe(depart,-12.,58.,54.)
        gain,pitch,press,air,shake,rough,support,jaw,proj = np.zeros((9,len(k)))

        if kind=="order":
            # Deliberate dark buildup, heavy chesty pressed attack, and an abrupt low cutoff.
            pitch = -1.85*prep+.90*lunge+.20*contact-2.55*after-3.45*tail
            gain = -2.35*prep+4.25*lunge+1.95*contact-2.15*after-3.55*tail
            press = .52*prep+.74*lunge+.36*hold
            rough = .54*lunge+.34*ending
            air = -.24*hold+.04*tail
            jaw = .52*contact
            proj = -.24*hold
        elif kind=="warn":
            # Immediate high urgent alarm spike with bright carrying projection and tense hold.
            pitch = 1.15*prep+5.15*lunge+2.85*hold+1.95*ending+1.15*tail
            gain = .55*prep+4.20*lunge+1.95*contact-.70*room*yield_to-.15*tail
            press = .48*lunge+.24*hold+.18*ending
            air = .12*prep+.16*room*after
            shake = .42*room*yield_to+.35*ending
            rough = .12*lunge
            jaw = .48*contact
            proj = .68*lunge+.45*hold+.32*ending
        elif kind=="remind":
            # Clear matter-of-fact highlight with steady modal support and tidy closure.
            pitch = -1.25*prep+2.55*hold+.45*late-.95*after-.45*tail
            gain = -1.20*prep+2.65*contact+.78*hold-.92*after-.65*tail
            press = .20*contact-.12*tail
            air = .06*prep+.14*tail
            jaw = .24*contact
            support = .44*hold
        elif kind=="plead":
            # Vulnerable pre-dip, late emotional swell, tremulous lingering breathy tail.
            peak = _lobe(step,26.,118.,115.)
            lost = _lobe(step,198.,79.,147.)
            pitch = -2.35*prep+3.65*peak+1.75*ending-1.25*lost-.45*tail
            gain = -3.85*prep+2.85*late-2.05*lost-3.45*tail
            press = -.20*prep+.34*contact-.30*tail
            air = .38*prep+.24*lost+.56*tail-.08*contact
            shake = .32*late+.52*ending
            pitch += .82*shake*np.sin((step-14.)*.0318)
            support = .38*contact
            jaw = .30*late
            proj = -.18*tail
        elif kind=="probe":
            # Hesitant low-pressure onset with unmistakable upward questioning lift and soft breathy fade.
            pitch = -1.15*prep+.15*contact+4.25*ending+3.15*tail
            gain = -2.10*prep+.15*contact-2.65*ending-3.10*tail
            press = -.38*prep-.12*contact-.42*ending
            air = .38*prep+.68*ending+.80*tail
            shake = .26*ending
            proj = -.48*(.35+.65*ending)
        elif kind=="soothe":
            # Warm low-effort comforting downward settling without sharp reminder emphasis.
            pitch = .35*hold-1.55*after-2.65*ending-1.20*tail
            gain = .55*late-.65*prep-1.85*ending-2.65*tail
            press = -.44*late-.42*ending
            air = .28*prep+.44*ending+.52*tail
            support = .92*hold+.45*after
            jaw = -.20*ending
            proj = -.82*(.45+.55*hold)-.45*ending
        elif kind=="deny":
            # Tight over-controlled front + late breathy collapse; damp stacking if already choking/crying.
            existing = float(np.max(m.shake[k])+np.max(m.catch[k]))
            damp = float(np.clip(1.-.65*existing,.22,1.))
            pitch = (-.85*prep+1.35*contact+.55*yield_to-2.05*tail)*(.55+.45*damp)
            gain = (-1.10*prep+2.05*contact-2.85*ending-3.15*tail)*(.55+.45*damp)
            press = (.46*contact+.20*late-.32*tail)*damp
            air = (-.18*contact+.56*ending+.64*tail)*damp
            shake = (.65*ending+.26*tail)*damp
            rough = .18*contact*damp
            support = .34*contact
            proj = (.12*contact-.36*ending)*damp
            if existing<.35:
                pitch += 1.05*ending*np.sin(depart*.026)
        elif kind=="call":
            # Open vocal-tract projection and sustained carrying release across distance.
            pitch = 2.65*hold-.75*prep+1.15*ending-.45*tail
            gain = 1.95*late-.35*yield_to+1.45*ending-.55*tail
            press = .28*contact+.16*late-.08*tail
            jaw = .52*late+.24*ending
            support = .55*hold+.28*ending
            air = .10*tail
            proj = .62*(.35+.65*hold)+.40*ending

        # Damp the contribution near a clipped or deliberately broken
        # emission. The glottal arrest itself retains priority.
        weight = factor*(1.-.55*np.clip(m.catch[k],0.,1.))
        shout_w = max((b.weight("shout") for b in m.beats),default=0.)
        if shout_w>.1 and kind in ("warn","call","order"):
            pitch = pitch*(1.-.50*min(1.,shout_w))
        m.pitch_st[k] += weight*pitch
        m.level_db[k] += weight*gain
        m.press[k] += weight*press
        m.leak[k] += weight*air
        m.shake[k] += weight*shake
        m.rough[k] += weight*rough
        m.support[k] = np.clip(m.support[k]+weight*support,0.,1.)
        m.jaw[k] += weight*jaw
        if np.any(proj):
            m.projection[k] += weight*proj
            proj_touched = True
    if proj_touched:
        m.projection = np.clip(gaussian_filter1d(m.projection,1.56),-1.15,1.3)*m.active
