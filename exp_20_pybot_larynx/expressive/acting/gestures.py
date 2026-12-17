"""Breath-group trajectories and a shape constraint in the log-frequency domain."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def _pulse(t,rise,fall):
    return np.exp(-.5*(t/np.where(t<0,rise,fall))**2)


def carry_effort(motion,base):
    """Plan a change of effort before its stress and let it decay through word boundaries.

    Gesture widths are in physical time. The following consonant can interrupt
    voicing, but it cannot make respiratory pressure disappear instantaneously.
    """
    spans,beats = motion.spans,motion.beats
    gain = np.zeros(len(motion.active))
    drive = np.zeros_like(gain)
    rise = np.zeros_like(gain)
    leak = np.zeros_like(gain)
    for i,(s,b) in enumerate(zip(spans,beats)):
        if not b.mix and not b.focus:
            continue
        a,z = s.split_fr,s.end_fr
        warm = b.weight("happy","smile","playful","excited")
        tight = b.weight("angry","shout","suppressed")
        shaken = b.weight("tense","fearful","trembling")
        tired = b.weight("tired","sad","resigned","sleepy","lazy")
        hurt = b.target.sob
        ease = b.weight("relief")
        hit = b.shock
        # Place an effort apex on a full syllable, with anticipation extending into
        # the preceding word. A long unstressed run has secondary word accents.
        prominent = max(b.focus,max(0.,b.accent-.51)*1.89)
        if (base.units[i].get("is_word_final",False) and s.tone!=5 and
                not base.units[i].get("is_func_word",False) and not b.tail):
            prominent = max(prominent,.32)
        push = max(prominent,.61*float(b.head))
        if not push and not b.tail and not hit:
            continue
        sl = slice(max(0,a-65),min(len(gain),z+69))
        x = np.arange(sl.start,sl.stop)
        site = a + (z-a)*np.clip(.44+.11*warm-.19*tight-.09*hit,.20,.60)
        # A lead-in dip, sustained emphasis and later pressure release are
        # coordinated. A hard attack has almost no lead-in and a much faster fall.
        arc = _pulse(x-site,22,32)
        anticipate = _pulse(x-site+29,11,15)
        attack = _pulse(x-a-3,6.,15.)
        off = _pulse(x-z+4.,14.,19.)
        late = _pulse(x-site-8.,17.,22.)
        soft = _pulse(x-a,9.,17.)
        pre = 0. if b.head else 1.
        rise[sl] += push*(warm*(1.34*late-.91*anticipate*pre)-.56*tired*off
                          +shaken*(.86*arc-.73*anticipate*pre)+hurt*(1.3*late-.53*soft)
                          +tight*(.92*attack-.63*off))
        rise[sl] += .95*hit*attack+.68*b.focus*(arc-anticipate*pre)
        gain[sl] += push*(warm*(1.13*late-.92*anticipate*pre)+shaken*(.86*arc-1.09*anticipate*pre)
                           +tight*(1.78*attack-.79*off)+hurt*(1.26*arc-.89*soft))
        gain[sl] += .92*hit*attack+.58*b.focus*arc
        drive[sl] += push*(.24*tight*attack+.20*warm*late+.27*hurt*arc)+.14*hit*attack
        if b.tail:
            loss = .85*shaken+.65*tired+1.2*hurt+1.12*ease
            gain[sl] -= 1.41*loss*off
            rise[sl] -= (.61*loss+.62*ease)*off
            leak[sl] += .28*loss*off
            drive[sl] -= .16*loss*off
        if b.head and ease:
            rise[sl] += ease*(2.13*soft-1.09*off)
            gain[sl] += ease*(1.10*soft-1.34*off)
            leak[sl] += ease*.24*off
    # Preserve the actor's headroom and limit the response to overlapping cues.
    voiced = motion.neutral.voiced
    active = motion.active.astype(float)
    motion.pitch_st += 2.2*np.tanh(rise/2.2)*voiced
    motion.level_db += 2.6*np.tanh(gain/2.6)*active*np.where(voiced,1.,.45)
    motion.press += .32*np.tanh(drive/.32)*active
    motion.leak += .46*np.tanh(leak/.46)*active


def protect_lexical_trend(st, delta, voice, spans):
    """Project large conflicting movements onto a limited residual slope.

    Measure slope by a least-squares line over the central 80% of a voiced
    rime. With a clear rise/fall retain at least 62% of the old movement and
    avoid flattening low turning points. The mean pitch remains free.
    """
    for s in spans:
        if s.tone not in (1,2,3,4):
            continue
        indices = np.flatnonzero(voice[s.split_fr:s.end_fr])+s.split_fr
        if len(indices)<9:
            continue
        u = np.linspace(-.5,.5,len(indices))
        weight = np.clip((.52-abs(u))/.20,0.,1.)
        slope = u*weight / np.sum(u*u*weight)
        old = float(slope@st[indices])
        move = float(slope@delta[indices])
        limit = np.clip(.38*abs(old),.65,1.44)
        if abs(old)>.85:
            # Constrain the component which competes with the lexical movement.
            signed = move*np.sign(old)
            new = np.clip(signed,-.38*abs(old),1.63)*np.sign(old)
        else:
            new = np.clip(move,-limit,limit)
        delta[indices] += (new-move)*u
        if s.tone==3:
            # Safeguard a genuine dip without imposing one on half-third tones.
            middle = np.exp(-.5*(u/.155)**2)
            middle -= middle.mean()
            w = middle/np.sum(middle**2)
            dip = -float(w@st[indices])
            if dip>.84:
                delta[indices] -= max(0.,float(w@delta[indices])-.46*dip)*middle
