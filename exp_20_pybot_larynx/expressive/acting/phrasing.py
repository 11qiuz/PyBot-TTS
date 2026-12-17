"""Pre-accent preparation, prominence and release in Mandarin phrases.

A wide gesture bends a whole word and its neighbors. A short gesture is
delayed into a vowel. Only the latter contributes a within-syllable F0 change.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PhraseShape:
    register: float = 0.    # semitones
    gain: float = 0.        # dB
    pressure: float = 0.
    speed: float = 0.       # log rate
    expand: float = 0.      # relative range inside tone
    lift: float = 0.        # delayed support of the vowel
    attack: float = 0.      # early pressure
    loss: float = 0.        # late escape of air
    lengthen: float = 0.    # only the rime


def phrase_shape(mix,unit,accent,upcoming,phase,head,tail,edge):
    """Choose a family of effort patterns rather than one global strength curve."""
    if not mix:
        return PhraseShape()
    def w(*styles):
        return sum(mix.get(k,0.) for k in styles)
    light = w("happy","excited","playful")+.51*w("smile","stifle")
    hard = w("angry","shout")+.42*w("suppressed")
    alarm = w("fearful","tense","trembling")
    hurt = w("cry","choked","restrained")
    ache = w("aggrieved")
    reject = w("disgust")
    slow = w("sad","tired","resigned","sleepy","lazy")
    startle = w("surprised")
    ease = w("relief","gentle")
    sure = min(1.,sum(mix.values()))
    weak = float(unit["tone"]==5 or unit.get("is_func_word",False))
    ch = unit.get("hanzi","")
    last = float(tail)
    first = float(head)
    peak = max(0.,accent-.19)/.81
    windup = max(0.,upcoming-accent-.19)/.81
    gram = float(ch in "你我他她它这那把在跟被给的得了着过吗呢呀啊吧" and peak<.28 and not tail)
    # A lightly spoken particle can still carry a question contour.
    reduction = max(weak, .78*gram)*(1.-peak)*(.56 if tail else 1.)
    arc = math.sin(math.pi*phase)
    arrive = math.exp(-.5*((phase-.69)/.22)**2)
    decay = math.exp(-3.9*phase)
    # A smile gathers into a bounce. A sharp command starts with a
    # high-pressure onset, loses height quickly and compresses weak neighbors.
    register = light*(1.86*peak-.92*windup+.79*arc-.47*last)
    register += hard*(1.25*peak+1.14*first-.76*phase-.66*windup)
    register += alarm*(1.08*arrive+1.23*peak-.95*windup-.26)
    register += hurt*(2.48*arrive-1.42*last-.81*first+.92*peak)
    register += startle*(2.41*decay-1.19*phase+.64*peak)
    register += ease*(.81*decay-.42*phase)+slow*(.58*decay-1.04*phase-.57*last)
    register -= .82*sure*reduction
    gain = light*(1.25*peak-.84*windup+.36*arc)
    gain += hard*(1.45*peak+1.29*first-.88*phase-.63*windup)
    gain += alarm*(.82*peak-1.17*windup-.65*last)
    gain += hurt*(.96*arc-1.32*first-1.94*last)
    gain += slow*(.49*peak-1.18*phase-.48*last)
    gain += startle*(1.63*decay-.76*phase)+ease*(.31*peak-.54*phase)
    gain -= 1.62*sure*reduction
    pressure = (hard*(.22*peak+.18*first-.11*phase)
                +alarm*(.21*arrive-.19*last)+hurt*(.40*arrive-.23*last)
                +light*(.15*peak-.07*windup)-slow*.16*phase)
    speed = (light*(.094-.09*peak)+hard*(.15-.13*peak+.03*phase)
             +alarm*(.085*arc-.071*first)+hurt*(.04*arc-.089*first)
             +startle*(.13-.24*first)-.062*ease*last+.132*sure*reduction)
    expand = .082*light*(.4+peak)+.067*hard*peak+.042*alarm-.068*slow-.046*ease
    lift = (.66*light+.35*ease+.61*alarm+.63*hurt)*(.46+.54*peak)
    attack = ((.86+peak*.65+first*.54)*hard+.75*startle*first+.68*alarm*peak)
    loss = (.39*light+.84*alarm+1.28*hurt+.96*slow+1.12*ease)*(.23+.77*last)
    lengthen = (.095*light+.14*hard+.14*startle)*peak
    lengthen += (.13*slow+.22*hurt+.07*alarm)*last + .16*hurt*first
    lengthen += .095*w("thinking","hesitant")*(first+windup)
    # A sustained plea remains phonated through the apex. Withdrawing the
    # chin and briefly holding back the next onset instead suggests rejection.
    plea = math.exp(-.5*((phase-.61)/.285)**2)
    register += ache*(2.92*plea-1.42*first-1.31*last+.63*peak)
    gain += ache*(1.82*plea-1.32*first-2.12*last-.72*windup)
    pressure += ache*(.21*plea-.17*last)
    lengthen += ache*(.14*peak+.146*last+.065*windup)
    loss += ache*(.14+.63*last)
    lift += ache*(.78*peak+.32*plea)
    speed += ache*(.078*reduction-.07*plea)
    register += reject*(1.48*decay-.99*arc-.57*last)
    expand -= .115*reject
    pressure += reject*(.45*first-.26*phase+.22*peak)
    gain += reject*(.81*first-1.44*phase-.65*reduction)
    speed += reject*(.17*phase-.18*first)
    lengthen += reject*(.11*first+.08*peak)
    loss += reject*(.11+.38*last)
    if "…" in edge:
        lengthen += .12*hurt+.06*w("unfinished","hesitant")
    return PhraseShape(register,gain,pressure,speed,expand,lift,attack,loss,lengthen)
