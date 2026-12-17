"""Choose metrical groups on word boundaries. A beat need not be a pause."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import numpy as np

from .phrasing import PhraseShape


@dataclass(frozen=True)
class Rhythm:
    stress: float
    phase: float
    boundary: float
    prepare: int
    surprise: bool
    air_break: bool


def bound_pair(text,i):
    """Avoid cutting a tightly bound pair. An index i denotes the cut before i."""
    if i<=0 or i>=len(text):
        return False
    prev,following = text[:i],text[i:]
    left,right = text[i-1],text[i]
    if (left in "把跟和从被让对很越在正还再也都为得的比没不" or
            right in "吗呀啊么着呢过吧了的得们"):
        return True
    if prev.endswith(("我就是","等到","还是","就是","这些","那些","这件","那件","一辆","你们","我们","一直","一定","已经","告诉","告诉过","要","想要","看见","听见","知道",
                      "应该","可以","只是","能够","完全","有没有","能不能","要不要","好像",
                      "一件","那件","这件","一种","一只","一个","这个","那个","每个","所有")):
        return True
    if left in "能会要想该应需给帮" and not following.startswith(("可是","但是")):
        return True
    if right in "我你他她您它" and (left in "过给告诉问找等见叫让帮对向带请害听看爱恨抱劝陪" or
                                    following[1:2] in ("的","了","吗","呢","呀","们")):
        return True
    if prev in ("我","你","他","她","它","这","那","谁","怎么","有","等"):
        return True
    if left in "这那一两几每只" and right in "个件次些点种回条位天本张":
        return True
    if any(text.startswith(w,i-j) for w in ("要不要","有没有","能不能","是不是","等一下",
           "不可以","还没有","不应该","也不","还要","就要","真的","听到","过来","再见")
           for j in range(1,len(w)) if i>=j):
        return True
    return False


def organize(units,marks,accents,styles):
    """An exact shortest path through optional word boundaries.

    The cost balances phrase length with lexical integrity and the availability
    of a salient full tone. The shared planner's prosodic breaks are soft priors.
    """
    n = len(units)
    text = "".join(m.char for m in marks)
    def strength(*names):
        return sum(styles.get(k,0.) for k in names)
    target = np.clip(5.65+1.04*strength("excited","playful")-1.27*strength("angry","shout")
                     -1.1*strength("hesitant","fearful","restrained"),3.7,7.)
    cost = np.full(n+1,np.inf)
    prior = np.zeros(n+1,int)
    cost[0] = 0.
    # Cost of placing a perceived group boundary after this syllable.
    penalty = np.zeros(n+1)
    for i in range(1,n):
        u = units[i-1]
        left,right = text[i-1],text[i]
        c = 0. if u.get("is_word_final") else 3.5
        if u.get("prosodic_break",0)>=2:
            c -= .96
        if right in "了着过吗呢呀吧的得地们啊么" or left in "的在把被比从对跟和让一不很也都正":
            c += 2.4
        if text[i-1:i+1] in ("一直","不要","这里","已经","还是","应该","原来","自己",
                              "就是","不是","怎么","什么","哪里","再见","回来"):
            c += 6.
        # Preserve a determiner with its noun and a modal with its verb.
        if text[max(0,i-2):i] in ("什么","哪个","多少","怎么","几个","一种","一只","这次","那次",
                                   "必须","应该","可以","能够","正在","所有","没有"):
            c += 4.
        if text[i-1:i+1] in ("东西","已经","外面","想说","好像","任何","几次","事情"):
            c += 5.
        if bound_pair(text,i):
            c += 1.94
        if marks[i-1].focus and marks[i].focus:
            c += 9.
        penalty[i] = c
    for b in range(1,n+1):
        for a in range(max(0,b-12),b):
            if b-a<2 and n>1:
                continue
            size = (b-a-target)/2.38
            d = .53 + size*size + penalty[b]
            if not any(u["tone"]!=5 for u in units[a:b]):
                d += 2.
            if cost[a]+d < cost[b]:
                prior[b],cost[b] = a,cost[a]+d
    groups = []
    end = n
    while end:
        start = int(prior[end])
        groups.append((start,end))
        end = start
    groups.reverse()
    result = []
    surprise_at = -1
    if n>=5:
        limit = min(4,n-3)
        cand = np.arange(2,limit+1)
        vals = penalty[cand]+.36*np.abs(cand-2)
        if vals.min()<1.8:
            surprise_at = int(cand[vals.argmin()])-1
    for a,b in groups:
        score = []
        for i in range(a,b):
            u = units[i]
            score.append(accents[i]+.38*(u["tone"]!=5)+.14*u.get("is_word_final",False)
                         -.5*u.get("is_func_word",False)-.34*(text[i] in "这那他们它你我")
                         +.22*(i-a+1)/(b-a))
        primary = int(a+np.argmax(score))
        if np.max(accents[a:b])>.85:
            primary = int(a+np.argmax(accents[a:b]))
        for i in range(a,b):
            prominence = max(float(accents[i]),.74*math.exp(-.5*((i-primary)/.74)**2))
            edge = float(i==b-1 and b<n and penalty[b]<1.7)
            # A rhythmic boundary alone is not evidence for interrupting the
            # air stream. Require both syntactic room and a phrase-level cue.
            surprise = i==surprise_at
            room = (i+1>=2 and n-i-1>=3 and penalty[i+1]<1.38 and not bound_pair(text,i+1))
            restart = text[i+1:].startswith(("但是","可是","然后","不过","其实","到底","而且"))
            bridge = units[i].get("prosodic_break",0)>=2
            opening = text[:i+1] in ("等一下","等一等","真的","天哪","什么","不会吧","没想到","原来")
            # Long clauses will receive a breath from the respiratory plan
            # if needed. Reserve a marked rhetorical silence for strong evidence.
            permit = room and (restart or opening or
                               (bridge and i>=2 and n>=10 and text[i] in "了吧呢呀"))
            result.append(Rhythm(prominence,(i-a+.47)/(b-a),edge,primary-i,surprise,permit))
    return result


def realize_beat(mix,rhythm,position,shape,pace,has_focus):
    """Adjust relative timing and the pressure envelope. Return an optional break."""
    def w(*names):
        return sum(mix.get(k,0.) for k in names)
    if not mix:
        return shape,pace,0.
    joyful = w("happy","playful","smile","stifle")
    rush = w("excited")
    surprise = w("surprised")
    alarm = w("fearful","tense")
    force = w("angry","shout","suppressed")
    sink = w("sad","tired","resigned","sleepy")
    restraint = w("restrained","choked","cry")
    soft = w("gentle","airy")
    search = w("thinking","hesitant","unfinished")
    peak = float(rhythm.stress)
    anticipation = float(rhythm.prepare==1)
    edge = rhythm.boundary
    phase = rhythm.phase
    # Joy rocks between preparations and sustained vowels. Excitement runs
    # into a late peak. Surprise first arrests, then cascades in shorter units.
    rate = joyful*(.13*anticipation-.07*peak)
    rate += rush*(.16*position-.18*peak+.07*(1.-peak))
    rate += force*(.135*(1.-peak)-.04*peak)
    rate += surprise*(.18*position-.18*float(position<.18))
    rate += alarm*(.09*position+.06*anticipation)
    rate -= w("fearful")*(.076+.139*float(position<.24)+.068*peak)
    rate -= w("aggrieved")*(.055+.084*peak+.042*anticipation)
    rate -= sink*(.145*position+.074*phase)
    rate -= restraint*(.088*anticipation+.13*edge)
    rate += soft*(.047-.08*peak)
    register = joyful*(1.12*peak-.64*anticipation+.33*math.sin(2.*math.pi*phase))
    register += rush*(1.8*position+.95*peak-.81)
    register += surprise*(.46*(1.-position)-.93*phase)
    register += force*(.74*peak-.53*anticipation)
    register += alarm*(.95*phase-.55*edge)-sink*(.83*phase+.42*edge)
    gain = (joyful*(.87*peak-.45*anticipation)+rush*(1.45*position-.7+.76*peak)
            +force*(1.18*peak-.87*anticipation)-sink*.92*phase-soft*.28*edge
            -alarm*(.67*anticipation+.92*edge)-restraint*.90*edge)
    accent_length = (.10*joyful+.16*rush+.19*force+.15*restraint)*peak
    length = accent_length+.072*edge*(sink+restraint+soft)
    strength = .42 if has_focus else 1.
    new = replace(shape,register=shape.register+strength*register,
                  pressure=shape.pressure+strength*(.13*force*peak+.12*rush*position),
                  gain=shape.gain+strength*gain,lengthen=shape.lengthen+strength*length)
    gap = 0.
    if rhythm.surprise and surprise>.43 and rhythm.air_break:
        gap = 47.+58.*surprise
    if edge and rhythm.air_break:
        gap = max(gap,102.*restraint,65.*w("fearful"),52.*force,136.*search)
    # A slight lengthening and loss of pressure can mark a boundary without
    # chopping the sound into isolated words. Preserve the onset of the next beat.
    if gap<45.:
        gap = 0.
        lean = (edge*(.84*force+.64*sink+.48*alarm+restraint+.88*search)
                + float(rhythm.surprise)*surprise)
        if lean>0.:
            new = replace(new, lengthen=new.lengthen+.068*lean,loss=new.loss+.34*lean,
                          register=new.register-.24*lean)
    return new,pace+strength*rate,gap
