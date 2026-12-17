"""Breath-group optimization on predicted articulation durations, not text length."""
from __future__ import annotations

from dataclasses import replace
import math
import numpy as np

from exp_20_pybot_larynx.arbiter import classify_onset_manner
from .rhythm import bound_pair


def _demand(span,beat,counts):
    onset,body,tail = counts
    m = classify_onset_manner(span.onset)
    consonant = .64 if m=="stop_unasp" else 1.16 if m in ("fric","stop_asp","affr_asp") else .92
    t = beat.target
    # The units are a fraction of a nominal 5.8 s neutral expiration.
    # Occupied time alone overpredicts air loss during a stopped first onset.
    use = 1.+.54*t.leak+.25*max(0.,t.press)+.24*t.whisper+.07*beat.shock
    return (.005/5.8)*(onset*consonant+(body+.53*tail)*use)


def _site(base,beats,text,k):
    """Cost of a breath after k syllables. Lower is better, no audio injected here."""
    b = beats[k-1]
    if "—" in b.edge or b.truncate:
        return 55.
    if b.edge:
        if k==1 and text[0] in "啊哎唉哦嗯":
            return 13.
        return -.25 if "…" in b.edge else 0.
    if b.focus and beats[k].focus:
        return 175.
    unit = base.units[k-1]
    after = text[k:]
    before = text[:k]
    if after.startswith(("但是","所以","可是","不过","如果","然后","其实","于是","既然","再说",
                         "而且","只是","结果","要不","反正","否则","看来","那就","只要")):
        return .46
    if bound_pair(text,k) or before.endswith(("这些","那些","还没","正在","没有","好像","什么","自己")):
        return 28.
    onset = min(3,base.spans[k-1].prosodic_break)
    cost = (7.6,4.8,2.6,1.2)[onset]
    if not unit.get("is_word_final",False) and onset==0:
        cost += 4.
    if text[k] in "我你他她它您" and after[1:2] not in ("的","呢","呀"):
        cost -= 1.12
    if text[k-1] in "了吧啊嘛呢":
        cost -= 1.34
    if b.pause_ms>40.:
        cost -= .62
    if text[k-1:k+1] in ("下楼","回家","早上","明天","起来","上楼","离开","完全","一定",
                          "一个","赶紧","以后","才会","怎样","最后","一点","一直","知道"):
        cost += 18.
    return max(.73,cost)


def _reserve(beat):
    return .81 if beat.target.sob>.40 else .93


def _cuts(base,beats,cost,initial):
    """DAG shortest path. At a chosen site the next group has a known capacity."""
    n = len(beats)
    text = "".join(s.hanzi for s in base.spans)
    amounts = np.r_[0.,np.cumsum(cost)]
    candidates = np.array([0.]+[_site(base,beats,text,k) for k in range(1,n)]+[0.])
    price = np.full(n+1,np.inf)
    previous = np.zeros(n+1,int)
    price[0] = 0.
    mandatory = 0
    for end in range(1,n+1):
        for start in range(end-1,mandatory-1,-1):
            used = amounts[end]-amounts[start]
            if used>1.25 and end-start>1:
                break
            budget = initial if start==0 else _reserve(beats[start-1])
            left = budget-used
            # Emergency overflow is a last resort for an impossible initial
            # budget. Lexical cuts remain possible only at much higher cost.
            penalty = 4.8*(used/max(.12,budget))**2
            penalty += 1100.*max(.0,.125-left)**2+1320.*max(.0,-left)
            if start or end<n:
                penalty += 52.*max(.0,.26-used)**2
                if end-start<3:
                    penalty += 4.5
            if end<n:
                penalty += 3.95+candidates[end]
            result = price[start]+penalty
            if result<price[end]:
                price[end] = result
                previous[end] = start
        if "…" in beats[end-1].edge and beats[end-1].target.sob>.45 and end<n:
            mandatory = end
    chosen = set()
    end = n
    while previous[end]:
        end = int(previous[end])
        chosen.add(end)
    return chosen


def budget(base,beats,counts,initial,auto_breath):
    cost = [_demand(s,b,c) for s,b,c in zip(base.spans,beats,counts)]
    chosen = _cuts(base,beats,cost,initial) if auto_breath and len(beats)>1 else set()
    left = initial
    out = []
    for i,(b,spent) in enumerate(zip(beats,cost)):
        left = float(max(0.,left-spent))
        take = i+1 in chosen
        pause = b.pause_ms
        if take:
            # Part of an existing break can be a breath. No extra time is
            # added to a long ellipsis; the end of the vowel retains its air state.
            pause = max(pause,5.*round(44.+23.*(1.-left)))
        out.append(replace(b,air=left,breath=take,pause_ms=pause))
        if take:
            left = max(left,_reserve(b))
    return out
