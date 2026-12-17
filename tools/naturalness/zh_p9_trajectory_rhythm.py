"""Plan Mandarin rhythm by matching runs of tones and prosodic boundaries.

A phrase's rhythm donor need not contain the requested words. Its normalized
duration, pitch and prominence are transferred together, leaving pronunciation
to an independent onset/rime search. All indices refer to TRAIN only.
"""
from __future__ import annotations

import numpy as np


class Rhythm:
    def __init__(self, voice):
        t = voice.tokens
        self.t = t
        self.start = t["initial"] | (t["prev_pause"] > 35.)
        self.end = t["last"] | (t["pause"] > 35.)
        self.tone = t["tone"].astype(np.int32)
        self.before = np.where(self.start,0,t["prev_tone"]).astype(np.int32)
        self.after = np.where(self.end,0,t["next_tone"]).astype(np.int32)
        self.boundary = np.minimum(t["break"], 3).astype(np.int32)
        self.before_break = np.where(self.start,3,np.roll(self.boundary,1))
        self.outer_left = np.where(self.start,0,np.roll(self.before,1))
        self.outer_right = np.where(self.end,0,np.roll(self.after,-1))
        self.relative = self._typical_duration()
        self.lookup = {}
        codes = self.before*100+self.tone*10+self.after
        for code in np.unique(codes):
            self.lookup[int(code)] = np.flatnonzero(codes == code)

    def _typical_duration(self):
        # Robust phone-dependent normalization for consonants and nuclei.
        # Sparse contexts back off to the broader phone duration estimate.
        t = self.t
        length = t["end"]-t["start"]
        onset = t["split"].astype(float)
        def expected(keys, dur):
            _,ix = np.unique(keys,return_inverse=True)
            n = np.bincount(ix)
            return (np.bincount(ix,weights=dur)/np.maximum(1,n))[ix]
        mu = expected(t["onset"],onset)+expected(t["final"],length-onset)
        return np.clip(length / np.maximum(mu,10.),.45,1.65)

    def _options(self, i, tones):
        left, tone, right = tones[i+1:i+4]
        exact = self.lookup.get(left*100+tone*10+right)
        if exact is not None and len(exact) >= 45:
            return exact
        return np.flatnonzero((self.tone==tone)&((self.before==left)|(self.after==right)))

    def _phrase(self, units):
        tones = [0,0]+[int(u["tone"]) for u in units]+[0,0]
        breaks = [3]+[min(3,u["prosodic_break"]) for u in units]
        history, previous = [], None
        for i,u in enumerate(units):
            a, b, _, c, d = tones[i:i+5]
            ix = self._options(i,tones)
            if len(ix)==0:
                ix = np.flatnonzero(self.tone==tones[i+2])
            q = self.t[ix]
            cost = .9*(self.before[ix]!=b)+.9*(self.after[ix]!=c)
            cost += .48*(self.outer_left[ix]!=a)+.48*(self.outer_right[ix]!=d)
            cost += .60*np.abs(self.boundary[ix]-breaks[i+1])
            cost += .39*np.abs(self.before_break[ix]-breaks[i])
            cost += .65*(self.start[ix]!=(i==0))+.65*(self.end[ix]!=(i==len(units)-1))
            cost += .20*(q["punct"]!=u["punct_after"])+q["penalty"]
            cost += .19*(q["hanzi"]!=u["hanzi"])
            cost += .19*(q["final"]!=u["final"])+.13*(q["onset"]!=u["onset"])
            error = np.abs(q["pitch"]-u["f0_3pt_st"]).mean(1)
            cost += .18*np.maximum(0,error-3.5)
            cost += .11*np.maximum(0,np.abs(q["gain"]-u["gain_db"]-1.6)-3.)
            cost += .85*np.maximum(0., .48-q["voiced"])
            if previous is not None:
                # Only a single arc can continue the previous donor utterance.
                pos = np.searchsorted(previous,ix-1).clip(0,len(previous)-1)
                same = ((previous[pos]==ix-1)&(self.t["end"][previous[pos]]==q["start"])
                        &(self.t["uid"][previous[pos]]==q["uid"]))
                best = prior.argmin()
                cont = prior[pos] - .94
                take = same & (cont < prior[best])
                back = np.where(take,pos,best)
                cost += np.where(take,cont,prior[best])
            else:
                back = None
            history.append((ix,back))
            previous,prior = ix,cost
        path = []
        j = prior.argmin()
        for ix,back in reversed(history):
            path.append(ix[j])
            if back is not None:
                j = back[j]
        return path[::-1]

    def apply(self, units, blend):
        # Avoid carrying over the declination of another clause across a pause.
        first = 0
        for i,u in enumerate(units):
            if i+1 < len(units) and u["pause_after_ms"] < 35:
                continue
            group = units[first:i+1]
            first = i+1
            path = self._phrase(group)
            for unit,ix in zip(group,path):
                donor = self.t[ix]
                p = np.array(unit["f0_3pt_st"])
                p = p + blend*(donor["pitch"]-p).clip(-6.,6.)
                unit["f0_3pt_st"] = p.tolist()
                base = 1.32 if self.end[ix] else (.68 if unit["tone"]==5 else 1.)
                ratio = np.clip(self.relative[ix]/base,.78,1.26)
                unit["duration_ms"] *= ratio**(.85*blend)
                unit["onset_ms"] *= ratio**(.3*blend)
                unit["gain_db"] += .7*blend*np.clip(donor["gain"]-1.6-unit["gain_db"],-4.,4.)
                unit["rhythm_idx"] = int(ix)
