"""Measure consonant release and across-syllable continuity in paired TRAIN speech.

Store sparse log-band powers, voicing and short-term spectral velocities only.
No recorded audio, waveform segments or per-frame spectra are exported.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.acoustics.knowledge import normalize_of, load_v15_index_cached
from exp_20_pybot_larynx.arbiter import classify_onset_manner, classify_final_group
from exp_20_pybot_larynx.expressive.acting import Actor, Options
from . import OUT
from .measure import db, frames, output_path, period_track, rms
from .voice_stats import group_ids
from .cadence import aligned

# Last 40% of rime, onset, first 40% of rime. Never cross actual pauses.
RIME = np.array([.03,.09,.15,.23,.31,.39])
ONSET = np.linspace(.05,.95,8)
NAMES = ("level_db","low","mid","high","air","corr","flux_db","level_step","brightness")
TAGS = ("manner","onset","from_final","to_final","left_group","right_group","word_edge","tone",
        "left_tone","initial","end")
F = np.arange(513)*SR/1024.
BANDS = np.array([95,800,1980,4320,10400])
CENTERS = np.geomspace(240.,9100.,25)
WINDOWS = np.exp(-.5*((F[:,None]-CENTERS)/(.115*CENTERS+135.))**2)
WINDOWS /= WINDOWS.sum(axis=0)


def tracks(y):
    x = frames(y,480)
    h = np.hanning(480)
    p = abs(rfft(x*h,n=1024,axis=-1))**2
    power = np.maximum(1.e-18,np.sum(p,axis=1,keepdims=True))
    sp = 10.*np.log10(p@WINDOWS/power+1.e-9)
    # Remove scalar gain before computing spectral velocity; include amplitude
    # velocity separately. Both use a 10 ms physical lag on either side.
    sp -= sp.mean(axis=1,keepdims=True)
    vel = rms(np.gradient(gaussian_filter1d(sp,.9,axis=0),axis=0),1)
    level = db(rms(x,1))
    bands = np.column_stack([p[:,(F>=a)&(F<b)].sum(axis=1) for a,b in zip(BANDS,BANDS[1:])])
    band_db = level[:,None]+10.*np.log10(bands/power+1.e-9)
    _,ac,_ = period_track(y)
    bright = np.sqrt(p)@F/np.maximum(1.e-10,np.sqrt(p).sum(axis=1))
    return np.column_stack((level,band_db,ac,vel,abs(np.gradient(gaussian_filter1d(level,.83))),bright))


@dataclass(frozen=True)
class Interval:
    left: int
    join: int
    onset: int
    split: int
    end: int

    def valid(self):
        return (self.join-self.left>=10 and self.end-self.split>=10 and
                0<=self.onset-self.join<=2 and self.split>=self.onset)

    def read(self,obs):
        old = self.join-self.left
        dur = self.end-self.split
        grid = np.r_[self.join-.5-old*RIME[::-1],
                     self.onset-.5+(self.split-self.onset)*ONSET,
                     self.split-.5+dur*RIME]
        values = np.column_stack([np.interp(grid,np.arange(len(obs)),v) for v in obs.T])
        first = obs[self.left+int(.22*old):self.left+int(.62*old),0]
        second = obs[self.split+int(.24*dur):self.split+int(.65*dur),0]
        core = .5*(np.median(first)+np.median(second))
        values[:,:5] = np.clip(values[:,:5]-core,-78.,21.)
        return values


def collect(actor,match,opts):
    y,p = actor.render(match.text,mode="neutral",options=opts)
    spans = p.spans
    if len(p.deliveries)!=1 or len(spans)!=len(match.tokens):
        return
    units = p.deliveries[0].base.units
    human,synth = tracks(match.wave),tracks(y)
    def good(t,s):
        return (t.hanzi==s.hanzi and t.tone==s.tone and normalize_of(t.onset,t.final)==(s.onset,s.final)
                and t.quality_penalty<=.45 and (t.prosodic_break>=3)==(s.prosodic_break>=3))
    for i in range(1,len(spans)):
        a,b = spans[i-1:i+1]
        u,v = match.tokens[i-1:i+1]
        if not (good(u,a) and good(v,b)) or a.prosodic_break>=3:
            continue
        real = Interval(u.start_fr+u.split_fr,u.end_fr,v.start_fr,v.start_fr+v.split_fr,v.end_fr)
        fake = Interval(a.split_fr,a.end_fr,b.start_fr,b.split_fr,b.end_fr)
        if not (real.valid() and fake.valid()):
            continue
        if b.onset and min(v.split_fr,b.split_fr-b.start_fr)<2:
            continue
        kind = classify_onset_manner(b.onset) if b.onset else "vowel"
        tag = (kind,b.onset or "-",a.final,b.final,classify_final_group(a.final),classify_final_group(b.final),
               str(int(units[i-1].get("is_word_final",False))),str(b.tone),str(a.tone),
               str(int(i==1 or spans[i-2].prosodic_break>=3)),str(int(b.prosodic_break>=3)))
        times = [(s.join-s.left,s.split-s.onset,s.end-s.split) for s in (real,fake)]
        yield (match.key,i,tag,times,np.stack((real.read(human),fake.read(synth))))


def path(label: str,first:int,last:int) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9_]+",label):
        raise ValueError(label)
    return output_path(OUT/"transitions"/label/f"{first:04}_{last:04}.npz")


def run(label,first,last,opts,step=80):
    if not 80<=first<last<=9666 or not 1<=step<=256:
        raise ValueError("Use an explicit, non-diagnostic TRAIN range")
    data = load_v15_index_cached()
    ids = group_ids()
    actor = Actor()
    for a in range(first,last,step):
        b = min(a+step,last)
        dest = path(label,a,b)
        if dest.exists():
            print("present",dest.name,flush=True)
            continue
        recs = [row for match in aligned(data,ids[a:b]) for row in collect(actor,match,opts)]
        uid,i,tag,times,feat = map(np.array,zip(*recs))
        np.savez(dest,uid=uid,index=i,tag=tag,tags=TAGS,times=times.astype(np.int16),
                 obs=feat.astype(np.float32),names=NAMES,options=repr(opts))
        print(a,b,len(set(uid)),len(i),flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--first",type=int,default=80)
    ap.add_argument("--last",type=int,default=720)
    ap.add_argument("--label",default="E12")
    ap.add_argument("--renderer",default="flow")
    ap.add_argument("--inflection",default="context")
    ap.add_argument("--articulation",default="off")
    args = ap.parse_args()
    o = Options(renderer=args.renderer,articulation=args.articulation,inflection=args.inflection,auto_breath=False)
    run(args.label,args.first,args.last,o)
