"""Speaker and articulation drift checks on emitted audio, without a voice encoder.

This is a coarse discrimination between two known native voices. It neither measures
listener identity nor recognizes speech. Use front-end boundaries for alignment only.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import numpy as np
from scipy.fft import rfft

from exp_20_pybot_larynx.acoustics.knowledge_stage7 import (
    AcousticKnowledgeStage7,STAGE7_MALE_KNOWLEDGE_PATH,
)
from exp_20_pybot_larynx.expressive.acting import Actor,Options,Stage7Voice
from .compare import FILTER,REMOVE_TILT,DEV,CHECK
from .tone_check import landmarks,trend
from .measure import frames,period_track,rms,write_report


MODES = ("neutral","happy","excited","surprised","angry","fearful","sad","aggrieved","restrained",
         "cry","gentle","hush","whisper")


def cast():
    return (Actor(),Actor(Stage7Voice(AcousticKnowledgeStage7.load(STAGE7_MALE_KNOWLEDGE_PATH))))


@dataclass
class Reading:
    spectrum: np.ndarray
    average: np.ndarray
    lexical: tuple
    onset: np.ndarray
    pitch: np.ndarray
    tone: np.ndarray


def measure(y,perf):
    p,ac,_ = period_track(y,lo=69.,hi=480.)
    f0 = 12.*np.log2(p/200.)
    f0[ac<.6] = np.nan
    power = abs(rfft(frames(y)*np.hanning(720),n=1024,axis=1))**2
    smooth = power@FILTER
    def shape(i):
        x = 10.*np.log10(np.maximum(1e-13,smooth[i].mean(axis=0)))
        return x@REMOVE_TILT
    regions,attacks,curves,pron,tones = [],[],[],[],[]
    for s in perf.spans:
        a,h,z = s.start_fr,s.split_fr,s.end_fr
        i = landmarks(h,z)
        regions.append(np.r_[shape(i[:5]),shape(i[-5:])])
        if h-a>=6 and s.onset:
            q = np.rint(np.linspace(.20,.71,5)*(h-a-1)+a).astype(int)
            attacks.append(shape(q))
        else:
            attacks.append(np.full(FILTER.shape[1],np.nan))
        curves.append(f0[i])
        pron.append((s.hanzi,s.onset,s.final,s.tone))
        tones.append(s.tone)
    regions = np.asarray(regions)
    return Reading(regions,regions.mean(axis=0),tuple(pron),np.asarray(attacks),np.array(curves),np.array(tones))


def paired(original,other,take,whisper):
    if original.lexical!=take.lexical or len(other.lexical)!=len(take.lexical):
        raise ValueError("Pronunciation alignment changed")
    # Compare to *both* same-text, neutral anchors. An apparent hit alone may
    # merely mean that these two speakers are easy to tell apart.
    dist = rms(original.spectrum-take.spectrum,axis=1)
    foil = rms(other.spectrum-take.spectrum,axis=1)
    template = rms(take.spectrum[:,None]-original.spectrum[None,:],axis=2)
    final = np.array([a[2] for a in original.lexical])
    nearest = np.argmin(template,axis=1)
    attack = rms(take.onset-original.onset,axis=1)
    known = np.isfinite(attack)
    a,dip = trend(original.pitch)
    b,bend = trend(take.pitch)
    lexical = (original.tone>=1)&(original.tone<=4)
    eligible = np.isfinite(a)&(abs(a)>1.)&lexical
    ok = eligible&np.isfinite(b)&(not whisper)
    turning = (original.tone==3)&(dip>1.)&np.isfinite(bend)&(not whisper)
    return {"n":len(dist),"nearer_same_voice":int((dist<foil).sum()),
            "spectrum_db":np.median(dist),"foil_db":np.median(foil),
            "same_final_nearest":int((final[nearest]==final).sum()),
            "attack_db":np.median(attack[known]) if np.any(known) else None,
            "attack_count":int(known.sum()),"tones_reference":int(eligible.sum()),
            "tones_measured":int(ok.sum()),"reversed":int((ok&(a*b<=0)).sum()),
            "flattened":int((ok&(abs(b)<.5*abs(a))).sum()),
            "dips":int(turning.sum()),"dips_lost":int((turning&(bend<=0.)).sum())}


def pack(rows):
    result = {}
    for k in rows[0]:
        values = [r[k] for r in rows if r[k] is not None]
        if k.endswith("_db") or k=="cross_margin":
            result[k] = float(np.median(values)) if values else None
        else:
            result[k] = int(sum(values))
    return result


def run(actors,lines,modes,opts,label):
    if len(actors)!=2 or len(lines)<2:
        raise ValueError("Two voices and more than one text are required")
    samples = {}
    for i,text in enumerate(lines):
        for v,actor in enumerate(actors):
            for mode in modes:
                y,p = actor.render(text,mode=mode,options=opts)
                samples[v,i,mode] = measure(y,p)
        print(i+1,flush=True)
    summary = {}
    for mode in modes:
        rows = []
        for i in range(len(lines)):
            templates = np.stack([np.mean([samples[v,j,"neutral"].average for j in range(len(lines)) if i!=j],
                                         axis=0) for v in (0,1)])
            for v in (0,1):
                take = samples[v,i,mode]
                row = paired(samples[v,i,"neutral"],samples[1-v,i,"neutral"],take,mode=="whisper")
                d = rms(templates-take.average,axis=1)
                row["cross_correct"] = int(d[v]<d[1-v])
                row["cross_total"] = 1
                row["cross_margin"] = float(d[1-v]-d[v])
                rows.append(row)
        summary[mode] = {"both":pack(rows),"default":pack(rows[::2]),"low":pack(rows[1::2]),"rows":rows}
        a = summary[mode]["both"]
        print(mode,a["cross_correct"],"/",len(rows),a["nearer_same_voice"],a["same_final_nearest"],
              "/",a["n"],round(a["spectrum_db"],3),round(a["foil_db"],3),a["reversed"],
              a["flattened"],"/",a["tones_measured"],a["dips_lost"],"/",a["dips"])
    write_report(label+".json",{"voices":["Stage7 female","Stage7 male"],"settings":vars(opts),"lines":lines,
                 "protocol":"Neutral references; mean-centered, tilt-removed 19-band spectra at two rime positions",
                 "modes":summary})
    return summary


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--renderer",default="flow")
    ap.add_argument("--inflection",default="context")
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--label",default="identity")
    args = ap.parse_args()
    o = Options(renderer=args.renderer,inflection=args.inflection,auto_breath=False,seed=1927)
    run(cast(),CHECK if args.check else DEV,MODES,o,args.label)
