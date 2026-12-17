"""Effect of the speaking purpose with fixed text, actor and background affect.

No rating or semantic classifier is inferred. Estimate where the *output audio*
changed relative to a reference and compare the resulting movements after
removing overall pitch, speech rate and gain.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx.expressive.acting import Options
from .identity import cast
from .tone_check import combine,risk,landmarks
from .measure import db,frames,period_track,rms,write_report

TEXTS = ("你在那边等我。","你把那扇门关上。","你再等等我。","别把它放在这里。",
         "你先不要走。","你跟我一起过来。","明天早上再来一趟。","你就站在那里。",
         "你能不能再说一遍。","这件事不能告诉他。","你看着我。","你听我说完。")
ACTS = ("提醒","挽留","命令","试探","呼唤","安抚","示警","强撑")
FIELDS = ("level_db","log_ms","register_st","early_minus_late_db","rise_st")


@dataclass
class Read:
    lexical: tuple
    pitch: np.ndarray
    focus: int
    vals: np.ndarray


def read(y,p):
    points = p.timeline()
    nuclei = [i for i,b in enumerate(points) if b.get("nucleus",False)]
    if len(nuclei)>1 or any("event" in b for b in points):
        raise ValueError("One clause and one action required")
    hz,corr,_ = period_track(y,lo=69.,hi=480.)
    st = 12.*np.log2(hz/200.)
    st[corr<.6] = np.nan
    amp = gaussian_filter1d(db(rms(frames(y,480),1)),1.)
    lex,scores,traces = [],[],[]
    for s in p.spans:
        lex.append((s.hanzi,s.onset,s.final,s.tone))
        n = s.end_fr-s.split_fr
        idx = landmarks(s.split_fr,s.end_fr)
        f0 = st[idx]
        v = f0[np.isfinite(f0)]
        h = np.median(v) if len(v)>=6 else np.nan
        level = amp[idx]
        traces.append(f0)
        scores.append((np.mean(level),np.log(n*5.),h,np.mean(level[:4])-np.mean(level[-4:]),
                       np.mean(f0[-2:])-np.mean(f0[:2])))
    return Read(tuple(lex),np.asarray(traces),nuclei[0] if nuclei else -1,np.asarray(scores))


def relative(ref,r):
    x = r.vals-ref.vals
    def delta(col):
        keep = np.isfinite(col)
        return col-np.mean(col[keep]) if keep.any() else col
    x[:,:3] = np.stack([delta(z) for z in x[:,:3].T],axis=1)
    return x


def probe(actors,options,affect,label,texts=TEXTS,acts=ACTS):
    all_rows = []
    profiles = []
    for voice,actor in enumerate(actors):
        for i,text in enumerate(texts):
            def take(tag):
                return read(*actor.render(f"[{affect}{tag}]{text}",options=options))
            ref = take("")
            group = []
            for act in acts:
                r = take("，"+act)
                tone = risk(ref,r)
                x = relative(ref,r)
                j = r.focus
                if j<0 or j>=len(x):
                    raise ValueError("Missing action")
                group.append(x)
                all_rows.append(dict(voice=voice,line=i,act=act,index=j,char=r.lexical[j][0],
                        level_peak=int(np.argmax(x[:,0])==j),hold_peak=int(np.argmax(x[:,1])==j),
                        local=x[j],tail=x[-1],tone=tone))
            profiles.append(np.stack(group))
        print("voice",voice+1,flush=True)
    def summary(rows):
        local = np.nanmedian(np.stack([r["local"] for r in rows]),axis=0)
        end = np.nanmedian(np.stack([r["tail"] for r in rows]),axis=0)
        return {"n":len(rows),"level_peak":sum(r["level_peak"] for r in rows),
                "hold_peak":sum(r["hold_peak"] for r in rows),
                "local":[float(v) if np.isfinite(v) else None for v in local],
                "end":[float(v) if np.isfinite(v) else None for v in end],
                "tone":combine([v for r in rows for v in r["tone"]])}
    summary_by_act = {act:summary([r for r in all_rows if r["act"]==act]) for act in acts}
    # RMS separation of relative profiles, across all syllables of a line,
    # computed within speaker and text before the median is taken.
    ds = []
    for profile in profiles:
        diff = profile[:,None]-profile[None,:]
        ds.append(np.sqrt(np.nanmean(diff**2,axis=2)))
    report = dict(affect=affect,options=vars(options),texts=texts,acts=acts,fields=FIELDS,
                  profile_distance=np.nanmedian(ds,axis=0),overall=summary(all_rows),results=summary_by_act,
                  centers=[(r["act"],r["line"],r["index"],r["char"]) for r in all_rows if r["voice"]==0])
    write_report(label+".json",report)
    for act,rec in summary_by_act.items():
        print(act,rec["level_peak"],rec["hold_peak"],np.round(rec["local"],2),np.round(rec["end"][:3],2))
    print(report["overall"]["tone"])
    return report


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label",default="E15_actions")
    ap.add_argument("--affect",default="中性")
    opt = ap.parse_args()
    settings = Options(renderer="flow",inflection="context",articulation="full",
                       auto_breath=False,headroom_db=7.,seed=109)
    probe(cast(),settings,opt.affect,opt.label)
