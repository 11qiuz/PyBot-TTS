"""Stress-test sustained rises, falling fourth tones and third-tone valleys.

Use the actual front-end tones *after* sandhi. Compare the waveform to neutral,
without assuming every lexical third tone has two voiced limbs or that a rising
second tone must end above its start in every Mandarin phrase.
"""
from __future__ import annotations

import argparse
import numpy as np

from exp_20_pybot_larynx.expressive.acting import Options
from . import OUT
from .identity import cast,measure
from .tone_check import landmarks,risk,combine
from .measure import output_path,write_report

LINES = (
    "你说的是米，还是笔？","我想买一把小雨伞。","我们去找老李。","我要买五本书，三把锁。",
    "早上我去北海找你。","哪里有水？","这里有一只小鸟。","我想起了那座小岛。",
    "我把伞放在了门口。","你还有没有别的办法？","我想把这封信亲手交给你。",
    "你看那座桥，那条河，还有那片海。","我买的是纸，她买的是笔。","怎么又下雨？",
    "今天的天气真好！","天亮以后再往北走。","先别走，等一等。","你叫小马还是小李？",
    "我只要一瓶水。","去看看窗外的树。","那件事情你说过多少次了？","他告诉我一定要小心。",
)
MODES = ("happy","angry","fearful","aggrieved","restrained","cry","hush")


def study(actors,opts,label,lines=LINES,modes=MODES,*,export=False):
    rows,records = [],[]

    def take(actor,text,mode,voice,line):
        y,p = actor.render(text,mode=mode,options=opts)
        result = measure(y,p)
        if export:
            points = np.array([landmarks(s.split_fr,s.end_fr) for s in p.spans])
            idx = len(records)
            rel = f"{label}_pcm/{idx:04d}.npz"
            # Only synthetic audio. Store control and the short-window tracker
            # separately so that neither is available to the Praat path search.
            np.savez(output_path(OUT/rel),y=np.rint(y*32767).astype('<i2'),frames=points,
                     f0=p.ctrl.f0_hz[points],local=result.pitch)
            records.append(dict(voice=voice,line=line,mode=mode,lexical=result.lexical,pcm=rel))
        return result
    for j,actor in enumerate(actors):
        for i,text in enumerate(lines):
            base = take(actor,text,"neutral",j,i)
            for mode in modes:
                result = take(actor,text,mode,j,i)
                rows.extend(dict(r,voice=j,line=i,mode=mode) for r in risk(base,result))
        print(j+1,len(rows),flush=True)
    by_mood = {k:combine([r for r in rows if r["mode"]==k]) for k in modes}
    by_tone = {k:combine([r for r in rows if r["tone"]==k]) for k in range(1,5)}
    cases = [r for r in rows if r["reversal"] or r["flatten"] or r["dip_lost"]]
    write_report(label+".json",dict(settings=vars(opts),texts=lines,summary=combine(rows),
                                    by_mood=by_mood,by_tone=by_tone,risks=cases,records=records))
    print(combine(rows))
    for name,stats in by_mood.items():
        print(name,stats)
    return rows


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label",default="tonal_risk")
    ap.add_argument("--export",action="store_true")
    ap.add_argument("--no-landmarks",action="store_true")
    ap.add_argument("--renderer",default="flow")
    ap.add_argument("--articulation",default="off")
    ap.add_argument("--seed",type=int,default=191)
    args = ap.parse_args()
    opts = Options(renderer=args.renderer,inflection="context",articulation=args.articulation,
                   auto_breath=False,seed=args.seed,landmarks=not args.no_landmarks)
    study(cast(),opts,args.label,export=args.export)
