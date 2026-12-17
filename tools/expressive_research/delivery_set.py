"""Short Mandarin clauses with the same role and literal content in every condition."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.expressive.acting import Actor,Options
from . import OUT
from .measure import output_path,period_track,write_report

LINES = (
    "我听见你说了。","你今天回来吗？","她早就知道了。","他们还在楼下。","我一直在等你。",
    "你看看这个吧。","他一直没有走。","你把灯关上吧。","我知道你会来。","她记得这件事。",
    "我终于找到你了。","我们一起回去吧。",
)
BASE = ("neutral","happy","excited","angry","surprised","fearful","sad","gentle",
        "restrained","cry","hush","tense")
EXTRA = ("aggrieved","disgust")


def generate(actor,options,label,modes):
    samples = {}
    rows = []
    for i,text in enumerate(LINES):
        for mode in modes:
            y,p = actor.render(text,mode=mode,options=options)
            key = f"{i:02}_{mode}"
            samples[key] = np.rint(32767.*y).astype("<i2")
            pitch,ac,_ = period_track(y,lo=75.,hi=450.)
            core = ac>.60
            ctrl = p.ctrl
            rows.append({"key":key,"i":i,"mode":mode,"peak":float(np.max(abs(y))),
                         "trim":p.output_gain,"wave_hz":float(np.mean(pitch[core])),
                         "median_ac":float(np.median(ac[ctrl.voiced])),
                         "mean_ctrl":float(np.mean(ctrl.f0_hz[ctrl.voiced])),
                         "voiced":float(np.mean(ctrl.voiced))})
        if (i+1)%4==0:
            print(i+1,flush=True)
    path = output_path(OUT/label/"waveforms.npz")
    np.savez(path,**samples)
    write_report(label+"/metadata.json",{"sr":SR,"text":LINES,"settings":asdict(options),"rows":rows})


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label",default="short_set")
    ap.add_argument("--renderer",default="v2")
    ap.add_argument("--inflection",default="off")
    ap.add_argument("--extra",action="store_true")
    args = ap.parse_args()
    generate(Actor(),Options(renderer=args.renderer,inflection=args.inflection,
                              seed=2034,auto_breath=False),args.label,BASE+EXTRA if args.extra else BASE)
