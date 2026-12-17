"""Single-gesture and inter-gesture dispersion, measured on rendered waves only."""
from __future__ import annotations
import argparse

from exp_20_pybot_larynx.expressive.acting import Actor, Options
from . import OUT
from .measure import write_wave, write_report
from .event_stats import quantiles
from .mav_stats import gesture


def run(voice, label, renderer, count=16):
    stats = {}
    for tag in ("大笑","叹气","抽泣","呜咽","抽气","喘气","轻笑","吸气","倒吸气","换气","呼气"):
        rows = []
        for seed in range(800,800+count):
            y,_ = voice.render(f"[{tag}]",options=Options(renderer=renderer,seed=seed))
            rows.append(gesture(y))
            if seed==800:
                write_wave(OUT/label/(tag+".wav"),y)
        stats[tag] = quantiles(rows)
        print(tag, {k:round(float(v[1]),2) for k,v in stats[tag].items()})
    write_report(label+"/events.json",dict(renderer=renderer,range=[800,800+count],quantiles=stats))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--renderer",choices=["pulse","v2","flow"],default="pulse")
    p.add_argument("--label",default="events_current")
    args = p.parse_args()
    run(Actor(),args.label,args.renderer)
