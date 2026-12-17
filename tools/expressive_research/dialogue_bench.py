"""Counterfactual one-turn QA. Compare the same audio region with a different preceding question."""
from __future__ import annotations

import argparse
import numpy as np

from exp_20_pybot_larynx import HOP
from exp_20_pybot_larynx.expressive.acting import Conversation, Actor, Options, Turn
from . import OUT
from .measure import summary, write_report, write_wave
from .compare import features

REACTIONS = (
    "今天轮到你了吗？","你听到外面的脚步声了吗？","我没事……真的。",
    "我们赢了！","已经安全了。","[生气]你到底听懂了没有！"
)
# Spans are literal, independently annotated answers, NOT computed from Reply.cue.
EXCHANGES = (
    ("小林明天去上海。",(("谁明天去上海？","小林"),("小林什么时候去上海？","明天"),("小林明天去哪儿？","上海"))),
    ("他们晚上去看电影。",(("谁晚上去看电影？","他们"),("他们什么时候去看电影？","晚上"),("他们晚上去看什么？","电影"))),
    ("爸爸后天回北京。",(("谁后天回北京？","爸爸"),("爸爸什么时候回北京？","后天"),("爸爸后天回哪儿？","北京"))),
    ("我今天要买苹果。",(("谁今天要买苹果？","我"),("我什么时候要买苹果？","今天"),("我今天要买什么？","苹果"))),
    ("姐姐周末去公司。",(("周末谁去公司？","姐姐"),("姐姐什么时候去公司？","周末"),("姐姐周末去哪儿？","公司"))),
    ("小王中午吃面条。",(("谁中午吃面条？","小王"),("小王什么时候吃面条？","中午"),("小王中午吃什么？","面条"))),
    ("老师昨天到了学校。",(("昨天谁到了学校？","老师"),("老师哪天到了学校？","昨天"),("老师昨天到了哪里？","学校"))),
    ("妈妈早上去了公园。",(("谁早上去了公园？","妈妈"),("妈妈什么时候去了公园？","早上"),("妈妈早上去了哪儿？","公园"))),
)


def run(actor,opts,label):
    scene = Conversation({"甲":actor,"乙":actor},options=opts)
    def take(prompt,answer):
        p = scene.plan_turn(Turn("甲",prompt))
        audio,t = scene.render_turn(Turn("乙",answer),p.state)
        return audio[t.gap_fr*HOP:],t

    brief = []
    for i,q in enumerate(REACTIONS):
        y,t = take(q,"嗯。")
        row = summary(y,t.performance.ctrl)
        brief.append({"prompt":q,"kind":t.reply.kind,"gap_ms":5*t.gap_fr,"audio":row})
        write_wave(OUT/label/f"response_{i}.wav",y)
    scores = []
    for g,(s,cases) in enumerate(EXCHANGES):
        measures = []
        timelines = []
        for j,(q,word) in enumerate(cases):
            y,t = take(q,s)
            p = t.performance
            if "".join(span.hanzi for span in p.spans)!=s.rstrip("。"):
                raise ValueError(s)
            _,wave,_,_,level,dur = features(p.ctrl,p.spans,y)
            st = np.asarray([np.median(w[np.isfinite(w)]) if np.isfinite(w).sum()>=5 else np.nan for w in wave])
            measures.append(np.column_stack((st,level,5*dur)))
            timelines.append(t.timeline())
            if g==0:
                write_wave(OUT/label/f"focus_{j}.wav",y)
        for j,(q,word) in enumerate(cases):
            start = s.index(word)
            idx = slice(start,start+len(word))
            relative = measures[j]-np.mean([m for k,m in enumerate(measures) if k!=j],axis=0)
            pitch,level,duration = relative[idx].mean(axis=0)
            focus = [k for k,x in enumerate(timelines[j]["items"]) if x.get("focus")]
            scores.append({"question":q,"answer":s,"new":word,
                           "focus_in_answer":bool(len(focus)==1 and start<=focus[0]<start+len(word)),
                           "focus":focus,"pitch_st":pitch if np.isfinite(pitch) else None,
                           "level_db":level,"ms_per_syllable":duration})
    out = {"settings":vars(opts),"conditions":"same role, answer and seed, different preceding question",
           "replies":brief,"contrast":scores}
    write_report(label+"/dialogue.json",out)
    print("focus within annotated answer",sum(s["focus_in_answer"] for s in scores),"/",len(scores))
    for k in ("pitch_st","level_db","ms_per_syllable"):
        a = np.array([x[k] for x in scores if x[k] is not None])
        print(k,len(a),"measured",sum(a>0),"positive",np.round(np.percentile(a,[10,50,90]),3))
    for r in brief:
        a = r["audio"]
        print(r["kind"],r["gap_ms"],round(a["seconds"]*1000),a["wave_f0"],a["core_level_db"])
    return out


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label",default="dialogue")
    ap.add_argument("--renderer",choices=("v2","pulse","flow"),default="v2")
    args = ap.parse_args()
    run(Actor(),Options(renderer=args.renderer,seed=2029),args.label)
