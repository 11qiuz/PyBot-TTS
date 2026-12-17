"""TRAIN-only paired diagnostics for within-speaker Mandarin articulation.

All signal paths use a common DSP tracker. Never estimate opinion scores from it.
Keep the diagnostic split and the adaptation split disjoint even within TRAIN.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import argparse
import re

import numpy as np

from exp_20_pybot_larynx.acoustics.knowledge import normalize_of, load_v15_index_cached
from exp_20_pybot_larynx.arbiter import classify_onset_manner
from exp_20_pybot_larynx.expressive.acting import Actor, Options
from .measure import write_report
from .voice_stats import group_ids, record, tracks

GRID = np.linspace(.025,.975,20)


@dataclass(frozen=True)
class Match:
    key: str
    text: str
    tokens: list
    wave: np.ndarray


def aligned(idx,ids):
    """Filter on transcription alone. Do not select by acoustic similarity."""
    for uid in ids:
        meta = idx["train_utt_metas"][uid]
        text = meta["text"]
        if (not re.fullmatch(r"[\u4e00-\u9fff…，、：—]+[。！？]?",text)
                or meta["n_syllables"]<6):
            continue
        y,tokens = record(uid,idx)
        if (len(tokens)!=meta["n_syllables"] or
                "".join(t.hanzi for t in tokens)!=re.sub(r"[^\u4e00-\u9fff]","",text)):
            continue
        yield Match(uid,text,tokens,y)


def resample(obs,start,end):
    x = GRID*(end-start-1)+start
    return np.stack([np.interp(x,np.arange(len(obs)),row) for row in obs.T],axis=1)


def token_stats(track,start,split,end):
    """Common measurements for a matched rime and its entrance."""
    x = resample(track,split,end)
    mid = x[3:16]
    clean = (mid[:,6]>.65)&(abs(mid[:,0])<12.5)
    voice = mid[clean]
    if len(voice)<6:
        return None
    f0,amp = np.median(voice[:,:2],axis=0)
    entry = np.percentile(track[max(0,start-3):min(split+4,end),1],12.)
    turn = np.diff(voice[:,0],n=2)
    turn = turn[np.abs(turn)<2.]
    return {
        "duration_ms":(end-start)*5.,"onset_ms":(split-start)*5.,"rime_ms":(end-split)*5.,
        "f0_st":f0,"span_st":np.ptp(np.percentile(voice[:,0],[10,90])),
        "curve_st":np.median(np.abs(turn)) if len(turn) else np.nan,
        "level_db":amp,"level_span_db":np.ptp(np.percentile(mid[:,1],[10,90])),
        "attack_db":x[1:3,1].mean()-amp,"release_db":x[-3:-1,1].mean()-amp,
        "valley_db":entry-amp,
        "corr":np.median(mid[:,6]), "hi_corr":np.median(mid[:,7]),
        "mid":np.median(mid[:,2]),"presence":np.median(mid[:,3]),"high":np.median(mid[:,4]),
        "height":np.percentile(mid[:,1],90),
        "peak_pos":float(GRID[3+np.argmax(mid[:,1])]),
    }


def rows(obs,tokens,spans):
    for i,(t,s) in enumerate(zip(tokens,spans)):
        if (s.hanzi!=t.hanzi or s.tone!=t.tone or normalize_of(t.onset,t.final)!=(s.onset,s.final)
                or min(s.end_fr-s.split_fr,t.end_fr-t.start_fr-t.split_fr)<10):
            continue
        pair = (token_stats(obs[0],t.start_fr,t.start_fr+t.split_fr,t.end_fr),
                token_stats(obs[1],s.start_fr,s.split_fr,s.end_fr))
        if any(d is None for d in pair):
            continue
        yield i, pair


def combine(data):
    out = {}
    if not data:
        return out
    for k in data[0][0]:
        m = np.array([[x[k] for x in pair] for pair in data])
        m = m[np.isfinite(m).all(axis=1)]
        if len(m):
            out[k] = {"n":len(m),"p10_50_90":np.percentile(m,[10,50,90],axis=0).T.round(3),
                      "mae":round(float(np.mean(abs(m[:,0]-m[:,1]))),4)}
    return out


def diagnose(actor,opts,ids,label):
    idx = load_v15_index_cached()
    groups = defaultdict(list)
    summary = []
    for match in aligned(idx,ids):
        y,p = actor.render(match.text,mode="neutral",options=opts)
        spans = p.spans
        if len(spans)!=len(match.tokens):
            raise ValueError(match.key)
        tracks_ = tracks(match.wave),tracks(y)
        taken = list(rows(tracks_,match.tokens,spans))
        if len(taken)<4:
            continue
        summary.append({"uid":match.key,"n":len(spans),"matched":len(taken)})
        levels = np.median([[x["level_db"] for x in a] for _,a in taken],axis=0)
        prior = None
        for j,pair in taken:
            token = match.tokens[j]
            s = spans[j]
            for x,l in zip(pair,levels):
                x["rel_level_db"] = x["level_db"]-l
            groups["all"].append(pair)
            groups["tone"+str(s.tone)].append(pair)
            if token.prosodic_break>=3 and s.prosodic_break>=3:
                groups["boundary"].append(pair)
            elif token.prosodic_break<2 and s.prosodic_break<2:
                groups["continuous"].append(pair)
            if j and prior and j==prior[0]+1 and not match.tokens[j-1].pause_after_ms and not spans[j-1].pause_after_ms:
                style = classify_onset_manner(s.onset) if s.onset else "vowel"
                jumps = tuple({k:abs(d[k]-e[k]) for k in ("level_db","f0_st","duration_ms","high","mid")}
                              for d,e in zip(pair,prior[1]))
                groups["adjacent"].append(jumps)
                groups["entry_"+style].append(pair)
            prior = j,pair
    stats = {k:combine(v) for k,v in groups.items()}
    report = {"pairs":["recorded","synthesized"],"ids":summary,"stats":stats,"settings":vars(opts)}
    write_report(label+".json", report)
    print(len(summary),"texts",sum(row["matched"] for row in summary),"matched of",sum(row["n"] for row in summary))
    for group in ("all","adjacent"):
        for k,v in stats[group].items():
            print(group,k,*np.asarray(v["p10_50_90"]).tolist())
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label",default="cadence")
    parser.add_argument("--renderer",choices=("v2","pulse","flow"),default="v2")
    parser.add_argument("--validation",action="store_true")
    parser.add_argument("--calibrate",action="store_true")
    parser.add_argument("--inflection",choices=["off","expand","context"],default="off")
    args = parser.parse_args()
    sample = group_ids()[32:80] if args.validation else group_ids()[:32]
    diagnose(Actor(),Options(renderer=args.renderer,auto_breath=False,calibration=args.calibrate,inflection=args.inflection),sample,args.label)
