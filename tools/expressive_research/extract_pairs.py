"""Estimate the mismatch of the neutral renderer and the same voice's TRAIN data.

Electronic and recorded speech are measured identically. No audio, spectral
envelopes, pronunciation prototypes, labels or paths are stored in the work files.
"""
from __future__ import annotations

import argparse
import numpy as np

from exp_20_pybot_larynx.acoustics.knowledge import load_v15_index_cached, normalize_of
from exp_20_pybot_larynx.acoustics.knowledge_stage7 import DEFAULT_UV_LEVEL_BOOST_DB_S7
from exp_20_pybot_larynx.arbiter import classify_onset_manner, classify_final_group
from exp_20_pybot_larynx.expressive.acting import Stage7Voice, parse_script
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from .cadence import aligned
from .measure import output_path
from .voice_stats import group_ids, tracks
from . import OUT


GRID = np.array([.05,.12,.24,.37,.50,.63,.76,.88,.95])


def sample(tr,start,end):
    x = start+(end-start-1)*GRID
    # A three-frame robust window suppresses pulse phase and residual jitter.
    i = np.clip(x.round().astype(int)[:,None]+np.arange(-1,2),start,end-1)
    w = np.median(tr[i],axis=1)
    w[(w[:,6]<.66)|(abs(w[:,0])>12.),0] = np.nan
    return w


def collect(voice,match):
    line, = parse_script(match.text)
    base = voice.plan(line)
    y = synthesize_larynx_v2(base.ctrl,coherent_phasor=voice.phase,
                           uv_level_boost_db=DEFAULT_UV_LEVEL_BOOST_DB_S7,seed=800)
    human, synth = tracks(match.wave),tracks(y)
    spans = base.spans
    for i,(s,t,unit) in enumerate(zip(spans,match.tokens,base.units)):
        boundary = s.prosodic_break>=3
        if (t.hanzi!=s.hanzi or s.tone!=t.tone or normalize_of(t.onset,t.final)!=(s.onset,s.final)
                or (t.prosodic_break>=3)!=boundary or t.quality_penalty>.45
                or min(t.end_fr-t.start_fr-t.split_fr,s.end_fr-s.split_fr)<10):
            continue
        r = sample(human,t.start_fr+t.split_fr,t.end_fr)
        z = sample(synth,s.split_fr,s.end_fr)
        if np.isfinite(r[2:-2,0]).sum()<3 or np.isfinite(z[2:-2,0]).sum()<3:
            continue
        def on(s):
            return classify_onset_manner(s.onset) if s.onset else "vowel"
        start = i==0 or spans[i-1].prosodic_break>=3
        tag = (str(s.tone), str(int(boundary)), on(s),
               on(spans[i+1]) if not boundary and i+1<len(spans) else "sil",
               str(int(start)),str(classify_final_group(s.final)),s.final,
               str(int(unit.get("is_func_word",False))),
               str(int(unit.get("is_word_final",False))),
               str(0 if start else spans[i-1].tone),
               str(0 if boundary or i+1==len(spans) else spans[i+1].tone))
        times = ((t.split_fr,t.end_fr-t.start_fr-t.split_fr),
                 (s.split_fr-s.start_fr,s.end_fr-s.split_fr))
        yield (match.key,tag,times,np.stack((r,z)))


def run(first,last,step=80):
    if first<80 or not 1<=step<=1000:
        raise ValueError("Do not touch the diagnostic partition")
    data = load_v15_index_cached()
    ids = group_ids()
    voice = Stage7Voice.load()
    for a in range(first,last,step):
        b = min(last,a+step)
        path = output_path(OUT/"pairs"/f"{a:04}_{b:04}.npz")
        if path.is_file():
            print("present",path.name,flush=True)
            continue
        recs = [row for match in aligned(data,ids[a:b]) for row in collect(voice,match)]
        uid,tag,times,feat = map(np.array,zip(*recs))
        np.savez(path,uid=uid,tag=tag,times=times.astype(np.int16),
                 feat=feat.astype(np.float32),grid=GRID)
        print(a,b,len(set(uid)),len(recs),path.name,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--first",type=int,default=80)
    p.add_argument("--last",type=int,default=720)
    args = p.parse_args()
    run(args.first,args.last)
