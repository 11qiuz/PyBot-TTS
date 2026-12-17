"""Same-text performance diagnostics. All uncertainty is at text level, never frames."""
from __future__ import annotations

import argparse
import re
from copy import deepcopy
from dataclasses import replace

import numpy as np
from scipy.fft import rfft

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.expressive import apply_emotion_to_zh_prosody, parse_expressive_text
from exp_20_pybot_larynx.expressive.acting import Actor, Options, parse_script
from . import OUT
from .baseline import ANCHOR, MODES, Baseline
from .measure import db, frames, period_track, rms, summary, write_report, write_wave

DEV = (
    ANCHOR,
    "我一直在这里等你回来。",
    "你把门关上，过来坐一会儿。",
    "我只是想再听你说一遍。",
    "等一下，你手里的东西是什么？",
    "我看见你了，你听得见我吗？",
    "原来你真的还记得那天的事情。",
    "窗外的小鸟已经飞走了。",
)
CHECK = (
    "你说的那个人今天来了。",
    "再往前走两步，就能看见了。",
    "他们怎么知道我还在这里？",
    "我把钥匙放在桌上了。",
    "今天早上我在门口看见了她。",
    "这件事你还没有告诉他吗？",
    "那个时候，你也在想我吗？",
    "现在我们终于可以回家了。",
)
F = np.arange(513)*SR/1024
CENTERS = np.geomspace(350,3950,19)
FILTER = np.exp(-.5*((F[:,None]-CENTERS)/(.090*CENTERS+98))**2)
FILTER /= FILTER.sum(axis=0)
Q = np.column_stack((np.ones(len(CENTERS)),np.log(CENTERS)))
REMOVE_TILT = np.eye(len(CENTERS))-Q@np.linalg.pinv(Q)


def old_spans(text, mood, base, ctrl, opts):
    part, = parse_expressive_text(text,emotion_mode=mood,emotion_intensity=opts.intensity,
                                     stability=opts.stability,auto_breath=False)
    pro,_ = apply_emotion_to_zh_prosody({"units":deepcopy(base.units)}, part,
                                         stability=opts.stability, seed=opts.seed)
    spans,cursor = [],0
    for s,u in zip(base.spans,pro["units"]):
        length = int(round(u["duration_ms"]/5))
        on = (max(1,min(length-2,round(u["onset_ms"]/5))) if s.onset else 0)
        spans.append(replace(s,start_fr=cursor,split_fr=cursor+on,end_fr=cursor+length))
        cursor += length
        if u["pause_after_ms"]>=20:
            cursor += round(u["pause_after_ms"]/5)
    assert spans[-1].end_fr==len(ctrl.voiced)
    return spans


def features(ctrl,spans,y):
    """Compare only syllable interiors, using no alignment to an external recording."""
    f0, ac, _ = period_track(y)
    lvl = db(rms(frames(y,480),axis=1))
    spec = np.abs(rfft(frames(y)*np.hanning(720),n=1024,axis=1))**2
    tract = np.exp(2*ctrl.log_env)
    curves, observed, shape, wave, level, dur = [],[],[],[],[],[]
    for s in spans:
        a,z = s.split_fr,s.end_fr
        # Use the same normalized positions for each condition, including whispers.
        x = np.linspace(.17,.76,9)*(z-a-1)+a
        i = x.round().astype(int)
        curves.append(12*np.log2(np.maximum(ctrl.f0_hz[i],1.)/240.))
        observed.append(np.where(ac[i]>.58,12*np.log2(f0[i]/240.),np.nan))
        shape.append(10*np.log10(np.maximum(1e-16,tract[i].mean(axis=0)@FILTER))@REMOVE_TILT)
        wave.append(10*np.log10(np.maximum(1e-16,spec[i].mean(axis=0)@FILTER))@REMOVE_TILT)
        level.append(np.median(lvl[i]))
        dur.append(z-s.start_fr)
    return tuple(map(np.asarray,(curves,observed,shape,wave,level,dur)))


def shift(reference, result, spans, whisper):
    base,orig,shape0,wave0,lvl0,dur0 = reference
    f0,wave,shape,wave_shape,lvl,dur = result
    valid = np.array([s.tone in (1,2,3,4) for s in spans])
    def edges(st):
        return np.median(st[:,-2:],axis=1)-np.median(st[:,:2],axis=1)
    a,b = edges(base),edges(f0)
    take = valid & (abs(a)>1.) & (base.min(axis=1)>-20.) & (f0.min(axis=1)>-20.)
    ow,rw = edges(orig),edges(wave)
    traced = take & np.isfinite(ow) & np.isfinite(rw) & (abs(ow)>1.) & (ow*a>0)
    out = {"control_comparable":int(take.sum()), "control_reversals":int(((a*b<=0)&take).sum()),
           "wave_comparable":int(traced.sum()), "wave_reversals":int(((ow*rw<=0)&traced).sum()),
           "n_syllables":len(spans),"wave_nuclei_measured":int((np.isfinite(ow)&np.isfinite(rw)).sum()),
           "level_shift":float(np.median(lvl-lvl0)),
           "local_gain_sd":float(np.std(lvl-lvl0)), "local_lndur_sd":float(np.std(np.log(dur/dur0))),
           "tract_shape_db":float(np.median(rms(shape-shape0,axis=1))),
           "wave_shape_db":float(np.median(rms(wave_shape-wave0,axis=1)))}
    if not whisper:
        full = (base.min(axis=1)>-20.)&(f0.min(axis=1)>-20.)
        if full.sum()>=3:
            a = base[full].mean(axis=1)
            b = f0[full].mean(axis=1)
            out["nonaffine_st"] = float(rms(b-np.polyval(np.polyfit(a,b,1),a)))
            diff = (f0-base)[full]
            out["tone_residual_st"] = float(np.median(rms(diff-diff.mean(axis=1,keepdims=True),axis=1)))
        out["n_retained"] = int(full.sum())
    return out


def combine(rows):
    mean_keys = ("seconds","core_level_db","level_shift","local_gain_sd","local_lndur_sd",
                 "tract_shape_db","wave_shape_db","core_ac","core_high_ac","high_db",
                 "nonaffine_st","tone_residual_st","core_periodic_ratio","f0_step_p99",
                 "own_wave_shape_db","own_tract_shape_db","own_nonaffine_st",
                 "own_local_gain_sd","own_local_lndur_sd","own_level_shift")
    sums = ("control_comparable","control_reversals","wave_comparable","wave_reversals",
            "n_syllables","wave_nuclei_measured","own_control_comparable","own_control_reversals",
            "own_wave_comparable","own_wave_reversals","trimmed")
    result = {k:round(float(np.mean([r[k] for r in rows])),4) for k in mean_keys if k in rows[0]}
    result.update({k:sum(r[k] for r in rows) for k in sums})
    result["peak"] = round(max(r["peak"] for r in rows),4)
    return result


def assess(actor, label="trial", *, texts=DEV, modes=MODES, opts=None, keep=1, with_old=True):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}",label) or label=="E0":
        raise ValueError("Use a new local comparison label")
    opts = opts or Options(auto_breath=False,intensity=.85)
    old = Baseline(actor.voice.kb,actor.voice.phase)
    rows = []
    for j,text in enumerate(texts):
        line, = parse_script(text)
        base = actor.voice.plan(line,repair=False)
        repaired = actor.voice.plan(line)
        if [(s.onset,s.final,s.tone) for s in base.spans] != [(s.onset,s.final,s.tone) for s in repaired.spans]:
            raise ValueError(f"Different G2P on {text}, exclude from matched protocol")
        ref_y,ref_meta = old(text,"neutral",opts.seed,opts.intensity)
        ref_ctrl = ref_meta["ctrl"]
        ref_spans = old_spans(text,"neutral",base,ref_ctrl,opts)
        ref = features(ref_ctrl,ref_spans,ref_y)
        own_y,own_actor = actor.render(text,mode="neutral",options=opts)
        own_ref = features(own_actor.ctrl,own_actor.spans,own_y)
        for mode in modes:
            for engine in (("E0",label) if with_old else (label,)):
                if engine=="E0":
                    y,meta = old(text,mode,opts.seed,opts.intensity)
                    c = meta["ctrl"]
                    spans = old_spans(text,mode,base,c,opts)
                    mask = c.voiced
                else:
                    y,p = (own_y,own_actor) if mode=="neutral" else actor.render(text,mode=mode,options=opts)
                    c = p.ctrl
                    spans = p.spans
                    delivery, = p.deliveries
                    mask = delivery.motion.neutral.voiced
                    if delivery.base.medoids!=base.medoids:
                        raise AssertionError("Changed pronunciation prototype")
                assert len(y)==len(mask)*HOP and len(spans)==len(ref_spans)
                assert np.array_equal(c.f0_hz>0,c.voiced)
                r = summary(y,c,mask)
                result = features(c,spans,y)
                step = np.abs(np.diff(12*np.log2(np.maximum(1.,c.f0_hz))))
                step = step[c.voiced[1:] & c.voiced[:-1]]
                r["f0_step_p99"] = float(np.percentile(step,99)) if len(step) else 0.
                r.update(shift(ref,result,spans,mode=="whisper"))
                own = shift(ref if engine=="E0" else own_ref,result,spans,mode=="whisper")
                r.update({"own_"+k:v for k,v in own.items()})
                r.update(text_id=j,mode=mode,engine=engine,
                         raw_peak=(r["peak"] if engine=="E0" else p.raw_peak),
                         trimmed=int(engine!="E0" and p.output_gain<1.))
                rows.append(r)
                if j<keep and engine!= "E0":
                    write_wave(OUT/label/f"{j:02d}_{mode}.wav",y,min(.85,.95/r["peak"]))
        print(j+1,len(rows),"renders",flush=True)
    agg = {f"{engine}/{mode}":combine([r for r in rows if r["engine"]==engine and r["mode"]==mode])
           for engine in (("E0",label) if with_old else (label,)) for mode in modes}
    write_report(label+".json",{"texts":texts,"settings":vars(opts),"summary":agg,"rows":rows})
    for k,r in agg.items():
        print(k," ".join(f"{m}={r[m]}" for m in
            ("tract_shape_db","wave_shape_db","local_gain_sd","nonaffine_st","wave_reversals",
             "wave_comparable","f0_step_p99","peak") if m in r))
    return agg


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label",default="trial")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--candidate-only",action="store_true")
    parser.add_argument("--renderer",choices=["v2","pulse","flow"],default="v2")
    parser.add_argument("--keep",type=int,default=1)
    args = parser.parse_args()
    assess(Actor(),args.label,texts=CHECK if args.check else DEV,keep=args.keep,
           opts=Options(auto_breath=False,intensity=.85,renderer=args.renderer),
           with_old=not args.candidate_only)
