"""Can a simple acoustic diagnostic distinguish the deliveries on a new sentence?

No reference recordings, neural embeddings, speaker labels or controls enter the
feature extractor. A nearest-centroid score here is *not* human recognition.
"""
from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np

from exp_20_pybot_larynx.expressive.acting import Actor, Options
from .baseline import Baseline
from .compare import DEV, CHECK
from .voice_stats import tracks
from .measure import write_report, rms, db


MODES = ("happy","excited","angry","surprised","fearful","sad","gentle")
CONDITIONS = ((804,.75),(1877,1.03))


def features(y):
    """Whole-wave features. No intended pitch track, text or alignment is used."""
    y = np.asarray(y,dtype=float)
    scale = float(rms(y))
    x = tracks(y/max(1.e-7,scale))
    level = x[:,1]
    active = level>np.percentile(level,96.)-24.
    take = active & (x[:,6]>.61) & (np.abs(x[:,0])<12.3)
    if take.sum()<15:
        raise ValueError("Too little periodic speech")
    f = x[take,0]
    core = x[take]
    volume = core[:,1]
    global_ = np.array([np.log(len(y)/24000.),db(scale),np.median(f)])
    # High/low pitch, level and contour motion relative to each utterance's
    # own center. Position on the time axis is scaled by utterance duration.
    pitch = np.clip(f-np.median(f),-9.5,9.5)
    energy = np.clip(volume-np.median(volume),-18.,11.)
    def describe(v):
        p = np.percentile(v,[10,25,75,90])
        sections = np.array_split(v,4)
        av = np.array([np.mean(q) for q in sections])
        return np.r_[p,av,np.std(v),av[0]-av[-1]]
    shape = np.r_[describe(pitch),describe(energy),np.corrcoef(pitch,energy)[0,1]]
    # Include periodicity, higher-frequency coherence and relative spectral levels.
    # They are correlated with F0. Omitting global features does not remove every cue.
    timbre = np.percentile(core[:,[2,3,4,6,7]],[20,50,80],axis=0).ravel()
    return np.r_[global_,shape,timbre]


def probe(feat,paired=False):
    """Leave the entire text (both seeds/intensities and all moods) out at once."""
    v = np.asarray(feat)
    features = v[:,:,1:]
    if paired:
        features = features-v[:,:,:1]
    n,k,m,d = features.shape
    scores = {}
    for name,sl in {"global":slice(0,3),"contour":slice(3,24),"timbre":slice(24,None),
                    "without_global":slice(3,None),"all":slice(None)}.items():
        blocks = features[:,:,:,sl]
        confusion = np.zeros((m,m),int)
        by_text = []
        for i in range(n):
            training = np.delete(blocks,i,axis=0)
            scale = np.maximum(1.e-4,np.std(training,axis=(0,1,2)))
            centers = training.mean(axis=(0,1))
            diff = (blocks[i,:,:,None]-centers)/scale
            pred = np.argmin(np.mean(diff*diff,axis=-1),axis=-1)
            y = np.broadcast_to(np.arange(m),pred.shape)
            np.add.at(confusion,(y.ravel(),pred.ravel()),1)
            by_text.append(np.mean(pred==y))
        scores[name] = {"n":int(confusion.sum()),"correct":int(np.trace(confusion)),
                        "by_text":by_text,"accuracy":np.mean(by_text),"counts":confusion}
    return scores


def run(label,engines=("E0","v2"),texts=DEV,conditions=CONDITIONS,opts=None):
    actor = Actor()
    old = Baseline(actor.voice.kb,actor.voice.phase)
    opts = opts or Options(auto_breath=False)
    results = {"modes":MODES, "texts":texts, "conditions":conditions,
               "options":vars(opts),"protocol":"hold out all deliveries of the test sentence"}
    for engine in engines:
        values = []
        for i,text in enumerate(texts):
            batch = []
            for seed,strength in conditions:
                mode_features = []
                for mode in ("neutral",)+MODES:
                    if engine=="E0":
                        y,_ = old(text,mode,seed,strength)
                    else:
                        y,_ = actor.render(text,mode=mode,options=replace(opts,renderer=engine,
                                         intensity=strength,seed=seed))
                    mode_features.append(features(y))
                batch.append(mode_features)
            values.append(batch)
            print(engine,i+1,flush=True)
        abs_score,rel_score = probe(values),probe(values,True)
        results[engine] = {"unpaired":abs_score,"paired":rel_score,"features":values}
        for k,item in (("unpaired",abs_score),("paired",rel_score)):
            print(engine,k,{key:round(float(v["accuracy"]),3) for key,v in item.items()},flush=True)
        write_report(label+".json",results)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--label",default="separability")
    p.add_argument("--engines",nargs="+",choices=("v2","pulse","flow","E0"),default=["E0","v2"])
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    run(args.label,args.engines,texts=CHECK if args.check else DEV)
