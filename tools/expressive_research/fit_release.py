"""Fit small speaker-specific transition adjustments and test actual waveforms.

Training and validation use disjoint TRAIN utterances. Scores weight each
transition once within an utterance, then weight utterances equally.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx.expressive.acting import release
from .transitions import path,RIME,ONSET,TAGS,NAMES
from .measure import write_report


@dataclass
class Pairs:
    uid: np.ndarray
    index: np.ndarray
    tag: np.ndarray
    obs: np.ndarray
    options: str

    @classmethod
    def load(cls,label,first,last):
        chunks = []
        modes = set()
        for a in range(first,last,80):
            with np.load(path(label,a,min(last,a+80)),allow_pickle=False) as f:
                if tuple(f["tags"])!=TAGS or tuple(f["names"])!=NAMES:
                    raise ValueError("Wrong transition grid")
                chunks.append({k:f[k] for k in ("uid","index","tag","obs")})
                modes.add(str(f["options"]))
        if len(modes)!=1:
            raise ValueError("Mixed engines in "+label)
        return cls(**{k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]},options=modes.pop())


def fit(label,export):
    s = Pairs.load(label,80,560)
    raw = np.clip(s.obs[:,0,:,:5]-s.obs[:,1,:,:5],-12.,12.)
    taper = np.array([.0,.21,.53,.81,.96,1.])
    shape = np.r_[taper,np.ones(len(ONSET)),taper[::-1]][:,None]
    curves = {}
    counts = {}
    for key in sorted(set(s.tag[:,0])):
        take = s.tag[:,0]==key
        n = int(take.sum())
        # First shrink to the consonant class. Distinct places of articulation
        # qualify for a residual only where enough same-place pairs exist.
        family = np.median(raw[take],axis=0)*n/(n+38.)
        curves[key] = family
        counts[key] = n
        places = sorted(set(s.tag[take,1]))
        if len(places)<2:
            continue
        for on in places:
            subset = take & (s.tag[:,1]==on)
            m = int(subset.sum())
            if m<72:
                continue
            local = np.median(raw[subset],axis=0)
            curves["/"+on] = family+(local-family)*m/(m+147.)
            counts["/"+on] = m
    for key,curve in curves.items():
        c = gaussian_filter1d(curve,.51,axis=0,mode="nearest")
        d = np.clip(c*shape,-5.5,4.5)
        curves[key] = np.round(d.astype(float),3).tolist()
    table = {"fields":NAMES[:5],"utterances":len(set(s.uid)),"pairs":len(raw),
         "rime":RIME.tolist(),"onset":np.round(ONSET,5).tolist(),"counts":counts,"curves":curves}
    write_report(label+"_release_fit.json",dict(source=s.options,table=table))
    if export:
        dest = Path(release.__file__).with_name("bz_release.json")
        if dest.resolve().parent!=Path(release.__file__).resolve().parent:
            raise ValueError(dest)
        dest.write_text(json.dumps(table,separators=(",",":"),allow_nan=False)+"\n",encoding="utf-8")
    print(table["utterances"],len(raw),len(curves),counts)
    return table


def stats(s):
    # Emphasize the region of the intervention. Do not overweight the
    # zero-duration onset of a vowel-to-vowel join.
    fields = list(NAMES)
    d = s.obs[:,1]-s.obs[:,0]
    w = np.ones(d.shape[:2])
    w[:,:2] = w[:,-2:] = 0.
    w[s.tag[:,0]=="vowel",6:14] = 1./8.
    w /= w.sum(axis=1,keepdims=True)
    absolute = np.sum(abs(d)*w[:,:,None],axis=1)
    err = {k:absolute[:,j] for j,k in enumerate(fields)}
    err["bands"] = absolute[:,1:5].mean(axis=1)
    err["min_db"] = abs(s.obs[:,1,4:16,0].min(axis=1)-s.obs[:,0,4:16,0].min(axis=1))
    err["peak_flux"] = abs(s.obs[:,1,4:16,6].max(axis=1)-s.obs[:,0,4:16,6].max(axis=1))
    err["vot_corr"] = abs(s.obs[:,1,10:14,5].mean(axis=1)-s.obs[:,0,10:14,5].mean(axis=1))
    err["edge_db"] = abs(s.obs[:,1,11:14,0].mean(axis=1)-s.obs[:,0,11:14,0].mean(axis=1))
    return err


def summarize(sets):
    all_stats = {k:stats(s) for k,s in sets.items()}
    s = next(iter(sets.values()))
    rows = {}
    for manner in ["all",*sorted(set(s.tag[:,0]))]:
        active = np.ones(len(s.uid),bool) if manner=="all" else s.tag[:,0]==manner
        ids,idx = np.unique(s.uid[active],return_inverse=True)
        sizes = np.bincount(idx)
        rng = np.random.default_rng(3146)
        boot = rng.integers(0,len(ids),(2400,len(ids)))
        metrics = {}
        for field in next(iter(all_stats.values())):
            errs = np.stack([np.bincount(idx,weights=a[field][active])/sizes for a in all_stats.values()],axis=1)
            z = errs-errs[:,:1]
            metrics[field] = {"mae":errs.mean(axis=0),"delta":z.mean(axis=0),
                               "ci95":np.quantile(z[boot].mean(axis=1),[.025,.975],axis=0).T,
                               "better":(z<-1.e-4).sum(axis=0)}
        rows[manner] = dict(transitions=int(active.sum()),texts=len(ids),metrics=metrics)
    return rows


def compare(engines,label,first=560,last=720):
    sets = {key:Pairs.load(key,first,last) for key in engines}
    ref = next(iter(sets.values()))
    train = Pairs.load("E12",80,560)
    if set(train.uid)&set(ref.uid):
        raise ValueError("Overlap with the training pairs")
    for s in sets.values():
        if not all(np.array_equal(a,b) for a,b in ((s.uid,ref.uid),(s.index,ref.index),
                  (s.tag,ref.tag),(s.obs[:,0],ref.obs[:,0]))):
            raise ValueError("Mismatched controls")
    report = summarize(sets)
    write_report(label+".json",{"engines":list(sets),"settings":{k:s.options for k,s in sets.items()},
                 "slice":[first,last],"summary":report})
    print(engines)
    print(report["all"]["texts"],report["all"]["transitions"])
    for k,v in report["all"]["metrics"].items():
        print(k,np.round(v["mae"],4),np.round(v["ci95"][-1],4))
    for k,v in report.items():
        print(k,*(k2+" "+str(np.round(v["metrics"][k2]["delta"][-1],3)) for k2 in ("level_db","bands","vot_corr")))
    return report


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference",default="E12")
    ap.add_argument("--export",action="store_true")
    ap.add_argument("--compare",nargs="+")
    ap.add_argument("--label",default="E13_release")
    ap.add_argument("--first",type=int,default=560)
    ap.add_argument("--last",type=int,default=720)
    args = ap.parse_args()
    if args.compare:
        compare(args.compare,args.label,args.first,args.last)
    else:
        fit(args.reference,args.export)
