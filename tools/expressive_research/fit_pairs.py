"""Transparent articulatory correction tables with text-disjoint checks.

Each number estimates an acoustic residual in st or dB, never a recording,
a spectral frame or a source pulse. Selection and estimation are separate.
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np

from . import OUT, ROOT
from .measure import write_report

NAMES = ("tone","boundary","on","next","initial","group","final","function","word","prev_tone","next_tone")
DIMS = ("st","db","low_mid","upper_mid","high")
MODELS = {
    "constant": (),
    "boundary": (3,),
    "context": (3,2,0,4,5,7,8,9,10),
    "vowel": (3,2,0,4,6,7,8,9,10),
}
GRID = np.array([.05,.12,.24,.37,.50,.63,.76,.88,.95])


def load(first,stop):
    bags = []
    for n in range(first,stop,80):
        with np.load(OUT/"pairs"/f"{n:04}_{n+80:04}.npz", allow_pickle=False) as p:
            if not np.array_equal(GRID,p["grid"]):
                raise ValueError("Mismatched phase grid")
            feat = p["feat"].astype(float)
            bags.append((p["uid"],p["tag"],feat[:,0,:,:5]-feat[:,1,:,:5]))
    return tuple(map(np.concatenate,zip(*bags)))


def estimate(tags,diff,columns):
    """One pass of partial pooling. Small cells tend to the common shape."""
    center = np.nanmedian(diff,axis=0)
    residual = diff-center
    levels = {}
    for col in columns:
        groups = {}
        for value in sorted(set(tags[:,col])):
            flag = tags[:,col]==value
            if flag.sum()<40:
                continue
            part = residual[flag]
            n = np.isfinite(part).sum(axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                raw = np.nan_to_num(np.nanmedian(part,axis=0))
            weight = n/(n+np.array([120,96,118,118,140]))
            # Endpoints may be unreliable. Shrink the first/last F0 correction again.
            weight[[0,-1],0] *= .5
            change = (raw*weight).round(3)
            residual[flag] -= change
            groups[value] = change
        levels[NAMES[col]] = groups
    return {"center":center.round(3),"offsets":levels}


def predict(tags,table):
    v = np.broadcast_to(table["center"],(len(tags),len(GRID),len(DIMS))).copy()
    for name,values in table["offsets"].items():
        k = NAMES.index(name)
        for value,shape in values.items():
            v[tags[:,k]==value] += shape
    # Bounded support prevents overly aggressive corrections on rare contexts.
    return np.clip(v,[-1.25,-2.8,-2.6,-2.8,-2.8],[1.25,2.8,2.6,2.8,2.8])


def errors(uid,z):
    ma = np.nanmean(abs(z),axis=1)
    rows = [ma[uid==k].mean(axis=0) for k in sorted(set(uid))]
    return np.array(rows)


def score(y,base):
    # Bootstrap whole texts. Each text contributes equally regardless of length.
    rng = np.random.default_rng(973)
    delta = y-base
    samples = delta[rng.integers(len(y),size=(2000,len(y)))].mean(axis=1)
    return {"mae":y.mean(axis=0).round(4),"improved_texts":(delta<0).sum(axis=0),
            "delta_ci":np.percentile(samples,[2.5,97.5],axis=0).round(4)}


def fit(export=None):
    tr,t,z = load(80,560)
    va,u,r = load(560,720)
    if set(tr)&set(va):
        raise ValueError("Utterance leakage")
    baseline = errors(va,r)
    report = {"train":[len(set(tr)),len(tr)],"validation":[len(set(va)),len(va)],
              "fields":DIMS,"baseline":baseline.mean(axis=0).round(4),"models":{}}
    print(report)
    for name,columns in MODELS.items():
        table = estimate(t,z,columns)
        e = errors(va,r-predict(u,table))
        s = score(e,baseline)
        report["models"][name] = s
        print(name,s["mae"],s["improved_texts"],s["delta_ci"][1])
        if export==name:
            dest = ROOT/"exp_20_pybot_larynx/expressive/acting/bz_contours.json"
            if dest.is_symlink() or dest.resolve().parent!=dest.parent:
                raise ValueError("Unexpected destination")
            meta = {"source":"BZNSYP TRAIN 80:560, paired-neutral v2","training":report["train"],
                    "model":name,"phase":GRID,"fields":DIMS,**table}
            dest.write_text(json.dumps(meta,default=lambda v:v.tolist(),allow_nan=False,
                                       separators=(",",":"))+"\n",encoding="utf-8")
    write_report("paired_fit.json",report)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",choices=tuple(MODELS))
    fit(p.parse_args().export)
