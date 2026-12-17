"""Robust conditional moment transport on the original paired TRAIN sample.

Match four coordinates jointly, while monitoring distance to the actual paired
readings. Improving the marginal distribution alone does not recover the reading.
"""
from __future__ import annotations

import argparse
import json
import numpy as np
from scipy.stats import wasserstein_distance

from exp_20_pybot_larynx.expressive.acting.inflection import (
    GRID,FIELDS,HZ0,SCALE,encode,transform,
)
from . import OUT,ROOT
from .measure import write_report


def load(first,stop):
    batches = []
    for k in range(first,stop,80):
        with np.load(OUT/"pairs"/f"{k:04}_{k+80:04}.npz",allow_pickle=False) as b:
            if not np.allclose(b["grid"][1:-1],GRID):
                raise ValueError("Unexpected grid")
            st = b["feat"][:,:,1:-1,0].astype(float)
            t = b["times"][:,:,1].astype(float)
            valid = np.isfinite(st).all(axis=(1,2))&(np.ptp(st,axis=2)<11.).all(axis=1)
            valid &= (np.max(abs(st[:,0]-st[:,1]),axis=1)<9.)
            batches.append((b["uid"][valid],b["tag"][valid],encode(st[valid],t[valid])))
    uid,tag,paired = map(np.concatenate,zip(*batches))
    # Adjacent *eligible* tokens are not necessarily neighbors in the original.
    # Require the same utterance plus reciprocal tones and no phrase boundary.
    tone = tag[:,0].astype(int)
    ends = tag[:,1]=="1"
    bonds = (uid[1:]==uid[:-1])&~ends[:-1]&(tag[:-1,10]==tag[1:,0])&(tag[1:,9]==tag[:-1,0])
    return uid,tone,ends,bonds,paired[:,0],paired[:,1]


def root(c,exponent):
    val,p = np.linalg.eigh(c)
    return (p*np.maximum(1.e-6,val)**exponent)@p.T


def estimate(y,x):
    """Smallest mean-square Gaussian map in scaled coordinates, with covariance shrinkage."""
    n = len(y)
    a,b = [np.clip(v,*np.percentile(v,[4,96],axis=0)) for v in (x,y)]
    ca,cb = (np.cov((v/SCALE).T) for v in (a,b))
    prior = np.eye(len(SCALE))*(.050+27./n)
    A = root(ca+prior,.5)
    inv = root(ca+prior,-.5)
    matrix = inv@root(A@(cb+prior)@A,.5)@inv
    z = (matrix-np.eye(len(SCALE)))*SCALE[None,:]/SCALE[:,None]
    z *= n/(n+83.)
    offset = np.median(b-a,axis=0)*n/(n+145.)
    return np.mean(a,axis=0),offset,z


def fit(tone,ends,y,x):
    groups = {}
    for k in sorted(set(tone)):
        for condition in (None,0,1):
            subset = (tone==k)
            if condition is not None:
                subset &= (ends==condition)
            if subset.sum()<50 or (condition==1 and subset.sum()<75):
                continue
            key = str(k) if condition is None else f"{k}_{condition}"
            groups[key] = estimate(y[subset],x[subset])
    return groups


def distances(y,x,tone,bonds):
    def w1(y,x):
        return np.array([wasserstein_distance(a,b) for a,b in zip(y.T,x.T)])
    conditional = sum(w1(y[tone==t],x[tone==t])*np.mean(tone==t) for t in sorted(set(tone)))
    def delta(v):
        return abs(np.diff(v,axis=0)[bonds])
    dy,dx = delta(y),delta(x)
    return {"by_tone_w1":conditional,"mae":np.mean(abs(y-x),axis=0),
            "p85-p15":np.percentile(x,85,axis=0)-np.percentile(x,15,axis=0),
            "median_change":np.median(dx,axis=0),"step_w1":w1(dy,dx)}


def build(export=False):
    u,tone,ends,bonds,y,x = load(80,560)
    v,test,tail,links,r,z = load(560,720)
    if set(u)&set(v):
        raise ValueError("Mixed groups")
    groups = fit(tone,ends,y,x)
    report = {"train":[len(set(u)),len(u)],"validation":[len(set(v)),len(v)],"axes":FIELDS,
              "human":distances(r,r,test,links)}
    print(report["train"],report["validation"],"links",links.sum())
    for mode in ("raw","expand","context","context_half"):
        q = z.copy()
        if mode!="raw":
            q += transform(z,mode.split("_")[0],test,tail,links,groups,.5 if mode.endswith("half") else 1.)
        report[mode] = distances(r,q,test,links)
    for name in ("human","raw","expand","context","context_half"):
        print(name, {k:np.round(a,3).tolist() for k,a in report[name].items()})
    write_report("inflection_fit.json",report)
    if export:
        path = ROOT/"exp_20_pybot_larynx/expressive/acting/bz_inflection.json"
        if path.is_symlink() or path.resolve().parent!=path.parent:
            raise ValueError(path)
        table = {"source":"BZNSYP TRAIN 80:560, robust moment transforms",
                 "axes":FIELDS,"hz":HZ0,"grid":GRID.tolist(),"groups":{}}
        for k,(a,b,t) in groups.items():
            table["groups"][k] = {"center":a.round(5).tolist(),"offset":b.round(5).tolist(),
                                  "linear":t.round(5).tolist()}
        path.write_text(json.dumps(table,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n",
                        encoding="utf8")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    build(p.parse_args().export)
