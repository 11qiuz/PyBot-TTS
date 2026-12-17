"""Estimate within-rime covariation of pitch, radiation, duration and broad bands.

An observational study on neutral Mandarin readings. Regression is conditioned
on observed changes of mean register, mean level and relative duration. Those
quantities are controls at synthesis time. A smaller residual on this task
does not imply the speaker actually expressed the requested emotion.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.fft import dct, idct

from . import OUT, ROOT
from .fit_pairs import DIMS, GRID, score


def data(first,last):
    rows = []
    for i in range(first,last,80):
        with np.load(OUT/"pairs"/f"{i:04}_{i+80:04}.npz",allow_pickle=False) as p:
            if not np.allclose(p["grid"],GRID):
                raise ValueError("Unknown clock")
            y = p["feat"][:,0,1:-1,:5].astype(float)-p["feat"][:,1,1:-1,:5].astype(float)
            good = np.isfinite(y).all(axis=(1,2))
            good &= np.ptp(y[:,:,0],axis=1)<9.
            good &= np.max(abs(y[:,:,0]),axis=1)<9.
            uid,tone,break_ = p["uid"][good],p["tag"][good,0],p["tag"][good,1]
            ht,zt = p["times"][good,:,1].astype(float).T
            d = y[good]
            # Use orthogonal projections to prevent subtracting one noisy central
            # measurement from every other point on the response curve.
            x = np.column_stack((d[:,:,:2].mean(axis=1),np.log(ht/zt)))
            shape = dct(d,type=2,norm="ortho",axis=1)[:,1:4,:]
            rows.append((uid,tone,break_,x,shape))
    return tuple(map(np.concatenate,zip(*rows)))


def regression(x,y,prior=None):
    n = len(x)
    if prior is None:
        prior = np.zeros((3,3,5))
    xx = np.clip(x,[-5.,-7.5,-.51],[5.,7.5,.51])
    yy = np.clip(y,*np.percentile(y,[3,97],axis=0))
    scale = np.array([2.,3.,.22])
    xx = (xx-np.mean(xx,axis=0))/scale
    yy = (yy-np.mean(yy,axis=0)).reshape(n,-1)
    lam = 154.
    a = np.linalg.solve(xx.T@xx + lam*np.eye(3),
                        xx.T@yy + lam*prior.reshape(3,-1)*scale[:,None])
    return (a/scale[:,None]).reshape(3,3,5)


def predict(x,tone,table):
    out = np.zeros((len(x),3,5))
    for k in sorted(set(tone)):
        keep = tone==k
        out[keep] = np.einsum("ni,ijk->njk",x[keep],table.get(k,table["all"]))
    return out


def by_text(uid,e):
    arr = np.array([np.mean(abs(e[uid==i]),axis=0) for i in sorted(set(uid))])
    return arr.reshape(len(arr),-1)


def fit(export=False):
    tr,tones,ends,x,y = data(80,560)
    va,test,edge,z,r = data(560,720)
    # First remove the common offsets by tone and major break. Evaluate
    # whether knowing effort improves *shape*, not the removed mean.
    for t in sorted(set(tones)):
        for end in ("0","1"):
            a = (tones==t)&(ends==end)
            b = (test==t)&(edge==end)
            if not a.any():
                continue
            base = x[a].mean(axis=0)
            shift = np.median(y[a],axis=0)
            x[a] -= base
            z[b] -= base
            y[a] -= shift
            r[b] -= shift
    pooled = regression(x,y)
    specific = {"all":pooled}
    for tone in sorted(set(tones)):
        keep = tones==tone
        specific[tone] = regression(x[keep],y[keep],pooled)
    base_error = by_text(va,r)
    report = {"train":[len(set(tr)),len(tr)],"validation":[len(set(va)),len(va)],
              "inputs":["register_st","level_db","ln_rime_ratio"],
              "fields":DIMS,"modes":["slope","curvature","third"],
              "base_error":base_error.mean(axis=0).reshape(3,-1)}
    print(report["train"],report["validation"])
    for name,params in (("pooled",{"all":pooled}),("by_tone",specific)):
        est = predict(z,test,params)
        test_err = by_text(va,r-est)
        s = score(test_err,base_error)
        report[name] = s
        print(name,"relative change, %",np.round(100*(test_err/base_error.mean(axis=0)).mean(axis=0).reshape(3,-1)-100,2))
        print("95% upper change",s["delta_ci"][1].reshape(3,-1))
        print("wins by text",s["improved_texts"].reshape(3,-1))
    # Keep the more specific estimate only if it improves absolute error on
    # unseen words and its text-bootstrap upper bound is strictly negative.
    move = report["by_tone"]["delta_ci"][1].reshape(3,-1)<0
    common = report["pooled"]["delta_ci"][1].reshape(3,-1)<0
    choose_tone = move & (report["by_tone"]["mae"]<=report["pooled"]["mae"]).reshape(3,-1)
    report["selection"] = np.where(choose_tone,2,np.where(common,1,0))
    print("selected",report["selection"])
    curves = {}
    for key,a in specific.items():
        coef = np.where(choose_tone[None,:,:],a,pooled*common[None,:,:])
        full = np.zeros((3,7,5))
        full[:,1:4] = coef
        curves[key] = idct(full,type=2,norm="ortho",axis=1).round(4)
    report["curves"] = curves
    from .measure import write_report
    write_report("joint_estimates.json",report)
    if export:
        path = ROOT/"exp_20_pybot_larynx/expressive/acting/bz_joint.json"
        if path.is_symlink() or path.resolve().parent!=path.parent:
            raise ValueError("Destination outside package")
        table = {"source":"BZNSYP TRAIN 80:560, conditional shape slopes",
                 "fields":DIMS,"inputs":report["inputs"],"grid":GRID[1:-1],"curves":curves}
        path.write_text(json.dumps(table,default=lambda a:a.tolist(),allow_nan=False,
                                   separators=(",",":"))+"\n",encoding="utf-8")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    fit(p.parse_args().export)
