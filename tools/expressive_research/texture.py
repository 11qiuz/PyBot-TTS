"""Phase-synchronous acoustic diagnostics for a single Mandarin voice.

Measure waveform repeatability, energy ripple, fine phase and harmonic balance
on independent period estimates. No aligned waveform or pulse is persisted.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import numpy as np
from scipy.fft import rfft
from scipy.signal import butter, sosfilt, sosfreqz

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.acoustics.knowledge import load_v15_index_cached,normalize_of
from exp_20_pybot_larynx.expressive.acting import Actor,Options
from .measure import db,frames,period_track,rms,write_report
from .voice_stats import group_ids
from .cadence import aligned

FIELDS = ("f0","ac","H1H2","H1H4","H1A3","phase12_cos","phase12_sin",
          "harm_low","harm_mid","harm_presence","harm_high",
          "period_diff_db","amp_ripple_db","amp_drift_db","slope_low","slope_high")
PHASES = tuple(range(2,11))
BASE_COUNT = len(FIELDS)
FIELDS += tuple(f"phase{k}_{v}" for k in PHASES for v in ("x","y","db"))
N = 192  # oversampled points per cycle
CYCLES = 8


def cubic(y,pos):
    """Four-point interpolation. Reject unsupported frames before analysis."""
    k = np.floor(pos).astype(int)
    t = pos-k
    a,b,c,d = y[k-1],y[k],y[k+1],y[k+2]
    return b+t*(.5*(c-a)+.5*t*((2*a-5*b+4*c-d)+t*(3*(b-c)+d-a)))


def period_window(y,at,f0,ac):
    """Invert a continuous piecewise-linear period clock around several vowel centers."""
    # Interpolate the phase at frame boundaries on the 5 ms time axis. Anchor
    # each independent observation locally to avoid distant tracking errors.
    grid = np.arange(-8,9)
    ix = np.clip(at[:,None]+grid,0,len(f0)-1)
    f = f0[ix]
    keep = (ac[at]>.68)&(f0[at]>125.)&(f0[at]<442.)&(at>=8)&(at+8<len(f0))
    keep &= (ac[ix[:,5:12]].min(axis=1)>.50)
    keep &= np.ptp(np.log2(f[:,5:12]),axis=1)<.32
    f = f[keep]
    at = at[keep]
    if not len(at):
        return np.empty((0,CYCLES,N)),keep
    f = np.clip(f,.84*f[:,8,None],1.21*f[:,8,None])
    phase = np.cumsum(.5*(f[:,1:]+f[:,:-1])*HOP/SR,axis=1)
    phase = np.pad(phase,((0,0),(1,0)))
    phase -= phase[:,8,None].copy()
    grid_y = np.arange(CYCLES*N)/N-CYCLES/2
    pos = np.stack([np.interp(grid_y,p,grid) for p in phase])
    return cubic(y,HOP*(pos+at[:,None])).reshape(-1,CYCLES,N),keep


def stats(y,locations):
    f0,ac,_ = period_track(y)
    loc = np.asarray(locations,int)
    mask = np.full((len(loc),len(FIELDS)),np.nan)
    # Reduction of low frequency leakage for per-period amplitude estimates.
    hp = butter(2,85,fs=SR,btype="highpass",output="sos")
    filtered = sosfilt(hp,np.asarray(y,float))
    for first in range(0,len(loc),192):
        sl = slice(first,first+192)
        cycles,v = period_window(filtered,loc[sl],f0,ac)
        if not np.any(v):
            continue
        at = loc[sl][v]
        freq = f0[at]
        axis = np.arange(N//2+1)[None,:]*freq[:,None]
        s = rfft(cycles,axis=-1)/N
        # Central four cycles carry more weight than neighbouring transitions.
        w = np.hanning(CYCLES+2)[1:-1]
        w /= w.sum()
        partial = np.sum(s*w[None,:,None],axis=1)
        energy = np.sum(abs(s)**2*w[None,:,None],axis=1)
        coherent = abs(partial)**2
        # Remove the complex response of our analysis high-pass from the
        # harmonic amplitude and relative phase estimates. Periodicity and
        # cycle differences still use the high-passed signal consistently.
        bins = slice(1,1+max(PHASES))
        _,transfer = sosfreqz(hp,worN=axis[:,bins].ravel(),fs=SR)
        partial[:,bins] /= transfer.reshape(len(at),-1)
        phi = np.angle(partial[:,2]*partial[:,1].conj()**2)
        def band(low,high):
            take = (axis>=low)&(axis<high)
            p = np.sum(energy*take,axis=1)
            h = np.sum(coherent*take,axis=1)
            # Relative periodic power over the observed 8 cycles. Includes
            # transient motion as well as aperiodicity. Not a clinical HNR.
            return 10.*np.log10(np.maximum(h,1e-12)/np.maximum(p-h,1e-12))
        def level(lo,hi):
            return 10.*np.log10(np.maximum(1e-12,np.sum(energy*((axis>=lo)&(axis<hi)),axis=1)))
        scale = db(abs(partial[:,1]))
        amplitude = db(rms(cycles,axis=2))
        center = cycles[:,1:-1]
        diff = rms(center[:,1:]-center[:,:-1],axis=(1,2))
        amp_slope = np.abs(amplitude[:,-2:].mean(axis=1)-amplitude[:,:2].mean(axis=1))
        third = np.max(coherent*((axis>=2000.)&(axis<3550.)),axis=1)
        angles = []
        for n in PHASES:
            angle = np.angle(partial[:,n])-n*np.angle(partial[:,1])
            angles.extend((np.cos(angle),np.sin(angle),scale-db(abs(partial[:,n]))))
        mask[sl][v] = np.column_stack((
            freq,ac[at],scale-db(abs(partial[:,2])),scale-db(abs(partial[:,4])),
            scale-db(np.sqrt(third)),np.cos(phi),np.sin(phi),
            band(100,900),band(900,2300),band(2300,4500),band(4500,8000),
            db(diff/rms(center,axis=(1,2))),rms(np.diff(amplitude,n=2,axis=1),axis=1)/np.sqrt(6),
            amp_slope,level(900,2300)-level(100,900),level(4500,8000)-level(100,900),*angles))
    return mask


def observations(match,p,positions=(.25,.49,.72)):
    labels,original,generated = [],[],[]
    for j,(tok,s) in enumerate(zip(match.tokens,p.spans)):
        if (s.hanzi!=tok.hanzi or tok.tone!=s.tone or normalize_of(tok.onset,tok.final)!=(s.onset,s.final)
            or tok.quality_penalty>.45):
            continue
        a,b = tok.start_fr+tok.split_fr,s.split_fr
        if min(tok.end_fr-a,s.end_fr-b)<17:
            continue
        for i,u in enumerate(positions):
            original.append(round(a+u*(tok.end_fr-1-a)))
            generated.append(round(b+u*(s.end_fr-1-b)))
            labels.append((i,s.tone,int(s.prosodic_break>=3),j))
    return np.asarray(labels).reshape(-1,4),original,generated


def aggregate(values):
    return {k:np.percentile(a,[10,50,90],axis=0).T.round(3) for k,a in zip(FIELDS,values.transpose(2,0,1))}


def collect(actor,modes,ids,tag):
    samples,labels,ids_taken = [],[],[]
    data = load_v15_index_cached()
    for i,match in enumerate(aligned(data,ids)):
        obs = []
        for name,o in modes.items():
            y,p = actor.render(match.text,mode="neutral",options=o)
            meta,x,z = observations(match,p)
            if not obs:
                saved = meta
                obs.append(stats(match.wave,x))
            if not np.array_equal(meta,saved):
                raise ValueError("Different vowel selection")
            obs.append(stats(y,z))
        combined = np.stack(obs,axis=1)
        take = np.isfinite(combined).all(axis=(1,2))
        if not take.any():
            continue
        samples.append(combined[take])
        labels.append(saved[take])
        ids_taken.append({"uid":match.key,"kept":int(take.sum()),"total":len(take),
                          "eligible_by_engine":np.isfinite(combined[:,:,0]).sum(axis=0)})
        if (i+1)%16==0:
            print(i+1,flush=True)
    all_x,meta = np.concatenate(samples),np.concatenate(labels)
    report = {"columns":["recorded",*modes],"settings":{k:vars(v) for k,v in modes.items()},
              "texts":ids_taken,"matched":len(all_x),"all":aggregate(all_x)}
    # Correct for possible microphone polarity. A sign inversion changes
    # phi(k)-k*phi(1) by pi only for even harmonics.
    report["partial_phase"] = {}
    for j,n in enumerate(PHASES):
        a = BASE_COUNT+3*j
        vals = all_x[:,:,a]+1j*all_x[:,:,a+1]
        if n%2==0:
            vals[:,0] *= -1.
        mean = vals.mean(axis=0)
        report["partial_phase"][str(n)] = {"angle":np.angle(mean),"strength":abs(mean),
                                           "amp_h1_minus_n":np.median(all_x[:,:,a+2],axis=0)}
    for n,sel in {"head":meta[:,0]==0,"mid":meta[:,0]==1,"final":meta[:,0]==2,
                  "tone3":meta[:,1]==3,"boundary":meta[:,2]==1}.items():
        if np.any(sel):
            report[n] = aggregate(all_x[sel])
    write_report(tag+".json",report)
    print(len(ids_taken),len(all_x))
    for k,a in list(report["all"].items())[:BASE_COUNT]:
        print(k,*a[:,1].tolist())
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label",default="texture_dev")
    parser.add_argument("--validation",action="store_true")
    args = parser.parse_args()
    ids = group_ids()[880:944] if args.validation else group_ids()[800:848]
    opts = Options(auto_breath=False,renderer="v2",inflection="off")
    collect(Actor(),{"v2":opts,"pulse":replace(opts,renderer="pulse"),"flow":replace(opts,renderer="flow")},ids,args.label)
