"""Within-call trajectories and relative pulse ordering. Offline comparison only.

For the human comparison use CRC-verified VocalSound laughter as in event_stats.
The local derived reference summary retains CC BY-SA 4.0. No sample export.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import numpy as np
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.expressive.acting import Actor,Options
from .event_stats import human,quantiles
from .measure import db,rms,frames,period_track,write_report


GRID = np.array([-95,-75,-55,-40,-25,-10,0,10,25,40,55,75,95])
FIELDS = ("level_db","ac","pitch_st","lowmid","presence","high","hiss","centroid","voiced")
BANDS = (110.,440.,940.,1700.,3100.,6200.,9500.)


def extract(y):
    x = frames(np.asarray(y,float),480)
    smooth = db(gaussian_filter1d(rms(x,1),1.78))
    smooth -= smooth.max()
    peaks,_ = find_peaks(smooth,height=-18.,distance=21,prominence=4.8)
    p,ac,_ = period_track(y,lo=77.,hi=660.)
    voiced = ac>.65
    freq = np.arange(513)*SR/1024.
    sp = abs(rfft(x*np.hanning(480),n=1024,axis=1))**2
    band = np.column_stack([10.*np.log10(np.maximum(sp[:,(freq>=a)&(freq<b)].sum(axis=1),1e-18))
                            for a,b in zip(BANDS,BANDS[1:])])
    bottom = 10.*np.log10(np.maximum(1.e-18,np.sum(sp[:,(freq>=110.)&(freq<940.)],axis=1)))
    center = np.sqrt(sp)@freq/np.maximum(1.e-10,np.sqrt(sp).sum(axis=1))
    values = np.column_stack((smooth,ac,np.where(voiced,12*np.log2(p/240.),np.nan),
                        band[:,2:]-bottom[:,None],center,voiced))
    events = []
    for i,at in enumerate(peaks):
        if at<10 or at>=len(p)-10:
            continue
        local = values[np.clip(at+GRID//5,0,len(p)-1)].copy()
        local[:,0] -= smooth[at]
        if np.isfinite(local[6,2]):
            local[:,2] -= local[6,2]
        else:
            local[:,2] = np.nan
        # A bout is split only after an extended separation.
        late = i+1<len(peaks) and peaks[i+1]-at<73
        earlier = i>0 and at-peaks[i-1]<73
        zone = "inside" if late and earlier else "first" if late else "last" if earlier else "single"
        lo = max(0,at-18)
        hi = min(len(p),at+18)
        ph = np.flatnonzero(voiced[lo:hi]&(smooth[lo:hi]>smooth[at]-16.))+lo
        peak = np.median(p[ph]) if len(ph)>=4 else None
        def extent(side):
            mask = np.flatnonzero(smooth[at+side*np.arange(0,10)]<smooth[at]-6.)
            return int(5*mask[0]) if len(mask) else 50
        info = dict(peak_hz=peak,attack6=extent(-1),release6=extent(1),intensity=smooth[at],
                    start=5*(ph[0]-at) if len(ph) else None,end=5*(ph[-1]-at) if len(ph) else None,
                    inter_peak=5*(peaks[i+1]-at) if late else None,
                    trough=np.min(smooth[at:peaks[i+1]])-smooth[at] if late else None,
                    next_db=smooth[peaks[i+1]]-smooth[at] if late else None)
        events.append((zone,info,local))
    return events


def aggregate(samples):
    groups = defaultdict(list)
    total = 0
    for y in samples:
        events = extract(y)
        total += 1
        for zone,point,values in events:
            groups[zone].append((point,values))
            groups["all"].append((point,values))
    out = {"recordings":total,"peaks":{}}
    for k,rows in sorted(groups.items()):
        values = np.array([r[1] for r in rows])
        medians = {}
        for j,name in enumerate(FIELDS):
            fn = np.mean if name=="voiced" else np.median
            medians[name] = [round(float(fn(z[np.isfinite(z)])),3) if np.isfinite(z).sum()>=3 else None
                             for z in values[:,:,j].T]
        out["peaks"][k] = dict(n=len(rows),quantiles=quantiles([r[0] for r in rows]),trajectory=medians)
    return out


def compare(label,engine,count,reference=False):
    report = {"grid_ms":GRID,"events":{}}
    if reference:
        report.update(source="Yuan Gong, Jin Yu, James Glass (2022) VocalSound",
                      url="https://github.com/YuanGongND/vocalsound",
                      license="https://creativecommons.org/licenses/by-sa/4.0/",
                      transform="Female laughter, pooled relative within-call trajectories; unweighted peaks")
        report["events"]["laughter_f"] = aggregate(y for kind,sex,y in human()
                                           if kind=="laughter" and sex=="f")
    else:
        actor = Actor()
        report.update(engine=engine,seeds=[911,911+count])
        for gesture in ("大笑","轻笑"):
            report["events"][gesture] = aggregate(
                actor.render(f"[{gesture}]",options=Options(renderer=engine,seed=seed))[0]
                for seed in range(911,911+count))
    for name,group in report["events"].items():
        q = group["peaks"]["all"]
        print(name,group["recordings"],q["n"],{k:v[1] for k,v in q["quantiles"].items()})
        for k,v in q["trajectory"].items():
            print(k,v[::2])
    write_report(label+".json",report)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference",action="store_true")
    ap.add_argument("--renderer",default="flow")
    ap.add_argument("--count",type=int,default=48)
    ap.add_argument("--label",default="calls")
    args = ap.parse_args()
    compare(args.label,args.renderer,args.count,args.reference)
