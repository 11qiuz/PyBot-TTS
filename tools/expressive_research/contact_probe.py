"""AVID speech-to-EGG alignment and contact waveform checks.

Use speech-only matching of human readings to the original dual-channel data.
An EGG level crossing measures relative electrode contact. It cannot give the
absolute glottal area, subglottal pressure or an aerodynamic open quotient.
Refer to avid.py for citation and terms. No audio export.
"""
from __future__ import annotations

import argparse
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly, fftconvolve, oaconvolve

from . import avid
from .measure import db,period_track,write_report

N = 96
CHANNELS = ("r35","r50","r65","steep_up","steep_down","asymmetry","h1h2","f0","periodic")


def match(template,signal):
    """Pearson correlation at all supported positions, with local DC and RMS."""
    n = len(template)
    template = template-np.mean(template)
    norm = np.linalg.norm(template)
    if len(signal)<n or norm<1.e-9:
        raise ValueError("Cannot match an empty or silent signal")
    dot = fftconvolve(signal,template[::-1],mode="valid")
    s = np.cumsum(np.r_[0.,signal])
    q = np.cumsum(np.r_[0.,signal**2])
    variance = q[n:]-q[:-n] - (s[n:]-s[:-n])**2/n
    return dot/(norm*np.sqrt(np.maximum(variance,1.e-12)))


def coarse_clock(record):
    # One sustained, energetic 230 ms fragment is enough to locate the
    # reading. Do not assume that all internal pauses have been retained.
    speech = resample_poly(record[:,0].astype(np.float32)/32768.,40,441)
    length = 920
    q = np.cumsum(np.r_[0.,speech**2],dtype=np.float64)
    norm = np.sqrt(np.maximum(1.e-10,q[length:]-q[:-length])).astype(np.float32)
    return speech,norm,length


def locate(x,clock):
    speech,norm,n = clock
    y = resample_poly(x.astype(np.float32),1,4)
    energy = np.cumsum(np.r_[0.,abs(y)])
    i = int(np.argmax(energy[n:]-energy[:-n]))
    template = y[i:i+n]
    scores = oaconvolve(speech,template[::-1],mode="valid")
    scores /= np.linalg.norm(template)*norm
    j = int(np.argmax(scores))
    return (j-i)/4000.,float(scores[j])


def correspond(x,raw,clock,take):
    """Short independent acoustic matches permit edits to interword gaps.

    The 4 kHz pass is only a search hint. Use 16 kHz waveforms over 100 ms
    centred on each voiced position for the final test before reading EGG.
    """
    t,coarse = locate(x,clock)
    if coarse<.49:
        return None
    a = max(0,int((t-.74)*44100))
    b = min(len(raw),int((t+.74+len(x)/16000.)*44100))
    y = resample_poly(raw[a:b,0].astype(float),160,441)
    offsets,indices,scores = [],[],[]
    last = -100
    for h in take:
        ref = 80*h
        template = x[ref-800:ref+800]
        local = match(template,y)
        # Require ordered evidence rather than hopping between similar
        # vowels. A reliable pause cut may advance by several hundred ms.
        idx = np.arange(len(local))+800
        hint = (t-a/44100.)*16000.+ref
        penalty = .022*np.minimum(1.,abs(idx-hint)/8000.)
        quality = np.where(idx>=last+91,local-penalty,-2.)
        j = int(quality.argmax())
        if quality[j]<.88 or local[j]<.90:
            continue
        indices.append(h)
        last = j+800
        offsets.append(last*441./160.)
        scores.append(local[j])
    if len(offsets)<8 or len(offsets)<.3*len(take):
        return None
    return raw[a:b,1].astype(float),np.asarray(indices),np.asarray(offsets),np.asarray(scores)


def sample_cycles(signal,at,hz):
    # Three local cycles with a fixed *relative* bandwidth of 8 partials.
    # This limits changes in measured slope caused by changing sample counts.
    phase = np.arange(-N,N*2)/N
    points = at[:,None]+44100./hz[:,None]*phase
    obs = np.interp(points,np.arange(len(signal)),signal).reshape(-1,3,N)
    x = obs-obs.mean(axis=2,keepdims=True)
    energy = np.sqrt(np.maximum(1.e-18,np.sum(x*x,axis=2)))
    x /= energy[:,:,None]
    stable = np.sum(x[:,1:]*x[:,:-1],axis=2).min(axis=1)
    coeff = np.fft.rfft(x.mean(axis=1))
    coeff[:,9:] = 0.
    mean = np.fft.irfft(coeff,n=N)
    span = np.ptp(mean,axis=1)
    main = (mean-mean.min(axis=1,keepdims=True))/np.maximum(1.e-10,span[:,None])
    diff = np.diff(main,axis=1,append=main[:,:1])*N
    up = diff.max(axis=1)
    down = -diff.min(axis=1)
    out = np.column_stack((*(np.mean(main>=q,axis=1) for q in (.35,.50,.65)),
                up,down,np.log(np.maximum(1.e-9,up)/np.maximum(1.e-9,down)),
                db(abs(coeff[:,1]))-db(abs(coeff[:,2])),hz,stable))
    return out[(stable>.76)&(span>.03)]


def audit(raw,clock,rec,x):
    y = resample_poly(x,3,2)
    hz,ac,_ = period_track(y,lo=69.,hi=484.)
    take = np.arange(12,len(ac)-12,4)
    take = take[ac[take]>.71]
    found = correspond(x,raw,clock,take)
    if found is None:
        return None,0.
    signal,indices,pos,scores = found
    filt = butter(3,[38.,5300.],btype="bandpass",fs=44100,output="sos")
    egg = sosfiltfilt(filt,signal)
    stats = sample_cycles(egg,pos,hz[indices])
    score = float(np.median(scores))
    if len(stats)<8:
        return None,score
    return dict(rec,n=len(stats),features=np.median(stats,axis=0),
                matched=len(pos),tested=len(take),min_score=float(scores.min())),score


def analyze(who):
    raw = avid.continuous(who)
    clock = coarse_clock(raw)
    rows = []
    scores = []
    for rec,x in avid.segmented(who=who,paired=False):
        item,score = audit(raw,clock,rec,x)
        scores.append(score)
        if item is not None:
            rows.append(item)
    if not rows:
        raise ValueError("No matched dual recordings")
    summary = {}
    for k in avid.CAT:
        subset = [r["features"] for r in rows if r["mode"]==k]
        if not subset:
            continue
        summary[k] = dict(n=len(subset),median=np.median(subset,axis=0),
                          frames=sum(r["n"] for r in rows if r["mode"]==k))
    # Summarize at the sentence level. Unpaired medians and same-item
    # contrasts are deliberately distinct, as there are few exact pairs.
    paired = {}
    for k in ("soft","loud","veryloud"):
        group = avid.groups(rows)
        d = [q[k]["features"]-q["normal"]["features"] for q in group.values() if k in q and "normal" in q]
        if d:
            paired[k] = dict(n=len(d),median=np.median(d,axis=0))
    print("voice",who,"accepted",len(rows),"of",len(scores),"match",np.round(np.percentile(scores,[0,10,50]),4))
    for k,z in summary.items():
        print(k,z["n"],np.round(z["median"],3))
    print("pairs",{k:v["n"] for k,v in paired.items()})
    return dict(voice=who,matched=len(rows),total=len(scores),
                candidate_windows=sum(x["tested"] for x in rows),
                matched_windows=sum(x["matched"] for x in rows),
                minimum_match=min(x["min_score"] for x in rows),
                match_percentiles=np.percentile(scores,[0,10,50,90,100]),summary=summary,paired=paired)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--who",type=int,nargs="+",default=(24,41),choices=(24,41))
    ap.add_argument("--label",default="avid_contact")
    args = ap.parse_args()
    results = [analyze(w) for w in args.who]
    write_report(args.label+".json",dict(**avid.CREDIT,results=results,fields=CHANNELS,
                 transform="EGG high contact time proxies and slopes after normalized phase low-pass, 8 partials"))
