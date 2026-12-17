"""Within-speaker, same-text, same-session loudness contrasts.

AVID is read only when --reference is used. English vocal intensity tasks
are independent checks for speaking effort, never labels for Mandarin anger.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import numpy as np
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly

from .measure import db,frames,period_track,rms,write_report
from . import avid

LINES = ("我一直在这边等你。","你把那扇门关上。","你听得见吗？","我记得是在下个星期。",
         "你别忘了带上手机。","你知道我在说什么。","天已经黑了。","我还有话要说。",
         "把东西放下。","他走到窗边。","再过一会儿就到了。","我刚才已经说过了。",
         "还有一个问题。","你说的我都记得。","他们在楼下等着。","你看见那个人了吗？")
MODES = ("neutral","hush","soft","low","loud","angry","shout","excited")
FIELDS = ("level","active_level","length_log","range_db","headroom","syllable_mod","pulse_flux",
          "edge","st","f0_range","st_speed","corr","corr_logit","harmonic_d12","harmonic_d14",
          "middle","presence","treble","ltas_mid","ltas_presence","ltas_high","frication_level",
          "voice_duty","voiced_duration","envelope_centroid")
FREQ = np.arange(513)*24000./1024.


def pull(power,pitch,take,n):
    q = (pitch[take]*n*1024./24000.)[:,None]+np.linspace(-1.,1.,5)
    k = np.clip(np.rint(q).astype(int),1,510)
    strength = power[take]
    return 10.*np.log10(np.maximum(1.e-20,np.take_along_axis(strength,k,axis=1).max(axis=1)))


def characterize(signal16):
    y = resample_poly(signal16,3,2)
    p,ac,_ = period_track(y,lo=72.,hi=502.)
    x = frames(y,480)
    level = db(rms(x,axis=1))
    activity = gaussian_filter1d(level,1.14)
    upper = np.percentile(activity,94.)
    region = np.flatnonzero(activity>upper-27.)
    inside = np.arange(region[0],region[-1]+1)
    strong = (activity>upper-20.)
    voiced = strong&(ac>.64)
    if voiced.sum()<8:
        return None
    thinned = np.flatnonzero(voiced)
    pitch = 12.*np.log2(p/180.)
    valid = voiced[:-4]&voiced[4:]&(abs(pitch[4:]-pitch[:-4])<5.2)
    if valid.sum()<3:
        return None
    f0 = pitch[voiced]
    pwr = np.abs(rfft(frames(y)*np.hanning(720),n=1024,axis=1))**2
    def band(a,b):
        return pwr[:,(FREQ>=a)&(FREQ<b)].sum(axis=1)
    core = band(70.,800.)
    areas = (band(800.,1950.),band(1950.,4050.),band(4050.,7380.))
    def ratio(power,reference):
        return 10.*np.log10(np.maximum(power,1.e-17)/np.maximum(reference,1.e-17))
    # Relative powers are invariant to a constant recording or output gain.
    tilt = [np.median(ratio(x[voiced],core[voiced])) for x in areas]
    ltas = [ratio(x[inside].sum(),core[inside].sum()) for x in areas]
    h1,h2,h4 = (pull(pwr,p,thinned,k) for k in (1.,2.,4.))
    h = np.clip(ac[voiced],.02,.9999)
    pressure = gaussian_filter1d(rms(x,1),2.)[inside]
    # Normalize the modulation spectrum for intensity. A Hann taper
    # suppresses spurious low-frequency energy from phrase boundaries.
    scaled = pressure/np.maximum(1.e-9,np.mean(pressure))
    m = abs(rfft((scaled-1.)*np.hanning(len(scaled)),n=2048))**2
    f = np.fft.rfftfreq(2048,d=.005)
    band5 = (f>=2.4)&(f<8.5)
    bandhi = (f>=9.)&(f<23.)
    region_m = (f>=.9)&(f<28.)
    centroid = np.sum(f[region_m]*m[region_m])/np.maximum(1.e-12,np.sum(m[region_m]))
    energy = rms(pressure)
    fric = np.percentile(level[strong&(ac<.55)],83.) if np.any(strong&(ac<.55)) else upper-25.
    return np.asarray([
        db(rms(signal16)),db(rms(x[strong].ravel())),np.log(len(inside)*.005),
        np.ptp(np.percentile(level[voiced],[10,90])),db(np.max(abs(y))/energy),
        np.std(scaled),ratio(m[bandhi].sum(),m[band5].sum()),
        np.median(abs(np.diff(activity))[strong[1:]&strong[:-1]]),
        np.median(f0),np.ptp(np.percentile(f0,[10,90])),
        np.median(abs(pitch[4:]-pitch[:-4])[valid]),np.median(h),
        np.median(10.*np.log10(h/(1.-h))),np.median(h1-h2),np.median(h1-h4),
        *tilt,*ltas,fric-np.median(level[voiced]),
        np.mean(voiced[inside]),np.log(.005*np.sum(voiced)),centroid])


def compare(rows,base):
    by_sex = defaultdict(list)
    for r in rows:
        by_sex[r["sex"]].append(r)
    result = {}
    for sex,subset in by_sex.items():
        d = avid.groups(subset)
        levels = sorted({r["mode"] for r in subset}-{base})
        by_mode = {}
        for name in levels:
            pairs = [(k,q[name],q[base]) for k,q in d.items() if name in q and base in q]
            if not pairs:
                continue
            x = np.stack([a["features"]-b["features"] for _,a,b in pairs])
            ids = np.asarray([k[0] for k,a,b in pairs])
            means = np.stack([np.median(x[ids==v],axis=0) for v in np.unique(ids)])
            pooled = np.percentile(x,[25,50,75],axis=0)
            med = np.median(means,axis=0)
            rng = np.random.default_rng(4053)
            # Resample voices for the corpus, texts for a single synthetic voice.
            units = means if len(means)>1 else x
            pick = rng.integers(0,len(units),(1200,len(units)))
            rep = np.median(units[pick],axis=1)
            boot = np.percentile(rep,[2.5,97.5],axis=0)
            by_mode[name] = dict(n=len(x),voices=len(means),pooled=pooled,med=med,interval=boot)
            if "db" in pairs[0][1]:
                sl = np.array([a["db"]-b["db"] for _,a,b in pairs])
                by_mode[name]["calibrated"] = np.percentile(sl,[25,50,75])
                by_mode[name]["spl_disagreement"] = np.percentile(abs(sl-x[:,0]),[50,90,100])
            print(sex,name,len(x),len(means),dict(zip(FIELDS,np.round(med,3).tolist())))
        result[sex] = by_mode
    return result


def observed():
    labels = avid.labels(avid.directory())
    summary = dict(**avid.CREDIT,representatives=avid.representatives(labels.values()),
                   transform="CRC verified SENT subset, 16 kHz. Paired with normal in same session.",
                   members=len(avid.index()),header_fields=avid.CAT)
    rows = []
    skipped = 0
    for r,x in avid.segmented():
        features = characterize(x)
        if features is None:
            skipped += 1
        else:
            rows.append(dict(r,features=features))
    summary.update(count=len(rows),rejected=skipped,contrasts=compare(rows,"normal"))
    return summary


def generated(options,modes=MODES,lines=LINES):
    from .identity import cast
    engine = cast()
    rows = []
    for j,(actor,sex) in enumerate(zip(engine,("Female","Male"))):
        for i,text in enumerate(lines):
            for name in modes:
                y,p = actor.render(text,mode=name,options=options)
                # Include any safety attenuation actually heard in the waveform.
                obs = characterize(resample_poly(y,2,3))
                if obs is None:
                    raise ValueError("Insufficient phonation in "+name)
                rows.append(dict(voice=j,session=0,sentence=i,sex=sex,mode=name,features=obs,
                            gain=float(p.output_gain)))
    return dict(settings=vars(options),lines=lines,count=len(rows),contrasts=compare(rows,"neutral"),
                minimum_gain={k:min(r["gain"] for r in rows if r["mode"]==k) for k in modes})


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label",default="E13_effort")
    ap.add_argument("--reference",action="store_true")
    ap.add_argument("--modes",nargs="+",default=MODES)
    ap.add_argument("--headroom",type=float,default=0.)
    ap.add_argument("--legacy-effort",action="store_true")
    args = ap.parse_args()
    if args.reference:
        data = observed()
    else:
        from exp_20_pybot_larynx.expressive.acting import Options
        settings = Options(renderer="flow",inflection="context",articulation="full",auto_breath=False,seed=551,
                           projection=not args.legacy_effort,headroom_db=args.headroom)
        data = generated(settings,args.modes)
    write_report(args.label+".json",dict(fields=FIELDS,**data))
