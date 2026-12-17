"""Optional, separate process for independent measurements of synthetic waves only.

Run in the isolated environment containing just numpy and praat-parselmouth.
No import of this program or Praat from voice generation. Parameter ranges for
the full-utterance summary follow Li et al., Scientific Data (2026), OSF 9JYZC.
Spectral summaries use our own 24 kHz bandwidth. Compare within-engine shifts only.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import re
import sys

import numpy as np
import parselmouth as pm
from parselmouth.praat import call

from . import OUT

FIELDS = ("register_st","ln_cv","duration_ratio","hnr_db","jitter_pp","shimmer_pp",
          "level_db","centroid_24k_hz","width_24k_hz")


def spectrum(y,sr):
    blocks = np.lib.stride_tricks.sliding_window_view(np.pad(y,1024),2048)[::512]
    mass = abs(np.fft.rfft(blocks*np.hanning(2049)[:-1]))
    f = np.fft.rfftfreq(2048,d=1./sr)
    active = mass.sum(axis=1)>1.e-6
    mass = mass[active]
    mass /= mass.sum(axis=1,keepdims=True)
    center = mass@f
    width = np.sqrt(np.sum(mass*(f-center[:,None])**2,axis=1))
    return np.mean(center),np.mean(width)


def stats(y,sr):
    snd = pm.Sound(y,sampling_frequency=sr)
    pitch = snd.to_pitch_ac(pitch_floor=75.,pitch_ceiling=450.).selected_array["frequency"]
    reliable = pitch[pitch>0.]
    h = snd.to_harmonicity_cc(time_step=.01,minimum_pitch=75.,silence_threshold=.1,periods_per_window=1.)
    point = call(snd,"To PointProcess (periodic, cc)",75.,450.)
    allowed = (0.,0.,1.e-4,.020,1.30)
    jitter = call(point,"Get jitter (local)",*allowed)
    shimmer = call([snd,point],"Get shimmer (local)",*allowed,1.60)
    if len(reliable)<4:
        raise ValueError("Very little periodic speech")
    amp = 10.*np.log10(np.mean(y*y))
    v = np.array([np.mean(reliable),np.std(reliable,ddof=1),snd.duration,
                  call(h,"Get mean",0.,0.),100*jitter,100*shimmer,amp,*spectrum(y,sr)])
    return v,len(reliable)/len(pitch)


def contrast(a,b):
    d = a-b
    d[0] = 12*np.log2(a[0]/b[0])
    d[1] = np.log((a[1]/a[0])/(b[1]/b[0]))
    d[2] = a[2]/b[2]
    return d


def run(label):
    if not re.fullmatch("[A-Za-z0-9_-]{1,64}",label):
        raise ValueError("Use a local folder label")
    folder = (OUT/label).resolve()
    if folder.parent!=OUT.resolve():
        raise ValueError(label)
    meta = json.loads((folder/"metadata.json").read_text(encoding="utf-8"))
    values = {}
    rows = []
    with np.load(folder/"waveforms.npz",allow_pickle=False) as source:
        for r in meta["rows"]:
            y = source[r["key"]]
            if y.dtype!=np.int16 or y.ndim!=1 or meta["sr"]!=24000:
                raise ValueError("Unexpected signal")
            v,coverage = stats(y.astype(float)/32767.,meta["sr"])
            if not np.isfinite(v).all():
                raise ValueError(r["key"])
            values[r["i"],r["mode"]] = v
            rows.append({"key":r["key"],"f0":float(v[0]),"coverage":coverage,
                         "versus_dsp_st":float(12*np.log2(v[0]/r["wave_hz"]))})
    shifts = defaultdict(list)
    for (i,m),a in values.items():
        shifts[m].append(contrast(a,values[i,"neutral"]))
    quantiles = {}
    for m,v in shifts.items():
        quantiles[m] = np.percentile(v,[25,50,75],axis=0).round(4).tolist()
        print(m,np.round(quantiles[m][1],3).tolist())
    report = {"parselmouth":pm.__version__,"praat":pm.PRAAT_VERSION,"settings":meta["settings"],
              "axes":FIELDS,"synthetic_only":True,"n":len(rows),"by_mood":quantiles,
              "pitch_compared_to_dsp":rows}
    path = folder/"praat.json"
    if path.is_symlink() or path.resolve().parent!=folder:
        raise ValueError(path)
    path.write_text(json.dumps(report,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    print("absolute pitch difference, st",np.percentile([abs(r["versus_dsp_st"]) for r in rows],[50,90,99]))


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    run(ap.parse_args().label)
