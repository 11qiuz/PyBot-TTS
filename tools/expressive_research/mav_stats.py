"""Offline, speaker-paired descriptive statistics for Montreal Affective Voices.

P. Belin, S. Fillion-Bilodeau & F. Gosselin, 2008. CC BY 4.0.
Zenodo v2 https://zenodo.org/records/17060901
No recordings, file paths or individual contours are exported or used for synthesis.
"""
from __future__ import annotations

from hashlib import sha256
import io
import re
import zipfile

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, resample_poly

from . import OUT
from .measure import db, frames, period_track, rms, write_report
from .event_stats import features, quantiles

SHA = "546a1cd26046fc77f6e7cfe57bc62a6056000c3d64d63830ed9131640f919a49"


def readings():
    path = OUT/"mav_17060901.zip"
    if sha256(path.read_bytes()).hexdigest()!=SHA:
        raise ValueError("Expected Sounds.zip from MAV v2")
    with zipfile.ZipFile(path) as f:
        for item in f.infolist():
            m = re.fullmatch(r"Sounds/(\d+)_([a-z]+)\.wav",item.filename)
            if not m:
                continue
            if item.file_size>1_000_000:
                raise ValueError("Unexpected length")
            sr,y = wavfile.read(io.BytesIO(f.read(item)))
            if sr!=44100 or y.dtype!=np.int16 or y.ndim!=1:
                raise ValueError("Unexpected format")
            yield m[1],m[2],resample_poly(y.astype(float)/32768.,80,147)


def gesture(y):
    data = features(y)
    f0,ac,_ = period_track(y,lo=82,hi=670)
    energy = db(gaussian_filter1d(rms(frames(y,600),1),sigma=2.45))
    energy -= energy.max()
    prominent = np.flatnonzero(energy>-18.)
    a,b = prominent[0],prominent[-1]
    peaks,_ = find_peaks(energy,height=-16,prominence=4.,distance=18)
    interval = np.diff(peaks)
    trough = [min(energy[i:j]) for i,j in zip(peaks,peaks[1:]) if j-i<96]
    tilt,shift,span = [],[],[]
    for i in peaks:
        if i<14 or i+14>=len(energy):
            continue
        z = energy[i-14:i+15]
        tilt.append(z[-8:].mean()-z[:8].mean())
        left = f0[i-8:i][ac[i-8:i]>.65]
        right = f0[i:i+8][ac[i:i+8]>.65]
        if len(left)>2 and len(right)>2:
            shift.append(12*np.log2(np.median(right)/np.median(left)))
        side = np.flatnonzero(z<z[14]-6.)
        before,after = side[side<14],side[side>14]
        span.append(5*((after[0] if len(after) else 28)-(before[-1] if len(before) else 0)))
    def md(v):
        return float(np.median(v)) if len(v) else None
    v = (energy>-18.)&(ac>.65)
    f = 12*np.log2(f0/230.)
    zones = np.linspace(a,b,4).round().astype(int)
    begin = f[zones[0]:zones[1]][v[zones[0]:zones[1]]]
    end = f[zones[2]:zones[3]][v[zones[2]:zones[3]]]
    data.update(crest_count=len(peaks), spacing_ms=md(interval*5.),dip_db=md(trough),
                width_6db_ms=md(span),late_minus_early_db=md(tilt),
                peak_motion_st=md(shift),duty_10db=float(np.mean(energy[a:b]>-10.)),
                phrase_motion_st=md(end)-md(begin) if len(begin) and len(end) else None)
    return data


def report():
    samples = {}
    for speaker,key,y in readings():
        samples.setdefault(speaker,{})[key] = gesture(y)
    if len(samples)!=10 or any(len(items)!=9 for items in samples.values()):
        raise ValueError("Missing speaker or style")
    stats = {}
    for key in next(iter(samples.values())):
        points = []
        for data in samples.values():
            value,base = data[key],data["neutral"]
            delta = 12*np.log2(value["f0"]/base["f0"]) if value.get("f0") and base.get("f0") else None
            points.append(dict(value,relative_pitch=delta))
        stats[key] = quantiles(points)
        print(key," ".join(f"{k}={stats[key][k][1]}" for k in
              ("active_ms","relative_pitch","periodic","spacing_ms","dip_db","width_6db_ms",
               "peak_motion_st","phrase_motion_st","duty_10db") if k in stats[key]))
    write_report("mav_summary.json",{"title":"Montreal Affective Voices, Zenodo v2",
                 "authors":"P. Belin, S. Fillion-Bilodeau & F. Gosselin",
                 "url":"https://zenodo.org/records/17060901","sha256":SHA,
                 "license":"https://creativecommons.org/licenses/by/4.0/",
                 "transform":"Resampling to 24 kHz and pooled descriptive quartiles with sample sizes",
                 "quantiles":stats})


if __name__=="__main__":
    report()
