"""Offline event diagnostics. Never imported by synthesis.

Y. Gong, J. Yu, J. Glass (ICASSP 2022), VocalSound. CC BY-SA 4.0.
https://github.com/YuanGongND/vocalsound
Only complete, CRC-verified laughter/sigh recordings from a 32 MiB prefix.
Aggregates are kept local under the same CC BY-SA 4.0 terms. No audio exports.
"""
from __future__ import annotations

import hashlib
import io
import re
import struct
import zlib

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks,resample_poly

from . import OUT
from .measure import db, frames, rms, period_track, write_report

SHA = "c2fd9d160a0f114744e1abe787d565673a2d673f66680fcfe8fda7e0488100a7"


def human():
    data = (OUT/"vs_prefix.bin").read_bytes()
    if hashlib.sha256(data).hexdigest()!=SHA:
        raise ValueError("Requires bytes 0-33554431 of the official 16kHz zip")
    for start in re.finditer(rb"PK\x03\x04",data):
        i = start.start()
        _,_,flags,method,_,_,_,_,size,n_len,extra = struct.unpack_from("<4s5H3I2H",data,i)
        name = data[i+30:i+30+n_len].decode()
        m = re.fullmatch(r"audio_16k/([fm])\d+_\d+_(sigh|laughter)\.wav",name)
        if not m or method!=8 or flags!=8 or not 50<size<=4_000_000:
            continue
        i += 30+n_len+extra
        dec = zlib.decompressobj(-15)
        block = data[i:i+size+2048]
        raw = dec.decompress(block,max_length=size+1)
        if not dec.eof or len(dec.unused_data)<16:
            continue
        tag,crc,length,original = struct.unpack_from("<4s3I",dec.unused_data)
        if (tag!=b"PK\x07\x08" or zlib.crc32(raw)!=crc or original!=len(raw)
            or original!=size or length!=len(block)-len(dec.unused_data)):
            raise ValueError("Broken member")
        sr,y = wavfile.read(io.BytesIO(raw))
        if sr!=16000 or y.dtype!=np.int16 or y.ndim!=1:
            raise ValueError("Unexpected audio")
        yield m[2],m[1],resample_poly(y.astype(float)/32768.,3,2)


def features(y):
    if len(y)<480 or not np.isfinite(y).all() or np.max(np.abs(y))<1.e-7:
        raise ValueError("Expected an audible, finite event lasting at least 20 ms")
    p,ac,_ = period_track(y,lo=82,hi=670)
    a = frames(y,600)
    level = db(rms(a,1))
    level -= np.percentile(level,99.)
    active = level>-20.
    voice = (ac>.65)&active
    smooth = db(gaussian_filter1d(rms(a,1),sigma=2.8))
    smooth -= smooth.max()
    peaks,_ = find_peaks(smooth,height=-15,prominence=4,distance=19)
    k = np.flatnonzero(active)
    step = np.diff(peaks)
    step = step[(step<76)&(step>18)]
    edges = np.flatnonzero(np.diff(np.r_[False,voice,False])).reshape(-1,2)
    lengths = np.diff(edges,axis=1).ravel()
    lengths = lengths[lengths>=6]
    rms_band = np.abs(np.fft.rfft(a*np.hanning(a.shape[1]),n=1024,axis=1))**2
    hz = np.arange(513)*24000/1024
    def band(lo,hi):
        return 10*np.log10(np.maximum(1e-18,rms_band[:,(hz>=lo)&(hz<hi)].sum(axis=1)))
    def median(v):
        return float(np.median(v)) if len(v) else None
    def spread(v):
        return float(np.ptp(np.percentile(v,[10,90]))) if len(v)>2 else None
    return dict(active_ms=(k[-1]-k[0]+1)*5.,n_peaks=len(peaks),
                pulse_ms=median(5*step), pulse_cv=np.std(step)/np.mean(step) if len(step)>1 else None,
                periodic=voice.sum()/active.sum(), corr=median(ac[active]),
                voiced_ms=median(5*lengths), f0=median(p[voice]),
                f0_span=spread(12*np.log2(p[voice])), peak_level_span=spread(smooth[peaks]),
                p_high=median((band(3300,6600)-band(145,1500))[active]),
                p_mid=median((band(1450,3300)-band(145,1450))[active]))


def quantiles(items):
    result = {}
    for key in items[0]:
        values = [z[key] for z in items if z[key] is not None]
        if values:
            result[key] = [*np.percentile(values,[25,50,75]).round(3),len(values)]
    return result


def main():
    real = {}
    for k,sex,y in human():
        v = features(y)
        real.setdefault(k,[]).append(v)
        if sex=="f":
            real.setdefault(k+"_f",[]).append(v)
    report = {"source":"Yuan Gong, Jin Yu, James Glass, VocalSound (ICASSP 2022)",
              "url":"https://github.com/YuanGongND/vocalsound",
              "license":"https://creativecommons.org/licenses/by-sa/4.0/",
              "prefix_sha256":SHA,"transformation":"Pooled descriptive quartiles and valid counts",
              "quantiles":{k:quantiles(a) for k,a in real.items()}}
    write_report("vs_reference.json",report)
    for k,v in report["quantiles"].items():
        print(k,v)


if __name__=="__main__":
    main()
