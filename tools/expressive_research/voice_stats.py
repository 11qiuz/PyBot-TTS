"""Estimate speaker-specific voice/effort covariation on a TRAIN-only sample.

Nothing here is imported by synthesis. Uses the repository's local aligned index
only to identify training tokens, timing and phones. No audio is exported.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256

import numpy as np
from scipy.fft import rfft
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfilt

from exp_20_pybot_larynx import SR, REPO_ROOT
from exp_20_pybot_larynx.acoustics.knowledge import get_splits, load_v15_index_cached
from .measure import db, frames, rms, period_track, write_report
from . import OUT


FIELDS = ("pitch_st","amp_db","0.8–2.2k","2.2–4.5k","4.5–8k","8–10.5k",
          "periodicity","hi_ac","within_amp_db","within_f0_st")


def group_ids():
    train, dev, held = get_splits()
    ranked = sorted(train, key=lambda u: sha256(("expressive-1/" + u).encode()).digest())
    if len(train) != 9666 or set(train) & (set(dev) | set(held)):
        raise RuntimeError("Unexpected split")
    return ranked


def record(utt, idx):
    rec = idx["train_utt_metas"][utt]
    wav_path = REPO_ROOT / "legacy/exp_v15_bznsyp_tts/bznsyp_data/BZNSYP/Wave" / (utt+".wav")
    sr, y = wavfile.read(wav_path)
    if y.dtype != np.int16 or sr != 48000:
        raise ValueError(str(wav_path))
    y = resample_poly(y / 32768., 1, 2)
    tokens = [idx["tokens"][idx["by_utt_syl"][utt, j]]
              for j in range(rec["n_syllables"]) if (utt,j) in idx["by_utt_syl"]]
    return y, tokens


def tracks(y):
    f0, ac, lag = period_track(y)
    mag = abs(rfft(frames(y) * np.hanning(720), n=1024, axis=-1))**2
    hz = np.arange(513) * SR / 1024
    def band(a,b):
        return 10*np.log10(np.maximum(1e-18, mag[:,(hz>=a)&(hz<b)].sum(axis=1)))
    core = band(120, 800)
    high = sosfilt(butter(4, (3500, 7000), fs=SR, btype="bandpass", output="sos"), y)
    obs = frames(high,840)
    a, b = obs[:,:480], np.take_along_axis(obs,lag[:,None]+np.arange(480),axis=1)
    high_ac = np.mean(a*b,axis=1) / np.maximum(rms(a,1)*rms(b,1),1e-15)
    amp = db(rms(frames(y,480),axis=1))
    return np.stack((12*np.log2(f0/247.72),amp,band(800,2200)-core,
                     band(2200,4500)-core,band(4500,8000)-core,
                     band(8000,10500)-core,ac,high_ac),axis=1)


def statistics(matrix, labels):
    """Robust within-cell regression after removing final × tone × boundary medians."""
    bins = defaultdict(list)
    for i,label in enumerate(labels):
        bins[label].append(i)
    X = np.zeros_like(matrix)
    valid = np.zeros(len(matrix),bool)
    for rows in bins.values():
        if len(rows)<8:
            continue
        X[rows] = matrix[rows] - np.median(matrix[rows],axis=0)
        valid[rows] = True
    X = X[valid]
    X = np.clip(X, *np.percentile(X,[3,97],axis=0))
    return {"n":len(matrix),"used":len(X),"fields":FIELDS,
            "p10_50_90":np.percentile(matrix,[10,50,90],axis=0).round(4),
            "per_st_within_phone_tone":(X[:,0] @ X / (X[:,0] @ X[:,0])).round(4),
            "per_db_within_phone_tone":(X[:,1] @ X / (X[:,1] @ X[:,1])).round(4),
            "joint_st_db":np.linalg.lstsq(X[:,:2],X,rcond=None)[0].round(4)}


def extract(count):
    idx = load_v15_index_cached()
    # Reserve 80 more TRAIN utterances separately for paired diagnostics.
    subset = group_ids()[80:80+count]
    cells, matrix, tone_shapes = [], [], defaultdict(list)
    for i,uid in enumerate(subset):
        x,tokens = record(uid,idx)
        a = tracks(x)
        for t in tokens:
            r = a[t.start_fr+t.split_fr:t.end_fr]
            if len(r)<12:
                continue
            region = r[round(.18*len(r)):round(.78*len(r))]
            core = region[(region[:,6]>.70)&(abs(region[:,0])<11.5)&(region[:,1]>-42.)]
            if len(core)<6:
                continue
            x_mid = np.median(core,axis=0)
            cells.append((t.final,t.tone,t.prosodic_break>=3))
            matrix.append(np.r_[x_mid,np.ptp(np.percentile(core[:,[1,0]],[10,90],axis=0),axis=0)])
            phase = np.linspace(0.,1.,len(r))
            tt = np.linspace(.05,.95,10)
            tone_shapes[str((t.tone,int(t.prosodic_break>=3)))].append(
                np.interp(tt,phase,r[:,1])-x_mid[1])
        if (i+1)%100==0:
            print(i+1,len(matrix),flush=True)
    report = statistics(np.array(matrix),cells)
    report.update(ids=subset, relative_level={key: {"n":len(rows),
        "median":np.median(rows,axis=0).round(3)} for key,rows in tone_shapes.items()})
    write_report("voice_stats.json",report)
    for k,v in report.items():
        if k not in ("ids","relative_level"):
            print(k,v)
    print("relative_level",report["relative_level"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count",type=int,default=640)
    extract(p.parse_args().count)
