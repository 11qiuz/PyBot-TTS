"""Offline audit for synthetic tone stability. Run in the isolated Praat venv.

Retain both independent measurements, all their denominators, and any disagreement
with the controller. No octave correction from the synthesis specification.
"""
from __future__ import annotations

import argparse
import json
import re
from types import SimpleNamespace

import numpy as np
import parselmouth as pm

from . import OUT
from .tone_check import risk,combine


def praat(y,indices):
    sound = pm.Sound(y.astype(float)/32767.,sampling_frequency=24000.)
    track = sound.to_pitch_ac(time_step=.005,pitch_floor=69.,pitch_ceiling=480.)
    pitch = track.selected_array["frequency"]
    # Nearest centre. Do not interpolate across a break in periodicity.
    q = np.rint((indices*.005-track.x1)/track.dx).astype(int)
    ok = (q>=0)&(q<len(pitch))
    return np.where(ok,pitch[np.clip(q,0,len(pitch)-1)],0.)


def log_st(hz):
    return 12.*np.log2(np.where(hz>0.,hz/200.,np.nan))


def track(label):
    if not re.fullmatch(r"[\w-]+",label):
        raise ValueError(label)
    data = json.loads((OUT/f"{label}.json").read_text(encoding="utf-8"))
    counts = {k:[] for k in ("local","praat","control")}
    ref = {}
    cases = []
    disagreement = {k:[0,0,0,0] for k in ("local","praat")}
    if not data["records"]:
        raise ValueError("Use tones --export to prepare the synthetic test set")
    for r in data["records"]:
        path = (OUT/r["pcm"]).resolve()
        if not path.is_relative_to(OUT.resolve()) or path.suffix!=".npz":
            raise ValueError(path)
        with np.load(path,allow_pickle=False) as x:
            found = praat(x["y"],x["frames"])
            readings = dict(local=x["local"],praat=log_st(found),control=log_st(x["f0"]))
        for k,q in disagreement.items():
            delta = abs(readings[k]-readings["control"])
            q[0] += int(np.isfinite(delta).sum())
            q[1] += int((delta>=1.5).sum())
            q[2] += int(((delta>=10.5)&(delta<=13.5)).sum())
            q[3] += int(delta.size)
        if r["mode"]=="neutral":
            ref[r["voice"],r["line"]] = r["lexical"],readings
            continue
        lex,base = ref[r["voice"],r["line"]]
        rows = {}
        for k,y in readings.items():
            a = SimpleNamespace(lexical=lex,pitch=base[k])
            b = SimpleNamespace(lexical=r["lexical"],pitch=y)
            out = risk(a,b)
            counts[k].extend(out)
            rows[k] = out
        for bundle in zip(*rows.values()):
            if not any(item["reversal"] or item["dip_lost"] for item in bundle):
                continue
            j = bundle[0]["index"]
            obj = dict(line=r["line"],mode=r["mode"],voice=r["voice"],char=bundle[0]["char"],index=j)
            for k,record in zip(rows,bundle):
                dist = abs(readings[k][j]-readings["control"][j])
                peak = np.max(dist[np.isfinite(dist)]) if np.isfinite(dist).any() else None
                obj[k] = dict(reversal=record["reversal"],dip_lost=record["dip_lost"],
                              delta=record["wave_delta"],dip=record["dip"],largest_deviation=peak)
            cases.append(obj)
    stats = {k:combine(rows) for k,rows in counts.items()}
    if data["summary"]!=stats["local"]:
        raise ValueError("Inconsistent export")
    details = {k:dict(voiced_overlap=n,outside_1_5_st=outside,octave=octave,total=total)
               for k,(n,outside,octave,total) in disagreement.items()}
    report = dict(source=label,version=pm.__version__,stats=stats,landmarks=details,cases=cases)
    print(stats,details)
    dest = (OUT/f"{label}_praat.json").resolve()
    if dest.parent!=OUT.resolve():
        raise ValueError(dest)
    dest.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    track(ap.parse_args().label)
