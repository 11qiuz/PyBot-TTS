"""Extract the non-target AISHELL-3 broadcast subset for the Mandarin pilot.

Use the local, manually aligned material from Stage 7. Exclude the entire
SSB0966 voice and check IDs and normalized texts against the P9 manifest.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import time

import numpy as np
from scipy.io import wavfile

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.clone.profile import log_env_to_mel_dct
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from .zh_p9_trajectory_index import DIM, ROOT, SCHEMA, TOKEN, FRAME, _edge, pack
from .zh_p9_trajectory_phase import average, contribution

MANIFEST = EXP_DIR / "crossling_data/zh_male_broadcast/manifest_broadcast.json"
RAW = ROOT / "broadcast"
SOURCES = ("SSB1863","SSB0784","SSB0273","SSB0394","SSB0590")
MALE = ROOT / "male"


def training():
    from .zh_nat_p6_bank import collect_p6_zh_excluded_texts, normalize_zh_cjk
    d = json.loads(MANIFEST.read_text(encoding="utf8"))
    targets = json.loads((ROOT.parent/"heldout_manifest.json").read_text(encoding="utf8"))["targets"]
    if {k.lower() for k in SOURCES}.intersection(targets):
        raise ValueError("Target speaker in the broadcast shortlist")
    ids = set(d["held30_ids"])
    texts = collect_p6_zh_excluded_texts()
    for td in targets.values():
        rows = td["ref_tiers"]["60s"]["clips"]+td["eval_real"]
        ids.update(r["id"] for r in rows)
        texts.update(normalize_zh_cjk(r.get("text","")) for r in rows)
    return [r for r in d["utterances"] if r["speaker"] in SOURCES and r["id"] not in ids
            and normalize_zh_cjk(r["text"]) not in texts]


def _wave(row):
    rate, pcm = wavfile.read(row["path"])
    if rate != SR or pcm.ndim != 1 or pcm.dtype != np.int16:
        raise ValueError(f"Expected 24 kHz PCM16 mono, got {rate} / {pcm.shape} / {pcm.dtype}")
    return pcm[row["trim_start_sample"]:row["trim_stop_sample"]].astype(float)/32768


def _extract(row):
    path = RAW / (row["id"]+".npy")
    if path.exists():
        return len(np.load(path,allow_pickle=False))
    wave = _wave(row)
    env, f0, voiced, bap = analyze_true_harmonic_env(wave)
    level = 10*np.log10(1e-15 + np.mean(np.exp(2*env), axis=1))
    a = np.column_stack((np.where(voiced,f0,0.),level,bap,log_env_to_mel_dct(env,n_dim=DIM)))
    if len(a) < row["n_frames"] or not np.isfinite(a).all():
        raise ValueError(row["id"])
    temp = path.with_suffix(".tmp.npy")
    np.save(temp,a.astype(np.float16))
    temp.replace(path)
    return len(a)


def analyze(workers):
    rows = training()
    start = time.monotonic()
    RAW.mkdir(parents=True,exist_ok=True)
    print("Broadcast utterances",len(rows),flush=True)
    total = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,task in enumerate(as_completed([pool.submit(_extract,r) for r in rows]),1):
            total += task.result()
            if i==1 or i%200==0 or i==len(rows):
                print(i,total,round(time.monotonic()-start,1),flush=True)
    manifest = dict(ids=[r["id"] for r in rows],frames=total,
                    source_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest())
    (RAW/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")


def _labels(row, x, offset, median_hz):
    units = row["syllables"]
    voiced = x[:,0] > 60
    f = x[voiced,0].astype(float)
    median = float(np.median(f)) if len(f) else median_hz
    register = float(np.clip(median,.90*median_hz,1.10*median_hz))
    q = np.percentile(x[:,1],85)
    change = -19.5-q
    x[:,1] += change
    x[:,8] += change*np.log(10.)/20.*16.
    rows = []
    for i,u in enumerate(units):
        a, s, b = u["syl_start"], u["f_split"], u["syl_end"]
        if b-a < 8 or b-a-s < 4:
            continue
        seg = x[a+s:b]
        v = seg[:,0] > 60
        if v.sum() < 2:
            continue
        st = 12*np.log2(seg[v,0]/register)
        # Reject octave swaps, but retain natural third-tone dips.
        if np.mean(np.abs(st)>9.) > .36:
            continue
        contour = np.interp(np.arange(len(seg)),np.flatnonzero(v),st)
        pitch = [np.median(contour[max(0,j-2):j+3]) for j in (int(w*len(seg)) for w in (.2,.5,.8))]
        penalty = (np.abs(st)>8.).mean()*3 + np.mean(np.abs(np.diff(st))>2.)*3
        db = float(np.percentile(x[a:b,1],75))
        left = units[i-1] if i else None
        right = units[i+1] if i+1 < len(units) else None
        rows.append((
            int(row["id"][3:]), i, u["hanzi"], u["onset"], u["final"], u["tone"], not left, not right,
            left["final"] if left else "SIL", right["onset"] if right else "SIL",
            left["tone"] if left else 0, right["tone"] if right else 0,
            u["break"], u["punct_after"], u["pause_after_ms"], left["pause_after_ms"] if left else 0.,
            a+offset, b+offset, s, register, pitch, np.clip(db+23,-10,7), db,
            voiced[a:b].mean(), penalty, 0, 0,
        ))
    tokens = np.asarray(rows,dtype=TOKEN)
    tokens["left"] = _edge(x,tokens["start"]-offset)
    tokens["right"] = _edge(x,tokens["end"]-offset)
    return tokens


def compile_male(dest=MALE):
    rows = training()
    doc = json.loads((RAW/"manifest.json").read_text(encoding="utf8"))
    ids = [r["id"] for r in rows]
    if (ids != doc["ids"] or doc["source_sha256"] != hashlib.sha256(MANIFEST.read_bytes()).hexdigest()):
        raise ValueError("Broadcast split changed")
    dest.mkdir(exist_ok=True,parents=True)
    pos, tables, registers = 0, [], {}
    phase_ids, phases = [], []
    work = dest / "frames.tmp.npy"
    data = np.lib.format.open_memmap(work,mode="w+",dtype=FRAME,shape=(doc["frames"],))
    for sp in SOURCES:
        subset = [r for r in rows if r["speaker"]==sp]
        waves = [np.load(RAW/(r["id"]+".npy"),allow_pickle=False).astype(np.float32) for r in subset]
        hz = float(np.median(np.concatenate([x[x[:,0]>60,0] for x in waves])))
        registers[sp] = hz
        for r, x in zip(subset[:5], waves[:5]):
            phase_ids.append(r["id"])
            phases.append(contribution(_wave(r), x))
        for r,x in zip(subset,waves):
            tokens = _labels(r,x,pos,hz)
            data[pos:pos+len(x)] = pack(x)
            pos += len(x)
            tables.append(tokens)
        print(sp,len(subset),hz,pos,flush=True)
    if pos != len(data):
        raise ValueError("Missing broadcast frames")
    data.flush()
    del data
    table = np.concatenate(tables)
    phasor = average(phases)
    meta = dict(schema=SCHEMA,train=len(ids),frames=pos,tokens=len(table),cepstra=DIM,
                split_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                speakers=registers,phase_ids=phase_ids,phones=len(set(zip(table["onset"],table["final"]))),
                bytes=pos*FRAME.itemsize+table.nbytes)
    np.savez(dest/"units.tmp.npz",tokens=table,phasor=phasor,train_ids=ids,manifest=json.dumps(meta))
    work.replace(dest/"frames.npy")
    (dest/"units.tmp.npz").replace(dest/"units.npz")
    print(json.dumps(meta),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=10)
    parser.add_argument("--compile",action="store_true")
    args = parser.parse_args()
    if args.compile:
        compile_male()
    else:
        analyze(args.workers)
