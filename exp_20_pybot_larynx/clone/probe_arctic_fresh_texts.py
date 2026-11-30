"""Lock 20 fresh Arctic lines before synthesizing them and reading the recordings.

Run the lock, render, score phases in that order. Other frozen models can use
--label NAME --model-dir DIRECTORY for render and score on the identical list.
"""
import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import re
import wave
import zlib

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import resample_poly

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.build_bdl_rms_split import load_prompt_table
from exp_20_pybot_larynx.clone.check_arctic_candidate_identity import describe
from exp_20_pybot_larynx.clone.prepare_bdl_rms_audio import CACHE
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames,score
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile
from exp_20_pybot_larynx.clone.synthesize_arctic_phone import synthesize
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice,_rms_norm
from pybot_webui import engine

SAMPLES = EXP_DIR/"samples"
OUT = SAMPLES/"arctic_fresh_texts"
SPLIT = OUT/"frozen_texts.json"
MODEL = SAMPLES/"arctic_phone_output"
SALT = "PyBotTTS fresh BDL/RMS future batch 20261129 ordinal 1"
ID = re.compile(r"(?<![a-zA-Z0-9])b\d{4}(?![a-zA-Z0-9])")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def write(path, record):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")


def norm(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def lock():
    if SPLIT.is_file():
        print("Existing locked list",digest(SPLIT.read_bytes()))
        return
    prompts = load_prompt_table()  # only 'file' and 'text' parquet columns
    original = data.load_split()
    excluded = set(original["enroll_indices"]+original["test_indices"])
    orig_count = len(excluded)
    audit = {}
    selectors = ("arctic","bdl","english_","studio_en","uv_quantile_en","studio_paired")
    for path in sorted(SAMPLES.rglob("*")):
        if not path.is_file() or OUT in path.parents:
            continue
        relative = path.relative_to(SAMPLES)
        if not any(k in relative.parts[0] for k in selectors):
            continue
        hits = set(ID.findall(path.name))
        if path.suffix == ".json":
            hits.update(ID.findall(path.read_text(encoding="utf8",errors="ignore")))
        if hits:
            excluded.update(hits)
            audit.setdefault(relative.parts[0],set()).update(hits)
    # Drop duplicates and all transcripts previously used with another index.
    texts = {sid:norm(line) for sid,line in prompts["bdl"].items()}
    counts = Counter(texts.values())
    banned = {norm(tab[s]) for tab in prompts.values() for s in excluded if s in tab}
    pool = [s for s,txt in texts.items() if s.startswith("b") and int(s[1:])>=300 and
            s in prompts["rms"] and prompts["bdl"][s]==prompts["rms"][s] and txt and
            s not in excluded and txt not in banned and counts[txt]==1]
    order = sorted(pool,key=lambda s:digest((SALT+s).encode()))
    assert len(order)>=20 and orig_count==240
    locked = {p.name:digest(p.read_bytes()) for p in MODEL.iterdir()
              if p.suffix==".npz" or p.name in ("locked.json","bdl_n200.json","rms_n200.json")}
    write(SPLIT,{"status":"Frozen before rendering or reading fresh target audio",
                 "rule":"Both readers have byte-identical transcript; b0300 onwards. Drop the original 200 enrollment "
                        "and 40 tested prompts, every canonical b ID occurring in prior corpus experiment JSONs or "
                        "filenames in the scanned groups, and normalized duplicate texts. Sort admissible IDs by "
                        "SHA-256(salt + ID); use the first 20. No acoustic selection.",
                 "scope":"Scan covers locally recorded Arctic, BDL, English, Studio EN, UV quantile EN and Studio "
                         "paired sample folders including AWB/CLB experiments. It cannot establish novelty for "
                         "unrecorded previous experiments or every historical system asset.",
                 "salt":SALT,"eligible_count":len(pool),"prior_split_ids":orig_count,
                 "scanned_groups":{k:len(v) for k,v in audit.items()},
                 "excluded_ids":sorted(excluded),"phone_output_hashes":locked,
                 "rows":[{"sentence":s,"text":prompts["bdl"][s]} for s in order[:20]]})
    print("Locked",len(pool),"eligible",digest(SPLIT.read_bytes()),[r["sentence"] for r in json.loads(SPLIT.read_bytes())["rows"]])


def render(args, rows, locked):
    choice = json.loads((args.model_dir/"locked.json").read_text("utf8"))
    files = {p.name:digest(p.read_bytes()) for p in args.model_dir.iterdir()
             if p.suffix==".npz" or p.name in ("locked.json","bdl_n200.json","rms_n200.json")}
    if args.model_dir.resolve()==MODEL.resolve():
        assert files==locked["phone_output_hashes"]
    folder = OUT/args.label
    folder.mkdir(exist_ok=True,parents=True)
    hashes = {}
    studio=engine.LarynxStudioEngine()
    studio.ensure_ready()
    for sp in data.SPEAKERS:
        path = args.model_dir/f"{sp}_n200.json"
        if not path.exists():
            path = data.OUT/"profiles"/f"{sp}_n200.json"
        profile = VoiceCloneProfile.from_json(path.read_text("utf8"))
        assert profile.n_clips==200
        for row in rows:
            sid,line = row["sentence"],row["text"]
            clip_id = digest(line.encode())[:16]
            slot = "route_profile"
            with studio._clone_lock:
                studio._clone_profiles[slot] = replace(profile,profile_id=slot)
            seed = zlib.crc32(line.encode()) % 1_000_000
            clip = studio.synthesize_segment(line,{"clone_profile_id":slot,"seed":seed},clip_id=clip_id)
            assert clip.n_en and not clip.n_zh
            candidate = synthesize(line,sp,args.model_dir,studio)
            for label,blob in (("studio",clip.wav_bytes),(args.label,candidate)):
                path = folder/f"{sp}_{sid}_{label}.wav"
                path.write_bytes(blob)
                hashes[path.name]=digest(blob)
    write(folder/"rendered.json",{"split_sha256":digest(SPLIT.read_bytes()),"choice":choice,
                                  "model_hashes":files,"wav_hashes":hashes})
    print("Frozen renders",len(hashes),flush=True)


def read_wave(blob, expected_rate):
    with wave.open(io.BytesIO(blob),"rb") as f:
        assert (f.getsampwidth(),f.getnchannels(),f.getframerate()) == (2,1,expected_rate)
        return np.frombuffer(f.readframes(f.getnframes()),"<i2").astype(float)/32768.


def evaluate(args, rows):
    folder = OUT/args.label
    provenance = json.loads((folder/"rendered.json").read_text("utf8"))
    assert provenance["split_sha256"]==digest(SPLIT.read_bytes()) and len(provenance["wav_hashes"])==80
    # Inventory verification precedes opening any new target recordings.
    for name,h in provenance["wav_hashes"].items():
        assert digest((folder/name).read_bytes())==h
    wanted={r["sentence"] for r in rows}
    result = []
    for sp in data.SPEAKERS:
        reader=pq.ParquetFile(next(CACHE.glob(f"{sp}-*.parquet")))
        references={}
        for batch in reader.iter_batches(columns=["file","audio"],batch_size=24):
            for raw in batch.to_pylist():
                sid=Path(raw["file"]).stem.split("-")[-1]
                if sid in wanted:
                    blob=raw["audio"]["bytes"]
                    references[sid]=blob
                    d=OUT/"recordings"
                    d.mkdir(exist_ok=True)
                    (d/f"{sp}_{sid}.wav").write_bytes(blob)
        assert set(references)==wanted
        for row in rows:
            sid=row["sentence"]
            ref=_rms_norm(_active_slice(resample_poly(read_wave(references[sid],16000),3,2),None,None))
            full=read_wave((folder/f"{sp}_{sid}_studio.wav").read_bytes(),SR)
            candidate=read_wave((folder/f"{sp}_{sid}_{args.label}.wav").read_bytes(),SR)
            active=_active_slice(full,None,None)
            start=(active.ctypes.data-full.ctypes.data)//full.itemsize
            same_clock=len(candidate)==len(full)
            candidate=candidate[start:start+len(active)] if same_clock else _active_slice(candidate,None,None)
            measured={}
            for key,scale,sr in (("full",1,SR),("below_6khz",2,SR//2)):
                reference=ref if scale==1 else resample_poly(ref,1,scale)
                feat=mel_frames(reference,sr)
                values={}
                for name,w in (("studio",active),(args.label,candidate)):
                    normalized=_rms_norm(w)
                    values[name]=score(feat,normalized if scale==1 else resample_poly(normalized,1,scale),sr=sr)
                measured[key]=values
            result.append(dict(speaker=sp,**row,scores=measured,equal_clock=same_clock,
                               reference_sha256=digest(references[sid])))
    scores={}
    for band in result[0]["scores"]:
        text_gain=[]
        vals=[[r["scores"][band]["studio"],r["scores"][band][args.label]] for r in result]
        base,corrected=np.asarray(vals).T
        gain=base-corrected
        for row in rows:
            text_gain.append(np.mean([v for r,v in zip(result,gain) if r["sentence"]==row["sentence"]]))
        boot=np.random.default_rng(20261129).integers(20,size=(10000,20))
        scores[band]=dict(baseline=float(base.mean()),candidate=float(corrected.mean()),gain_db=float(gain.mean()),
                          paired_text_ci95=np.quantile(np.asarray(text_gain)[boot].mean(1),[.025,.975]).tolist(),
                          improved_recordings=int((gain>0).sum()),improved_texts=int((np.asarray(text_gain)>0).sum()),
                          by_reader={s:{"studio":float(base[[r["speaker"]==s for r in result]].mean()),
                                        "candidate":float(corrected[[r["speaker"]==s for r in result]].mean()),
                                        "improved":int((gain[[r["speaker"]==s for r in result]]>0).sum())}
                                     for s in data.SPEAKERS})
    write(folder/"scores.json",dict(rows=result,summary=scores,split_sha256=digest(SPLIT.read_bytes()),
              metric="Centered 40-band project DTW Mel-LSD. Full 24 kHz or resample all to 12 kHz before analysis "
                     "for the below-6-kHz check. Normalize each active crop. Same-clock candidates use the baseline "
                     "crop. Bootstrap over prompt IDs, both readers together. No results selected by score."))
    print(scores,flush=True)


def identity(args, rows):
    folder = OUT/args.label
    items = data.by_key(data.load_manifest())
    gallery_ids = data.load_split()["test_indices"]
    assert not {r["sentence"] for r in rows}.intersection(gallery_ids)
    assert len(gallery_ids)==40
    centers = {s:np.mean([describe(data.REPO/items[s,sid]["path"]) for sid in gallery_ids],axis=0)
               for s in data.SPEAKERS}
    measurements=[]
    for r in rows:
        for s in data.SPEAKERS:
            prefix=f"{s}_{r['sentence']}"
            paths={"real":OUT/"recordings"/f"{prefix}.wav","studio":folder/f"{prefix}_studio.wav",
                   args.label:folder/f"{prefix}_{args.label}.wav"}
            metrics={}
            for name,path in paths.items():
                v=describe(path)
                metrics[name]={k:float(np.linalg.norm(v-c)) for k,c in centers.items()}
            measurements.append(dict(speaker=s,sentence=r["sentence"],distance=metrics))
    summaries={}
    for s in data.SPEAKERS:
        sub=[r for r in measurements if r["speaker"]==s]
        t=next(sp for sp in data.SPEAKERS if sp!=s)
        info={}
        for name in ("real","studio",args.label):
            d=np.array([[r["distance"][name][x] for x in (s,t)] for r in sub])
            info[name]=dict(mean_distance_to_own=float(d[:,0].mean()),correct=int((d[:,0]<d[:,1]).sum()))
        delta=np.array([r["distance"]["studio"][s]-r["distance"][args.label][s] for r in sub])
        draws=np.random.default_rng(20261129).integers(20,size=(10000,20))
        info["paired_gain"]=dict(mean=float(delta.mean()),closer_to_own=int((delta>0).sum()),
                                 paired_ci95=np.quantile(delta[draws].mean(1),[.025,.975]).tolist())
        summaries[s]=info
    write(folder/"identity.json",dict(protocol="Fixed distinct-text real gallery from the 40 prior evaluation prompts "
              "per speaker. Distance to the gallery mean in 36 voiced-frame cepstral quartiles, not a perceptual score.",
              gallery_ids=gallery_ids,summary=summaries,rows=measurements))
    print(summaries,flush=True)


def compare(args, rows):
    previous, current = "joint", args.label
    condition = [previous, current]
    assert current != previous
    scores, identities = {}, {}
    for label in condition:
        folder = OUT/label
        values = json.loads((folder/"scores.json").read_text("utf8"))
        assert values["split_sha256"] == digest(SPLIT.read_bytes())
        scores[label] = {(r["speaker"],r["sentence"]):r for r in values["rows"]}
        identities[label] = {(r["speaker"],r["sentence"]):r for r in
                             json.loads((folder/"identity.json").read_text("utf8"))["rows"]}
    comparisons = []
    for prompt in rows:
        for speaker in data.SPEAKERS:
            key = speaker,prompt["sentence"]
            old, new = (scores[b][key] for b in condition)
            assert old["reference_sha256"]==new["reference_sha256"]
            for band in old["scores"]:
                assert abs(old["scores"][band]["studio"]-new["scores"][band]["studio"])<1e-5
            measures = {band:{"studio":old["scores"][band]["studio"],previous:old["scores"][band][previous],
                              current:new["scores"][band][current]} for band in old["scores"]}
            a,b = (identities[n][key]["distance"] for n in condition)
            assert abs(a["studio"][speaker]-b["studio"][speaker])<1e-5
            measures["own_gallery_distance"]={"studio":a["studio"][speaker],previous:a[previous][speaker],
                                              current:b[current][speaker]}
            comparisons.append(dict(**prompt,speaker=speaker,measures=measures))
    summary = {}
    draws = np.random.default_rng(20261129).integers(len(rows),size=(10000,len(rows)))
    for metric in comparisons[0]["measures"]:
        info = {}
        for old in ["studio",previous]:
            x = np.array([r["measures"][metric][old] for r in comparisons]).reshape(len(rows),2)
            y = np.array([r["measures"][metric][current] for r in comparisons]).reshape(len(rows),2)
            gains = x-y
            paired = gains.mean(axis=1)
            info[old+"_to_"+current] = dict(start=float(x.mean()),end=float(y.mean()),gain=float(paired.mean()),
                ci95=np.percentile(paired[draws].mean(axis=1),[2.5,97.5]).tolist(),
                improved_items=int((gains>0).sum()),improved_texts=int((paired>0).sum()),
                by_speaker={s:{"start":float(x[:,j].mean()),"end":float(y[:,j].mean()),
                    "gain":float(gains[:,j].mean()),"improved":int((gains[:,j]>0).sum()),
                    "ci95":np.percentile(gains[:,j][draws].mean(axis=1),[2.5,97.5]).tolist()}
                            for j,s in enumerate(data.SPEAKERS)})
        summary[metric]=info
    write(OUT/current/"comparison.json",dict(protocol="Identical frozen prompts and real recordings; equal weight by "
          "text, paired text bootstrap, two speakers per draw. Frozen prior joint vs current published outcome.",
          summary=summary,rows=comparisons))
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("lock","render","score","identity","compare"))
    parser.add_argument("--label",default="joint")
    parser.add_argument("--model-dir",type=Path,default=MODEL)
    args=parser.parse_args()
    if args.phase=="lock":
        lock()
    else:
        report=json.loads(SPLIT.read_text("utf8"))
        if args.phase=="render":
            render(args,report["rows"],report)
        elif args.phase=="identity":
            identity(args,report["rows"])
        elif args.phase=="compare":
            compare(args,report["rows"])
        else:
            evaluate(args,report["rows"])
