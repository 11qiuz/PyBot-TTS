"""Offline evaluation of Mandarin trajectories. Only the scorer needs ASR and speaker models.

The optional 'conversation' development set supplements the very short
ZH_DEV10 samples. Keep ZH_R1_20 separate until settings have been frozen.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf

from .zh_p9_trajectory_index import ROOT, VOICE, Voice
from .zh_p9_trajectory_voice import Articulation, Enrollment, MandarinVoice
from .zh_p9_phase2c_eval import _corpus, _digest, _references, _speakers, _source
from .zh_p9_phase2c import Mandarin2C
from .zh_p9_ceiling_ladder import SR, STUDIO_SEED, _ScoringRig, _write_pcm24
from .zh_nat_p6_bank import normalize_zh_cjk

EVALUATION = ROOT / "evaluation"
PROFILES = EVALUATION / "enrollment" / "v2"
BASELINES = ("clean_traj","p8_full","p8_s65_light")
LEGACY_OVERLAP = frozenset(("neuvillette","ssb0966"))
CONVERSATION = (
    "慢一点，地上有水，别滑倒了。",
    "你刚才说的那家店，我好像去过。",
    "早上好，今天想先听哪一首歌？",
    "把门关好以后，记得把钥匙放回原来的地方。",
    "我在楼下等你，穿蓝色外套的那个就是我。",
    "要是明天还下雨，我们就改在家里吃饭吧。",
    "先别急着回答，听我把话说完。",
    "这张照片是什么时候拍的？我怎么一点印象都没有？",
    "小朋友踮起脚尖，悄悄地推开了书房的门。",
    "从这里出发，过两个路口，左边就是图书馆。",
    "我以为你已经走了，没想到你还在这儿。",
    "给我一杯温水就好，谢谢。",
    "外面风太大了，窗户一直在响。",
    "这件事没那么简单，我们得坐下来好好商量一下。",
    "等车停稳了再下去，小心脚下的台阶。",
    "我想再确认一下，周五下午三点开会，对吗？",
)


def corpus(name):
    if name == "conversation":
        return [(f"talk_{i:02d}",s) for i,s in enumerate(CONVERSATION,1)]
    if name not in ("dev10","r1"):
        raise ValueError(name)
    return _corpus(name)


def profile(speaker,td):
    refs = _references(td)
    key = hashlib.sha256(b"".join(hashlib.sha256(p.read_bytes()).digest() for p in refs)).hexdigest()
    PROFILES.mkdir(parents=True,exist_ok=True)
    path = PROFILES/f"{speaker}_{key[:20]}.npz"
    if not path.exists():
        built = Enrollment.from_files(refs)
        if built.digest != key:
            raise ValueError("Enrollment changed while reading")
        built.write(path)
    out = Enrollment.read(path)
    if out.digest != key:
        raise ValueError("Stale profile")
    return out


def _file(name,sp,arm,uid):
    if arm in BASELINES and name != "conversation":
        return _source(name,sp,arm,uid)
    return EVALUATION/name/sp/arm/(uid+".wav")


def _baseline(sp,td,texts,name,arms):
    if not arms:
        return
    if name!="conversation":
        for uid,_ in texts:
            for arm in arms:
                if not _file(name,sp,arm,uid).is_file():
                    raise FileNotFoundError(_file(name,sp,arm,uid))
        return
    model = Mandarin2C(_references(td),policy=td["policy"],pid=f"p9_l6_{sp}_30s")
    for i,(uid,text) in enumerate(texts):
        for arm in arms:
            dst = _file(name,sp,arm,uid)
            if arm == "p8_s65_light":
                x = model.synthesize(text,seed=STUDIO_SEED+i)
            else:
                x = model.source(text,preset=arm,strength=.90,seed=STUDIO_SEED+i)
            _write_pcm24(dst,x)


def _render(job):
    sp,td,name,base,configs,bank = job
    texts = corpus(name)
    _baseline(sp,td,texts,name,base)
    if not configs:
        print(sp,"baselines complete",flush=True)
        return
    t = time.perf_counter()
    speaker = profile(sp,td)
    seconds = time.perf_counter()-t
    t = time.perf_counter()
    voice = Voice(bank)
    model = MandarinVoice(voice,speaker)
    setup = time.perf_counter()-t
    for arm,params in configs.items():
        if arm in BASELINES or not arm.isidentifier():
            raise ValueError(arm)
        model.art = Articulation(**params)
        elapsed,duration = [],[]
        folder = EVALUATION/name/sp/arm
        folder.mkdir(exist_ok=True,parents=True)
        for i,(uid,text) in enumerate(texts):
            t = time.perf_counter()
            x = model.synthesize(text,seed=STUDIO_SEED+i)
            elapsed.append(time.perf_counter()-t)
            if not np.isfinite(x).all() or not len(x) or np.max(np.abs(x)) < 1e-5:
                raise ValueError(f"Invalid output for {arm}/{sp}/{uid}")
            duration.append(len(x)/SR)
            _write_pcm24(_file(name,sp,arm,uid),x)
        record = dict(arm=arm,speaker=sp,corpus=name,bank=voice.meta,controls=asdict(model.settings),
                      articulation=asdict(model.art),profile=speaker.digest,
                      preparation_s=setup,profile_load_or_analysis_s=seconds,
                      cadence=asdict(model.cadence),duration_s=duration,elapsed_s=elapsed,
                      warm_rtf=sum(elapsed[1:])/sum(duration[1:]))
        (folder/"render.json").write_text(json.dumps(record,indent=2),encoding="utf8")
        print(sp,arm,"profile",round(seconds,2),"setup",round(setup,2),"RTF",round(record["warm_rtf"],3),flush=True)


def render(speakers,name,configs,*,workers=2,baselines=BASELINES,bank=VOICE):
    jobs = [(sp,td,name,baselines,configs,bank) for sp,td in speakers.items()]
    if workers==1:
        for job in jobs:
            _render(job)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_render,jobs))


def _independent(speakers):
    # The development speaker sparkle has no recordings outside of the 30 s
    # prompt. Do not count the same recordings as an independent comparison.
    used = {r["sha256"] for td in speakers.values() for r in td["ref_tiers"]["30s"]["clips"]}
    result = {}
    for k,td in speakers.items():
        paths = [Path(r["wav"]) for r in td["eval_real"] if r["sha256"] not in used]
        if td["split"] == "heldout" and (not paths or len(paths) != len(td["eval_real"])):
            raise ValueError(f"Missing or overlapping held-out references for {k}")
        result[k] = paths
    return result


def _verify(speakers,name):
    texts = corpus(name)
    frozen = {normalize_zh_cjk(t) for _,t in texts}
    if len(frozen)!=len(texts) or "" in frozen:
        raise ValueError("Empty or overlapping evaluation prompts")
    _independent(speakers)
    for k,td in speakers.items():
        for rows in (td["ref_tiers"]["30s"]["clips"],td["eval_real"]):
            for r in rows:
                if normalize_zh_cjk(r.get("text","")) in frozen:
                    raise ValueError(f"{k} enrollment or evaluation text overlap")
    return texts


def _aggregate(group,keys,arms):
    fields = ("ecapa","campp","cer","seconds","independent_ecapa","independent_campp")
    def mean(a,f):
        values = [group[k][a][f] for k in keys if group[k][a][f] is not None]
        return round(float(np.mean(values)),5) if values else None
    return {a:{f:mean(a,f) for f in fields} for a in arms}


def score(speakers,name,arms,split):
    texts = _verify(speakers,name)
    groups = {(sp,arm):[dict(id=uid,text=t,wav=str(_file(name,sp,arm,uid))) for uid,t in texts]
              for sp in speakers for arm in arms}
    all_wav = [(Path(r["wav"]),r["text"]) for group in groups.values() for r in group]
    stamp = _digest([k for k,t in all_wav])
    refs = {sp:_references(td) for sp,td in speakers.items()}
    other = _independent(speakers)
    files = [p for d in (refs,other) for rows in d.values() for p in rows]
    rig = _ScoringRig(load_asr=True,asr_cache_path=EVALUATION/"asr"/(stamp+".json"))
    rig.embed_both(files[0])
    with ThreadPoolExecutor(max_workers=4) as pool:
        job = pool.submit(rig.transcribe_batch,all_wav)
        for _ in pool.map(rig.embed_both,dict.fromkeys(files+[k for k,t in all_wav])):
            pass
        job.result()
    results = {}
    for sp in speakers:
        results[sp] = {}
        for arm in arms:
            g = groups[sp,arm]
            primary = rig.score_group(items=g,ref_paths=refs[sp])
            second = rig.score_group(items=g,ref_paths=other[sp],run_asr=False) if other[sp] else {}
            if primary["n"] != len(texts) or primary["cer"] is None:
                raise ValueError(f"Incomplete scoring of {sp}/{arm}")
            dur = [sf.info(r["wav"]).duration for r in g]
            results[sp][arm] = dict(ecapa=primary["ecapa_mean"],campp=primary["campplus_mean"],
                cer=primary["cer"],seconds=round(float(np.mean(dur)),4),
                independent_ecapa=second.get("ecapa_mean"),independent_campp=second.get("campplus_mean"))
    clean = [k for k in speakers if k not in LEGACY_OVERLAP]
    report = dict(corpus=name,split=split,items_per_speaker=len(texts),audio_sha256=stamp,
                  references_sha256=_digest(files),per_speaker=results,independent_keys=[k for k,v in other.items() if v],
                  means=_aggregate(results,list(speakers),arms),clean_keys=clean,
                  means_no_legacy_overlap=_aggregate(results,clean,arms) if clean else None)
    EVALUATION.mkdir(exist_ok=True,parents=True)
    path = EVALUATION/f"{name}_{split}_{stamp[:12]}.json"
    path.write_text(json.dumps(report,indent=2),encoding="utf8")
    print(path,flush=True)
    for arm,row in report["means"].items():
        print(arm,*(round(v,4) if v is not None else "N/A" for v in row.values()),flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus",choices=["dev10","conversation","r1"],default="dev10")
    p.add_argument("--split",choices=["dev","heldout"],default="dev")
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--mode",choices=["render","score","both"],default="both")
    p.add_argument("--bank",type=Path,default=VOICE)
    p.add_argument("--variants",type=Path,help="Optional JSON mapping arm names to articulation overrides")
    p.add_argument("--no-baselines",action="store_true")
    args = p.parse_args()
    speakers = _speakers(args.split)
    configs = json.loads(args.variants.read_text(encoding="utf8")) if args.variants else {"trajectory":{}}
    base = () if args.no_baselines else BASELINES
    _verify(speakers,args.corpus)
    if args.mode != "score":
        render(speakers,args.corpus,configs,workers=args.workers,baselines=base,bank=args.bank)
    if args.mode != "render":
        score(speakers,args.corpus,(*base,*configs),args.split)


if __name__=="__main__":
    main()
