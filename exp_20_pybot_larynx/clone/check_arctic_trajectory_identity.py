"""Compare candidate dynamic speaker differences on the fixed original 28-text clock.

From the repository root, run python -m exp_20_pybot_larynx.clone.check_arctic_trajectory_identity.
Append --candidate NAME DIRECTORY SUFFIX for additional DIRECTORY/{speaker}_{sentence}_{suffix}.wav
and the companion DIRECTORY/{speaker}_{sentence}_studio.wav. Supply --output to keep separate audits.
"""
import argparse
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile

from exp_20_pybot_larynx import EXP_DIR


SAMPLES = EXP_DIR / "samples"
AUDIT = SAMPLES / "bdl_rms_route_audit"
PRIOR = AUDIT / "listening_01"
spec = importlib.util.spec_from_file_location("within_sentence", PRIOR / "within_sentence.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


def read_pcm(path):
    sr, y = wavfile.read(path)
    assert sr == 24000 and y.dtype == np.int16 and y.ndim == 1, path
    return y


def pad_and_verify(directory, suffix, prefix, full, temp):
    reference = read_pcm(directory / f"{prefix}_studio.wav").astype(float)
    candidate = read_pcm(directory / f"{prefix}_{suffix}.wav")
    assert len(reference) == len(candidate)
    source = full.astype(float)
    ix = np.flatnonzero(np.abs(source) >= .02 * np.max(np.abs(source)))
    start, end = max(0, ix[0] - 480), min(len(full), ix[-1] + 481)
    assert len(reference) == end-start, f"Studio active trim length disagrees for {prefix}/{suffix}"
    target = source[start:end]
    gain = np.dot(reference,target)/np.dot(target,target)
    error = np.abs(reference - gain * target)
    assert gain > 0 and error.max() < 1.6 and np.mean(error**2)**.5 < .7, (prefix,error.max(),gain)
    padded = np.zeros_like(full)
    padded[start:end] = candidate
    wavfile.write(temp, 24000, padded)
    return old.features(temp), {"start":int(start),"end":int(end),"length":len(full),"gain":float(gain),
                                "baseline_max_pcm_error":float(error.max())}


def one_sentence(sid, candidates, temp, prior_result):
    feat, checks = {}, {}
    for sp in old.SPEAKERS:
        prefix = f"{sp}_{sid}"
        paths = {"real":old.CORPUS/"wav"/sp/f"{prefix}.wav",
                 "c0":old.CORPUS/"renders"/"c0"/"n200"/f"{prefix}.wav",
                 "n3":AUDIT/"renders"/"n3"/f"{prefix}.wav","n200":AUDIT/"renders"/"n200"/f"{prefix}.wav"}
        for label,path in paths.items():
            feat[label,sp] = old.features(path)
        full = read_pcm(paths["n200"])
        for label, folder, suffix in candidates:
            feat[label,sp], checks[f"{sp}/{label}"] = pad_and_verify(folder, suffix, prefix, full, temp)
    left, right = [feat["real",s]["align"] for s in old.SPEAKERS]
    template = np.mean([feat[b,s]["align"] for b in ("n3","n200") for s in old.SPEAKERS],axis=0)
    originals = (np.arange(len(left)),old.warp(left,right))
    c0_clock = tuple(np.minimum(i,len(feat["c0",s]["cep"])-1) for i,s in zip(originals,old.SPEAKERS))
    routes = {"bdl_pivot":old.warp(left,template),"rms_pivot":old.warp(right,template)[originals[1]],
              "linear_native":np.rint(np.linspace(0,len(template)-1,len(left))).astype(int)}
    result = {}
    labels = list(old.BRANCHES)+[label for label,_,_ in candidates]
    for route,clock in routes.items():
        maps = {label:(clock,clock) for label in labels}
        maps.update(real=originals,c0=c0_clock)
        for mode in ("periodic","active"):
            masks = {b:np.logical_and.reduce([feat[b,s][mode][ix] for s,ix in zip(old.SPEAKERS,maps[b])])
                     for b in labels}
            fixed = np.logical_and.reduce([masks[b] for b in old.BRANCHES])
            for mask_name,mask in (("fixed",fixed),("common",np.logical_and.reduce(list(masks.values())))):
                assert mask.sum() >= 8
                differences = {b:feat[b,"rms"]["cep"][maps[b][1][mask]]-feat[b,"bdl"]["cep"][maps[b][0][mask]]
                               for b in labels}
                scores = {b:old.measures(differences["real"],differences[b]) for b in labels if b!="real"}
                if mask_name == "fixed":
                    expected = prior_result["experiments"][f"{route}_{mode}"]
                    assert int(mask.sum()) == expected["frames"]
                    for b in old.BRANCHES[1:]:
                        for met,val in scores[b].items():
                            assert np.isclose(val,expected["branches"][b][met],atol=1e-9), (sid,b,met)
                result[f"{route}_{mode}_{mask_name}"] = {"frames":int(mask.sum()),"branches":scores}
    return {"sentence":sid,"clocks":checks,"experiments":result}


def summary(rows):
    n = len(rows)
    draws = np.random.default_rng(20261129).integers(0,n,size=(10000,n))
    result = {}
    for setting in rows[0]["experiments"]:
        group = [r["experiments"][setting] for r in rows]
        stat = {"frames":sum(r["frames"] for r in group),"branches":{}}
        for label in group[0]["branches"]:
            branch = {}
            for metric in ("cos","rel_error","amp_ratio","shift_cos"):
                values = np.asarray([r["branches"][label][metric] for r in group])
                diff = values-np.asarray([r["branches"]["n200"][metric] for r in group])
                branch[metric] = {"mean":float(values.mean()),"delta":float(diff.mean()),
                                  "paired_95pct":np.quantile(diff[draws].mean(1),[.025,.975]).tolist(),
                                  "higher":int((diff>0).sum())}
            stat["branches"][label] = branch
        result[setting] = stat
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate",nargs=3,action="append",metavar=("NAME","DIRECTORY","SUFFIX"),default=[])
    ap.add_argument("--output",type=Path,default=SAMPLES/"arctic_trajectory_identity"/"scores.json")
    args = ap.parse_args()
    candidates = [("phone",SAMPLES/"arctic_phone","joint"),("dynamic",SAMPLES/"arctic_output_calibration","dynamic")]
    candidates.extend((label,Path(folder),suffix) for label,folder,suffix in args.candidate)
    labels = [v[0] for v in candidates]
    assert len(set(labels))==len(labels) and not set(labels).intersection(old.BRANCHES)
    ids = json.loads((AUDIT/"partial_manifest.json").read_text("utf8"))["complete_ids"]
    prior = {r["sentence"]:r for r in json.loads((PRIOR/"within_sentence_scores.json").read_text("utf8"))["rows"]}
    assert len(set(ids))==len(ids)==28
    with TemporaryDirectory() as directory:
        temp = Path(directory)/"padded.wav"
        rows = [one_sentence(s, candidates, temp, prior[s]) for s in ids]
    aggregation = summary(rows)
    out = {"method":"Use original 28-prompt BDL/RMS PCM, pooled n3/n200 native warp and real-real DTW; candidates "
                   "never contribute to the mapping. Reconstruct each crop on full 24 kHz n200 clock, pad with zeros; "
                   "verify active trim and gain-matched original vs each saved cropped baseline before scoring. "
                   "Subtract each utterance's static speaker difference. Fixed mask is the exact historical "
                   "intersection on 8 original waveforms. Common mask also requires all candidates to be active/"
                   "periodic on each accepted frame. Equal weight per text. Bootstrap resamples texts with fixed speakers.",
           "limits":"Measures dynamic low-order cepstral differences only. The same-take C0 inherits source timing. "
                    "Padded candidate tails contain no observed samples. Fixed masks are independent of candidates, "
                    "whereas common masks may change when a candidate is added. No inference about listener identity.",
           "candidates":{c:{"dir":str(p),"suffix":s} for c,p,s in candidates},"summary":aggregation,"rows":rows}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for k in ("bdl_pivot_periodic_fixed","bdl_pivot_periodic_common","rms_pivot_periodic_common"):
        q = aggregation[k]
        print(k,q["frames"],{n:[round(v[t]["mean"],4) for t in ("cos","rel_error","amp_ratio")]
                              for n,v in q["branches"].items()},flush=True)


if __name__ == "__main__":
    main()
