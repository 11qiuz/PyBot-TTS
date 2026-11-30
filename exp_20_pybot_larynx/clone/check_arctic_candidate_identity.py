"""Check calibrated renders against independent real voices on different texts."""
import argparse
import json
from pathlib import Path

import numpy as np

from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.probe_sparkle_cross_text_identity import descriptor


def describe(path):
    return descriptor(data.read_wav_24k(path)).ravel()


def evaluate(folder, candidate):
    items = data.by_key(data.load_manifest())
    ids = sorted(data.load_split()["test_indices"])
    halves = [ids[::2], ids[1::2]]
    assert len(ids) == len(set(ids)) == 40
    real = {(s, sid): describe(data.REPO / items[s, sid]["path"]) for s in data.SPEAKERS for sid in ids}
    modes = ["real", "c0", "studio", candidate]
    rows = []
    for j, group in enumerate(halves):
        centers = {s: np.mean([real[s, sid] for sid in halves[1-j]], axis=0) for s in data.SPEAKERS}
        for sid in group:
            for s in data.SPEAKERS:
                other = next(sp for sp in data.SPEAKERS if s != sp)
                vectors = {"real": real[s,sid], "c0": describe(data.OUT/"renders"/"c0"/"n200"/f"{s}_{sid}.wav")}
                for condition in ("studio", candidate):
                    vectors[condition] = describe(folder/f"{s}_{sid}_{condition}.wav")
                metrics = {mode:dict(own=float(np.linalg.norm(vec-centers[s])),other=float(np.linalg.norm(vec-centers[other])),
                                     same_take=float(np.linalg.norm(vec-real[s,sid])))
                           for mode, vec in vectors.items()}
                rows.append(dict(speaker=s, sid=sid, scores=metrics))
    summary = {}
    for s in data.SPEAKERS:
        group = [r for r in rows if r["speaker"]==s]
        b = np.array([r["scores"]["studio"]["own"] for r in group])
        c = np.array([r["scores"][candidate]["own"] for r in group])
        delta = b-c
        draws = np.random.default_rng(20261129).integers(len(group), size=(5000,len(group)))
        summary[s] = dict(
            own_distance_mean={k:float(np.mean([r["scores"][k]["own"] for r in group])) for k in modes},
            same_take_distance_mean={k:float(np.mean([r["scores"][k]["same_take"] for r in group])) for k in modes},
            correct_of_40={k:sum(r["scores"][k]["own"]<r["scores"][k]["other"] for r in group) for k in modes},
            closer_count=int(sum(delta>0)),distance_gain=float(delta.mean()),
            paired_bootstrap95=np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist())
    result = dict(candidate=candidate,protocol="Each half of the 40 evaluation texts uses the other half's real "
                  "BDL and RMS recordings as fixed galleries. No same-text or enrollment items in gallery. "
                  "Euclidean distance in 36 voiced-frame cepstral quartiles, 120-6250 Hz, no explicit pitch or "
                  "level feature. Distance is in descriptor units. Real scores calibrate natural spread. "
                  "Intervals resample texts within each reader, with galleries fixed. No listening score.",
                  summary=summary,rows=rows)
    (folder/f"identity_{candidate}.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--candidate",default="dynamic")
    args=p.parse_args()
    evaluate(args.folder,args.candidate)
