"""Compare two real readings of the same embedded Mandarin five-syllable phrase."""
from collections import defaultdict
import argparse
import hashlib
import json
from unittest.mock import patch

import numpy as np
from scipy.signal import correlate

from exp_20_pybot_larynx import HOP
from exp_20_pybot_larynx.clone.probe_zh_context_trajectory import (
    EXP_DIR, SR, _rms_norm, _active_slice, crossling, engine, get_splits,
    load_v15_index_cached, compute_spectral_distances, read_bznsyp_wav_24k,
)
from exp_20_pybot_larynx.clone.render_bilingual_id import render_c0


def rank(key):
    return hashlib.sha256(repr(key).encode("utf8")).digest()


def phrase_groups(index, ids, length):
    groups = defaultdict(list)
    by_syl = index["by_utt_syl"]
    for uid in ids:
        meta = index["train_utt_metas"][uid]
        seq = [index["tokens"][by_syl[uid, i]] if (uid,i) in by_syl else None
               for i in range(meta["n_syllables"])]
        for i in range(len(seq)-length+1):
            span = seq[i:i+length]
            if any(t is None for t in span) or any(t.pause_after_ms > 70 for t in span[:-1]):
                continue
            key = tuple((t.hanzi,t.onset,t.final,t.tone) for t in span)
            groups[key].append((uid,i))
    return groups


def find_pairs(index, train):
    groups = phrase_groups(index, train, 5)
    seen = set()
    pairs = []
    for key in sorted((k for k,v in groups.items() if len({uid for uid,_ in v})>=2), key=rank):
        options = [p for p in sorted(groups[key],key=rank) if p[0] not in seen]
        if not options:
            continue
        a = options[0]
        b = next((p for p in options[1:] if p[0]!=a[0]),None)
        if b:
            pairs.append((key,a,b))
            seen.update((a[0],b[0]))
    return pairs


def cross_split_pairs(index, train, dev):
    used = set()
    pairs = []
    for length in (5,4,3):
        targets = phrase_groups(index, dev, length)
        pool = phrase_groups(index, train, length)
        for key in sorted(targets.keys() & pool.keys(), key=rank):
            a = next((p for p in sorted(targets[key],key=rank) if p[0] not in used),None)
            b = next((p for p in sorted(pool[key],key=rank) if p[0] not in used),None)
            if a and b:
                used.update((a[0],b[0]))
                pairs.append((key,a,b))
    return pairs


def render_span(studio, uid, text, key):
    by_chunk, timeline = {}, []
    original_run, original_concat = crossling.build_zh_run_control, crossling._concat_controls
    def run(*args, **kwargs):
        spans = []
        ctrl, info = original_run(*args, spans_out=spans, **kwargs)
        by_chunk[id(ctrl)] = spans
        return ctrl, info
    def concat(chunks):
        offset = 0
        for j,(ctrl,pause) in enumerate(chunks):
            for s in by_chunk.get(id(ctrl),[]):
                timeline.append(((s.hanzi,s.onset,s.final,s.tone), offset+s.start_fr, offset+s.end_fr))
            offset += len(ctrl.voiced)
            if j < len(chunks)-1 and pause >= 20:
                offset += max(1,int(round(pause/5)))
        out = original_concat(chunks)
        assert offset == len(out.voiced)
        return out
    with patch.object(crossling, "build_zh_run_control", run), patch.object(crossling,"_concat_controls",concat):
        wav = studio.synthesize_segment(text,clip_id=uid).samples
    phone_keys = [v[0] for v in timeline]
    n = len(key)
    matches = [i for i in range(len(timeline)-n+1) if tuple(phone_keys[i:i+n]) == key]
    if len(matches)!=1:
        return None
    i = matches[0]
    return wav[HOP*timeline[i][1]:HOP*timeline[i+n-1][2]]


def score(a,b):
    a,b = (_rms_norm(_active_slice(w,None,None)) for w in (a,b))
    return compute_spectral_distances(a,b,sr=SR)["mel_lsd_db"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cross-split", action="store_true")
    args = parser.parse_args()
    index = load_v15_index_cached()
    train,dev,_ = get_splits()
    pairs = cross_split_pairs(index,train,dev) if args.cross_split else find_pairs(index,train)
    output = EXP_DIR / "samples" / "zh_repeated_phrases"
    output.mkdir(exist_ok=True,parents=True)
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    rows = []
    skipped = defaultdict(int)
    for key,a,b in pairs:
        reals, synthetics = [], []
        for uid,i in (a,b):
            meta = index["train_utt_metas"][uid]
            wav = read_bznsyp_wav_24k(EXP_DIR.parent/"legacy"/meta["wav_path"])
            start,end = [index["tokens"][index["by_utt_syl"][uid,j]] for j in (i,i+len(key)-1)]
            reals.append(wav[start.start_fr*HOP:end.end_fr*HOP])
            if not args.cross_split or uid in dev:
                synthetics.append(render_span(studio,uid,meta["text"],key))
        if any(w is None for w in synthetics):
            skipped["text pronunciation or ambiguous location"] += 1
            continue
        x,y = reals
        xcorr = np.max(np.abs(correlate(x,y,method="fft"))) / (np.linalg.norm(x)*np.linalg.norm(y))
        if xcorr > .85:
            skipped["possible same waveform"] += 1
            continue
        same_real = score(x,y)
        synth = [score(w,s) for w,s in zip(reals,synthetics)]
        c0_inputs = reals[:1] if args.cross_split else reals
        ceiling = [score(w,render_c0(_rms_norm(w),123)) for w in c0_inputs]
        row = dict(text="".join(k[0] for k in key), recording_ids=[a[0],b[0]],
                   start_syllable=[a[1],b[1]],real_seconds=[len(w)/SR for w in reals],
                   max_normalized_xcorr=float(xcorr),real_to_real=same_real,
                   text_to_own_recordings=synth, c0_to_own_recordings=ceiling)
        if not rows:
            example = output / ("cross_split_example" if args.cross_split else "five_syllable_example")
            example.mkdir(exist_ok=True)
            for label, wav in (("real_a",x), ("real_b",y), ("text_a",synthetics[0]),
                               ("c0_a",render_c0(_rms_norm(x),123))):
                (example/f"{label}.wav").write_bytes(engine.encode_wav_bytes(_rms_norm(wav)))
        rows.append(row)
        if len(rows) % 8 == 0: print("scored",len(rows),flush=True)
        if len(rows)==40 and not args.cross_split: break
    rng = np.random.default_rng(123)
    selection = ("One DEV target per pair, other reading in TRAIN. Prefer 5, then 4, then 3 consecutive identical syllables. "
                 "Report native and C0 only against the unseen DEV recording. " if args.cross_split else
                 "Five consecutive syllables from TRAIN only. Report native and C0 against both recordings. ")
    report = dict(selection=selection + "Identical characters/onsets/finals/tones, internal annotated pauses <=70ms. "
                            "Deterministically hash-order distinct phrases and unique source sentences. "
                            "Require the native text front end to produce the annotated phones in each scored synthetic carrier. "
                            "Exclude candidate duplicate waveforms when peak full-energy-normalized cross-correlation exceeds .85. "
                            "Real and native candidates cropped on their respective phrase boundaries. "
                            "Reference C0 computed independently for each cropped phrase. Surrounding text may differ.",
                  eligible_disjoint_pairs=len(pairs),skipped=dict(skipped),rows=rows)
    values = np.asarray([[r["real_to_real"],np.mean(r["text_to_own_recordings"]),np.mean(r["c0_to_own_recordings"])]
                         for r in rows])
    diff = values[:,1]-values[:,0]
    report["means_real_native_c0"] = values.mean(0).tolist()
    report["mean_native_minus_real_db"] = float(diff.mean())
    report["paired_95pct_ci"] = np.percentile(diff[rng.integers(len(rows),size=(10000,len(rows)))].mean(1),[2.5,97.5]).tolist()
    name = "cross_split.json" if args.cross_split else "scores.json"
    (output/name).write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(report["means_real_native_c0"],report["paired_95pct_ci"], flush=True)


if __name__ == "__main__":
    main()
