"""Measure two real readings of identical words against same-take C0 on LJSpeech."""
from collections import defaultdict
from itertools import combinations
import json
from math import gcd
import re

import numpy as np
from scipy.io.wavfile import read
from scipy.signal import correlate, resample_poly
from scipy.spatial.distance import cdist

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.clone.render_bilingual_id import render_c0
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.crossling.en_stage10_renderer import build_stage10_en_control
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import get_en_stage10_knowledge
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v5_eval.metrics import _dtw_mean_l2, _extract_mfcc_and_logmel
from pybot_webui.presets import VoiceParams


def mel(wav):
    _, bands = _extract_mfcc_and_logmel(_rms_norm(wav), sr=SR)
    return bands - bands.mean(axis=1, keepdims=True)


def lsd(x, y):
    # Same predecessor ties and path-length normalization as the project's scorer.
    dist = cdist(x, y) / np.sqrt(x.shape[1])
    n, m = dist.shape
    costs = np.full((n+1, m+1), np.inf)
    counts = np.zeros((n+1, m+1), dtype=int)
    costs[0, 0] = 0.
    for d in range(n+m-1):
        i = np.arange(max(0, d-m+1), min(n, d+1))
        j = d-i
        parent = np.argmin(np.stack([costs[i,j], costs[i,j+1], costs[i+1,j]]), axis=0)
        pi, pj = i + (parent == 2), j + (parent == 1)
        costs[i+1,j+1] = costs[pi,pj] + dist[i,j]
        counts[i+1,j+1] = counts[pi,pj] + 1
    return float(costs[-1,-1] / counts[-1,-1])


def load_audio(path):
    sr, pcm = read(path)
    assert pcm.dtype == np.int16 and pcm.ndim == 1
    div = gcd(sr,SR)
    wav = resample_poly(pcm.astype(np.float64)/32768., SR//div, sr//div)
    return _rms_norm(_active_slice(wav,None,None))


def run():
    raw = EXP_DIR / "crossling_data" / "ljspeech_raw" / "LJSpeech-1.1"
    groups = defaultdict(list)
    transcripts = {}
    manifest = json.loads((EXP_DIR / "crossling_data" / "ljspeech_s11" / "manifest.json").read_text("utf8"))
    train_ids = set(manifest["train_ids"])
    trained_texts = {" ".join(re.findall("[a-z]+",item["text"].casefold())) for item in manifest["utterances"]
                     if item["id"] in train_ids}
    bank = get_en_stage10_knowledge()
    for line in (raw / "metadata.csv").read_text(encoding="utf8").splitlines():
        uid, original, normal = line.split("|")
        words = " ".join(re.findall("[a-z]+",(normal or original).casefold()))
        if len(words.split()) >= 3:
            groups[words].append(uid)
            transcripts[uid] = normal or original
    rows, prompts = [], []
    for words, ids in groups.items():
        if len(ids) < 2:
            continue
        signals, spectra, c0_spectra, same_take = {}, {}, {}, {}
        ctrl, _ = build_stage10_en_control(transcripts[ids[0]], bank.speaker_f0_med_hz, VoiceParams(seed=123),
                                           en_kb=bank, project_to_zh_speaker=False, clone_target_profile=None)
        native = mel(_active_slice(synthesize_larynx_v2(ctrl, seed=123), None, None))
        for uid in ids:
            wav = load_audio(raw / "wavs" / f"{uid}.wav")
            down = resample_poly(wav, 1, 3)
            signals[uid] = down/np.linalg.norm(down)
            spectra[uid] = mel(wav)
            c0_spectra[uid] = mel(render_c0(wav, 123))
            same_take[uid] = lsd(spectra[uid], c0_spectra[uid])
        native_scores = {uid:lsd(spectra[uid], native) for uid in ids}
        local = []
        for a,b in combinations(ids,2):
            corr = float(np.max(np.abs(correlate(signals[a],signals[b], method="fft"))))
            distance = lsd(spectra[a], spectra[b])
            if not rows:
                assert abs(distance-_dtw_mean_l2(spectra[a],spectra[b])/np.sqrt(40)) < 1e-8
            item = dict(a=a,b=b,words=words,peak_normalized_correlation=corr,real_real_db=distance,
                        same_take_c0_db=(same_take[a]+same_take[b])/2,
                        other_take_c0_db=(lsd(spectra[a],c0_spectra[b])+lsd(spectra[b],c0_spectra[a]))/2,
                        native_db=(native_scores[a]+native_scores[b])/2)
            rows.append(item)
            if corr < .80:
                local.append(item)
        if local:
            prompts.append(dict(words=words,pairs=len(local),bank_contains_transcript=words in trained_texts,
                                **{k:float(np.mean([x[k] for x in local])) for k in
                                   ("real_real_db","same_take_c0_db","other_take_c0_db","native_db")}))
    summary = {k:float(np.mean([r[k] for r in prompts])) for k in
               ("real_real_db","same_take_c0_db","other_take_c0_db","native_db")}
    result = dict(eligible_prompts=len({r["words"] for r in rows}),eligible_pairs=len(rows),
                  retained_pairs=sum(r["pairs"] for r in prompts),retained_prompts=len(prompts),
                  summary_prompt_weighted=summary,prompts=prompts,pairs=rows,
                  protocol="Exact normalized English word sequences, >=3 words. All pairs in raw LJSpeech. Exclude "
                           "candidate duplicates with peak absolute 8kHz waveform correlation over any lag >=0.8. "
                           "Each prompt has equal weight; first average surviving pairs within prompt. All audio "
                           "trimmed and RMS matched. Same-take measurement uses C0 with fixed seed. No fitting. "
                           "Other-take C0 averages both scoring directions. Native uses the original punctuation "
                           "of the first rendition for every reference; annotated transcript overlap with its bank. "
                           "Small sample enriched for titles. Distinct acoustics can include recording conditions.")
    out = EXP_DIR / "samples" / "lj_natural_repeats"
    out.mkdir(parents=True,exist_ok=True)
    (out/"scores.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print({k:v for k,v in result.items() if k not in ("prompts","pairs","protocol")},flush=True)


if __name__ == "__main__":
    run()
