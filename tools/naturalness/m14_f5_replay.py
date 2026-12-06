"""Measure what PyBot C0 changes when replaying the NAT-01 human and F5 waveforms."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.fft import rfft
import soundfile as sf

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.render_bilingual_id import render_c0
from exp_v5_eval.metrics import _mel_filterbank, extract_active_frames

from .m14_probe import seed_for, write_json
from .m14_ruler import DEFAULT_OUT, decode, level_match, read_json
from .m14_ruler_dnsmos import load_model, predict


SOURCES = ("human", "f5")
FRAME = SR // 40
HOP = SR // 100
N_FFT = 2048
MEL = _mel_filterbank(sr=SR, nfft=N_FFT, n_mels=40)
WINDOW = np.hamming(FRAME)


def log_mel(frames):
    centered = frames - frames.mean(axis=1, keepdims=True)
    power = np.abs(rfft(centered * WINDOW, n=N_FFT, axis=1)) ** 2
    return 10 * np.log10(np.maximum(power @ MEL.T, 1e-12))


def same_clock_error(source, replay):
    before, active, _ = extract_active_frames(source, frame_len=FRAME, hop=HOP, db_thresh=30.0)
    after, _, _ = extract_active_frames(replay, frame_len=FRAME, hop=HOP, db_thresh=30.0)
    if before.shape != after.shape or active.sum() < 4:
        raise ValueError("Source and replay need shared active frames on the same clock")
    difference = log_mel(after[active]) - log_mel(before[active])
    shape = difference - difference.mean(axis=1, keepdims=True)
    return float(np.sqrt(np.mean(shape ** 2, axis=1)).mean())


def replay_study(root, weights):
    manifest = read_json(root / "manifest.json")
    audit = read_json(root / "dnsmos_audit.json")
    digest = sha256(weights.read_bytes()).hexdigest()
    if digest != audit["sha256"]:
        raise ValueError("Use the same DNSMOS checkpoint as the NAT-01 audit")
    quality = {row["key"]: row["scores"] for row in audit["records"]}
    judge = load_model(weights)
    rows = []
    for i, trial in enumerate(manifest["trials"], 1):
        key = trial["key"]
        audio = root / "audio" / key
        metrics = {}
        for label in SOURCES:
            source = decode(audio / f"{label}.flac")
            replay, _ = level_match(render_c0(source, seed_for(key)))
            if len(source) != len(replay):
                raise ValueError(f"The C0 replay changed the sample clock for {key}/{label}")
            # Use the same 16-bit quantization as the NAT-01 quality audit.
            pcm = np.clip(np.floor(replay * 32768), -32768, 32767).astype(np.int16)
            replay = pcm.astype(np.float64) / 32768
            original_score = quality[key][label]
            replay_score = predict(judge, replay)
            metrics[label] = {
                "samples": int(len(source)),
                "same_clock_mel_shape_lsd_db": same_clock_error(source, replay),
                "reference_p808": original_score,
                "replay_p808": replay_score,
                "p808_change": replay_score - original_score,
                "replay_minus_m14_p808": replay_score - quality[key]["m14"],
            }
            if trial["quick"]:
                destination = root / "replay_audio" / key
                destination.mkdir(parents=True, exist_ok=True)
                sf.write(destination / f"{label}_c0.flac", pcm, SR)
        rows.append({"key": key, "lang": trial["lang"], "speaker": trial["speaker"], "sources": metrics})
        if i % 10 == 0:
            print(f"{i}/{manifest['trial_count']} paired C0 replays", flush=True)
    stats = {}
    for lang in ("zh", "en"):
        stats[lang] = {}
        for label in SOURCES:
            group = [row["sources"][label] for row in rows if row["lang"] == lang]
            medians = {name: float(np.median([r[name] for r in group])) for name in group[0] if name != "samples"}
            stats[lang][label] = dict(
                medians, n=len(group),
                quality_lower=sum(r["p808_change"] < 0 for r in group),
                replay_above_m14=sum(r["replay_minus_m14_p808"] > 0 for r in group),
            )
    result = {"schema": "pybottts-nat-01-c0-replay", "dnsmos_sha256": digest, "statistics": stats, "trials": rows}
    write_json(root / "source_replay.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    replay_study(args.root, args.weights)


if __name__ == "__main__":
    main()
