"""Learn envelope corrections on other readers, select a strength on development
readers, then predict the two held-out readers on exactly the same carrier.

Run from the repository root with python -m exp_20_pybot_larynx.clone.probe_paired_timbre.
The independent ECAPA judge runs in the project's offline evaluation environment.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zlib

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.clone.bilingual_id_common import active_region
from exp_20_pybot_larynx.clone.paired_timbre_carrier import (
    align_reference, make_carrier, measured_oracle, mel_shape, p3c_baseline,
    render_locked, set_mel_shape,
)
from exp_20_pybot_larynx.clone.paired_timbre_data import build_split, materialize
from exp_20_pybot_larynx.clone.paired_timbre_model import SharedTimbreModel, TrainingUtterance
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames, score
from exp_20_pybot_larynx.clone.probe_p3_xling import EVAL_PYTHON_ENV, _decode_24k
from exp_20_pybot_larynx.clone.profile import _dequantize_cep_int8, extract_clone_profile
from exp_20_pybot_larynx.clone.render_bilingual_id import render_c0
from exp_20_pybot_larynx.clone.verify_clone_melcd import _rms_norm


OUT = EXP_DIR / "samples" / "paired_timbre"
REPO = EXP_DIR.parent
STRENGTHS = (0.5, 1.0)


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    temporary.replace(path)


def audio_path(speaker, uid):
    return OUT / "data" / "wav" / speaker / f"{uid}.wav"


def enroll(speaker, ids):
    waves = [_decode_24k(audio_path(speaker, uid)) for uid in ids]
    prof = extract_clone_profile(waves, name=speaker, profile_id=f"{speaker}_{len(ids)}", orig_sr_hint=SR)
    pool = prof.voiced_pool
    mel = _dequantize_cep_int8(pool["mel48_mid"], pool["mel48_half"], pool["mel48_q"])
    return prof, mel


def carrier_for(uid, text):
    return make_carrier(text, seed=zlib.crc32(uid.encode()) % 1_000_000, pitch_hz=120.0)


def prepare_speaker(job):
    split, speaker, cache = job
    path = cache / f"{speaker}.npz"
    if path.exists():
        return
    profile, enrollment = enroll(speaker, split["ids"]["train_enroll"])
    arrays = {"enrollment": enrollment.astype("f4")}
    for idx, uid in enumerate(split["ids"]["train"]):
        carrier = carrier_for(uid, split["texts"][uid])
        baseline = p3c_baseline(carrier, profile)
        env, valid = align_reference(carrier, _decode_24k(audio_path(speaker, uid)))
        arrays[f"x{idx}"] = mel_shape(baseline).astype("f4")
        arrays[f"y{idx}"] = mel_shape(env).astype("f4")
        arrays[f"m{idx}"] = valid
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)
    print("Prepared donor", speaker, flush=True)


def fit_model(split, workers):
    digest = hashlib.sha256(json.dumps(split, sort_keys=True).encode())
    for name in ("paired_timbre_carrier.py", "profile.py", "xling_profile.py", Path(__file__).name):
        digest.update(Path(__file__).with_name(name).read_bytes())
    cache = OUT / "train_cache" / digest.hexdigest()[:16]
    cache.mkdir(parents=True, exist_ok=True)
    speakers = split["speakers"]["train"]
    jobs = [(split, sp, cache) for sp in speakers]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(prepare_speaker, jobs))
    enrollment, pairs = {}, []
    for sp in speakers:
        with np.load(cache / f"{sp}.npz", allow_pickle=False) as records:
            enrollment[sp] = records["enrollment"]
            for i, _ in enumerate(split["ids"]["train"]):
                pairs.append(TrainingUtterance(sp, records[f"x{i}"], records[f"y{i}"], records[f"m{i}"]))
    print("Training pairs / usable frames", len(pairs), sum(int(p.mask.sum()) for p in pairs), flush=True)
    return SharedTimbreModel.fit(pairs, enrollment)


def visible_wave(x):
    return _rms_norm(active_region(x), target_dbfs=-20)


def evaluate(split, model, part, strength=None):
    directory = OUT / part
    ids = split["ids"][part + "_enroll"]
    speakers = split["speakers"][part]
    budgets = (12,) if part == "dev" else (12, 3)
    enrollment, descriptors = {}, {}
    for s in speakers:
        for n in budgets:
            prof, pool = enroll(s, ids[:n])
            enrollment[s, n], descriptors[s, n] = prof, model.describe(pool)
    manifest = {
        "baseline": "p3c_12", "variant_baselines": {"learned_3": "p3c_3", "p3c_3": "p3c_3"},
        "enrollment_ids": ids, "enrollment_texts": [split["texts"][u] for u in ids],
        "references": {s: [{"uid": u, "text": split["texts"][u], "wav": str(audio_path(s, u))}
                           for u in split["ids"]["judge"]] for s in speakers}, "items": [],
    }
    acoustic = []
    for idx, uid in enumerate(split["ids"][part]):
        text = split["texts"][uid]
        carrier = carrier_for(uid, text)
        for s in speakers:
            other = next(t for t in speakers if t != s)
            controls = {}
            for n in budgets:
                b = p3c_baseline(carrier, enrollment[s, n])
                x = mel_shape(b)
                pred = model.predict(x, descriptors[s, n], mask=b.voiced)
                controls[f"p3c_{n}"] = b
                scales = STRENGTHS if part == "dev" else (strength,)
                for a in scales:
                    name = f"strength_{a:g}" if part == "dev" else f"learned_{n}"
                    controls[name] = set_mel_shape(b, x + a * (pred - x))
                if part == "test" and n == 12:
                    wrong = model.predict(x, descriptors[other, n], mask=b.voiced)
                    controls["wrong_descriptor_12"] = set_mel_shape(b, x + strength * (wrong-x))
            # Prediction above only used the shared text carrier and fixed enrollment profiles.
            real = _decode_24k(audio_path(s, uid))
            env, valid = align_reference(carrier, real)
            if not np.any(valid):
                raise ValueError(f"No aligned voiced frames for {s}, {uid}")
            measured = measured_oracle(controls["p3c_12"], env, valid)
            if part == "test":
                controls["same_clock_oracle"] = measured
            waves = {k: render_locked(carrier, v) for k, v in controls.items()}
            if part == "test":
                waves["c0"] = render_c0(real, carrier.seed)
                waves["recorded"] = real
            reference_mel = mel_frames(visible_wave(real), SR)
            for name, wave in waves.items():
                wav_path = directory / "wavs" / name / s / f"{uid}.wav"
                wav_path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(wav_path), wave, SR, subtype="PCM_16")
                row = {"uid": uid, "speaker": s, "text": text, "variant": name}
                manifest["items"].append({**row, "wav": str(wav_path)})
                acoustic.append({
                    **row, "mel_lsd_db": score(reference_mel, visible_wave(wave)),
                    "aligned_voiced_frames": int(valid.sum()),
                    "carrier_voiced_frames": int(carrier.control.voiced.sum()),
                })
        print(part, idx + 1, uid, flush=True)
    write_json(directory / "manifest.json", manifest)
    write_json(directory / "acoustic.json", acoustic)
    env = {**os.environ, **EVAL_PYTHON_ENV}
    subprocess.run([sys.executable, "-B", "-m", "tools.judge.score_paired_timbre",
                    str(directory / "manifest.json"), "--out", str(directory / "identity.json")],
                   cwd=REPO, env=env, check=True)
    identity = json.loads((directory/"identity.json").read_text(encoding="utf8"))["variants"]
    return {name: {"mel_lsd_db": float(np.mean([r["mel_lsd_db"] for r in acoustic if r["variant"] == name])),
                   "target_sim": scores["target_sim"]["mean"], "margin": scores["margin"]["mean"]}
            for name, scores in identity.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    split = build_split()
    materialize(split, OUT / "data" / "wav")
    write_json(OUT / "protocol.json", split)
    model = fit_model(split, args.workers)
    dev = evaluate(split, model, "dev")
    base = dev["p3c_12"]
    names = [f"strength_{v:g}" for v in STRENGTHS]
    passed = [k for k in names if dev[k]["mel_lsd_db"] < base["mel_lsd_db"]
              and dev[k]["target_sim"] >= base["target_sim"] and dev[k]["margin"] >= base["margin"]]
    chosen = min(passed or names, key=lambda k: dev[k]["mel_lsd_db"])
    scale = float(chosen.split("_")[1])
    selection = {"strength": scale, "dev_joint_improvement": bool(passed), "dev": dev,
                 "rule": "Among strengths improving dB, target similarity and margin, choose lowest dB. "
                         "If none qualifies, measure the lowest-dB nonzero candidate as exploratory."}
    write_json(OUT / "selection.json", selection)
    print("Selection before target evaluation", selection, flush=True)
    test = evaluate(split, model, "test", strength=scale)
    write_json(OUT / "summary.json", {**selection, "test": test})
    print(json.dumps(test, indent=2), flush=True)


if __name__ == "__main__":
    main()
