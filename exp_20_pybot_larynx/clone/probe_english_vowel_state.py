"""Infer one vowel correction from its V8 envelope; check entirely new recordings and voices.

Uses local CMU ARCTIC Parquet shards for an independent set. The training texts,
source controls, clone settings and spectral/gain limits follow probe_english_vowel_rules.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import zlib

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.probe_english_envelope import log_level
from exp_20_pybot_larynx.clone.probe_english_vowel_rules import (
    BAND,
    TRAIN_TEXTS,
    Token,
    aligned_residual,
    apply_vowel_curve,
    capture_with_context,
    fit,
)
from exp_20_pybot_larynx.clone.probe_english_vowel_motion import audition_focus, read_sets
from exp_20_pybot_larynx.clone.verify_clone_melcd import REPO_ROOT, _read_wav, _active_slice, _rms_norm
from exp_20_pybot_larynx.clone.verify_studio_pairs import Recording
from exp_20_pybot_larynx.larynx.synth import log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v5_eval.metrics import check_wav_sanity, compute_spectral_distances
from pybot_webui import engine

VOICES = ("bdl", "rms", "aew", "awb", "jmk", "lnh")
FEATURES = 16


@dataclass
class ShapeToken(Token):
    feature: np.ndarray


def token_features(base, spans):
    if not np.any(base.voiced):
        return [None] * len(spans)
    normalized = base.log_env - log_level(base.log_env)
    # Express each vowel relative to the voice already synthesized for this utterance.
    location = np.median(normalized[base.voiced], axis=0)
    coeff = log_env_to_cep((normalized - location) * BAND, n_cep=FEATURES)
    result = []
    for s in spans:
        margin = max(1, (s.end - s.start) // 5)
        indices = np.flatnonzero(base.voiced[s.start : s.end]) + s.start
        core = indices[(indices >= s.start + margin) & (indices < s.end - margin)]
        result.append(np.median(coeff[core], axis=0) if len(core) >= 3 else None)
    return result


def fit_shape(tokens):
    static, _ = fit(tokens)
    rows = [t for t in tokens if t.phone in static]
    centers = {p: np.median([t.feature for t in rows if t.phone == p], axis=0) for p in static}
    features = np.stack([t.feature - centers[t.phone] for t in rows])
    scale = np.maximum(features.std(axis=0), 0.1)
    x = np.clip(features / scale, -3, 3)
    y = np.stack([t.cep - static[t.phone][0] for t in rows])
    # A shared, regularized linear map for departures from the normal shape of this phoneme.
    weights = np.linalg.solve(x.T @ x + 0.5 * len(x) * np.eye(FEATURES), x.T @ y)
    return static, centers, scale, weights


def predict(base, spans, model):
    static, centers, scale, weights = model
    plain, state = base.copy(), base.copy()
    for s, feat in zip(spans, token_features(base, spans)):
        frames = np.flatnonzero(base.voiced[s.start : s.end]) + s.start
        if s.phone not in static or not len(frames):
            continue
        mean, strength = static[s.phone]
        constant = strength * mean
        variable = (
            constant if feat is None else constant + np.clip((feat - centers[s.phone]) / scale, -3, 3) @ weights
        )
        for out, coeff in ((plain, constant), (state, variable)):
            apply_vowel_curve(base, out, s.start, s.end, frames, coeff)
    return plain, state


def canonical(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def independent_arctic(cache, output, excluded):
    import pyarrow.parquet as pq
    from exp_v8_data.fetch_corpus import decode_audio_bytes_to_24k, _write_pcm16_wav

    shards, metadata = {}, {}
    for sp in VOICES:
        choices = sorted(cache.rglob(f"{sp}-*.parquet"))
        if not choices:
            raise FileNotFoundError(f"No local ARCTIC Parquet shard for {sp}")
        shard = pq.ParquetFile(choices[0])
        table = shard.read(columns=["file", "text"]).to_pylist()
        shards[sp] = shard
        metadata[sp] = {
            Path(row["file"]).stem.rsplit("-", 1)[-1]: (i, row["text"]) for i, row in enumerate(table)
        }
    prompt_ids = ["a0001", "a0002", "a0003"]
    excluded = set(excluded) | {canonical(metadata[sp][key][1]) for sp in VOICES for key in prompt_ids}
    target_ids = []
    local_targets = {sp: [] for sp in VOICES}
    by_text = {sp: {canonical(text): key for key, (_, text) in metadata[sp].items()} for sp in VOICES}
    # Some readers have extra utterances. Choose by the BDL ID, match the other readers by transcript.
    for number in range(50, 400, 10):
        key = f"a{number:04}"
        if key not in metadata["bdl"]:
            continue
        transcript = canonical(metadata["bdl"][key][1])
        if transcript not in excluded and all(transcript in by_text[sp] for sp in VOICES):
            target_ids.append(key)
            excluded.add(transcript)
            for sp in VOICES:
                local_targets[sp].append(by_text[sp][transcript])
        if len(target_ids) == 8:
            break
    if len(target_ids) != 8:
        raise ValueError("Missing eight shared unseen texts")
    result = {}
    for sp in VOICES:
        wanted = {metadata[sp][key][0]: key for key in prompt_ids + local_targets[sp]}
        samples, start = {}, 0
        for batch in shards[sp].iter_batches(batch_size=32, columns=["audio"]):
            for i in range(start, start + len(batch)):
                if i not in wanted:
                    continue
                key = wanted[i]
                data = batch.column(0)[i - start].as_py()["bytes"]
                y, sr = decode_audio_bytes_to_24k(data)
                uid = f"{sp}_{key}"
                path = output / "inputs" / f"{uid}.wav"
                _write_pcm16_wav(path, y, sr)
                samples[key] = Recording(uid, metadata[sp][key][1], path)
            start += len(batch)
            if len(samples) == len(wanted):
                break
        result[sp] = ([samples[k] for k in prompt_ids], [samples[k] for k in local_targets[sp]])
    return result, target_ids


def ljspeech_confirmation(excluded):
    path = REPO_ROOT / "exp_20_pybot_larynx/crossling_data/ljspeech_s11/manifest.json"
    rows = json.loads(path.read_text("utf-8"))["utterances"]

    def recordings(which):
        return [
            Recording(r["id"], r["text"], REPO_ROOT / r["wav_path"])
            for r in sorted(rows, key=lambda r: r["id"])
            if r["split"] == which
        ]

    prompts = recordings("train")[:3]
    tests = [r for r in recordings("heldout")[12:] if canonical(r.text) not in excluded][:8]
    if len(tests) != 8:
        raise ValueError("Missing LJSpeech confirmation utterances")
    return prompts, tests


def run(output, cache):
    output.mkdir(parents=True, exist_ok=True)
    arctic, _ = read_sets()
    old_lines = {canonical(r.text) for pp, tt in arctic.values() for r in pp + tt}
    independent, ids = independent_arctic(cache, output, old_lines)
    independent["ljspeech"] = ljspeech_confirmation(old_lines)
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()

    def enroll(sp, prompts):
        return studio.extract_and_save_clone_profile(
            sp, [p.path.read_bytes() for p in prompts], profile_id=f"paired_{sp}", save_to_disk=False
        )

    def capture(profile, target):
        return capture_with_context(
            studio,
            target,
            {
                "clone_profile_id": profile.profile_id,
                "imitation_strength": 0.9,
                "seed": zlib.crc32(target.text.encode()) % 1000000,
            },
        )

    def read(target):
        return _rms_norm(_active_slice(_read_wav(target.path), None, None), target_dbfs=-20)

    tokens = []
    for sp, (pp, tt) in arctic.items():
        profile = enroll(sp, pp)
        for target in tt:
            if target.uid[-4:] not in TRAIN_TEXTS:
                continue
            wav, base, _, spans = capture(profile, target)
            gold, valid = aligned_residual(read(target), wav, base)
            for s, feat in zip(spans, token_features(base, spans)):
                margin = max(1, (s.end - s.start) // 5)
                indexes = np.flatnonzero(valid[s.start : s.end]) + s.start
                core = indexes[(indexes >= s.start + margin) & (indexes < s.end - margin)]
                if feat is not None and len(core) >= 3:
                    tokens.append(ShapeToken(sp, target.text, s.phone, np.median(gold[core], axis=0), feat))
        print(f"Training {sp}, {len(tokens)} cumulative tokens", flush=True)
    rows = []
    models = {}
    for sp, (pp, tt) in independent.items():
        train = [t for t in tokens if t.speaker != sp]
        model = fit_shape(train)
        models[sp] = {"training_voices": sorted({x.speaker for x in train}), "tokens": len(train)}
        profile = enroll(sp, pp)
        for target in tt:
            if canonical(target.text) in {canonical(p.text) for p in pp}:
                raise ValueError("Enrollment transcript repeated")
            # The optional correction and both controls require only the text and enrolled voice.
            wav, base, kw, spans = capture(profile, target)
            active = _active_slice(wav, None, None)
            off = (active.ctypes.data - wav.ctypes.data) // wav.itemsize
            cut = slice(off, off + len(active))
            tracks = {"v8": _rms_norm(active, target_dbfs=-20)}
            for name, ctrl in zip(("static", "state"), predict(base, spans, model)):
                if not np.allclose(log_level(ctrl.log_env), log_level(base.log_env), rtol=0, atol=1e-12):
                    raise ValueError("Frame energy changed")
                tracks[name] = _rms_norm(synthesize_larynx_v2(ctrl, **kw)[cut], target_dbfs=-20)
            ref = read(target)
            row = {
                "id": target.uid,
                "speaker": sp,
                "text": target.text,
                "split": "ljspeech" if sp == "ljspeech" else "known" if sp in arctic else "new_voice",
                "metrics": {},
            }
            for name, y in tracks.items():
                if len(y) != len(active) or not check_wav_sanity(y, SR, expected_sr=SR)["ok"]:
                    raise ValueError(f"Bad output {target.uid}/{name}")
                row["metrics"][name] = compute_spectral_distances(ref, y, sr=SR)
            if sp in ("rms", "bdl", "aew") and target.uid == tt[0].uid:
                sounds = {"reference": ref, **tracks}
                rms = {k: float(np.sqrt(np.mean(y * y))) for k, y in sounds.items()}
                level = min(0.085, *(0.92 * rms[k] / np.max(np.abs(y)) for k, y in sounds.items()))
                for k, y in sounds.items():
                    (output / f"{target.uid}_{k}.wav").write_bytes(
                        engine.encode_wav_bytes(y * (level / rms[k]))
                    )
                focus = audition_focus(base, spans, model[0], off, len(active))
                (output / f"{target.uid}_focus.json").write_text(
                    json.dumps(focus, ensure_ascii=False), encoding="utf-8"
                )
            rows.append(row)
        print("Scored", sp, len(tt), flush=True)
    (output / "vowel_state.json").write_text(
        json.dumps(
            {"train_ids": sorted(TRAIN_TEXTS), "shared_test_ids": ids, "models": models, "rows": rows},
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
        / "datasets--MikhailT--cmu-arctic"
        / "snapshots",
    )
    run(**vars(parser.parse_args()))
