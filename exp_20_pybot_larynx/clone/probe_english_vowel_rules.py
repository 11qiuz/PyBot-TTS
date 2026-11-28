"""Learn a small English vowel-envelope correction and evaluate on held-out voices and texts."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import zlib

import numpy as np

from exp_20_pybot_larynx import N_BINS, SR
from exp_20_pybot_larynx.clone.probe_english_envelope import (
    ANCHORS, alignment_features, capture, frame_map, log_level,
)
from exp_20_pybot_larynx.clone.probe_english_frication import groups
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _read_wav, _rms_norm
from exp_20_pybot_larynx.clone.verify_studio_pairs import evaluation_sets
from exp_20_pybot_larynx.crossling import en_stage10_renderer as english
from exp_20_pybot_larynx.crossling.en_articulation import VOWEL_IPAS, classify_articulatory_class
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from exp_v5_eval.metrics import check_wav_sanity, compute_spectral_distances
from pybot_webui import crossling, engine

TRAIN_TEXTS = {"0004", "0006", "0008", "0010", "0013", "0016", "0018", "0021", "0024", "0028", "0032", "0036"}
FRESH_TEXTS = {"0009", "0014", "0023", "0038"}
LISTEN = ANCHORS | {"clb_0014", "rms_0023"}
HZ = np.linspace(0.0, SR / 2, N_BINS)
# Fit the common recording bandwidth around the vowel formants.
BAND = np.interp(HZ, (0, 150, 350, 4000, 5000, SR/2), (0, 0, 1, 1, 0, 0))


@dataclass(frozen=True)
class PhoneSpan:
    phone: str
    start: int
    end: int
    left: int
    right: int


VowelSpan = PhoneSpan


def capture_with_context(studio, target, params, *, vowels_only=True):
    """Read the actual Stage 10 phone spans and propagate offsets across clauses and pauses."""
    build_bank, build_run, stitch = english.build_en_stage10_control, crossling.build_stage10_en_control, crossling._concat_controls
    chunks, pending, spans = {}, [], []
    def bank(plans, *args, **kwargs):
        classes = [0, *[classify_articulatory_class(None if p.get("is_pause") else p.get("ipa"))
                        for p in plans], 0]
        pending.append([PhoneSpan(p["ipa"], int(p["start_fr"]), int(p["end_fr"]), classes[i], classes[i+2])
                        for i, p in enumerate(plans)
                        if not p.get("is_pause") and (not vowels_only or p.get("ipa") in VOWEL_IPAS)])
        return build_bank(plans, *args, **kwargs)
    def run(*args, **kwargs):
        ctrl, subh = build_run(*args, **kwargs)
        if len(pending) != 1:
            raise ValueError("Expected one English phone plan per run")
        chunks[id(ctrl)] = pending.pop()
        return ctrl, subh
    def join(parts):
        offset = 0
        for index, (part, pause_ms) in enumerate(parts):
            for span in chunks.pop(id(part), []):
                if not 0 <= span.start <= span.end <= len(part.voiced):
                    raise ValueError("Invalid phone span")
                spans.append(PhoneSpan(span.phone, span.start+offset, span.end+offset, span.left, span.right))
            offset += len(part.voiced)
            if index < len(parts)-1 and pause_ms >= 20.0:
                offset += max(1, int(round(pause_ms / 5.0)))
        ctrl = stitch(parts)
        if offset != len(ctrl.voiced) or chunks:
            raise ValueError("Phone spans did not follow the Studio timeline")
        return ctrl
    with patch.object(english, "build_en_stage10_control", bank), \
         patch.object(crossling, "build_stage10_en_control", run), patch.object(crossling, "_concat_controls", join):
        samples, ctrl, kw = capture(studio, target, params)
    if pending or not spans:
        raise ValueError(f"No phone spans for {target.uid}")
    return samples, ctrl, kw, spans


def capture_with_vowels(studio, target, params):
    samples, ctrl, kw, spans = capture_with_context(studio, target, params)
    return samples, ctrl, kw, [(s.phone, s.start, s.end) for s in spans]


@dataclass
class Token:
    speaker: str
    text: str
    phone: str
    cep: np.ndarray


def aligned_residual(ref, wav, v8):
    env, f0, voiced, bap = analyze_true_harmonic_env(ref, bap_scale=1.0)
    real = LarynxControl(f0, voiced, env, bap, n_samples=len(ref))
    synth_features, _ = alignment_features(wav, v8)
    real_features, _ = alignment_features(ref, real)
    iv, ir = _dtw_align_path(synth_features, real_features)
    warp = frame_map(v8, real, iv, ir)
    src = warp.sample(real.log_env)
    residual = (src - log_level(src)) - (v8.log_env - log_level(v8.log_env))
    return log_env_to_cep(residual * BAND, n_cep=24), v8.voiced & warp.valid


def training_tokens(speaker, target, ref, wav, v8, spans):
    cep, valid = aligned_residual(ref, wav, v8)
    tokens = []
    for phone, start, end in spans:
        length = end-start
        margin = max(1, length//5)
        frames = np.arange(start+margin, end-margin)
        frames = frames[valid[frames]]
        if len(frames) >= 3:
            tokens.append(Token(speaker, target.text, phone, np.median(cep[frames], axis=0)))
    return tokens


def fit(tokens):
    by_phone = defaultdict(list)
    for token in tokens:
        by_phone[token.phone].append(token)
    def voice_balanced(group):
        speakers = sorted({t.speaker for t in group})
        per_speaker = [np.median([t.cep for t in group if t.speaker == sp], axis=0) for sp in speakers]
        return np.median(per_speaker, axis=0)
    pooled = voice_balanced(tokens)
    rules = {}
    for phone, examples in by_phone.items():
        if len({t.speaker for t in examples}) < 2 or len({t.text for t in examples}) < 2:
            continue
        rules[phone] = (voice_balanced(examples), len(examples)/(len(examples)+4.0))
    return rules, pooled


def apply_vowel_curve(ctrl, out, start, end, frames, coefficients):
    """Alter spectral shape while retaining the original power at each frame."""
    cap = 6.0 * np.log(10) / 20
    curve = np.clip(cep_to_log_env(coefficients) * BAND, -cap, cap)
    ramp = np.minimum(1.0, np.minimum(frames-start+1, end-frames)/3.0)
    env = ctrl.log_env[frames]
    adjusted = env + ramp[:, None] * curve
    out.log_env[frames] = adjusted + log_level(env) - log_level(adjusted)


def correct_vowels(ctrl, spans, rules, pooled=None):
    out = ctrl.copy()
    for phone, start, end in spans:
        if phone not in rules or end <= start:
            continue
        frames = np.arange(start, end)
        frames = frames[ctrl.voiced[frames]]
        if not len(frames):
            continue
        coeff, strength = rules[phone]
        apply_vowel_curve(ctrl, out, start, end, frames, strength * (coeff if pooled is None else pooled))
    return out


def study(paired_dir, out_dir):
    old = json.loads((paired_dir / "studio_pairs.json").read_text(encoding="utf-8"))
    frozen = {r["id"]: r["release"]["sha256"] for r in old["rows"] if r["lang"] == "en"}
    arctic = [(sp, pp, tt) for lang, sp, pp, tt in evaluation_sets(False) if lang == "en"]
    lj = [(sp, pp, tt) for dataset, sp, pp, tt in groups() if dataset == "ljspeech"]
    train_lines = {r.text.casefold().strip() for _, _, targets in arctic for r in targets if r.uid[-4:] in TRAIN_TEXTS}
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    profiles = {}
    def inputs(speaker, prompts, target):
        if speaker not in profiles:
            profiles[speaker] = studio.extract_and_save_clone_profile(
                speaker, [p.path.read_bytes() for p in prompts], profile_id=f"paired_{speaker}", save_to_disk=False,
            )
        params = {"clone_profile_id": profiles[speaker].profile_id, "imitation_strength": 0.90,
                  "seed": zlib.crc32(target.text.encode()) % 1000000}
        return capture_with_vowels(studio, target, params)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens = []
    for sp, pp, targets in arctic:
        for target in targets:
            if target.uid[-4:] in TRAIN_TEXTS:
                wav, v8, _, spans = inputs(sp, pp, target)
                ref = _rms_norm(_active_slice(_read_wav(target.path), None, None), target_dbfs=-20)
                tokens.extend(training_tokens(sp, target, ref, wav, v8, spans))
        print(f"training {sp}, {len(tokens)} cumulative tokens", flush=True)
    rows, summary = [], {}
    for sp, pp, targets in arctic + lj:
        eligible = [t for t in tokens if t.speaker != sp]
        rules, pooled = fit(eligible)
        summary[sp] = {"training_speakers": sorted({t.speaker for t in eligible}),
                       "training_texts": len({t.text for t in eligible}), "vowel_rules": sorted(rules)}
        for target in targets:
            suffix = target.uid[-4:]
            if sp != "ljspeech" and suffix not in FRESH_TEXTS and suffix != "0007":
                continue
            if target.text.casefold().strip() in train_lines:
                raise ValueError("Held-out transcript appeared in rule training")
            wav, v8, kw, spans = inputs(sp, pp, target)
            active = _active_slice(wav, None, None)
            offset = (active.ctypes.data - wav.ctypes.data) // wav.itemsize
            cut = slice(offset, offset + len(active))
            baseline = _rms_norm(active, target_dbfs=-20)
            if sp != "ljspeech" and hashlib.sha256(engine.encode_wav_bytes(baseline)).hexdigest() != frozen[target.uid]:
                raise ValueError(f"V8 drift for {target.uid}")
            # Both candidates are rendered before the test recording is read.
            tracks = {"v8": baseline}
            for name, common in (("phone", None), ("pooled", pooled)):
                ctrl = correct_vowels(v8, spans, rules, pooled=common)
                changed = np.any(v8.log_env != ctrl.log_env, axis=1)
                if np.any(changed & ~v8.voiced) or not np.allclose(log_level(ctrl.log_env), log_level(v8.log_env), atol=1e-12):
                    raise ValueError("Voicing or per-frame energy changed")
                tracks[name] = _rms_norm(synthesize_larynx_v2(ctrl, **kw)[cut], target_dbfs=-20)
            ref = _rms_norm(_active_slice(_read_wav(target.path), None, None), target_dbfs=-20)
            row = {"id": target.uid, "speaker": sp, "text": target.text,
                   "split": "anchor" if sp != "ljspeech" and suffix == "0007" else "fresh" if sp != "ljspeech" else "ljspeech"}
            for name, y in tracks.items():
                if len(y) != len(baseline) or not check_wav_sanity(y, SR, expected_sr=SR)["ok"]:
                    raise ValueError(f"{target.uid}/{name} failed audio checks")
                row[name] = compute_spectral_distances(ref, y, sr=SR)
            if target.uid in LISTEN:
                sounds = {"reference": ref, **tracks}
                rms = {k: np.sqrt(np.mean(y*y)) for k, y in sounds.items()}
                level = min(0.085, *(0.92*rms[k]/np.max(np.abs(y)) for k, y in sounds.items()))
                for name, y in sounds.items():
                    (out_dir / f"{target.uid}_rule_{name}.wav").write_bytes(engine.encode_wav_bytes(y*level/rms[name]))
            rows.append(row)
        print(f"tested {sp}, {len(rules)} vowel rules", flush=True)
    (out_dir / "vowel_rules.json").write_text(json.dumps(
        {"train_text_ids": sorted(TRAIN_TEXTS), "fresh_text_ids": sorted(FRESH_TEXTS),
         "folds": summary, "rows": rows}, ensure_ascii=False, indent=2, allow_nan=False,
    ) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    study(**vars(parser.parse_args()))

