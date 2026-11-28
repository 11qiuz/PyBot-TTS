"""Cross-speaker English vowel trajectory ablation on the Studio V8 renderer.

Compare a constant correction, three time-varying shapes, and corrections
conditioned on the neighboring sound. Matched oracles quantify the room left
by one versus three shapes for the actual vowel occurrence.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.clone.probe_english_frication import VALIDATION, ANCHOR
from exp_20_pybot_larynx.clone.probe_english_vowel_rules import (
    BAND,
    FRESH_TEXTS,
    HZ,
    TRAIN_TEXTS,
    Token,
    aligned_residual,
    apply_vowel_curve,
    capture_with_context,
    correct_vowels,
    fit,
)
from exp_20_pybot_larynx.clone.probe_english_envelope import log_level
from exp_20_pybot_larynx.clone.verify_clone_melcd import REPO_ROOT, _active_slice, _read_wav, _rms_norm
from exp_20_pybot_larynx.clone.verify_studio_pairs import Recording, evaluation_sets
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v5_eval.metrics import check_wav_sanity, compute_spectral_distances
from pybot_webui import engine

SHOW = {"rms_0007", "rms_0005", "bdl_0017"}
BAND_SCORE = (HZ >= 350) & (HZ <= 4000)
SIDES = (0, 2)


@dataclass
class MotionToken(Token):
    left: int
    right: int
    offsets: np.ndarray | None


def phase_weights(frames, span):
    """Linear interpolation at 1/6, 1/2 and 5/6 of the planned vowel duration."""
    pos = (frames - span.start + 0.5) / (span.end - span.start)
    anchors = [1 / 6, 1 / 2, 5 / 6]
    return np.column_stack([np.interp(pos, anchors, col) for col in np.eye(3)])


def time_offsets(frames, span, coef):
    pos = (frames - span.start + 0.5) / (span.end - span.start)
    if len(frames) < 6 or len(np.unique(np.minimum((3 * pos).astype(int), 2))) < 3:
        return None
    basis = phase_weights(frames, span)
    basis -= basis.mean(axis=0)
    # Penalize 1 frame's worth of extreme anchor motion in short or poorly aligned vowels.
    return np.linalg.solve(basis.T @ basis + np.eye(3), basis.T @ (coef - coef.mean(axis=0)))


def extract_tokens(sp, target, ref, wav, v8, spans):
    coef, valid = aligned_residual(ref, wav, v8)
    result = []
    for span in spans:
        length = span.end - span.start
        margin = max(1, length // 5)
        frames = np.flatnonzero(valid[span.start : span.end]) + span.start
        core = frames[(frames >= span.start + margin) & (frames < span.end - margin)]
        if len(core) < 3:
            continue
        result.append(
            MotionToken(
                sp,
                target.text,
                span.phone,
                np.median(coef[core], axis=0),
                span.left,
                span.right,
                time_offsets(frames, span, coef[frames]),
            )
        )
    return result


def estimate(examples):
    """Speaker-balanced estimates, backed off for sparse phones or contexts."""
    speakers = sorted({t.speaker for t, _ in examples})
    if len(speakers) < 2 or len({t.text for t, _ in examples}) < 2:
        return None
    per_voice = [np.median([v for t, v in examples if t.speaker == s], axis=0) for s in speakers]
    return np.median(per_voice, axis=0) * (len(examples) / (len(examples) + 4.0))


def fit_motion(tokens):
    static, _ = fit(tokens)
    groups = defaultdict(list)
    for t in tokens:
        if t.offsets is not None and t.phone in static:
            groups[t.phone].append((t, t.offsets))
    phase = {}
    neighbors = defaultdict(list)
    for phone, group in groups.items():
        curve = estimate(group)
        if curve is None:
            continue
        phase[phone] = curve
        for token, offsets in group:
            for side, neighbor in ((0, token.left), (2, token.right)):
                neighbors[(phone, side, neighbor)].append((token, offsets[side] - curve[side]))
    context = {}
    for key, group in neighbors.items():
        correction = estimate(group)
        if correction is not None:
            context[key] = correction
    return static, phase, context


def interpolate(frames, span, offsets):
    trajectory = phase_weights(frames, span) @ offsets
    return trajectory - trajectory.mean(axis=0)


def predict(v8, spans, static, phase, context):
    simple = [(s.phone, s.start, s.end) for s in spans]
    controls = {"static": correct_vowels(v8, simple, static), "phase": v8.copy(), "context": v8.copy()}
    touched = dict(vowels=0, phase=0, context=0)
    for span in spans:
        frames = np.flatnonzero(v8.voiced[span.start : span.end]) + span.start
        if span.phone not in static or not len(frames):
            continue
        touched["vowels"] += 1
        base, strength = static[span.phone]
        plain = base * strength
        end_points = phase.get(span.phone)
        if end_points is None:
            for key in ("phase", "context"):
                apply_vowel_curve(v8, controls[key], span.start, span.end, frames, plain)
            continue
        touched["phase"] += 1
        contextual = end_points.copy()
        has_context = False
        for side, neighbor in ((0, span.left), (2, span.right)):
            adjustment = context.get((span.phone, side, neighbor))
            if adjustment is not None:
                contextual[side] += adjustment
                has_context = True
        touched["context"] += int(has_context)
        for key, points in (("phase", end_points), ("context", contextual)):
            coeff = plain + interpolate(frames, span, points)
            apply_vowel_curve(v8, controls[key], span.start, span.end, frames, coeff)
    return controls, touched


def occurrence_oracles(v8, spans, static, coeff, valid):
    """All three variants use the same matched vowel frames, band, ramp and gain cap."""
    ctrls = {k: v8.copy() for k in ("oracle_one", "oracle_three", "oracle_frames")}
    edited = np.zeros_like(v8.voiced)
    for span in spans:
        frames = np.flatnonzero(valid[span.start : span.end]) + span.start
        if span.phone not in static or not len(frames):
            continue
        target = coeff[frames]
        offsets = time_offsets(frames, span, target)
        if offsets is None:
            continue
        edited[frames] = True
        one = target.mean(axis=0)
        values = (one, one + interpolate(frames, span, offsets), target)
        for ctrl, correction in zip(ctrls.values(), values):
            apply_vowel_curve(v8, ctrl, span.start, span.end, frames, correction)
    return ctrls, edited


def measured_residual_error(v8, ctrl, gold, frames):
    if not frames.any():
        return None
    legacy, current = v8.log_env[frames], ctrl.log_env[frames]
    delta = (current - log_level(current)) - (legacy - log_level(legacy))
    remainder = gold[frames] - log_env_to_cep(delta * BAND, n_cep=24)
    db = (20 / np.log(10)) * cep_to_log_env(remainder)[:, BAND_SCORE]
    return float(np.median(np.sqrt(np.mean(db * db, axis=1))))


def read_sets():
    arctic = {sp: (pp, tt) for lang, sp, pp, tt in evaluation_sets(False) if lang == "en"}
    manifest = REPO_ROOT / "exp_20_pybot_larynx/crossling_data/ljspeech_s11/manifest.json"
    records = json.loads(manifest.read_text("utf-8"))["utterances"]

    def take(split, count):
        selected = sorted((r for r in records if r["split"] == split), key=lambda r: r["id"])[:count]
        return [Recording(r["id"], r["text"], REPO_ROOT / r["wav_path"]) for r in selected]

    return arctic, {"ljspeech": (take("train", 3), take("heldout", 12))}


def audition_focus(ctrl, spans, rules, offset, sample_count):
    """Choose the longest continuous voiced stretch within a covered vowel, using the V8 plan only."""
    regions = []
    for span in spans:
        if span.phone not in rules:
            continue
        edges = np.flatnonzero(np.diff(np.r_[False, ctrl.voiced[span.start : span.end], False]))
        for a, b in edges.reshape(-1, 2):
            regions.append((span.phone, span.start + int(a), span.start + int(b)))
    if not regions:
        return None
    phone, start, end = max(regions, key=lambda r: r[2] - r[1])
    margin = round(0.060 * SR)
    lo = max(0, start * HOP - offset - margin)
    hi = min(sample_count, end * HOP - offset + margin)
    return {"ipa": phone, "times": [lo / SR, hi / SR]} if hi > lo else None


def run(paired_dir, static_dir, output):
    paired = json.loads((paired_dir / "studio_pairs.json").read_text("utf-8"))
    checksums = {r["id"]: r["release"]["sha256"] for r in paired["rows"] if r["lang"] == "en"}
    old_static = {r["id"]: r for r in json.loads((static_dir / "vowel_rules.json").read_text("utf-8"))["rows"]}
    arctic, lj = read_sets()
    output.mkdir(parents=True, exist_ok=True)
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    profiles = {}

    def capture_target(sp, prompts, target):
        if sp not in profiles:
            profiles[sp] = studio.extract_and_save_clone_profile(
                sp, [p.path.read_bytes() for p in prompts], profile_id=f"paired_{sp}", save_to_disk=False
            )
        seed = zlib.crc32(target.text.encode("utf-8")) % 1000000
        params = {"clone_profile_id": profiles[sp].profile_id, "seed": seed, "imitation_strength": 0.90}
        return capture_with_context(studio, target, params)

    def recording(target):
        return _rms_norm(_active_slice(_read_wav(target.path), None, None), target_dbfs=-20)

    tokens = []
    train_text = set()
    for sp, (pp, targets) in arctic.items():
        for target in targets:
            if target.uid[-4:] not in TRAIN_TEXTS:
                continue
            wav, ctrl, _, spans = capture_target(sp, pp, target)
            train_text.add(target.text.strip().casefold())
            tokens.extend(extract_tokens(sp, target, recording(target), wav, ctrl, spans))
        print(f"Training {sp}, {len(tokens)} cumulative tokens", flush=True)

    rows, folds = [], {}
    for sp, (pp, targets) in {**arctic, **lj}.items():
        eligible = [t for t in tokens if t.speaker != sp]
        static, phase, ctx = fit_motion(eligible)
        folds[sp] = {
            "train_speakers": sorted({t.speaker for t in eligible}),
            "train_texts": len({t.text for t in eligible}),
            "tokens": len(eligible),
            "static_rules": len(static),
            "phase_rules": len(phase),
            "context_rules": len(ctx),
        }
        for i, target in enumerate(targets):
            uid = target.uid
            code = uid[-4:]
            if sp in arctic:
                if code in TRAIN_TEXTS or code in VALIDATION:
                    continue
                split = "anchor" if code == ANCHOR else "repeat" if code in FRESH_TEXTS else "new_arctic"
            else:
                split = "repeat_lj" if i < 4 else "new_lj"
            if target.text.strip().casefold() in train_text or any(p.uid == uid for p in pp):
                raise ValueError(f"Prediction target overlaps training/enrollment: {uid}")
            wav, base, kw, spans = capture_target(sp, pp, target)
            active = _active_slice(wav, None, None)
            offset = (active.ctypes.data - wav.ctypes.data) // wav.itemsize
            cut = slice(offset, offset + len(active))
            release = _rms_norm(active, target_dbfs=-20)
            if sp in arctic and hashlib.sha256(engine.encode_wav_bytes(release)).hexdigest() != checksums[uid]:
                raise ValueError(f"V8 check failed for {uid}")
            ctrls, hits = predict(base, spans, static, phase, ctx)

            def render(ctrl):
                if np.any(ctrl.log_env[~base.voiced] != base.log_env[~base.voiced]) or not np.allclose(
                    log_level(ctrl.log_env), log_level(base.log_env), rtol=0, atol=1e-12
                ):
                    raise ValueError(f"Non-vowel control or frame energy changed: {uid}")
                return _rms_norm(synthesize_larynx_v2(ctrl, **kw)[cut], target_dbfs=-20)

            # No target recording is available to either the single-shape or time-varying synthesizers.
            wavs = {"v8": release, **{name: render(ctrl) for name, ctrl in ctrls.items()}}
            ref = recording(target)
            true_coeff, valid = aligned_residual(ref, wav, base)
            oc, mask = occurrence_oracles(base, spans, static, true_coeff, valid)
            wavs.update({name: render(ctrl) for name, ctrl in oc.items()})
            controls = {"v8": base, **ctrls, **oc}
            row = {
                "id": uid,
                "speaker": sp,
                "text": target.text,
                "split": split,
                "coverage": hits,
                "aligned_vowel_frames": int(mask.sum()),
                "metrics": {},
            }
            for name, y in wavs.items():
                if len(y) != len(release) or not check_wav_sanity(y, SR, expected_sr=SR)["ok"]:
                    raise ValueError(f"Failed waveform check: {uid}/{name}")
                metrics = compute_spectral_distances(ref, y, sr=SR)
                metrics["vowel_shape_db"] = measured_residual_error(base, controls[name], true_coeff, mask)
                row["metrics"][name] = metrics
            if uid in old_static:
                for current, previous in (("v8", "v8"), ("static", "phone")):
                    if (
                        abs(row["metrics"][current]["mel_lsd_db"] - old_static[uid][previous]["mel_lsd_db"])
                        > 1e-6
                    ):
                        raise ValueError(f"Earlier static model did not reproduce: {uid}")
            if uid in SHOW:
                focus = audition_focus(base, spans, static, offset, len(release))
                (output / f"{uid}_focus.json").write_text(
                    json.dumps(focus, ensure_ascii=False), encoding="utf-8"
                )
                sounds = {"reference": ref, **wavs}
                rms = {k: float(np.sqrt(np.mean(y * y))) for k, y in sounds.items()}
                level = min(0.085, *(0.92 * rms[k] / np.max(np.abs(y)) for k, y in sounds.items()))
                for name, y in sounds.items():
                    (output / f"{uid}_{name}.wav").write_bytes(engine.encode_wav_bytes(y * (level / rms[name])))
            rows.append(row)
        print(f"Scored {sp}; {len(rows)} cumulative predictions", flush=True)
    (output / "vowel_motion.json").write_text(
        json.dumps(
            {
                "train_text_ids": sorted(TRAIN_TEXTS),
                "prior_validation_ids": sorted(FRESH_TEXTS | VALIDATION | {ANCHOR}),
                "folds": folds,
                "rows": rows,
            },
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired_dir", type=Path)
    parser.add_argument("static_dir", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
