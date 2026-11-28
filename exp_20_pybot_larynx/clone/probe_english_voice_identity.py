"""Compare BDL's timbre across texts and calibrate vowels from his enrollment clips."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
from unittest.mock import patch
import zlib

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import (
    active_recording,
    assert_matched,
    write_listening_wavs,
)
from exp_20_pybot_larynx.clone.probe_english_envelope import (
    alignment_features,
    capture,
    exchange_envelope,
    frame_map,
    log_level,
    single_pass_envelope,
)
from exp_20_pybot_larynx.clone.probe_english_resynthesis_gap import ENROLLMENT
from exp_20_pybot_larynx.clone.probe_english_vowel_motion import read_sets
from exp_20_pybot_larynx.clone.probe_english_vowel_rules import BAND, capture_with_context
from exp_20_pybot_larynx.clone.probe_english_vowel_state import canonical
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.clone.verify_studio_pairs import Recording
from exp_20_pybot_larynx.crossling import en_stage10_renderer
from exp_20_pybot_larynx.crossling.en_articulation import VOWEL_IPAS
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from exp_v5_eval.metrics import check_wav_sanity, compute_spectral_distances
from pybot_webui import engine

ANCHORS = {"bdl_a0230", "bdl_a0140"}
VOICES = {"bdl", "rms", "aew"}
DB_PER_NEPER = 20 / np.log(10)


@dataclass(frozen=True)
class Alignment:
    envelope: np.ndarray
    f0: np.ndarray
    active_voiced: np.ndarray
    valid: np.ndarray


def aligned_reference(reference, base, features, active):
    env, f0, voiced, bap = analyze_true_harmonic_env(reference, bap_scale=1.0)
    real = LarynxControl(f0, voiced, env, bap, n_samples=len(reference))
    other_features, other_active = alignment_features(reference, real)
    src, dst = _dtw_align_path(features, other_features)
    mapping = frame_map(base, real, src, dst)
    valid = mapping.valid
    usable = valid & base.voiced & active & other_active[mapping.lo] & other_active[mapping.hi]
    return Alignment(mapping.sample(real.log_env), mapping.sample(real.f0_hz), usable, valid)


def shape(env):
    return env - log_level(env)


def vowel_core(span, valid):
    margin = max(1, (span.end - span.start) // 5)
    begin, end = span.start + margin, span.end - margin
    return np.flatnonzero(valid[begin:end]) + begin


def enrollment_shapes(studio, profile, prompts):
    samples = defaultdict(list)
    for prompt in prompts:
        params = parameters(profile, prompt)
        wav, base, _, spans = capture_with_context(studio, prompt, params)
        features, active = alignment_features(wav, base)
        ref = aligned_reference(active_recording(prompt), base, features, active)
        natural, synthetic = shape(ref.envelope), shape(base.log_env)
        for span in spans:
            core = vowel_core(span, ref.active_voiced)
            if len(core) >= 5:
                measured = np.median(natural[core], axis=0)
                predicted = np.median(synthetic[core], axis=0)
                samples[span.phone].append((measured, measured - predicted))
    return samples


def coverage_prompts(prompts, pool, excluded):
    """Replace the three vowel references within their original active-duration budget."""
    budget = sum(len(active_recording(prompt)) for prompt in prompts)
    options = []
    for prompt in pool:
        if canonical(prompt.text) in excluded:
            continue
        counts = Counter(p["ipa"] for p in plan_en_v2(prompt.text)["phones"] if p["ipa"] in VOWEL_IPAS)
        options.append((prompt, counts, len(active_recording(prompt))))
    best, best_score, length = None, None, 0
    for group in combinations(options, len(prompts)):
        samples = sum(item[2] for item in group)
        if samples > budget:
            continue
        phones = sum((item[1] for item in group), Counter())
        score = (
            min(phones["u"], 4),
            min(phones["ʊ"], 2),
            len(phones),
            sum(min(n, 3) for n in phones.values()),
            -abs(samples - budget),
        )
        if best_score is None or score > best_score:
            best, best_score, length = group, score, samples
    if best is None:
        raise ValueError("No independent three-clip vowel references fit the original budget")
    return [item[0] for item in best], budget / SR, length / SR


def voice_corrections(base, spans, active, samples):
    mask = np.zeros_like(base.voiced)
    voices = shape(base.log_env)
    pairs = [item for group in samples.values() for item in group]
    global_delta = np.median([delta for _, delta in pairs], axis=0)
    envelopes = {name: base.log_env.copy() for name in ("average", "vowel_offset", "vowel_anchor")}
    stable = active & base.voiced
    phones = []
    for span in spans:
        targets = samples.get(span.phone)
        core = vowel_core(span, stable)
        if not targets or len(core) < 4:
            continue
        anchors, deltas = zip(*targets, strict=True)
        measured = np.median(anchors, axis=0)
        predicted = np.median(voices[core], axis=0)
        gain = 0.80 * len(targets) / (len(targets) + 2.0)
        frames = np.flatnonzero(stable[span.start : span.end]) + span.start
        ramp = np.minimum(1.0, np.minimum(frames - span.start + 1, span.end - frames) / 3)
        corrections = (global_delta, np.median(deltas, axis=0), measured - predicted)
        for envelope, delta in zip(envelopes.values(), corrections, strict=True):
            filtered = cep_to_log_env(log_env_to_cep(delta, n_cep=48), n_bins=voices.shape[1]) * BAND
            bounded = np.clip(filtered, -8 / DB_PER_NEPER, 8 / DB_PER_NEPER)
            envelope[frames] += (gain * ramp)[:, None] * bounded
        mask[frames] = True
        phones.append(span.phone)
    ctrls = {}
    for key, envelope in envelopes.items():
        ctrl = exchange_envelope(base, envelope, mask)
        assert_matched(base, ctrl, mask)
        ctrls[key] = ctrl
    return ctrls, phones


def native_control(studio, target, params):
    """Capture the English bank envelope before the pivot and clone stages."""

    def no_clone(ctrl, source, target, **kwargs):
        return ctrl, kwargs.get("base_coherent_phasor"), {}

    with (
        patch.object(en_stage10_renderer, "_project_en_to_bznsyp", lambda ctrl, *a, **k: ctrl),
        patch.object(engine, "apply_clone_to_control", no_clone),
    ):
        _, native, _ = capture(studio, target, params)
    return native


def stable_band(env, base):
    hz = np.fft.rfftfreq(base.n_fft, 1 / base.sr)
    values = env[:, (hz >= 350) & (hz <= 4000)]
    return DB_PER_NEPER * (values - values.mean(axis=1, keepdims=True))


def voice_distances(base, spans, refs, controls, native):
    """Compare stable same-phone spectra to BDL and two other readers of the same text."""
    arrays = {speaker: stable_band(ref.envelope, base) for speaker, ref in refs.items()}
    bank = stable_band(native.log_env, base)
    targets = {name: stable_band(ctrl.log_env, base) for name, ctrl in controls.items()}
    matching = np.logical_and.reduce([ref.active_voiced for ref in refs.values()])
    by_phone = []
    for span in spans:
        indices = vowel_core(span, matching)
        if len(indices) < 4:
            continue
        genuine = {key: np.median(v[indices], axis=0) for key, v in arrays.items()}
        guess = {key: np.median(v[indices], axis=0) for key, v in targets.items()}
        center = genuine["bdl"]
        axis = np.median(bank[indices], axis=0) - center
        axial = np.dot(axis, axis)
        distances = {}
        for key, estimate in guess.items():
            dist = {sp: float(np.sqrt(np.mean((estimate - spec) ** 2))) for sp, spec in genuine.items()}
            margin = min(dist["rms"], dist["aew"]) - dist["bdl"]
            distances[key] = {
                "target_db": dist["bdl"],
                "margin_db": margin,
                "native_projection": float(np.dot(estimate - center, axis) / max(axial, 1e-6)),
            }
        by_phone.append({"phone": span.phone, "frames": len(indices), "conditions": distances})
    if not by_phone:
        raise ValueError("No shared vowel centers for the voice comparison")
    summary = {
        key: {
            metric: float(np.median([row["conditions"][key][metric] for row in by_phone]))
            for metric in ("target_db", "margin_db", "native_projection")
        }
        for key in controls
    }
    return summary, by_phone


def parameters(profile, recording):
    return {
        "clone_profile_id": profile.profile_id,
        "imitation_strength": 0.90,
        "seed": zlib.crc32(recording.text.encode("utf-8")) % 1000000,
    }


def text_cases(directories):
    files = ("text_vowel_controls.json", "phone_generation.json")
    for directory, file in zip(directories, files, strict=True):
        data = json.loads((directory / file).read_text("utf-8"))
        groups = defaultdict(dict)
        for row in data["rows"]:
            if row["speaker"] in VOICES:
                uid = row["id"]
                groups[canonical(row["text"])][row["speaker"]] = Recording(
                    uid, row["text"], directory / "inputs" / f"{uid}.wav"
                )
        for group in groups.values():
            if set(group) != VOICES:
                raise ValueError("Missing a matched speaker recording")
            yield group


def run(previous_dir, generation_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    arctic, _ = read_sets()
    prompts = [
        Recording(f"bdl_{name}", original.text, generation_dir / "inputs" / f"bdl_{name}.wav")
        for name, original in zip(ENROLLMENT, arctic["bdl"][0], strict=True)
    ]
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    profile = studio.extract_and_save_clone_profile(
        "bdl", [p.path.read_bytes() for p in prompts], profile_id="paired_bdl", save_to_disk=False
    )
    samples = enrollment_shapes(studio, profile, prompts)
    print("Enrolled", {phone: len(z) for phone, z in sorted(samples.items())}, flush=True)
    voice = active_recording(prompts[0])
    enrollment_texts = {canonical(p.text) for p in prompts}
    cases = list(text_cases((previous_dir, generation_dir)))
    test_texts = {canonical(r["bdl"].text) for r in cases}
    better_prompts, original_seconds, alternate_seconds = coverage_prompts(
        prompts, arctic["bdl"][1], test_texts | enrollment_texts
    )
    better_samples = enrollment_shapes(studio, profile, better_prompts)
    print(
        "Coverage enrollment",
        [p.uid for p in better_prompts],
        {phone: len(z) for phone, z in sorted(better_samples.items())},
        flush=True,
    )
    new_profile = studio.extract_and_save_clone_profile(
        "bdl", [p.path.read_bytes() for p in better_prompts], profile_id="coverage_bdl", save_to_disk=False
    )
    new_samples = enrollment_shapes(studio, new_profile, better_prompts)
    rows = []
    for group in cases:
        target = group["bdl"]
        if canonical(target.text) in enrollment_texts:
            raise ValueError("Enrollment and test text overlap")
        params = parameters(profile, target)
        wav, base, kwargs, spans = capture_with_context(studio, target, params)
        features, active = alignment_features(wav, base)
        raw_native = native_control(studio, target, params)
        from_english = single_pass_envelope(studio, target, params)
        for variant in (raw_native, from_english):
            if len(variant.voiced) != len(base.voiced) or not np.array_equal(variant.voiced, base.voiced):
                raise ValueError(f"English route changed the frame clock: {target.uid}")
        direct = exchange_envelope(base, from_english.log_env, np.ones_like(base.voiced))
        assert_matched(base, direct, np.ones_like(base.voiced))
        personal, phones = voice_corrections(base, spans, active, samples)
        alternate, alternate_phones = voice_corrections(base, spans, active, better_samples)
        controls = {"v8": base, "direct": direct, **personal, "coverage": alternate["vowel_anchor"]}
        active_wav = _active_slice(wav, None, None)
        start = (active_wav.ctypes.data - wav.ctypes.data) // wav.itemsize
        cut = slice(start, start + len(active_wav))
        tracks = {"v8": _rms_norm(active_wav, target_dbfs=-20)}
        for name, ctrl in controls.items():
            if name != "v8":
                tracks[name] = _rms_norm(synthesize_larynx_v2(ctrl, **kwargs)[cut], target_dbfs=-20)
        if target.uid in ANCHORS:
            only_target_phase = {**kwargs, "coherent_phasor": profile.reconstruct_coherent_phasor()}
            tracks["target_phase"] = _rms_norm(
                synthesize_larynx_v2(base, **only_target_phase)[cut], target_dbfs=-20
            )
            other_wav, other, other_kw, other_spans = capture_with_context(
                studio, target, parameters(new_profile, target)
            )
            _, other_active = alignment_features(other_wav, other)
            end_to_end, _ = voice_corrections(other, other_spans, other_active, new_samples)
            tracks["three_refs"] = _rms_norm(
                _active_slice(synthesize_larynx_v2(end_to_end["vowel_anchor"], **other_kw), None, None),
                target_dbfs=-20,
            )
        # Candidate speech never uses a recording of this test sentence.
        recordings = {speaker: active_recording(rec) for speaker, rec in group.items()}
        aligned = {
            speaker: aligned_reference(ref, base, features, active) for speaker, ref in recordings.items()
        }
        bdl = aligned["bdl"]
        spectra, by_phone = voice_distances(base, spans, aligned, controls, raw_native)
        pitch = {
            "v8_hz": float(np.median(base.f0_hz[bdl.active_voiced])),
            "real_hz": float(np.median(bdl.f0[bdl.active_voiced])),
            "bank_hz": float(np.median(raw_native.f0_hz[bdl.active_voiced])),
        }
        if target.uid in ANCHORS:
            mask = bdl.valid
            offset = np.median(log_level(base.log_env[mask & active]) - log_level(bdl.envelope[mask & active]))
            measured = exchange_envelope(base, bdl.envelope + offset, mask, mode="full")
            tracks["measured"] = _rms_norm(synthesize_larynx_v2(measured, **kwargs)[cut], target_dbfs=-20)
            write_listening_wavs(output, target.uid, {"real": recordings["bdl"], "voice": voice, **tracks})
        scores = {}
        for key, audio in tracks.items():
            if (key != "three_refs" and len(audio) != len(active_wav)) or not check_wav_sanity(
                audio, SR, expected_sr=SR
            )["ok"]:
                raise ValueError(f"Invalid waveform {target.uid}/{key}")
            scores[key] = compute_spectral_distances(recordings["bdl"], audio, sr=SR)
        rows.append(
            {
                "id": target.uid,
                "text": target.text,
                "pitch": pitch,
                "phones": phones,
                "coverage_phones": alternate_phones,
                "spectra": spectra,
                "by_phone": by_phone,
                "whole_utterance": scores,
            }
        )
        print(target.uid, pitch, {k: round(v["target_db"], 3) for k, v in spectra.items()}, flush=True)
    report = {
        "enrollment": {key: len(v) for key, v in samples.items()},
        "coverage_enrollment": {
            "references": [p.uid for p in better_prompts],
            "phone_counts": {key: len(v) for key, v in better_samples.items()},
            "original_seconds": original_seconds,
            "alternate_seconds": alternate_seconds,
        },
        "rows": rows,
    }
    (output / "voice_identity.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous_dir", type=Path)
    parser.add_argument("generation_dir", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
