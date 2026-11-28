"""Separate measured timbre cues and try a target-speaker phone trajectory table."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import (
    active_recording,
    assert_matched,
    write_listening_wavs,
)
from exp_20_pybot_larynx.clone.probe_english_envelope import (
    alignment_features,
    exchange_envelope,
    log_level,
)
from exp_20_pybot_larynx.clone.probe_english_phone_coverage import (
    aligned_envelope,
    voicing_runs,
)
from exp_20_pybot_larynx.clone.probe_english_resynthesis_gap import ENROLLMENT
from exp_20_pybot_larynx.clone.probe_english_voice_identity import (
    ANCHORS,
    aligned_reference,
    native_control,
    parameters,
    text_cases,
    voice_distances,
)
from exp_20_pybot_larynx.clone.probe_english_vowel_motion import read_sets
from exp_20_pybot_larynx.clone.probe_english_vowel_rules import capture_with_context
from exp_20_pybot_larynx.clone.probe_english_vowel_state import canonical
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.clone.verify_studio_pairs import Recording
from exp_20_pybot_larynx.crossling.en_articulation import VOWEL_IPAS
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v5_eval.metrics import check_wav_sanity, compute_spectral_distances
from pybot_webui import engine

PHASES = np.linspace(0.0, 1.0, 9)
ORDER = 96
MATCH_ORDER = 16
DB_PER_NEPER = 20 / np.log(10)


@dataclass(frozen=True)
class Trajectory:
    left: int
    right: int
    frames: int
    cue: np.ndarray
    measured: np.ndarray


def phone_counts(recording):
    return Counter(phone["ipa"] for phone in plan_en_v2(recording.text)["phones"])


def extend_references(short, pool, count):
    selected = list(short)
    totals = sum(map(phone_counts, selected), Counter())
    known = {canonical(item.text) for item in selected}
    remaining = [
        (item, phone_counts(item)) for item in pool if canonical(item.text) not in known
    ]
    while len(selected) < count:
        if not remaining:
            raise ValueError("Not enough independent reference texts")
        index = max(
            range(len(remaining)),
            key=lambda i: sum(
                min(n, max(0, 5 - totals[key])) for key, n in remaining[i][1].items()
            ),
        )
        item, tallies = remaining.pop(index)
        selected.append(item)
        totals.update(tallies)
    return selected


def phone_key(span, voiced):
    return span.phone, bool(voiced)


def resize(values, source, destination):
    return np.column_stack(
        [np.interp(destination, source, column) for column in values.T]
    )


def center_cue(cepstrum):
    start = len(cepstrum) // 5
    stop = len(cepstrum) - start
    return np.median(cepstrum[start:stop, 1:MATCH_ORDER], axis=0)


def extract_trajectories(studio, profile, clips):
    table = defaultdict(list)
    for clip in clips:
        wav, ctrl, _, spans = capture_with_context(
            studio, clip, parameters(profile, clip), vowels_only=False
        )
        donor, _, _, matched = aligned_envelope(active_recording(clip), wav, ctrl)
        measured = log_env_to_cep(donor, n_cep=ORDER)
        measured[:, 0] = 0.0
        initial = log_env_to_cep(ctrl.log_env, n_cep=MATCH_ORDER)
        for span in spans:
            for run in voicing_runs(span, ctrl.voiced):
                n = run.stop - run.start
                valid = matched[run]
                if n < 4 or valid.sum() < max(4, 0.7 * n):
                    continue
                t = (np.flatnonzero(valid) + 0.5) / n
                # Trim extrapolation to the closest valid recording frame.
                values = resize(measured[run][valid], t, PHASES)
                table[phone_key(span, ctrl.voiced[run.start])].append(
                    Trajectory(
                        span.left, span.right, n, center_cue(initial[run]), values
                    )
                )
    return table


def trajectory_controls(base, spans, table, *, include_mean=False):
    initial = log_env_to_cep(base.log_env, n_cep=MATCH_ORDER)
    names = ("nearest", "mean") if include_mean else ("nearest",)
    envelopes = {name: base.log_env.copy() for name in names}
    mask = np.zeros_like(base.voiced)
    weight = np.zeros(len(mask))
    hz = np.fft.rfftfreq(base.n_fft, 1 / base.sr)
    band = np.interp(hz, [0, 100, 280, 7300, 9000, hz[-1]], [0, 0, 1, 1, 0, 0])
    for span in spans:
        for run in voicing_runs(span, base.voiced):
            pool = table.get(phone_key(span, base.voiced[run.start]))
            n = run.stop - run.start
            if not pool or n < 4:
                continue
            cue = center_cue(initial[run])

            def distance(example):
                neighbors = int(span.left != example.left) + int(
                    span.right != example.right
                )
                return (
                    0.30 * neighbors
                    + 0.30 * abs(np.log(n / example.frames))
                    + 0.06 * np.sqrt(np.mean((cue - example.cue) ** 2))
                )

            pick = min(pool, key=distance)
            curves = {"nearest": pick.measured}
            if include_mean:
                curves["mean"] = np.mean([unit.measured for unit in pool], axis=0)
            t = (np.arange(n) + 0.5) / n
            edge = np.minimum(np.arange(1, n + 1), np.arange(n, 0, -1))
            weight[run] = 0.9 * np.minimum(1.0, edge / 3)
            for name, curve in curves.items():
                envelopes[name][run] = cep_to_log_env(
                    resize(curve, PHASES, t), n_bins=base.log_env.shape[1]
                )
            mask[run] = True
    result = {
        name: weighted_shape(base, envelope, mask, weight, band)
        for name, envelope in envelopes.items()
    }
    return result, mask, weight, band


def weighted_shape(base, env, mask, weight, band):
    current = base.log_env
    delta = (env - log_level(env)) - (current - log_level(current))
    change = np.clip(delta * band[None, :], -13 / DB_PER_NEPER, 13 / DB_PER_NEPER)
    control = exchange_envelope(base, current + weight[:, None] * change, mask)
    assert_matched(base, control, mask)
    return control


def measured_controls(base, reference, active):
    env, valid = reference.envelope, reference.valid
    use = valid & active
    level_delta = log_level(env) - log_level(base.log_env)
    shift = np.median(level_delta[use])
    return {
        "measured": exchange_envelope(base, env - shift, valid, mode="full"),
        "shape": exchange_envelope(base, env, valid),
        "level": exchange_envelope(
            base, base.log_env + level_delta - shift, valid, mode="full"
        ),
        "broad": exchange_envelope(base, env, valid, mode="coarse"),
        "detail": exchange_envelope(base, env, valid, mode="detail"),
    }


def run(previous_dir, generation_dir, identity_dir, output):
    earlier = json.loads((identity_dir / "voice_identity.json").read_text("utf-8"))
    prior = {item["id"]: item for item in earlier["rows"]}
    arctic, _ = read_sets()
    original, possible = arctic["bdl"]
    profile_clips = [
        Recording(
            f"bdl_{suffix}", clip.text, generation_dir / "inputs" / f"bdl_{suffix}.wav"
        )
        for suffix, clip in zip(ENROLLMENT, original, strict=True)
    ]
    cases = list(text_cases((previous_dir, generation_dir)))
    test_texts = {canonical(case["bdl"].text) for case in cases}
    pool = [clip for clip in possible if canonical(clip.text) not in test_texts]
    by_id = {clip.uid: clip for clip in pool}
    few = [by_id[uid] for uid in earlier["coverage_enrollment"]["references"]]
    extended = extend_references(few, pool, 12)
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    profile = studio.extract_and_save_clone_profile(
        "bdl",
        [p.path.read_bytes() for p in profile_clips],
        profile_id="paired_bdl",
        save_to_disk=False,
    )
    table3 = extract_trajectories(studio, profile, few)
    extra = extract_trajectories(studio, profile, extended[len(few) :])
    table12 = {
        key: table3.get(key, []) + extra.get(key, [])
        for key in table3.keys() | extra.keys()
    }
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    print("Tables", len(table3), len(table12), flush=True)
    for group in cases:
        target = group["bdl"]
        if canonical(target.text) in {
            canonical(item.text) for item in (*extended, *profile_clips)
        }:
            raise ValueError("Reference and scoring sentences overlap")
        params = parameters(profile, target)
        wav, base, kwargs, spans = capture_with_context(
            studio, target, params, vowels_only=False
        )
        features, active = alignment_features(wav, base)
        src = _active_slice(wav, None, None)
        start = (src.ctypes.data - wav.ctypes.data) // wav.itemsize
        cut = slice(start, start + len(src))

        def render(control):
            audio = _rms_norm(
                synthesize_larynx_v2(control, **kwargs)[cut], target_dbfs=-20
            )
            if (
                len(audio) != len(src)
                or not check_wav_sanity(audio, SR, expected_sr=SR)["ok"]
            ):
                raise ValueError(f"Invalid waveform for {target.uid}")
            return audio

        short, mask3, _, _ = trajectory_controls(base, spans, table3)
        rich, mask12, weight, band = trajectory_controls(
            base, spans, table12, include_mean=True
        )
        controls = {
            "v8": base,
            "bank3": short["nearest"],
            "bank12": rich["nearest"],
            "mean12": rich["mean"],
        }
        tracks = {"v8": _rms_norm(src, target_dbfs=-20)}
        tracks.update({k: render(ctrl) for k, ctrl in controls.items() if k != "v8"})
        native = native_control(studio, target, params)

        # These same-text recordings are used only after the text candidates exist.
        recordings = {
            speaker: active_recording(record) for speaker, record in group.items()
        }
        refs = {
            speaker: aligned_reference(ref, base, features, active)
            for speaker, ref in recordings.items()
        }
        gold = refs["bdl"]
        oracles = measured_controls(base, gold, active)
        oracles["matched"] = weighted_shape(
            base, gold.envelope, mask12 & gold.valid, weight, band
        )
        for name, control in oracles.items():
            controls[name] = control
            tracks[name] = render(control)
        measures = {
            name: compute_spectral_distances(recordings["bdl"], audio, sr=SR)
            for name, audio in tracks.items()
        }
        known = prior[target.uid]["whole_utterance"]
        for name in ("v8", "measured"):
            if name in known and not np.isclose(
                known[name]["mel_lsd_db"],
                measures[name]["mel_lsd_db"],
                atol=1e-7,
                rtol=0,
            ):
                raise ValueError(
                    f"The previous {name} comparison changed in {target.uid}"
                )
        vowels = [span for span in spans if span.phone in VOWEL_IPAS]
        identity, _ = voice_distances(base, vowels, refs, controls, native)
        if target.uid in ANCHORS:
            write_listening_wavs(
                output, target.uid, {"real": recordings["bdl"], **tracks}
            )
        rows.append(
            {
                "id": target.uid,
                "text": target.text,
                "coverage": {
                    "bank3": float(np.mean(mask3[active])),
                    "bank12": float(np.mean(mask12[active])),
                    "matched": float(np.mean((mask12 & gold.valid)[active])),
                },
                "identity": identity,
                "scores": measures,
            }
        )
        print(
            target.uid,
            {
                key: round(measures[key]["mel_lsd_db"], 3)
                for key in ("v8", "bank3", "bank12", "mean12", "matched", "measured")
            },
            flush=True,
        )
    model = {
        "references3": [clip.uid for clip in few],
        "references12": [clip.uid for clip in extended],
        "seconds3": sum(len(active_recording(item)) for item in few) / SR,
        "seconds12": sum(len(active_recording(item)) for item in extended) / SR,
        "tokens3": sum(map(len, table3.values())),
        "tokens12": sum(map(len, table12.values())),
    }
    (output / "speaker_trajectories.json").write_text(
        json.dumps(
            {"model": model, "rows": rows},
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous_dir", type=Path)
    parser.add_argument("generation_dir", type=Path)
    parser.add_argument("identity_dir", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
