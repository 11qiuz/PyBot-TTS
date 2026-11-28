"""Transfer paired vocal-tract differences while retaining the carrier's articulation."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.lsf_ops import env_to_lpc, lpc_to_lsf_fast
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import (
    active_recording,
    assert_matched,
    write_listening_wavs,
)
from exp_20_pybot_larynx.clone.probe_english_envelope import (
    alignment_features,
    exchange_envelope,
)
from exp_20_pybot_larynx.clone.probe_english_phone_coverage import voicing_runs
from exp_20_pybot_larynx.clone.probe_english_resynthesis_gap import ENROLLMENT
from exp_20_pybot_larynx.clone.probe_english_target_voice import (
    LPC_ORDER,
    SPEAKERS,
    phone_spectra,
    pole_envelopes,
    voice_scores,
)
from exp_20_pybot_larynx.clone.probe_english_voice_identity import (
    aligned_reference,
    parameters,
    stable_band,
    text_cases,
    vowel_core,
)
from exp_20_pybot_larynx.clone.probe_english_vowel_motion import read_sets
from exp_20_pybot_larynx.clone.probe_english_vowel_rules import capture_with_context
from exp_20_pybot_larynx.clone.probe_english_vowel_state import canonical
from exp_20_pybot_larynx.clone.verify_clone_melcd import (
    _active_slice,
    _read_wav,
    _rms_norm,
)
from exp_20_pybot_larynx.crossling.en_articulation import VOWEL_IPAS
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import (
    analyze_true_harmonic_env,
    synthesize_larynx_v2,
)
from exp_v5_eval.metrics import check_wav_sanity, compute_spectral_distances
from pybot_webui import engine

N_RESIDUAL = 64


@dataclass(frozen=True)
class Difference:
    left: int
    right: int
    frames: int
    lsf: np.ndarray
    residual: np.ndarray
    shape: np.ndarray


def spectral_shape(env):
    return env - env.mean(axis=1, keepdims=True)


def factorize(env):
    poles, _ = env_to_lpc(env, order=LPC_ORDER)
    lsf = lpc_to_lsf_fast(poles, grid_n=384)
    return lsf, spectral_shape(env - pole_envelopes(lsf))


def fit_differences(studio, profile, recordings, support):
    tokens = []
    source_shapes, target_shapes = [], []
    for recording in recordings:
        wav, base, _, spans = capture_with_context(
            studio, recording, parameters(profile, recording), vowels_only=False
        )
        features, active = alignment_features(wav, base)
        measured = aligned_reference(
            active_recording(recording), base, features, active
        )
        for span in spans:
            if span.phone not in support:
                continue
            for run in voicing_runs(span, base.voiced):
                n = run.stop - run.start
                if n < 5 or not base.voiced[run.start]:
                    continue
                core = np.arange(run.start + n // 5, run.stop - n // 5)
                use = core[measured.active_voiced[core]]
                if len(use) < max(4, 0.65 * len(core)):
                    continue
                tokens.append((span, n))
                source_shapes.append(np.median(base.log_env[use], axis=0))
                target_shapes.append(np.median(measured.envelope[use], axis=0))

    src, dst = (
        spectral_shape(np.array(source_shapes)),
        spectral_shape(np.array(target_shapes)),
    )
    src_lsf, src_residue = factorize(src)
    dst_lsf, dst_residue = factorize(dst)
    residue_change = log_env_to_cep(dst_residue - src_residue, n_cep=N_RESIDUAL)
    shape_change = log_env_to_cep(dst - src, n_cep=N_RESIDUAL)
    table = defaultdict(list)
    for i, (s, n) in enumerate(tokens):
        table[s.phone].append(
            Difference(
                s.left,
                s.right,
                n,
                dst_lsf[i] - src_lsf[i],
                residue_change[i],
                shape_change[i],
            )
        )
    return table


def apply_differences(base, spans, model, support):
    mask = np.zeros_like(base.voiced)
    delta = np.zeros((len(mask), LPC_ORDER + N_RESIDUAL * 2))
    for span in spans:
        if span.phone not in support:
            continue
        pool = model[span.phone]
        for run in voicing_runs(span, base.voiced):
            n = run.stop - run.start
            if n < 4 or not base.voiced[run.start]:
                continue
            weights = [
                np.exp(
                    0.8 * (int(row.left == span.left) + int(row.right == span.right))
                    - 0.4 * abs(np.log(n / row.frames))
                )
                for row in pool
            ]
            changes = [
                np.concatenate((row.lsf, row.residual, row.shape)) for row in pool
            ]
            delta[run] = np.average(changes, axis=0, weights=weights)
            mask[run] = True

    for first, last in np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(
        -1, 2
    ):
        part = slice(first, last)
        edge = np.minimum(
            np.arange(1, last - first + 1), np.arange(last - first, 0, -1)
        )
        delta[part] = gaussian_filter1d(delta[part], 0.85, axis=0, mode="nearest")
        delta[part] *= np.minimum(1.0, edge / 3.0)[:, None]

    lsf, residual, offset = np.split(
        delta[mask], (LPC_ORDER, LPC_ORDER + N_RESIDUAL), axis=1
    )
    old = base.log_env[mask]
    base_lsf, _ = factorize(spectral_shape(old))
    change = pole_envelopes(base_lsf + lsf) - pole_envelopes(base_lsf)
    corrections = {
        "transport": change + cep_to_log_env(residual),
        "offset": cep_to_log_env(offset),
    }
    controls = {}
    for name, tweak in corrections.items():
        spectrum = base.log_env.copy()
        spectrum[mask] += tweak
        controls[name] = exchange_envelope(base, spectrum, mask)
        assert_matched(base, controls[name], mask)
    return controls, mask


def rms_matrix(x):
    return float(np.sqrt(np.mean(np.square(x))))


def spectral_motion(actual, reference, base, spans, valid):
    """Decompose same-clock error into a phone's average spectrum and its departures."""
    seq = stable_band(actual, base)
    real = stable_band(reference, base)
    rows = []
    for span in spans:
        if span.phone not in VOWEL_IPAS:
            continue
        use = vowel_core(span, valid)
        if len(use) < 5:
            continue
        measured, truth = seq[use], real[use]
        center = measured.mean(axis=0)
        target = truth.mean(axis=0)
        trajectory, expected = measured - center, truth - target
        rows.append(
            (
                rms_matrix(center - target),
                rms_matrix(trajectory - expected),
                rms_matrix(trajectory),
                rms_matrix(expected),
            )
        )
    if not rows:
        raise ValueError("No matched vowel motion")
    return {
        name: float(value)
        for name, value in zip(
            ("center_db", "motion_error_db", "motion_db", "real_motion_db"),
            np.median(rows, axis=0),
            strict=True,
        )
    }


def read_prior(folder, uid, name, baseline, start, length):
    saved = _read_wav(folder / f"{uid}_{name}.wav")
    if len(saved) != length:
        raise ValueError(f"Prior waveform length changed for {uid}/{name}")
    if (
        name == "v8"
        and np.corrcoef(saved, baseline[start : start + length])[0, 1] < 0.999999
    ):
        raise ValueError(f"Prior V8 conditions changed for {uid}")
    out = np.zeros_like(baseline)
    out[start : start + length] = saved
    return out


def run(previous_dir, generation_dir, prior, output):
    earlier = json.loads((prior / "target_voice.json").read_text("utf-8"))
    all_sets, _ = read_sets()
    cases = list(text_cases((previous_dir, generation_dir)))
    test_texts = {canonical(g["bdl"].text) for g in cases}
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    profiles, models = {}, {}
    support = set(earlier["support"])
    for speaker in SPEAKERS:
        recordings = {r.uid: r for r in all_sets[speaker][1]}
        references = [
            recordings[uid] for uid in earlier["enrollment"][speaker]["references"]
        ]
        assert not test_texts.intersection(canonical(r.text) for r in references)
        clips = [
            generation_dir / "inputs" / f"{speaker}_{suffix}.wav"
            for suffix in ENROLLMENT
        ]
        profiles[speaker] = studio.extract_and_save_clone_profile(
            speaker,
            [p.read_bytes() for p in clips],
            profile_id=f"timbre_{speaker}",
            save_to_disk=False,
        )
        models[speaker] = fit_differences(
            studio, profiles[speaker], references, support
        )
        print(
            speaker,
            "matched phone centers",
            sum(len(v) for v in models[speaker].values()),
            flush=True,
        )

    support.intersection_update(*(set(table) for table in models.values()))
    assert len(support) >= 13
    output.mkdir(parents=True, exist_ok=True)
    report = []
    for group in cases:
        for speaker in SPEAKERS:
            target = group[speaker]
            wav, base, kwargs, spans = capture_with_context(
                studio, target, parameters(profiles[speaker], target), vowels_only=False
            )
            variations, mask = apply_differences(base, spans, models[speaker], support)
            renders = {
                name: synthesize_larynx_v2(variant, **kwargs)
                for name, variant in variations.items()
            }
            src = _active_slice(wav, None, None)
            begin = (src.ctypes.data - wav.ctypes.data) // wav.itemsize
            take = slice(begin, begin + len(src))
            for name in ("v8", "target", "mean12", "shape_oracle"):
                renders[name] = read_prior(
                    prior, target.uid, name, wav, begin, len(src)
                )

            # Start scoring only after predicting the two text candidates.
            recordings = {key: active_recording(r) for key, r in group.items()}
            features, active = alignment_features(wav, base)
            refs = {
                key: aligned_reference(y, base, features, active)
                for key, y in recordings.items()
            }
            valid = mask & np.logical_and.reduce(
                [ref.active_voiced for ref in refs.values()]
            )
            ref_shapes = {
                key: phone_spectra(r.envelope, base, spans, valid)
                for key, r in refs.items()
            }
            scores, motion, tracks, spectral = {}, {}, {}, {}
            for name, render in renders.items():
                assert len(render) == len(wav)
                active_audio = _rms_norm(render[take], target_dbfs=-20)
                assert check_wav_sanity(active_audio, SR, expected_sr=SR)["ok"]
                # Analyze all variants on the same clock with the same active cut.
                measured = np.zeros_like(render)
                measured[take] = active_audio
                env, _, _, _ = analyze_true_harmonic_env(measured, bap_scale=1.0)
                assert len(env) == len(base.voiced)
                query = phone_spectra(env, base, spans, valid)
                scores[name] = voice_scores(query, ref_shapes, speaker)
                motion[name] = spectral_motion(
                    env, refs[speaker].envelope, base, spans, valid
                )
                tracks[name] = active_audio
                spectral[name] = compute_spectral_distances(
                    recordings[speaker], active_audio, sr=SR
                )["mel_lsd_db"]
            write_listening_wavs(
                output, target.uid, {"real": recordings[speaker], **tracks}
            )
            report.append(
                {
                    "id": target.uid,
                    "speaker": speaker,
                    "text": target.text,
                    "edited_voiced": float(np.mean(mask[base.voiced & active])),
                    "identity": scores,
                    "trajectory": motion,
                    "mel_lsd": spectral,
                }
            )
            print(
                target.uid,
                "identity margin",
                {
                    k: round(scores[k]["margin_db"], 2)
                    for k in ("v8", "target", "transport", "offset")
                },
                "motion error",
                {
                    k: round(motion[k]["motion_error_db"], 2)
                    for k in ("v8", "target", "transport", "offset")
                },
                flush=True,
            )
    (output / "timbre_transport.json").write_text(
        json.dumps(
            {
                "support": sorted(support),
                "enrollment": earlier["enrollment"],
                "rows": report,
            },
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
    parser.add_argument("prior", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
