"""Test whether directly generated target-speaker filters carry cross-text voice identity."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.lsf_ops import (
    enforce_lsf_spacing,
    env_to_lpc,
    lpc_to_log_env,
    lpc_to_lsf_fast,
    lsf_to_lpc_batch,
)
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
from exp_20_pybot_larynx.clone.probe_english_speaker_trajectories import (
    ORDER,
    PHASES,
    extract_trajectories,
    resize,
    trajectory_controls,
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
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.crossling.en_articulation import VOWEL_IPAS
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import (
    analyze_true_harmonic_env,
    synthesize_larynx_v2,
)
from exp_v5_eval.metrics import check_wav_sanity, compute_spectral_distances
from exp_v6_crossling_dsp.ipa_acoustics import IPA_SPECS
from pybot_webui import engine

SPEAKERS = ("bdl", "rms")
LPC_ORDER = 24


@dataclass(frozen=True)
class FilterToken:
    left: int
    right: int
    frames: int
    lsf: np.ndarray
    residual: np.ndarray


def pole_envelopes(lsf):
    coeffs = lsf_to_lpc_batch(enforce_lsf_spacing(lsf, min_sep=0.004))
    return lpc_to_log_env(coeffs, np.ones(len(coeffs)))


def factor_bank(table):
    bank = defaultdict(list)
    for key, tokens in table.items():
        phone, voiced = key
        spec = IPA_SPECS.get(phone)
        sonorant = phone in VOWEL_IPAS or (
            spec is not None and spec.manner in {"nasal", "liquid", "glide"}
        )
        if not voiced or not sonorant:
            continue
        measured = np.concatenate([token.measured for token in tokens])
        spectra = cep_to_log_env(measured)
        lpc, _ = env_to_lpc(spectra, order=LPC_ORDER)
        lsf = lpc_to_lsf_fast(lpc, grid_n=384)
        residual = log_env_to_cep(spectra - pole_envelopes(lsf), n_cep=ORDER)
        for i, token in enumerate(tokens):
            phase = slice(i * len(PHASES), (i + 1) * len(PHASES))
            bank[key].append(
                FilterToken(
                    token.left, token.right, token.frames, lsf[phase], residual[phase]
                )
            )
    return bank


def target_filter(base, spans, bank, support):
    mask = np.zeros_like(base.voiced)
    lsf_track = np.zeros((len(mask), LPC_ORDER))
    residual_track = np.zeros((len(mask), ORDER))
    for span in spans:
        key = (span.phone, True)
        if key not in support:
            continue
        pool = bank[key]
        for run in voicing_runs(span, base.voiced):
            n = run.stop - run.start
            if not base.voiced[run.start] or n < 4:
                continue
            weights = np.array(
                [
                    np.exp(
                        0.8
                        * (int(unit.left == span.left) + int(unit.right == span.right))
                        - 0.4 * abs(np.log(n / unit.frames))
                    )
                    for unit in pool
                ]
            )
            phase = (np.arange(n) + 0.5) / n
            lsf = np.average([unit.lsf for unit in pool], axis=0, weights=weights)
            residue = np.average(
                [unit.residual for unit in pool], axis=0, weights=weights
            )
            lsf_track[run] = resize(lsf, PHASES, phase)
            residual_track[run] = resize(residue, PHASES, phase)
            mask[run] = True

    env = base.log_env.copy()
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    for start, stop in boundaries:
        part = slice(start, stop)
        lsf = gaussian_filter1d(lsf_track[part], 0.85, axis=0, mode="nearest")
        residual = gaussian_filter1d(residual_track[part], 0.85, axis=0, mode="nearest")
        estimate = pole_envelopes(lsf) + cep_to_log_env(residual)
        old = base.log_env[part]
        length = stop - start
        edge = np.minimum(np.arange(1, length + 1), np.arange(length, 0, -1))
        weight = np.minimum(1.0, edge / 3.0)[:, None]
        # Match the shapes before crossing the edge from the previous filter.
        estimate -= estimate.mean(axis=1, keepdims=True)
        centered = old - old.mean(axis=1, keepdims=True)
        env[part] = old + weight * (estimate - centered)
    result = exchange_envelope(base, env, mask)
    assert_matched(base, result, mask)
    return result, mask


def phone_spectra(envelope, base, spans, valid):
    band = stable_band(envelope, base)
    by_phone = defaultdict(list)
    for span in spans:
        if span.phone not in VOWEL_IPAS:
            continue
        use = vowel_core(span, valid)
        if len(use) >= 4:
            by_phone[span.phone].append(np.median(band[use], axis=0))
    return {phone: np.median(vectors, axis=0) for phone, vectors in by_phone.items()}


def voice_scores(query, templates, target):
    keys = set(query).intersection(*(t.keys() for t in templates.values()))
    if not keys:
        raise ValueError("No common vowels for speaker comparison")
    distances = {
        name: float(
            np.median(
                [
                    np.sqrt(np.mean(np.square(query[phone] - table[phone])))
                    for phone in sorted(keys)
                ]
            )
        )
        for name, table in templates.items()
    }
    return {
        "vowels": len(keys),
        "nearest": min(distances, key=distances.get),
        "target_db": distances[target],
        "margin_db": min(d for sp, d in distances.items() if sp != target)
        - distances[target],
    }


def other_text_templates(cases, index):
    banks = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(cases):
        if i == index:
            continue
        for name, vector in row["bdl"]["references"].items():
            for phone, shape in vector.items():
                banks[name][phone].append(shape)
    return {
        name: {
            phone: np.median(tokens, axis=0)
            for phone, tokens in table.items()
            if len(tokens) >= 2
        }
        for name, table in banks.items()
    }


def run(previous_dir, generation_dir, earlier_tables, output):
    selection = json.loads(
        (earlier_tables / "speaker_trajectories.json").read_text("utf-8")
    )["model"]["references12"]
    all_sets, _ = read_sets()
    old_refs = {r.uid: canonical(r.text) for r in all_sets["bdl"][1]}
    texts = [old_refs[uid] for uid in selection]
    groups = list(text_cases((previous_dir, generation_dir)))
    evaluation_texts = [canonical(g["bdl"].text) for g in groups]
    assert len(set(evaluation_texts)) == len(groups) and not set(texts) & set(
        evaluation_texts
    )
    output.mkdir(parents=True, exist_ok=True)
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    profiles, tables, banks, enrollment = {}, {}, {}, {}
    for speaker in SPEAKERS:
        seed_clips, pool = all_sets[speaker]
        assert not set(evaluation_texts).intersection(
            canonical(r.text) for r in seed_clips
        )
        files = [
            generation_dir / "inputs" / f"{speaker}_{suffix}.wav"
            for suffix in ENROLLMENT
        ]
        profiles[speaker] = studio.extract_and_save_clone_profile(
            speaker,
            [p.read_bytes() for p in files],
            profile_id=f"timbre_{speaker}",
            save_to_disk=False,
        )
        by_text = {canonical(r.text): r for r in pool}
        refs = [by_text[t] for t in texts]
        tables[speaker] = extract_trajectories(studio, profiles[speaker], refs)
        banks[speaker] = factor_bank(tables[speaker])
        enrollment[speaker] = {
            "references": [r.uid for r in refs],
            "seconds": sum(len(active_recording(r)) for r in refs) / SR,
            "tokens": sum(len(units) for units in banks[speaker].values()),
        }
        print("Target bank", speaker, enrollment[speaker], flush=True)
    support = set.intersection(*(set(bank) for bank in banks.values()))
    assert len(support) >= 13
    cases = []
    for group in groups:
        pair = {}
        for speaker, opposite in (SPEAKERS, SPEAKERS[::-1]):
            target = group[speaker]
            wav, base, kwargs, spans = capture_with_context(
                studio, target, parameters(profiles[speaker], target), vowels_only=False
            )
            own, mask = target_filter(base, spans, banks[speaker], support)
            swap, other_mask = target_filter(base, spans, banks[opposite], support)
            assert np.array_equal(mask, other_mask)
            older, _, _, _ = trajectory_controls(
                base, spans, tables[speaker], include_mean=True
            )
            feature, active = alignment_features(wav, base)
            controls = {"mean12": older["mean"], "target": own, "swap": swap}
            raw = {"v8": wav}
            raw.update(
                {
                    name: synthesize_larynx_v2(ctrl, **kwargs)
                    for name, ctrl in controls.items()
                }
            )

            # Read true held-out waveforms only after the text candidates have been rendered.
            recordings = {
                key: active_recording(record) for key, record in group.items()
            }
            refs = {
                key: aligned_reference(record, base, feature, active)
                for key, record in recordings.items()
            }
            gold = refs[speaker]
            oracle = exchange_envelope(base, gold.envelope, gold.valid)
            raw["shape_oracle"] = synthesize_larynx_v2(oracle, **kwargs)

            shared = mask & np.logical_and.reduce(
                [r.active_voiced for r in refs.values()]
            )
            reference_vectors = {
                key: phone_spectra(r.envelope, base, spans, shared)
                for key, r in refs.items()
            }
            source = _active_slice(wav, None, None)
            begin = (source.ctypes.data - wav.ctypes.data) // wav.itemsize
            tracks, queries, spectral = {}, {}, {}
            for name, audio in raw.items():
                assert len(audio) == len(wav)
                trimmed = _rms_norm(audio[begin : begin + len(source)], target_dbfs=-20)
                assert check_wav_sanity(trimmed, SR, expected_sr=SR)["ok"]
                env, _, _, _ = analyze_true_harmonic_env(audio, bap_scale=1.0)
                assert len(env) == len(base.voiced)
                tracks[name] = trimmed
                queries[name] = phone_spectra(env, base, spans, shared)
                spectral[name] = compute_spectral_distances(
                    recordings[speaker], trimmed, sr=SR
                )["mel_lsd_db"]
            scores = {
                name: voice_scores(q, reference_vectors, speaker)
                for name, q in queries.items()
            }
            pair[speaker] = {
                "id": target.uid,
                "text": target.text,
                "speaker": speaker,
                "edited_voiced": float(np.mean(mask[base.voiced & active])),
                "same_text": scores,
                "mel_lsd": spectral,
                "references": reference_vectors,
                "queries": queries,
            }
            write_listening_wavs(
                output, target.uid, {"real": recordings[speaker], **tracks}
            )
            print(
                target.uid,
                "edited voiced",
                round(pair[speaker]["edited_voiced"], 2),
                "target margin",
                {k: round(v["margin_db"], 2) for k, v in scores.items()},
                flush=True,
            )
        cases.append(pair)

    genuine = []
    checked = []
    for i, pair in enumerate(cases):
        templates = other_text_templates(cases, i)
        genuine.extend(
            {"speaker": sp, **voice_scores(v, templates, sp)}
            for sp, v in pair["bdl"]["references"].items()
        )
        for speaker, row in pair.items():
            result = {
                key: val
                for key, val in row.items()
                if key not in {"queries", "references"}
            }
            result["other_text"] = {
                name: voice_scores(v, templates, speaker)
                for name, v in row["queries"].items()
            }
            checked.append(result)
    payload = {
        "enrollment": enrollment,
        "support": sorted(p for p, _ in support),
        "genuine": genuine,
        "rows": checked,
    }
    (output / "target_voice.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous_dir", type=Path)
    parser.add_argument("generation_dir", type=Path)
    parser.add_argument("earlier_tables", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
