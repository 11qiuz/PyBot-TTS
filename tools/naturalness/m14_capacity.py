"""Measure compression and candidate-selection limits on the M14 development set."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_english_envelope import exchange_envelope
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.multilingual import renderer
from exp_20_pybot_larynx.multilingual.build_sf_native_multilingual_kb import _bin_segment
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import N_BINS_M

from .m14_data import corpus
from .m14_probe import (
    OUT, energy_delta, five_bin_envelope, load_aligner, pair, profile_for,
    put_on_clock, render, render_baseline, seed_for, wave_metrics, write_json,
)


@dataclass
class CandidateScorer:
    targets: list[np.ndarray | None]
    events: list
    cursor: int = 0
    choices: int = 0

    def __call__(self, event, cep, regular):
        index = self.cursor
        expected = self.events[index]
        self.cursor += 1
        if (event.phone_key, event.end_fr - event.start_fr) != (expected.phone_key, expected.end_fr - expected.start_fr):
            raise ValueError(f"Phone {index} changed before scoring the candidate set")
        target = self.targets[index]
        if target is None or len(regular) < 2:
            return regular
        self.choices += 1
        trajectory = cep[:, :, 1:24].astype(np.float64)
        trajectory -= trajectory.mean(axis=1, keepdims=True)
        reference = target - target.mean(axis=0, keepdims=True)
        # Score within-phone motion across the same five phase bins. Preserve the
        # normal transition term and use the regular unary cost to break ties.
        error = np.sqrt(np.mean((trajectory - reference[None, :, :]) ** 2, axis=(1, 2)))
        return error + 1e-4 * (regular - regular.min())


def best_available(case, paired, base, profile, seed):
    target_cep = log_env_to_cep(paired.real.log_env, n_cep=24)[:, 1:]
    targets = [
        _bin_segment(target_cep[a:b], N_BINS_M) if np.count_nonzero(paired.matched[a:b]) >= 5 else None
        for a, b in paired.spans
    ]
    scorer = CandidateScorer(targets, base.events)
    build = renderer.build_multilingual_native_control

    def rescore(*args, **kwargs):
        return build(*args, **kwargs, diagnostic_unary=scorer)

    with patch.object(renderer, "build_multilingual_native_control", rescore):
        chosen = render_baseline(case.text, case.lang, profile, seed, controls_only=True)
    if scorer.cursor != len(base.events) or not np.array_equal(base.spans, chosen.spans):
        raise ValueError(f"{case.key}: candidate scoring changed the synthesis clock")
    return put_on_clock(chosen.control, base.spans, paired.real, paired.spans), scorer.choices


def evaluate_case(case, data, aligner, profile):
    seed = seed_for(case.key)
    base = render_baseline(case.text, case.lang, profile, seed, controls_only=True)
    paired = pair(case, data, aligner, base)
    real, clock, mask = paired.real, paired.carrier, paired.matched
    oracle, choices = best_available(case, paired, base, profile, seed)
    gain = energy_delta(clock, real, mask)
    reference_mel = mel_frames(visible_wave(paired.wave), SR)
    values = {}
    for name, env in (
        ("m12_selection", clock.log_env),
        ("oracle_selection", oracle.log_env),
        ("five_bin_c0", five_bin_envelope(real, base.events, paired.spans)),
        ("framewise_cep64", cep_to_log_env(log_env_to_cep(real.log_env))),
        ("framewise_c0", real.log_env),
    ):
        ctrl = exchange_envelope(clock, env, mask)
        ctrl.log_env[mask] += gain[:, None]
        wave = render(ctrl, base.kwargs)
        values[name] = wave_metrics(wave, reference_mel)["mel_lsd_db"]
    return {"key": case.key, "lang": case.lang, "phones_with_candidate_choice": choices, "mel_lsd_db": values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "capacity.json")
    args = parser.parse_args()
    data = corpus()
    aligner = load_aligner(data)
    profiles = {}
    rows = []
    for case in data.dev:
        if case.speaker not in profiles:
            profiles[case.speaker] = profile_for(case.speaker, data.references[case.speaker])
        row = evaluate_case(case, data, aligner, profiles[case.speaker])
        print(case.key, {k: round(v, 2) for k, v in row["mel_lsd_db"].items()}, flush=True)
        rows.append(row)
        write_json(args.out, {"rows": rows})


if __name__ == "__main__":
    main()
