"""Measure which parts of the remaining M14 spectral error can be restored."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_english_envelope import exchange_envelope
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.clone.profile import log_env_to_mel_dct, mel_dct_to_log_env

from .m14_candidate import STRENGTH, apply, enroll, load_model
from .m14_data import corpus
from .m14_probe import DB_PER_NEPER, OUT, load_aligner, pair, render, render_baseline, seed_for, wave_metrics, write_json


FOLLOWUP = OUT / "followup"


def phone_components(delta, spans, matched, voiced):
    """Within each phone and voicing class, separate the mean from its variation."""
    mean = np.zeros_like(delta)
    for a, b in spans:
        for is_voiced in (False, True):
            take = matched[a:b] & (voiced[a:b] == is_voiced)
            if take.any():
                mean[a:b][take] = delta[a:b][take].mean(axis=0)
    variation = np.zeros_like(delta)
    variation[matched] = delta[matched] - mean[matched]
    return mean, variation


def constrained_oracle(env_delta, paired):
    """Project the measured residual into the coarse cepstral band used by M14."""
    ctrl = paired.carrier
    matched = paired.matched
    coeff = log_env_to_mel_dct(env_delta, n_dim=24)
    coeff[:, 0] = 0.0
    for v in (True, False):
        take = matched & (ctrl.voiced == v)
        if take.any():
            coeff[take] -= coeff[take].mean(axis=0)
    correction = mel_dct_to_log_env(coeff)
    freq = np.fft.rfftfreq(ctrl.n_fft, 1 / SR)
    correction *= np.clip((8500.0 - freq) / 1000.0, 0.0, 1.0)
    window = np.zeros(len(matched))
    for a, b in paired.spans:
        frames = np.arange(b - a)
        window[a:b] = np.minimum(np.minimum(frames, frames[::-1]) / 2.0, 1.0)
    rms = np.sqrt(np.mean(correction ** 2, axis=1, keepdims=True))
    bounded = correction * np.minimum(1.0, (2.0 / DB_PER_NEPER) / np.maximum(rms, 1e-9))
    return correction * window[:, None], bounded * (STRENGTH * window)[:, None]


def diagnose(case, data, aligner, profile, model):
    base = render_baseline(case.text, case.lang, profile, seed_for(case.key), controls_only=True)
    corrected = apply(base, model, "shape_level")
    aligned = pair(case, data, aligner, replace(base, control=corrected))
    ctrl, real, mask = aligned.carrier, aligned.real, aligned.matched
    difference = real.log_env - ctrl.log_env
    mean, motion = phone_components(difference, aligned.spans, mask, real.voiced)
    projected, limited = constrained_oracle(difference, aligned)
    regions = {
        "voiced_vowel": mask & real.voiced & aligned.vowel,
        "voiced_nonvowel": mask & real.voiced & ~aligned.vowel,
        "unvoiced": mask & ~real.voiced,
    }
    reference = mel_frames(visible_wave(aligned.wave), SR)
    variants = {
        "m14_on_real_clock": ctrl,
        "phone_mean": exchange_envelope(ctrl, ctrl.log_env + mean, mask),
        "within_phone_motion": exchange_envelope(ctrl, ctrl.log_env + motion, mask),
        "full": exchange_envelope(ctrl, real.log_env, mask),
        "coarse_bounded": exchange_envelope(ctrl, ctrl.log_env + limited, mask),
        "coarse_unbounded": exchange_envelope(ctrl, ctrl.log_env + projected, mask),
    }
    for label, region in regions.items():
        variants[label] = exchange_envelope(ctrl, real.log_env, region)
    metrics = {key: wave_metrics(render(value, base.kwargs), reference)["mel_lsd_db"] for key, value in variants.items()}
    return {
        "key": case.key, "lang": case.lang, "speaker": case.speaker,
        "mel_lsd_db": metrics,
        "frames": {label: int(region.sum()) for label, region in regions.items()},
    }


def main():
    data = corpus()
    aligner = load_aligner(data)
    models = load_model(OUT / "locked/correction.npz")
    profiles = {}
    rows = []
    for case in data.dev:
        row = diagnose(case, data, aligner, enroll(profiles, data, case.speaker), models[case.lang])
        rows.append(row)
        write_json(FOLLOWUP / "localization.json", {"rows": rows})
        print(case.key, {k: round(v, 3) for k, v in row["mel_lsd_db"].items()}, flush=True)


if __name__ == "__main__":
    main()
