"""Test if independent, transcribed enrollment adds useful speaker-specific vowel corrections."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave

from .m14_candidate import N_SHAPE, enroll
from .m14_data import Case, ReferenceAlignmentError, analyze, corpus, normalized
from .m14_probe import load_aligner, render, wave_metrics, write_json
from .m14_ruler import read_json
from .m14_vowels import (
    RUN, Fit, apply_vowels, corrected_base, load_m14, observation_block, read_fits,
    selected_control, verify_selection,
)


def speaker_fit(blocks):
    observations = defaultdict(lambda: np.zeros(N_SHAPE))
    counts = defaultdict(float)
    for entries, target, weights, _ in blocks:
        center = np.average(target, axis=0, weights=weights)
        for entry, delta, weight in zip(entries, target - center, weights):
            key = entry.terms[0]
            observations[key] += weight * delta
            counts[key] += weight
    terms = {name: i for i, name in enumerate(sorted(observations))}
    beta = np.array([observations[t] / (counts[t] + 3.0) for t in terms]).reshape(len(terms), N_SHAPE)
    return Fit(terms, np.empty(0), beta)


def compare():
    data = corpus()
    aligner = load_aligner(data)
    prior = load_m14()
    choice = read_json(RUN / "selection.json")
    verify_selection(choice, RUN, prior)
    frozen = read_fits(RUN / "fit.npz")
    profiles = {}
    already_dev = {normalized(c.text) for c in data.dev}
    by_speaker = defaultdict(list)
    for case in data.dev:
        by_speaker[case.speaker].append(case)
    rows, used = [], {}
    for speaker, cases in by_speaker.items():
        lang = cases[0].lang
        profile = enroll(profiles, data, speaker)
        usable = {}
        for i, (wav, text) in enumerate(zip(data.references[speaker], data.reference_texts[speaker])):
            if normalized(text) in already_dev:
                raise ValueError(f"Enrollment transcript overlaps development for {speaker}")
            entry = Case(lang, speaker, wav.stem, text, wav, "Enrollment")
            base = corrected_base(text, lang, profile, entry.key, prior)
            base = replace(base, control=selected_control(base, lang, frozen, choice))
            try:
                block = observation_block(entry, data, aligner, base)
            except ReferenceAlignmentError:
                continue
            if block is not None:
                usable[i] = block
        fitted = {shots: speaker_fit([block for i, block in usable.items() if i < shots]) for shots in (3, 12)}
        used[speaker] = {str(shots): sum(i < shots for i in usable) for shots in fitted}
        for case in cases:
            base = corrected_base(case.text, lang, profile, case.key, prior)
            base = replace(base, control=selected_control(base, lang, frozen, choice))
            variants = {"vowels": base.control}
            for shots, trained in fitted.items():
                variants[str(shots)] = apply_vowels(base, trained, 2)
            wave, _ = analyze(case)
            ref = mel_frames(visible_wave(wave), SR)
            scores = {k: wave_metrics(render(ctrl, base.kwargs), ref)["mel_lsd_db"] for k, ctrl in variants.items()}
            rows.append({"key": case.key, "lang": lang, "speaker": speaker, "mel_lsd_db": scores})
        print(f"{speaker}: {len(usable)}/{len(data.references[speaker])} enrollment alignments", flush=True)
    summary = {}
    for lang in ("zh", "en"):
        cases = [r["mel_lsd_db"] for r in rows if r["lang"] == lang]
        summary[lang] = {key: float(np.mean([r["vowels"] - r[key] for r in cases])) for key in ("3", "12")}
    write_json(RUN / "enrollment_probe.json", {"mean_gain_db": summary, "usable_refs": used, "rows": rows})
    print(summary, flush=True)


if __name__ == "__main__":
    compare()
