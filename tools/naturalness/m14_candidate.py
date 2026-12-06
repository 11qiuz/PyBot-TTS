"""Fit and evaluate an experimental text-only spectral and energy correction for M12."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_english_envelope import log_level
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.clone.profile import log_env_to_mel_dct, mel_dct_to_log_env
from exp_20_pybot_larynx.multilingual.schema import lookup_ipa_info

from .m14_data import ReferenceAlignmentError, analyze, corpus, reference_spans
from .m14_probe import (
    DB_PER_NEPER, OUT, _time_map, equalized_wavs, load_aligner, pair, profile_for,
    put_on_clock, render, render_baseline, seed_for, wave_metrics, write_json,
)


N_PHASE = 5
N_FEATURE = 3
N_SHAPE = 23
RIDGE = 12.0
STRENGTH = 0.65
VARIANTS = ("motion", "shape", "shape_level")
MODES = ("zh", "en")
TRAIN_LIMIT = {"zh": 64, "en": 96}


@dataclass
class PhoneObservation:
    terms: tuple[str, ...]
    scalars: np.ndarray
    value: np.ndarray
    weight: np.ndarray


@dataclass
class TrajectoryModel:
    terms: dict[str, int]
    beta: np.ndarray

    def predict(self, terms, scalars):
        ids = [self.terms[key] + N_FEATURE for key in terms if key in self.terms]
        return scalars @ self.beta[:, :N_FEATURE, :] + self.beta[:, ids, :].sum(axis=1)


def context(events, i, voiced):
    event = events[i]
    manner = lookup_ipa_info(event.ipa).manner
    neighbors = []
    for index in (i - 1, i + 1):
        previous = events[index] if 0 <= index < len(events) else None
        touches = previous and (previous.end_fr == event.start_fr or event.end_fr == previous.start_fr)
        neighbors.append(lookup_ipa_info(previous.ipa).art_class if touches else 0)
    duration = event.end_fr - event.start_fr
    terms = (
        f"phone/{event.ipa}", f"manner/{manner}",
        f"prev/{manner}/{neighbors[0]}", f"next/{manner}/{neighbors[1]}",
        f"prosody/{manner}/{event.prosody_tag}", f"position/{manner}/{event.word_pos}",
        f"final/{manner}/{event.is_phrase_final}", f"function/{manner}/{event.is_func_word}",
    )
    scalars = np.array([1.0, np.clip(np.log(max(duration, 1) / 20), -1.6, 1.6), np.mean(voiced) - 0.5])
    return terms, scalars


def observations(case, data, aligner, profile):
    base = render_baseline(case.text, case.lang, profile, seed_for(case.key), controls_only=True)
    paired = pair(case, data, aligner, base)
    ctrl = base.control
    target = put_on_clock(paired.real, paired.spans, ctrl, base.spans)
    pos, covered = _time_map(len(ctrl.voiced), len(paired.real.voiced), base.spans, paired.spans)
    mask = covered & paired.speech[np.rint(pos).astype(int)] & (target.voiced == ctrl.voiced)
    if not mask.any():
        raise ReferenceAlignmentError(f"No matching speech on the synthesis clock for {case.key}")
    shape = log_env_to_mel_dct(target.log_env - ctrl.log_env, n_dim=N_SHAPE + 1)[:, 1:]
    for voiced in (False, True):
        matching = mask & (ctrl.voiced == voiced)
        if matching.any():
            shape[matching] -= np.median(shape[matching], axis=0)
    energy = (log_level(target.log_env) - log_level(ctrl.log_env))[:, 0]
    energy -= np.median(energy[mask])
    target_values = np.column_stack((shape, np.clip(energy, -1.0, 1.0)))
    result = []
    for i, ev in enumerate(base.events):
        a, b = ev.start_fr, ev.end_fr
        if mask[a:b].sum() < 4:
            continue
        terms, scalars = context(base.events, i, ctrl.voiced[a:b])
        phases = ((np.arange(b - a) + 0.5) * N_PHASE / (b - a)).astype(int)
        value = np.zeros((N_PHASE, N_SHAPE + 1))
        weight = np.zeros(N_PHASE)
        for phase in range(N_PHASE):
            use = (phases == phase) & mask[a:b]
            if use.any():
                value[phase] = np.mean(target_values[a:b][use], axis=0)
                weight[phase] = min(1.0, use.sum() / 3.0)
        result.append(PhoneObservation(terms, scalars, value, weight))
    return result


def fit(observations):
    terms = {k: i for i, k in enumerate(sorted({k for row in observations for k in row.terms}))}
    x = np.zeros((len(observations), N_FEATURE + len(terms)))
    for i, row in enumerate(observations):
        x[i, :N_FEATURE] = row.scalars
        x[i, [terms[k] + N_FEATURE for k in row.terms]] = 1.0
    y = np.stack([row.value for row in observations])
    w = np.stack([row.weight for row in observations])
    penalty = RIDGE * np.eye(x.shape[1])
    beta = []
    for phase in range(N_PHASE):
        xtw = x.T * w[:, phase]
        beta.append(np.linalg.solve(xtw @ x + penalty, xtw @ y[:, phase]))
    return TrajectoryModel(terms, np.stack(beta))


def apply(base, model, variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown M14 variant: {variant}")
    ctrl = base.control
    n_frames = len(ctrl.voiced)
    residual = np.zeros((n_frames, N_SHAPE + 1))
    fade = np.zeros(n_frames)
    centers = (np.arange(N_PHASE) + 0.5) / N_PHASE
    for i, event in enumerate(base.events):
        a, b = event.start_fr, event.end_fr
        length = b - a
        if length < 4:
            continue
        terms, scalars = context(base.events, i, ctrl.voiced[a:b])
        knots = model.predict(terms, scalars)
        steps = np.arange(length)
        phase = (steps + 0.5) / length
        window = np.minimum(np.minimum(steps, steps[::-1]) / 2.0, 1.0)
        tracks = np.column_stack([np.interp(phase, centers, one) for one in knots.T])
        if variant == "motion":
            tracks[:, :N_SHAPE] -= np.average(tracks[:, :N_SHAPE], axis=0, weights=window)
        fade[a:b] = window
        residual[a:b] = tracks

    edited = fade > 0
    if not edited.any():
        return ctrl.copy()
    if variant != "motion":
        for voiced in (False, True):
            keep = edited & (ctrl.voiced == voiced)
            if keep.any():
                residual[keep, :N_SHAPE] -= np.average(residual[keep, :N_SHAPE], axis=0, weights=fade[keep])
    delta = np.column_stack((np.zeros(edited.sum()), residual[edited, :N_SHAPE]))
    env_delta = mel_dct_to_log_env(delta)
    freq = np.fft.rfftfreq(ctrl.n_fft, 1 / SR)
    env_delta *= np.clip((8500.0 - freq) / 1000.0, 0.0, 1.0)
    rms = np.sqrt(np.mean(env_delta ** 2, axis=1))
    cap = 2.0 / DB_PER_NEPER
    env_delta *= np.minimum(1.0, cap / np.maximum(rms, 1e-9))[:, None]
    old = ctrl.log_env[edited]
    new = old + env_delta * (fade[edited] * STRENGTH)[:, None]
    new += log_level(old) - log_level(new)
    if variant == "shape_level":
        gain = np.clip(residual[edited, -1] * STRENGTH, -cap, cap)
        new += (fade[edited] * gain)[:, None]
    out = ctrl.copy()
    out.log_env[edited] = new
    return out


def render_candidate(base, model, variant):
    started = perf_counter()
    derived = apply(base, model, variant)
    wave = render(derived, base.kwargs)
    if len(wave) != len(base.wave):
        raise ValueError("Experimental correction changed the synthesis clock")
    return wave, perf_counter() - started


def save_model(path, models):
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for lang, model in models.items():
        arrays[f"{lang}_terms"] = np.array(list(model.terms))
        arrays[f"{lang}_beta"] = model.beta
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    path.with_suffix(".tmp").replace(path)


def load_model(path):
    with np.load(path, allow_pickle=False) as archive:
        return {
            lang: TrajectoryModel({k: i for i, k in enumerate(archive[f"{lang}_terms"].tolist())}, archive[f"{lang}_beta"])
            for lang in MODES
        }


def enroll(profiles, data, speaker, shots=12):
    key = (speaker, shots)
    if key not in profiles:
        profiles[key] = profile_for(speaker, data.references[speaker][:shots])
    return profiles[key]


def train(data, aligner, profiles):
    models = {}
    skipped = []
    for lang in MODES:
        records = []
        cases = [c for c in data.train if c.lang == lang][:TRAIN_LIMIT[lang]]
        for i, case in enumerate(cases, start=1):
            try:
                records.extend(observations(case, data, aligner, enroll(profiles, data, case.speaker)))
            except ReferenceAlignmentError as exc:
                skipped.append({"case": case.key, "error": str(exc)})
                print(f"Skip training alignment {case.key}: {exc}", flush=True)
            if i % 8 == 0:
                print(f"{lang}: {i}/{len(cases)} training recordings, {len(records)} phone observations", flush=True)
        models[lang] = fit(records)
    return models, skipped


def developer_choice(data, profiles, models):
    rows = []
    for case in data.dev:
        base = render_baseline(case.text, case.lang, enroll(profiles, data, case.speaker), seed_for(case.key))
        candidates = {v: render_candidate(base, models[case.lang], v)[0] for v in VARIANTS}
        reference, _ = analyze(case)
        mel = mel_frames(visible_wave(reference), SR)
        metrics = {name: wave_metrics(wave, mel)["mel_lsd_db"] for name, wave in {"m12": base.wave, **candidates}.items()}
        rows.append({"case": case.key, "lang": case.lang, "mel_lsd_db": metrics})
    gains = {
        v: {
            lang: float(np.mean([r["mel_lsd_db"]["m12"] - r["mel_lsd_db"][v] for r in rows if r["lang"] == lang]))
            for lang in MODES
        } for v in VARIANTS
    }
    both = [v for v in VARIANTS if min(gains[v].values()) > 0]
    chosen = max(both or VARIANTS, key=lambda v: sum(gains[v].values()))
    return {"variant": chosen, "gains_db": gains, "both_languages_improved": bool(both), "rows": rows}


def evaluate(data, aligner, profiles, models, choice, out):
    chosen = choice["variant"]
    plan = []
    for case in data.test:
        base = render_baseline(case.text, case.lang, enroll(profiles, data, case.speaker), seed_for(case.key))
        candidate, elapsed = render_candidate(base, models[case.lang], chosen)
        plan.append((case, base, candidate, elapsed))
    rows = []
    for case, base, candidate, elapsed in plan:
        ref, ctrl = analyze(case)
        spans = reference_spans(case, data, aligner, ref, ctrl, base.events)
        c0 = render(ctrl, {"seed": seed_for(case.key)})
        waves = {"real": ref, "c0": c0, "m12": base.wave, "candidate": candidate}
        a, b = spans[0, 0] * HOP, min(len(ref), spans[-1, 1] * HOP)
        s, e = base.spans[0, 0] * HOP, min(len(base.wave), base.spans[-1, 1] * HOP)
        equalized_wavs(out / "wavs" / case.key, waves, {"real": (a, b), "c0": (a, b), "m12": (s, e), "candidate": (s, e)})
        reference_mel = mel_frames(visible_wave(ref), SR)
        row = {
            "key": case.key, "uid": case.uid, "lang": case.lang, "speaker": case.speaker, "text": case.text,
            "measures": {k: wave_metrics(waves[k], reference_mel) for k in ("c0", "m12", "candidate")},
            "rtf": {"m12": base.seconds / (len(base.wave) / SR), "candidate_replay": elapsed / (len(candidate) / SR)},
            "timeline": [{"ipa": ev.ipa, "m12": src.tolist(), "real": dst.tolist()} for ev, src, dst in zip(base.events, base.spans, spans)],
            "wav_samples": {k: len(v) for k, v in waves.items()},
        }
        write_json(out / "rows" / f"{case.key}.json", row)
        rows.append(row)
    return rows


def check_short_enrollment(data, profiles, models, choice, out):
    cases = []
    for speaker in sorted({c.speaker for c in data.test}):
        cases.extend([c for c in data.test if c.speaker == speaker][:2])
    cases.append(data.regression)
    trials = []
    for case in cases:
        base = render_baseline(case.text, case.lang, enroll(profiles, data, case.speaker, 3), seed_for(case.key))
        wave = render_candidate(base, models[case.lang], choice["variant"])[0]
        trials.append((case, base.wave, wave))
    rows = []
    for case, m12, candidate in trials:
        ref, _ = analyze(case)
        mel = mel_frames(visible_wave(ref), SR)
        scores = {k: wave_metrics(wave, mel) for k, wave in {"m12": m12, "candidate": candidate}.items()}
        equalized_wavs(out / "wavs" / case.key, {"m12": m12, "candidate": candidate})
        rows.append({"key": case.key, "lang": case.lang, "text": case.text, "measures": scores})
    write_json(out / "three-shot.json", {"rows": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "locked")
    parser.add_argument("--reuse-fit", action="store_true")
    parser.add_argument("--text", help="Render an unseen, monolingual sentence with a frozen fit.")
    parser.add_argument("--lang", choices=MODES)
    parser.add_argument("--reference", type=Path, nargs="+")
    parser.add_argument("--wav", type=Path)
    args = parser.parse_args()
    fit_path = args.out / "correction.npz"
    selection_path = args.out / "selection.json"
    if args.text is not None:
        if not (args.lang and args.reference and args.wav):
            parser.error("--text requires --lang, --reference and --wav")
        selection = json.loads(selection_path.read_text(encoding="utf8"))
        if selection["fit_sha256"] != sha256(fit_path.read_bytes()).hexdigest():
            raise ValueError("Frozen parameter file does not match the selected candidate")
        profile = profile_for("text_candidate", args.reference)
        model = load_model(fit_path)[args.lang]
        base = render_baseline(args.text, args.lang, profile, seed_for(args.text), controls_only=True)
        wave, _ = render_candidate(base, model, selection["variant"])
        rms = float(np.sqrt(np.mean(wave * wave) + 1e-18))
        if rms <= 1e-7:
            raise ValueError("Text synthesis produced silent audio")
        gain = min(10 ** (-19.5 / 20) / rms, 0.96 / float(np.max(np.abs(wave))))
        sf.write(args.wav, wave * gain, SR, subtype="PCM_16")
        return

    data = corpus()
    aligner = load_aligner(data)
    profiles = {}
    if args.reuse_fit:
        models = load_model(fit_path)
        selection = json.loads(selection_path.read_text(encoding="utf8"))
        if selection["fit_sha256"] != sha256(fit_path.read_bytes()).hexdigest():
            raise ValueError("Frozen parameter file does not match the selected candidate")
    else:
        models, skipped = train(data, aligner, profiles)
        selection = developer_choice(data, profiles, models)
        selection["skipped_training_alignments"] = skipped
        save_model(fit_path, models)
        selection["fit_sha256"] = sha256(fit_path.read_bytes()).hexdigest()
        write_json(selection_path, selection)
    print("Frozen dev choice", selection["variant"], selection["gains_db"], flush=True)
    rows = evaluate(data, aligner, profiles, models, selection, args.out)
    write_json(args.out / "summary.json", {"selection": selection, "rows": rows})
    print(f"Wrote all {len(rows)} locked comparisons", flush=True)
    check_short_enrollment(data, profiles, models, selection, args.out / "short-enrollment")


if __name__ == "__main__":
    main()
