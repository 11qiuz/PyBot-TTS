"""Fit a power-preserving vowel envelope correction for text-only M14 synthesis."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_english_envelope import log_level
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.clone.profile import log_env_to_mel_dct, mel_dct_to_log_env

from .m14_candidate import MODES, N_SHAPE, apply, context, enroll, load_model
from .m14_data import ReferenceAlignmentError, analyze
from .m14_localize import FOLLOWUP
from .m14_probe import (
    DB_PER_NEPER, OUT, _time_map, equalized_wavs, load_aligner, pair, profile_for,
    put_on_clock, render, render_baseline, seed_for, wave_metrics, write_json,
)
from .m14_ruler import read_json


RUN = FOLLOWUP / "vowels"
FAMILIES = ("phonetic", "acoustic")
CAPS = (2, 4)
N_ACOUSTIC = 10
RIDGE = 10.0


@dataclass
class Vowel:
    frames: np.ndarray
    window: np.ndarray
    terms: tuple[str, ...]
    acoustic: np.ndarray


@dataclass
class Fit:
    terms: dict[str, int]
    scale: np.ndarray
    beta: np.ndarray

    def predict(self, vowels):
        design = matrix(vowels, self.terms, self.scale)
        return design @ self.beta


def load_m14():
    root = OUT / "locked"
    params = root / "correction.npz"
    spec = read_json(root / "selection.json")
    checksum = sha256(params.read_bytes()).hexdigest()
    if spec["fit_sha256"] != checksum:
        raise ValueError("M14 parameters differ from the frozen predictor")
    return load_model(params), spec["variant"], checksum


def corrected_base(text, lang, profile, key, prior):
    models, variant, _ = prior
    base = render_baseline(text, lang, profile, seed_for(key), controls_only=True)
    return replace(base, control=apply(base, models[lang], variant))


def vowels_of(base):
    ctrl = base.control
    if not ctrl.voiced.any():
        return []
    pitch_ref = np.median(ctrl.f0_hz[ctrl.voiced])
    reference = np.mean(ctrl.log_env[ctrl.voiced], axis=0)
    result = []
    for i, event in enumerate(base.events):
        if not event.is_vowel:
            continue
        start, stop = event.start_fr, event.end_fr
        indices = np.arange(start, stop)
        window = np.minimum(np.minimum(indices - start, stop - 1 - indices) / 3, 1)
        use = (window > 0) & ctrl.voiced[indices]
        frames = indices[use]
        if len(frames) < 3:
            continue
        tags, scalar = context(base.events, i, ctrl.voiced[start:stop])
        keys = (tags[0], *(f"{tags[0]}/{t}" for t in tags[2:]))
        center = np.average(ctrl.log_env[frames], axis=0, weights=window[use])
        shape = log_env_to_mel_dct(center - reference, n_dim=N_ACOUSTIC + 1)[1:]
        pitch = np.log2(np.median(ctrl.f0_hz[frames]) / pitch_ref)
        acoustic = np.r_[scalar[1:], pitch, shape]
        result.append(Vowel(frames, window[use], keys, acoustic))
    return result


def matrix(vowels, terms, scale):
    features = np.zeros((len(vowels), len(terms) + len(scale)))
    for i, vowel in enumerate(vowels):
        features[i, [terms[t] for t in vowel.terms if t in terms]] = 1.0
        if len(scale):
            features[i, len(terms):] = np.clip(vowel.acoustic / scale, -8, 8)
    return features


def observation_block(case, data, aligner, base):
    paired = pair(case, data, aligner, base)
    src, real = base.control, paired.real
    target = put_on_clock(real, paired.spans, src, base.spans)
    pos, covered = _time_map(len(src.voiced), len(real.voiced), base.spans, paired.spans)
    use_target = covered & paired.speech[np.rint(pos).astype(int)] & target.voiced
    entries, targets, weights = [], [], []
    for vowel in vowels_of(base):
        covered_vowel = use_target[vowel.frames]
        frames = vowel.frames[covered_vowel]
        if len(frames) < 3:
            continue
        diff = np.average(target.log_env[frames] - src.log_env[frames],
                          axis=0, weights=vowel.window[covered_vowel])
        shape = log_env_to_mel_dct(diff, n_dim=N_SHAPE + 1)[1:]
        entries.append(vowel)
        targets.append(shape)
        weights.append(min(1.0, len(frames) / 12.0))
    if len(entries) < 2:
        return None
    return entries, np.stack(targets), np.array(weights), case.key


def collect(lang):
    from .m14_followup_data import followup_corpus

    data = followup_corpus()
    prior = load_m14()
    aligner = load_aligner(data) if lang == "en" else None
    profiles = {}
    blocks, skipped = [], []
    cases = [c for c in data.train if c.lang == lang]
    for i, case in enumerate(cases, 1):
        base = corrected_base(case.text, lang, enroll(profiles, data, case.speaker), case.key, prior)
        try:
            block = observation_block(case, data, aligner, base)
        except ReferenceAlignmentError as error:
            skipped.append({"case": case.key, "error": str(error)})
            continue
        if block is not None:
            blocks.append(block)
        if i % 30 == 0:
            print(f"{lang}: {i}/{len(cases)} fit clips, {len(blocks)} usable", flush=True)
    return blocks, skipped


def fit(blocks, acoustic):
    vowels = [vowel for entries, _, _, _ in blocks for vowel in entries]
    terms = {key: i for i, key in enumerate(sorted({key for vowel in vowels for key in vowel.terms}))}
    if not terms:
        raise ValueError("No usable vowels in the training recordings")
    scale = np.maximum(np.std([v.acoustic for v in vowels], axis=0), .15) if acoustic else np.empty(0)
    diagonal = RIDGE * np.eye(len(terms) + len(scale))
    rhs = np.zeros((len(diagonal), N_SHAPE))
    for entries, target, weights, _ in blocks:
        design = matrix(entries, terms, scale)
        design -= np.average(design, axis=0, weights=weights)
        delta = target - np.average(target, axis=0, weights=weights)
        weighted = design.T * weights
        diagonal += weighted @ design
        rhs += weighted @ delta
    return Fit(terms, scale, np.linalg.solve(diagonal, rhs))


def apply_vowels(base, model, cap_db):
    ctrl = base.control
    vowels = [v for v in vowels_of(base) if v.terms[0] in model.terms]
    if len(vowels) < 2:
        return ctrl
    coefficients = model.predict(vowels)
    env = mel_dct_to_log_env(np.column_stack((np.zeros(len(vowels)), coefficients)))
    freq = np.fft.rfftfreq(ctrl.n_fft, 1 / SR)
    env *= np.clip((8000 - freq) / 1200, 0, 1)
    env -= np.average(env, axis=0, weights=[v.window.sum() for v in vowels])
    max_rms = np.max(np.sqrt(np.mean(env ** 2, axis=1)))
    env *= min(1.0, cap_db / DB_PER_NEPER / max(max_rms, 1e-9))
    out = ctrl.copy()
    for vowel, residual in zip(vowels, env):
        old = ctrl.log_env[vowel.frames]
        new = old + vowel.window[:, None] * residual
        new += log_level(old) - log_level(new)
        out.log_env[vowel.frames] = new
    return out


def save_fits(path, fits):
    items = {}
    for (lang, family), fit_model in fits.items():
        stem = f"{lang}_{family}"
        items[stem + "_terms"] = np.array(list(fit_model.terms))
        items[stem + "_scale"] = fit_model.scale
        items[stem + "_beta"] = fit_model.beta
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **items)
    tmp.replace(path)


def read_fits(path):
    values = {}
    with np.load(path, allow_pickle=False) as data:
        for lang in MODES:
            for family in FAMILIES:
                stem = f"{lang}_{family}"
                terms = {name: i for i, name in enumerate(data[stem + "_terms"].tolist())}
                values[lang, family] = Fit(terms, data[stem + "_scale"], data[stem + "_beta"])
    return values


def fit_study(data, out, workers):
    from .m14_followup_data import materialize

    materialize(data.train)
    if workers == 1:
        results = [collect(lang) for lang in MODES]
    else:
        with ProcessPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(collect, MODES))
    fits, stats = {}, {}
    for lang, (blocks, skipped) in zip(MODES, results):
        if len(blocks) < 30:
            raise ValueError(f"Too few training recordings for {lang}")
        for family in FAMILIES:
            fits[lang, family] = fit(blocks, acoustic=family == "acoustic")
        stats[lang] = {
            "fit_utterances": len(blocks),
            "vowels": sum(len(entries) for entries, _, _, _ in blocks),
            "case_keys": [key for _, _, _, key in blocks],
            "skipped_alignments": skipped,
        }
    save_fits(out / "fit.npz", fits)
    write_json(out / "fit_summary.json", stats)
    return fits


def choose(data, profiles, prior, fits, out):
    selected = {}
    rows = []
    configs = [(family, cap) for family in FAMILIES for cap in CAPS]
    for case in data.dev:
        base = corrected_base(case.text, case.lang, enroll(profiles, data, case.speaker), case.key, prior)
        real, _ = analyze(case)
        mel = mel_frames(visible_wave(real), SR)
        waves = {"m14": render(base.control, base.kwargs)}
        for family, cap in configs:
            alt = apply_vowels(base, fits[case.lang, family], cap)
            waves[f"{family}_{cap}"] = render(alt, base.kwargs)
        scored = {key: wave_metrics(wave, mel)["mel_lsd_db"] for key, wave in waves.items()}
        rows.append({"key": case.key, "lang": case.lang, "mel_lsd_db": scored})
    gains = {}
    for lang in MODES:
        group = [row["mel_lsd_db"] for row in rows if row["lang"] == lang]
        gains[lang] = {f"{family}_{cap}": float(np.mean([r["m14"] - r[f"{family}_{cap}"] for r in group]))
                       for family, cap in configs}
        family, cap = max(configs, key=lambda c: gains[lang][f"{c[0]}_{c[1]}"])
        selected[lang] = {"family": family, "cap_db": cap}
    selection = {
        "m14_fit_sha256": prior[2], "fit_sha256": sha256((out / "fit.npz").read_bytes()).hexdigest(),
        "language_config": selected, "mean_development_gain_db": gains, "rows": rows,
    }
    write_json(out / "selection.json", selection)
    print("Frozen developer choices:", selected, gains, flush=True)
    return selection


def selected_control(base, lang, fits, selection):
    config = selection["language_config"][lang]
    return apply_vowels(base, fits[lang, config["family"]], config["cap_db"])


def verify_selection(selection, out, prior):
    if selection["m14_fit_sha256"] != prior[2] or selection["fit_sha256"] != sha256((out / "fit.npz").read_bytes()).hexdigest():
        raise ValueError("Selection does not match the frozen M14 and vowel parameters")


def evaluate(data, profiles, prior, fits, choice, out):
    from .m14_followup_data import materialize

    planned = []
    for case in data.test:
        base = corrected_base(case.text, case.lang, enroll(profiles, data, case.speaker), case.key, prior)
        old = render(base.control, base.kwargs)
        started = perf_counter()
        control = selected_control(base, case.lang, fits, choice)
        new = render(control, base.kwargs)
        elapsed = perf_counter() - started
        if len(old) != len(new) or not all(
            np.array_equal(getattr(control, key), getattr(base.control, key)) for key in ("f0_hz", "voiced", "bap")
        ):
            raise ValueError(f"The spectral correction changed period, voicing or clock in {case.key}")
        planned.append((case, old, new, base.seconds + elapsed))
    materialize(data.test)
    rows = []
    for case, old, new, elapsed in planned:
        real, ctrl = analyze(case)
        c0 = render(ctrl, {"seed": seed_for(case.key)})
        waves = {"real": real, "c0": c0, "m14": old, "vowels": new}
        equalized_wavs(out / "wavs" / case.key, waves)
        mel = mel_frames(visible_wave(real), SR)
        scores = {name: wave_metrics(wave, mel)["mel_lsd_db"] for name, wave in waves.items() if name != "real"}
        rows.append({
            "key": case.key, "lang": case.lang, "speaker": case.speaker, "text": case.text,
            "seconds": len(new) / SR, "rtf": elapsed / (len(new) / SR), "mel_lsd_db": scores,
        })
    write_json(out / "heldout.json", {"selection": choice, "rows": rows})
    print(f"Synthesized and scored {len(rows)} previously reserved texts.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUN)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--reuse-fit", action="store_true")
    parser.add_argument("--text")
    parser.add_argument("--lang", choices=MODES)
    parser.add_argument("--reference", nargs="+", type=Path)
    parser.add_argument("--wav", type=Path)
    args = parser.parse_args()
    prior = load_m14()
    if args.text is not None:
        if not args.lang or not args.reference or not args.wav:
            parser.error("--text requires --lang, --reference and --wav")
        choice = read_json(args.out / "selection.json")
        verify_selection(choice, args.out, prior)
        fits = read_fits(args.out / "fit.npz")
        profile = profile_for("text_candidate", args.reference)
        base = corrected_base(args.text, args.lang, profile, args.text, prior)
        wave = render(selected_control(base, args.lang, fits, choice), base.kwargs)
        rms = np.sqrt(np.mean(wave ** 2))
        if not np.isfinite(rms) or rms <= 1e-7:
            raise ValueError("Text synthesis produced invalid audio")
        gain = min(10 ** (-19.5 / 20) / rms, .96 / np.max(np.abs(wave)))
        sf.write(args.wav, wave * gain, SR, subtype="PCM_16")
        return

    from .m14_followup_data import followup_corpus

    data = followup_corpus()
    profiles = {}
    if args.reuse_fit:
        choice = read_json(args.out / "selection.json")
        verify_selection(choice, args.out, prior)
        fits = read_fits(args.out / "fit.npz")
    else:
        fits = fit_study(data, args.out, args.workers)
        choice = choose(data, profiles, prior, fits, args.out)
    evaluate(data, profiles, prior, fits, choice, args.out)


if __name__ == "__main__":
    main()
