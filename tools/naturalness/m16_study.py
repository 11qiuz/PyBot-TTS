"""Run M16 text-only vowel envelope prediction and same-clock capacity controls."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, N_CEP, SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_english_envelope import log_level
from exp_20_pybot_larynx.clone.probe_lj_natural_repeats import lsd
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep

from .m14_f5_replay import same_clock_error
from .m14_probe import put_on_clock, seed_for
from .m14_ruler import decode
from .m15_lj import align, analyze, file_sha, load_aligner, save_wave, speech_file
from .m15_lj_data import LJ, N_KNOTS, OUT as M15, STAGE11, TOKENS, read_json, words, write_json
from .m15_lj_model import base_control, render
from .m16_spectral_model import (
    ARMS, FREQ, Model, contexts, edge_window, interpolate_knots, measure_training,
    predict_controls, prominence, set_shape,
)


OUT = EXP_DIR / "samples/m16_vowel_spectrum"
STRENGTHS = (.65, 1.)
SYSTEMS = ("baseline", *ARMS)


def freeze(out):
    file = out / "split.json"
    current = M15 / "split.json"
    if file.is_file():
        split = read_json(file)
        if split["m15_sha256"] != file_sha(current) or split["stage11_sha256"] != file_sha(STAGE11):
            raise ValueError("Earlier split or baseline assets changed")
        return split

    previous = read_json(current)
    stage = read_json(STAGE11)
    excluded = {words(u["text"]) for u in stage["utterances"] + previous["dev"] + previous["heldout"]}
    excluded.update(r["words"] for r in previous["repeats"])
    metadata = LJ / "metadata.csv"
    corpus = {}
    for line in metadata.read_text(encoding="utf-8").splitlines():
        uid, orig, text = line.split("|")
        corpus[uid] = (text or orig).strip()
    repetitions = Counter(map(words, corpus.values()))
    groups = defaultdict(list)
    def ranks(entry):
        return sha256(("m16-ljspeech/" + entry["id"]).encode()).digest()

    for uid, text in corpus.items():
        key = words(text)
        n = len(key.split())
        if key in excluded or repetitions[key] != 1 or uid.startswith("LJ050-"):
            continue
        if not re.fullmatch(r"[A-Z][A-Za-z', \-]*\.", text) or text.count(",") > 1:
            continue
        if re.match(r"(?:And|But|Or|Because|Which|Whose|Chapter|Volume)\b", text) or not 6 <= n <= 16:
            continue
        groups["short" if n <= 10 else "long"].append({"id": uid, "text": text})
    dev, heldout = [], []
    for label in ("short", "long"):
        cases = sorted(groups[label], key=ranks)[:18]
        dev.extend(cases[:6])
        heldout.extend(cases[6:])
    if len(dev) != 12 or len(heldout) != 24:
        raise ValueError("Expected 36 fresh and distinct LJSpeech prompts")
    fit_ids = previous["fit_ids"]
    fit_texts = {words(corpus[uid]) for uid in fit_ids}
    new_texts = {words(r["text"]) for r in dev + heldout}
    if len(new_texts) != 36 or new_texts & (excluded | fit_texts):
        raise ValueError("New LJSpeech text overlaps an earlier phase")
    if not all(speech_file(r["id"]).is_file() for r in dev + heldout):
        raise FileNotFoundError("Missing an M16 recording")
    split = {"schema": "m16-ljspeech-spectrum-v1", "fit_ids": fit_ids, "dev": dev, "heldout": heldout,
             "listen_ids": [heldout[0]["id"], heldout[12]["id"]], "m15_sha256": file_sha(current),
             "stage11_sha256": file_sha(STAGE11), "metadata_sha256": file_sha(metadata)}
    write_json(file, split)
    return split


def fit(out):
    split = freeze(out)
    start = perf_counter()
    cep, symbols, vowels, used = measure_training(split["fit_ids"])
    model = Model.fit(cep, symbols, vowels)
    model.save(out / "model.npz")
    info = {"model_sha256": file_sha(out / "model.npz"), "split_sha256": file_sha(out / "split.json"),
            "train_sha256": file_sha(TOKENS), "recordings": len(used), "used_ids": used, "vowels": len(vowels),
            "coefficients": N_CEP - 1, "knots": N_KNOTS, "features": len(model.keys),
            "peak_anchors_hz": dict(zip(model.symbols.tolist(), model.anchors.tolist())),
            "seconds": perf_counter() - start}
    write_json(out / "fit.json", info)
    print(f"Fit {len(used)} recordings, {len(vowels)} vowels, {len(model.keys)} context features in {info['seconds']:.1f}s", flush=True)


def frozen_model(out):
    fit_info = read_json(out / "fit.json")
    if fit_info["model_sha256"] != file_sha(out / "model.npz") or fit_info["split_sha256"] != file_sha(out / "split.json"):
        raise ValueError("M16 model or split changed")
    return Model.load(out / "model.npz"), fit_info


def from_text(text, seed, model, strength):
    phones, spans, control, subharm = base_control(text, seed)
    return phones, spans, predict_controls(model, phones, spans, control, strength), subharm


def verify_controls(controls):
    base = controls["baseline"]
    level = log_level(base.log_env)
    for name, ctrl in controls.items():
        arrays = ("f0_hz", "voiced", "bap", "rd", "glottal_tilt_db_per_oct", "jitter_frac", "shimmer_frac")
        if ctrl.n_samples != base.n_samples or any(not np.array_equal(getattr(ctrl, a), getattr(base, a)) for a in arrays):
            raise ValueError(f"M16 changed a non-spectral control: {name}")
        if not np.allclose(log_level(ctrl.log_env), level, atol=2e-12, rtol=0.):
            raise ValueError(f"M16 changed frame power: {name}")
        if not np.array_equal(ctrl.log_env[~base.voiced], base.log_env[~base.voiced]):
            raise ValueError(f"M16 changed an unvoiced frame: {name}")


def pcm_distance(ref, path):
    return lsd(ref, mel_frames(visible_wave(decode(path)), SR))


def choice(out, model_info):
    selected = read_json(out / "selection.json")
    if selected["model_sha256"] != model_info["model_sha256"] or selected["strength"] not in STRENGTHS:
        raise ValueError("M16 development selection is invalid")
    if selected["candidate"] not in ARMS:
        raise ValueError("M16 development candidate is invalid")
    return selected


def development(out):
    split = freeze(out)
    model, info = frozen_model(out)
    rows = []
    for case in split["dev"]:
        uid, text = case["id"], case["text"]
        seed = seed_for(uid)
        phones, spans, base, subharm = base_control(text, seed)
        original = decode(speech_file(uid))
        ref = mel_frames(visible_wave(original), SR)
        distances = {}
        for strength in STRENGTHS:
            alternatives = predict_controls(model, phones, spans, base, strength)
            verify_controls(alternatives)
            distances[str(strength)] = {name: lsd(ref, mel_frames(visible_wave(render(ctrl, seed, subharm)), SR))
                                        for name, ctrl in alternatives.items()}
        rows.append({**case, "db": distances})
    summary = {str(s): {m: float(np.mean([r["db"][str(s)][m] for r in rows])) for m in SYSTEMS} for s in STRENGTHS}
    strength = min(STRENGTHS, key=lambda s: np.mean([summary[str(s)][a] for a in ("direct", "aligned")]))
    candidate = min(ARMS, key=lambda name: summary[str(strength)][name])
    selection = {"model_sha256": info["model_sha256"], "strength": strength, "candidate": candidate,
                 "rule": "Shared strength minimizes the mean DTW Mel-LSD of both complete trajectory models on development texts. Best variant is based on the same development set.",
                 "mean_db": summary, "rows": rows}
    write_json(out / "selection.json", selection)
    print(summary, "selected", strength, candidate, flush=True)


def exact_clock(phones, spans, controls, original, real, ref_spans, seed, subharm):
    mapped = {k: put_on_clock(ctrl, spans, real, ref_spans) for k, ctrl in controls.items()}
    base = mapped["baseline"]
    exact, five = base.copy(), base.copy()
    cep = log_env_to_cep(real.log_env, n_cep=N_CEP)
    voices = 0
    prominence_by_arm = defaultdict(list)
    midband = (FREQ >= 220.) & (FREQ <= 3500.)
    for _, vowel in contexts(phones):
        a, b = ref_spans[vowel.phone]
        n = b-a
        if n < 5:
            continue
        good = base.voiced[a:b] & real.voiced[a:b]
        taper = good * edge_window(n)
        if not np.any(taper > 0):
            continue
        voices += int(good.sum())
        # Match the phase pooling used to extract the stored training targets.
        edges = (np.arange(N_KNOTS + 1) * n) // N_KNOTS
        knots = np.stack([cep[a+s:a+t].mean(axis=0) for s, t in zip(edges, edges[1:])])
        limited = cep_to_log_env(interpolate_knots(knots, n))
        exact.log_env[a:b] = set_shape(base.log_env[a:b], real.log_env[a:b], taper)
        five.log_env[a:b] = set_shape(base.log_env[a:b], limited, taper)
        keep = (taper >= .99)
        if np.any(keep):
            for name, ctrl in {**mapped, "human": real}.items():
                y = prominence(ctrl.log_env[a:b][keep])[:, midband]
                prominence_by_arm[name].extend(np.sqrt(np.mean(y * y, axis=1)).tolist())
    comparisons = {**mapped, "oracle_full": exact, "oracle_five": five}
    result = {name: same_clock_error(original, render(ctrl, seed, subharm)) for name, ctrl in comparisons.items()}
    return {"mel_lsd_db": result, "matched_vowel_frames": voices,
            "peak_prominence_rms": {k: float(np.mean(v)) for k, v in prominence_by_arm.items()}}


def generate_holdout(out):
    split = freeze(out)
    model, info = frozen_model(out)
    selected = choice(out, info)
    rows = []
    for case in split["heldout"]:
        seed = seed_for(case["id"])
        started = perf_counter()
        phones, spans, controls, subharm = from_text(case["text"], seed, model, selected["strength"])
        control_seconds = perf_counter() - started
        verify_controls(controls)
        folder = out / "wavs" / case["id"]
        sample_counts, levels = {}, {}
        for name, ctrl in controls.items():
            waveform = render(ctrl, seed, subharm)
            sample_counts[name] = len(waveform)
            levels[name] = save_wave(folder / f"{name}.wav", waveform)
        if len(set(sample_counts.values())) != 1:
            raise ValueError("Text variants changed the waveform length")
        row = {**case, "seed": seed, "rms_dbfs": levels, "samples": sample_counts, "control_seconds": control_seconds}
        rows.append(row)
    write_json(out / "generated.json", {"model_sha256": info["model_sha256"],
                                        "selection_sha256": file_sha(out / "selection.json"), "rows": rows})
    print(f"Frozen all {len(rows) * len(SYSTEMS)} text-only WAVs", flush=True)


def score_holdout(out, limit=None):
    split = freeze(out)
    model, info = frozen_model(out)
    selected = choice(out, info)
    generated = read_json(out / "generated.json")
    selection_sha = file_sha(out / "selection.json")
    if generated["model_sha256"] != info["model_sha256"] or generated.get("selection_sha256", selection_sha) != selection_sha:
        raise ValueError("Heldout audio uses a different M16 experiment")
    if [r["id"] for r in generated["rows"]] != [r["id"] for r in split["heldout"]]:
        raise ValueError("Expected the whole frozen heldout set before scoring")
    if any(not (out / "wavs" / r["id"] / f"{name}.wav").is_file() for r in generated["rows"] for name in SYSTEMS):
        raise FileNotFoundError("Heldout synthesis is incomplete")
    aligner = load_aligner()
    partial = out / "scored"
    prior_rows = {}
    pending = []
    for r in generated["rows"]:
        checkpoint = partial / f"{r['id']}.json"
        if checkpoint.is_file():
            record = read_json(checkpoint)
            if record["model_sha256"] == info["model_sha256"] and record["selection_sha256"] == selection_sha:
                prior_rows[r["id"]] = record["row"]
                continue
        pending.append(r)
    for row in pending[:limit]:
        uid, seed = row["id"], row["seed"]
        phones, spans, controls, subharm = from_text(row["text"], seed, model, selected["strength"])
        source = decode(speech_file(uid))
        real = analyze(source)
        folder = out / "wavs" / uid
        save_wave(folder / "human.wav", source)
        save_wave(folder / "c0.wav", render(real, seed, subharm))
        ref = mel_frames(visible_wave(source), SR)
        row["db"] = {name: pcm_distance(ref, folder / f"{name}.wav") for name in (*SYSTEMS, "c0")}
        ref_spans = align(aligner, source, real, phones)
        row["diagnostic"] = exact_clock(phones, spans, controls, source, real, ref_spans, seed, subharm)
        write_json(partial / f"{uid}.json", {"model_sha256": info["model_sha256"], "selection_sha256": selection_sha, "row": row})
        prior_rows[uid] = row
    if len(prior_rows) < len(generated["rows"]):
        print(f"Scored {len(prior_rows)} of {len(generated['rows'])} frozen texts", flush=True)
        return
    data = [prior_rows[r["id"]] for r in generated["rows"]]
    means = {name: float(np.mean([r["db"][name] for r in data])) for name in data[0]["db"]}
    write_json(out / "result.json", {"model_sha256": info["model_sha256"], "selection_sha256": file_sha(out / "selection.json"),
                                     "mean_db": means, "rows": data})
    print(means, flush=True)


def heldout(out, limit=None):
    generate_holdout(out)
    score_holdout(out, limit=limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "dev", "heldout", "score", "text"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--text")
    parser.add_argument("--wav", type=Path)
    parser.add_argument("--mode", choices=SYSTEMS)
    parser.add_argument("--batch", type=int)
    args = parser.parse_args()
    if args.action == "text":
        if not args.text or args.wav is None:
            parser.error("text synthesis requires --text and --wav")
        model, info = frozen_model(args.out)
        selected = choice(args.out, info)
        seed = seed_for(args.text)
        _, _, controls, subharm = from_text(args.text, seed, model, selected["strength"])
        verify_controls(controls)
        save_wave(args.wav, render(controls[args.mode or selected["candidate"]], seed, subharm))
        print(args.wav, flush=True)
    elif args.action in ("score", "heldout"):
        if args.batch is not None and args.batch < 1:
            parser.error("a scoring batch must contain at least one text")
        if args.action == "heldout":
            heldout(args.out, limit=args.batch)
        else:
            score_holdout(args.out, limit=args.batch)
    else:
        {"fit": fit, "dev": development}[args.action](args.out)


if __name__ == "__main__":
    main()
