"""Test shifts of recorded unvoiced events and fit a text-only energy-order model."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import pickle
import re

import numpy as np
from scipy.linalg import solve
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, HOP, SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave

from .m14_probe import put_on_clock, seed_for
from .m14_ruler import decode
from .m15_lj import align, analyze, file_sha, load_aligner, save_wave, speech_file
from .m15_lj_data import LJ, STAGE11, TOKENS, read_json, words, write_json
from .m15_lj_model import base_control, design, render
from .m16_study import M15, OUT as M16, pcm_distance
from .m17_study import OUT as M17
from .m17_unvoiced_energy import phone_contexts
from .m18_events import (
    FAMILY, GUARD, MIN_FRAMES, SHIFT_FRAMES, envelope_db, event_order, landmark,
    longest_unvoiced, recorded_db, set_level, shift_event, training_target,
    verify_control, verify_histograms,
)


OUT = EXP_DIR / "samples/m18_unvoiced_events"
MODES = ("baseline", "histogram", "uniform", "event", "native_anchor")
SHIFTS = {-2: "early_10ms", -1: "early_5ms", 1: "late_5ms", 2: "late_10ms"}
ORACLE_MODES = ("clock", "recorded_order", *SHIFTS.values(), "c0", "human")
SOURCES = (STAGE11, M15 / "split.json", M16 / "split.json", M16 / "detail_followup/split.json",
           M17 / "split.json", M17 / "unvoiced_energy/split.json")


def freeze(out):
    path = out / "split.json"
    metadata = LJ / "metadata.csv"
    hashes = [file_sha(p) for p in (*SOURCES, metadata)]
    if path.is_file():
        split = read_json(path)
        if split["source_sha256"] != hashes:
            raise ValueError("A source split or the LJSpeech metadata changed")
        return split
    stage = read_json(STAGE11)
    fit_ids = read_json(SOURCES[1])["fit_ids"]
    excluded = {words(row["text"]) for row in stage["utterances"]}
    for source in SOURCES[1:]:
        old = read_json(source)
        excluded.update(words(row["text"]) for phase in ("dev", "heldout") for row in old.get(phase, ()))
        excluded.update(row["words"] for row in old.get("repeats", ()))
    transcripts = {}
    for line in metadata.read_text(encoding="utf-8").splitlines():
        uid, original, normalized = line.split("|")
        transcripts[uid] = (normalized or original).strip()
    reserved = set(stage["train_ids"]) | set(stage["heldout_ids"])
    excluded.update(words(transcripts[uid]) for uid in reserved)
    counts = Counter(words(text) for text in transcripts.values())
    groups = defaultdict(list)
    for uid, text in transcripts.items():
        key = words(text)
        n = len(key.split())
        if (key in excluded or counts[key] != 1 or uid.startswith("LJ050-") or not 6 <= n <= 16
                or not re.fullmatch(r"[A-Z][A-Za-z', \-]*\.", text) or text.count(",") > 1):
            continue
        groups["short" if n <= 10 else "long"].append({"id": uid, "text": text})
    ranked = [sorted(group, key=lambda c: sha256(("m18-events/" + c["id"]).encode()).digest())
              for group in (groups["short"], groups["long"])]
    if any(len(group) < 20 for group in ranked):
        raise ValueError("Insufficient disjoint M18 prompts")
    diagnostic = [case for group in ranked for case in group[:8]]
    heldout = [case for group in ranked for case in group[8:20]]
    if not all(speech_file(row["id"]).is_file() for row in diagnostic + heldout):
        raise ValueError("Missing M18 reference recordings")
    split = {"schema": "m18-unvoiced-events-v1", "fit_ids": fit_ids, "diagnostic": diagnostic,
             "heldout": heldout, "source_sha256": hashes}
    write_json(path, split)
    return split


def usable_span(voiced):
    start, end = longest_unvoiced(voiced)
    if end-start < max(MIN_FRAMES, .8 * len(voiced)):
        return 0, 0
    return start, end


def measure_training(row):
    path = EXP_DIR.parent / row["wav_path"]
    wave, sr = sf.read(path, dtype="float64")
    if sr != SR or row["hop"] != HOP or wave.ndim != 1:
        raise ValueError(f"Unexpected training recording format for {row['id']}")
    voiced = row["voiced"]
    level = recorded_db(wave[row["trim_s0"]:row["trim_s1"]], len(voiced))
    if voiced.sum() < 8:
        return None
    return np.clip(level - np.median(level[voiced]), -65., 20.)


def fit(out):
    fit_ids = set(freeze(out)["fit_ids"])
    with TOKENS.open("rb") as source:
        cache = pickle.load(source)
    if cache["speaker"] != "ljspeech" or not fit_ids <= set(cache["train_ids"]):
        raise ValueError("Unexpected M18 training corpus")
    features, data, symbols = [], [], []
    used = []
    candidates = Counter()
    for row in cache["utterances"]:
        if row["id"] not in fit_ids:
            continue
        level = measure_training(row)
        if level is None:
            continue
        phones = row["phones"]
        before = len(data)
        for phone, context in zip(phones, phone_contexts(phones)):
            symbol = phone["ipa"]
            family = FAMILY.get(symbol)
            if family is None:
                continue
            a, b = phone["p_start"], phone["p_end"]
            start, end = usable_span(row["voiced"][a:b])
            if start == end:
                continue
            candidates[symbol] += 1
            values = level[a+start:a+end]
            peak = landmark(values, family)
            if peak is None or not 0 < peak < len(values)-1:
                continue
            data.append(training_target(values, peak))
            features.append(context)
            symbols.append(symbol)
        if len(data) > before:
            used.append(row["id"])
    y = np.stack(data)
    frequency = Counter(key for row in features for key in row.features)
    keys = np.asarray(sorted(key for key, count in frequency.items() if count >= 30))
    x = design(features, keys)
    gram = (x.T @ x).toarray()
    penalty = np.full(len(keys), 45.)
    penalty[keys == "intercept"] = .01
    gram.flat[::len(gram) + 1] += penalty
    weights = solve(gram, x.T @ y, assume_a="pos")
    count = Counter(symbols)
    supported = np.asarray(sorted(p for p, n in count.items() if n >= 25))
    prior = np.asarray([np.median(y[np.asarray(symbols) == p, -1]) for p in supported])
    path = out / "model.npz"
    np.savez_compressed(path, keys=keys, weights=weights, phones=supported, prior=prior)
    record = {"model_sha256": file_sha(path), "split_sha256": file_sha(out / "split.json"),
              "tokens_sha256": file_sha(TOKENS), "recordings": len(used), "phones": count,
              "eligible_before_event_filter": candidates, "features": len(keys),
              "prior_anchor": dict(zip(supported.tolist(), prior.tolist()))}
    write_json(out / "fit.json", record)
    print(record, flush=True)


def load_model(out):
    info = read_json(out / "fit.json")
    path = out / "model.npz"
    if info["model_sha256"] != file_sha(path) or info["split_sha256"] != file_sha(out / "split.json"):
        raise ValueError("M18 model and frozen split do not match")
    with np.load(path, allow_pickle=False) as model:
        return {name: model[name] for name in model.files}


def controls(text, seed, model):
    phones, spans, base, source = base_control(text, seed)
    variants = {"baseline": base, **{name: base.copy() for name in MODES[1:]}}
    if not base.voiced.any():
        return variants, source, []
    level = envelope_db(base)
    anchor = np.median(level[base.voiced])
    predictions = design(phone_contexts(phones), model["keys"]) @ model["weights"]
    priors = dict(zip(model["phones"], model["prior"]))
    mask = np.zeros(len(level), dtype=bool)
    events = []
    for index, ((start, end), phone, prediction) in enumerate(zip(spans, phones, predictions)):
        symbol = phone["ipa"]
        if symbol not in priors or end-start < MIN_FRAMES or base.voiced[start:end].any():
            continue
        old = level[start:end]
        family = FAMILY[symbol]
        levels, acoustic_peak = event_order(old - anchor, prediction, family)
        verify_histograms(levels.values())
        mask[start+GUARD:end-GUARD] = True
        ordered = {"baseline": old, **levels}
        n = len(old)
        anchors = {name: landmark(values, family, require_contrast=False) / (n-1)
                   for name, values in ordered.items()}
        anchors.update(prior=float(priors[symbol]), anchor=float(np.clip(prediction[-1], 1/(n-1), 1-1/(n-1))),
                       acoustic_anchor=acoustic_peak)
        events.append({"phone_index": index, "ipa": symbol, "family": family, "text_frames": n, "position": anchors})
        for name, values in levels.items():
            # The untouched guards use the original absolute level, including floating-point rounding.
            new = np.r_[old[0], values[1:-1] + anchor, old[-1]]
            set_level(variants[name], start, end, old, new)
    for ctrl in variants.values():
        verify_control(base, ctrl, mask)
    return variants, source, events


def render_set(folder, variants, seed, source, n_samples):
    receipt = {}
    for name, ctrl in variants.items():
        wave = render(ctrl, seed, source)
        if len(wave) != n_samples or not np.isfinite(wave).all():
            raise ValueError(f"Render length changed or nonfinite audio in {folder.name}/{name}")
        path = folder / f"{name}.wav"
        save_wave(path, wave)
        receipt[name] = file_sha(path)
    return receipt


def generate(out):
    cases = freeze(out)["heldout"]
    model = load_model(out)
    rows = []
    for case in cases:
        uid = case["id"]
        seed = seed_for(uid)
        variants, source, events = controls(case["text"], seed, model)
        n = variants["baseline"].n_samples
        hashes = render_set(out / "wavs" / uid, variants, seed, source, n)
        rows.append({**case, "n_samples": n, "audio_sha256": hashes, "events": events})
    write_json(out / "generated.json", {"model_sha256": file_sha(out / "model.npz"), "rows": rows})
    print(f"Rendered {len(rows)} heldout texts without opening their audio", flush=True)


def oracle_controls(clock, ref, phones, base, spans, reference_spans):
    names = ("recorded_order", *SHIFTS.values())
    controls = {"clock": clock, **{name: clock.copy() for name in names}}
    own, target = envelope_db(clock), envelope_db(ref)
    matched = ~(clock.voiced | ref.voiced)
    mask = np.zeros(len(own), dtype=bool)
    events = []
    eligible = Counter()
    for phone, (a, b), (start, end) in zip(phones, spans, reference_spans):
        symbol = phone["ipa"]
        family = FAMILY.get(symbol)
        if family is None or base.voiced[a:b].any():
            continue
        left, right = usable_span(~matched[start:end])
        if left == right:
            continue
        eligible[symbol] += 1
        start, end = int(start) + left, int(start) + right
        old = own[start:end]
        values = target[start:end].copy()
        peak = landmark(values, family)
        margin = max(abs(s) for s in SHIFT_FRAMES) + GUARD
        if peak is None or not margin <= peak < len(values)-margin:
            continue
        values[[0, -1]] = old[[0, -1]]
        orders = {"recorded_order": values, **{SHIFTS[s]: shift_event(values, peak, s) for s in SHIFT_FRAMES}}
        verify_histograms(orders.values())
        mask[start+GUARD:end-GUARD] = True
        realized = {}
        for name, level in orders.items():
            set_level(controls[name], start, end, old, level)
            realized[name] = landmark(level, family, require_contrast=False)
        events.append({"ipa": symbol, "family": family, "start": start, "end": end,
                       "original_landmark": peak, "realized_landmark": realized})
    for ctrl in controls.values():
        verify_control(clock, ctrl, mask)
    return {**controls, "c0": ref}, events, eligible


def reference(case, aligner):
    uid, text = case["id"], case["text"]
    wave = decode(speech_file(uid))
    ref = analyze(wave)
    phones, spans, base, source = base_control(text, seed_for(uid))
    aligned = align(aligner, wave, ref, phones)
    return wave, ref, phones, spans, base, source, aligned


def distances(wave, folder, modes):
    mel = mel_frames(visible_wave(wave), SR)
    return {name: pcm_distance(mel, folder / f"{name}.wav") for name in modes}


def checkpoint(path, cases, inputs):
    if path.is_file():
        saved = read_json(path)
        rows = saved["rows"]
        if saved["inputs"] != inputs or [row["id"] for row in rows] != [case["id"] for case in cases[:len(rows)]]:
            raise ValueError(f"Inputs changed since {path} was generated")
        return rows
    return []


def oracle(out, batch=None):
    cases = freeze(out)["diagnostic"]
    folder = out / "same_clock"
    result = folder / "result.json"
    inputs = {"split_sha256": file_sha(out / "split.json")}
    rows = checkpoint(result, cases, inputs)
    start = len(rows)
    stop = start + batch if batch is not None else len(cases)
    aligner = load_aligner()
    for case in cases[start:stop]:
        uid = case["id"]
        wave, ref, phones, spans, base, source, aligned = reference(case, aligner)
        clock = put_on_clock(base, spans, ref, aligned)
        variants, events, eligible = oracle_controls(clock, ref, phones, base, spans, aligned)
        sample = folder / "wavs" / uid
        render_set(sample, variants, seed_for(uid), source, len(wave))
        save_wave(sample / "human.wav", wave)
        rows.append({**case, "events": events, "eligible": eligible, "db": distances(wave, sample, variants)})
        write_json(result, {"inputs": inputs, "expected": len(cases), "rows": rows})
        print(f"Same-clock {len(rows)}/{len(cases)} {uid}: {len(events)} events", flush=True)


def score(out, batch=None):
    generated = out / "generated.json"
    manifest = read_json(generated)
    if manifest["model_sha256"] != file_sha(out / "model.npz"):
        raise ValueError("Generated controls used a different model")
    cases = manifest["rows"]
    result = out / "result.json"
    inputs = {"generated_sha256": file_sha(generated)}
    rows = checkpoint(result, cases, inputs)
    first = len(rows)
    last = first + batch if batch is not None else len(cases)
    aligner = load_aligner()
    for row in cases[first:last]:
        folder = out / "wavs" / row["id"]
        if any(file_sha(folder / f"{name}.wav") != digest for name, digest in row["audio_sha256"].items()):
            raise ValueError(f"M18 render changed for {row['id']}")
        wave, ref, _, _, _, _, aligned = reference(row, aligner)
        level = envelope_db(ref)
        compared = []
        for event in row["events"]:
            a, b = aligned[event["phone_index"]]
            start, end = usable_span(ref.voiced[a:b])
            if start == end:
                continue
            values = level[a+start:a+end]
            peak = landmark(values, event["family"])
            if peak is None or not 0 < peak < len(values)-1:
                continue
            n = len(values) - 1
            errors = {name: 1_000 * HOP / SR * abs(value*n - peak) for name, value in event["position"].items()}
            compared.append({**event, "recorded_frames": len(values), "recorded_position": peak / n, "errors_ms": errors})
        rows.append({**row, "db": distances(wave, folder, MODES), "comparable_events": compared})
        write_json(result, {"inputs": inputs, "expected": len(cases), "rows": rows})
        print(f"Text only {len(rows)}/{len(cases)} {row['id']}: {len(compared)} aligned events", flush=True)


def require_complete(out):
    result = read_json(out / "result.json")
    if len(result["rows"]) != result["expected"]:
        raise ValueError(f"Finish generating the results in {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "oracle", "generate", "score", "quality", "speaker", "text"))
    parser.add_argument("--out", default=OUT, type=Path)
    parser.add_argument("--batch", type=int, help="Maximum sentences to process in oracle or score")
    parser.add_argument("--text")
    parser.add_argument("--wav", type=Path)
    args = parser.parse_args()
    if args.batch is not None and args.batch < 1:
        parser.error("--batch must be positive")
    if args.action == "text":
        if not args.text or args.wav is None:
            parser.error("--text and --wav are required")
        seed = seed_for(args.text)
        variants, source, _ = controls(args.text, seed, load_model(args.out))
        save_wave(args.wav, render(variants["event"], seed, source))
    elif args.action == "quality":
        from .m15_lj_judge import add_eval_site
        from .m16_check import quality

        require_complete(args.out)
        require_complete(args.out / "same_clock")
        add_eval_site()
        import onnxruntime

        onnxruntime.disable_telemetry_events()
        quality(args.out / "same_clock", modes=ORACLE_MODES)
        quality(args.out, modes=MODES)
    elif args.action == "speaker":
        from .m16_check import similarity

        require_complete(args.out)
        similarity(args.out, modes=MODES)
    elif args.action in ("oracle", "score"):
        {"oracle": oracle, "score": score}[args.action](args.out, batch=args.batch)
    else:
        {"fit": fit, "generate": generate}[args.action](args.out)


if __name__ == "__main__":
    main()
