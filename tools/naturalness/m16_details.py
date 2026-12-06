"""Compare whole-vowel prediction and preserving the carrier's finer structure on fresh texts."""

from hashlib import sha256
from collections import Counter
from pathlib import Path
import re

import numpy as np

from exp_20_pybot_larynx import N_CEP, SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave

from .m14_probe import put_on_clock, seed_for
from .m14_ruler import decode
from .m15_lj import align, analyze, file_sha, load_aligner, save_wave, speech_file
from .m15_lj_data import DB_PER_NEPER, LJ, STAGE11, read_json, words, write_json
from .m15_lj_model import base_control, render
from .m16_spectral_model import FREQ, apply, contexts, edge_window, prominence
from .m16_study import M15, OUT, choice, freeze, frozen_model, pcm_distance, verify_controls


MODES = ("baseline", "direct", "retain_detail", "detail_only")
SPLIT_COEFFICIENT = 24


def reserve(root):
    out = root / "detail_followup"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "split.json"
    if path.is_file():
        return read_json(path)
    series = freeze(root)
    prior = read_json(M15 / "split.json")
    excluded = {words(r["text"]) for r in read_json(STAGE11)["utterances"]}
    for split in (series, prior):
        excluded.update(words(r["text"]) for r in (*split["dev"], *split["heldout"]))
    excluded.update(r["words"] for r in prior["repeats"])
    dataset = {}
    source = LJ / "metadata.csv"
    for line in source.read_text(encoding="utf-8").splitlines():
        uid, original, normalized = line.split("|")
        dataset[uid] = (normalized or original).strip()
    counts = Counter(words(text) for text in dataset.values())
    picked = {"short": [], "long": []}
    for uid in sorted(dataset, key=lambda x: sha256(("m16-detail/" + x).encode()).digest()):
        text = dataset[uid]
        key = words(text)
        length = len(key.split())
        if key in excluded or counts[key] != 1 or uid.startswith("LJ050-") or not 6 <= length <= 15:
            continue
        if not re.fullmatch(r"[A-Z][A-Za-z', \-]*\.", text) or text.count(",") > 1:
            continue
        group = picked["short" if length <= 10 else "long"]
        if len(group) < 8:
            group.append({"id": uid, "text": text})
        if sum(map(len, picked.values())) == 16:
            break
    heldout = picked["short"] + picked["long"]
    if len(heldout) != 16 or any(not speech_file(r["id"]).is_file() for r in heldout):
        raise ValueError("Missing isolated texts for M16 detail retention")
    result = {"schema": "m16-details-v1", "source_split_sha256": file_sha(root / "split.json"),
              "fit_ids": series["fit_ids"], "heldout": heldout, "split_coefficient": SPLIT_COEFFICIENT}
    write_json(path, result)
    return result


def detail_controls(text, seed, model, strength):
    phones, spans, base, subharm = base_control(text, seed)
    entries = list(contexts(phones))
    result = {"baseline": base}
    if not entries:
        return phones, spans, {name: base.copy() for name in MODES}, subharm
    direct, _ = model.predict(entries)
    bands = (slice(1, N_CEP), slice(1, SPLIT_COEFFICIENT), slice(SPLIT_COEFFICIENT, N_CEP))
    for name, band in zip(MODES[1:], bands):
        result[name] = apply(base, spans, entries, direct, strength=strength, band=band)
    verify_controls(result)
    return phones, spans, result, subharm


def run(root=OUT):
    out = root / "detail_followup"
    split = reserve(root)
    model, info = frozen_model(root)
    strength = choice(root, info)["strength"]
    generated = []
    for case in split["heldout"]:
        seed = seed_for(case["id"])
        phones, spans, controls, subharm = detail_controls(case["text"], seed, model, strength)
        target = out / "wavs" / case["id"]
        for name, control in controls.items():
            save_wave(target / f"{name}.wav", render(control, seed, subharm))
        generated.append((case, phones, spans, controls))
    write_json(out / "generated.json", {"model_sha256": info["model_sha256"], "rows": [r for r, *_ in generated]})
    print(f"Generated {len(generated) * len(MODES)} text-only follow-up WAVs", flush=True)
    aligner = load_aligner()
    rows = []
    for case, phones, spans, controls in generated:
        sound = decode(speech_file(case["id"]))
        real = analyze(sound)
        t = align(aligner, sound, real, phones)
        target = out / "wavs" / case["id"]
        ref = mel_frames(visible_wave(sound), SR)
        estimates = {k: put_on_clock(c, spans, real, t) for k, c in controls.items()}
        central = np.zeros(len(real.voiced), dtype=bool)
        for _, v in contexts(phones):
            a, b = t[v.phone]
            if b-a > 4:
                central[a:b] |= edge_window(b-a) > .99
        band = (FREQ >= 220.) & (FREQ <= 3500.)
        matching = central & real.voiced & estimates["baseline"].voiced
        strengths = {}
        for name, ctrl in {**estimates, "human": real}.items():
            local = prominence(ctrl.log_env[matching])[:, band]
            strengths[name] = float(DB_PER_NEPER * np.mean(np.sqrt(np.mean(local ** 2, axis=1))))
        rows.append({**case, "db": {k: pcm_distance(ref, target / f"{k}.wav") for k in MODES},
                     "prominence_db": strengths, "matched_frames": int(matching.sum())})
    write_json(out / "result.json", {"model_sha256": info["model_sha256"], "selection_sha256": file_sha(root / "selection.json"), "rows": rows})
    print(f"Scored {len(rows)} follow-up texts", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--text")
    parser.add_argument("--wav", type=Path)
    parser.add_argument("--mode", choices=MODES, default="retain_detail")
    args = parser.parse_args()
    if args.text is None and args.wav is None:
        run(args.out)
    else:
        if not args.text or args.wav is None:
            parser.error("text synthesis requires --text and --wav")
        fit_model, model_info = frozen_model(args.out)
        settings = choice(args.out, model_info)
        seed = seed_for(args.text)
        _, _, controls, subharm = detail_controls(args.text, seed, fit_model, settings["strength"])
        save_wave(args.wav, render(controls[args.mode], seed, subharm))
