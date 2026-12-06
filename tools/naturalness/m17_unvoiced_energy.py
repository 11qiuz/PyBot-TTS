"""Fit and test relative energy trajectories on unvoiced phone frames only."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import pickle
import re

import numpy as np
from scipy.linalg import solve

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_english_envelope import log_level
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env

from .m14_probe import seed_for
from .m14_ruler import decode
from .m15_lj import file_sha, save_wave, speech_file
from .m15_lj_data import DB_PER_NEPER, LJ, N_KNOTS, STAGE11, TOKENS, read_json, words, write_json
from .m15_lj_model import base_control, design, render
from .m16_check import quality, similarity
from .m16_spectral_model import edge_window, interpolate_knots
from .m16_study import M15, OUT as M16, pcm_distance
from .m17_study import OUT, freeze


MODES = ("baseline", "phone_level", "context_level", "context_curve")
STRENGTH = .65
CAP_DB = 12.


@dataclass(frozen=True)
class Features:
    features: tuple[str, ...]


def phone_contexts(phones):
    rows = []
    for i, ph in enumerate(phones):
        ipa = ph["ipa"]
        left = phones[i-1] if i > 0 and phones[i-1].get("pause_after_ms", 0.) < 25. else None
        right = phones[i+1] if i+1 < len(phones) and ph.get("pause_after_ms", 0.) < 25. else None
        left_ipa = left["ipa"] if left is not None else "sil"
        right_ipa = right["ipa"] if right is not None else "sil"
        position = int(4*i / max(1, len(phones)))
        rows.append(Features(("intercept", f"p={ipa}", f"l={left_ipa}", f"r={right_ipa}",
                              f"pl={ipa}/{left_ipa}", f"pr={ipa}/{right_ipa}",
                              f"lpr={left_ipa}/{ipa}/{right_ipa}", f"position={position}",
                              f"word_start={int(ph['is_word_initial'])}", f"word_end={int(ph['is_word_final'])}",
                              f"phrase_final={int(ph.get('is_phrase_final', False))}",
                              f"same_word_right={right is not None and right['word_idx']==ph['word_idx']}")))
    return rows


def reserve(root):
    out = root / "unvoiced_energy"
    path = out / "split.json"
    sha = file_sha(root / "split.json")
    if path.is_file():
        split = read_json(path)
        if split["source_split_sha256"] != sha:
            raise ValueError("Earlier M17 split changed")
        return split
    source = freeze(root)
    excluded = {words(r["text"]) for r in read_json(STAGE11)["utterances"]}
    for p in (M15 / "split.json", M16 / "split.json", M16 / "detail_followup/split.json", root / "split.json"):
        older = read_json(p)
        excluded.update(words(r["text"]) for phase in ("dev", "heldout") for r in older.get(phase, ()))
        excluded.update(r["words"] for r in older.get("repeats", ()))
    ids = {}
    for line in (LJ / "metadata.csv").read_text(encoding="utf-8").splitlines():
        uid, actual, normalized = line.split("|")
        ids[uid] = (normalized or actual).strip()
    count = Counter(words(text) for text in ids.values())
    groups = {"short": [], "long": []}
    for uid in sorted(ids, key=lambda x: sha256(("m17-energy/" + x).encode()).digest()):
        text = ids[uid]
        key = words(text)
        n = len(key.split())
        if uid.startswith("LJ050-") or key in excluded or count[key] != 1 or not 6 <= n <= 16:
            continue
        if not re.fullmatch(r"[A-Z][A-Za-z', \-]*\.", text) or text.count(",") > 1:
            continue
        bucket = groups["short" if n <= 10 else "long"]
        if len(bucket) < 10:
            bucket.append({"id": uid, "text": text})
        if sum(map(len, groups.values())) == 20:
            break
    cases = groups["short"] + groups["long"]
    if len(cases) != 20 or any(not speech_file(r["id"]).is_file() for r in cases):
        raise ValueError("Missing new independent LJSpeech prompts")
    split = {"schema": "m17-unvoiced-energy-v1", "fit_ids": source["fit_ids"], "heldout": cases,
             "source_split_sha256": sha, "strength": STRENGTH, "cap_db": CAP_DB}
    write_json(path, split)
    return split


def fit(root):
    out = root / "unvoiced_energy"
    split = reserve(root)
    fit_ids = set(split["fit_ids"])
    with TOKENS.open("rb") as handle:
        data = pickle.load(handle)
    if data["speaker"] != "ljspeech" or not fit_ids <= set(data["train_ids"]):
        raise ValueError("Wrong training source for unvoiced energy")
    frames, features, phonemes = [], [], []
    used = []
    for row in data["utterances"]:
        if row["id"] not in fit_ids:
            continue
        phones = row["phones"]
        valid = np.stack([p["vp_5"] for p in phones])
        voiced = valid >= .8
        if voiced.sum() < 8:
            continue
        cep = np.concatenate([p["cep_5"] for p in phones], axis=0)
        level = DB_PER_NEPER * log_level(cep_to_log_env(cep))[:, 0].reshape(len(phones), N_KNOTS)
        anchor = float(np.median(level[voiced]))
        contexts = phone_contexts(phones)
        before = len(frames)
        for i, item in enumerate(phones):
            if valid[i].max() <= .25 and item["dur_ms"] >= 20.:
                frames.append(np.clip(level[i]-anchor, -65., 20.))
                features.append(contexts[i])
                phonemes.append(item["ipa"])
        if len(frames) > before:
            used.append(row["id"])
    y = np.stack(frames)
    frequency = Counter(key for row in features for key in row.features)
    keys = np.asarray(sorted(key for key, n in frequency.items() if n >= 30))
    x = design(features, keys)
    gram = (x.T @ x).toarray()
    penalty = np.full(len(keys), 45.)
    penalty[keys == "intercept"] = .01
    gram.flat[::len(gram) + 1] += penalty
    w = solve(gram, x.T @ y, assume_a="pos")
    ids = np.asarray(phonemes)
    symbols = np.asarray(sorted(k for k, n in Counter(phonemes).items() if n >= 25))
    median = np.stack([np.median(y[ids == name], axis=0) for name in symbols])
    model = out / "model.npz"
    np.savez_compressed(model, keys=keys, weights=w, symbols=symbols, median=median)
    record = {"model_sha256": file_sha(model), "split_sha256": file_sha(out / "split.json"), "recordings": len(used),
              "phones": len(y), "symbols": symbols.tolist(), "keys": len(keys)}
    write_json(out / "fit.json", record)
    print(record, flush=True)


def load(root):
    out = root / "unvoiced_energy"
    info = read_json(out / "fit.json")
    model = out / "model.npz"
    if info["model_sha256"] != file_sha(model) or info["split_sha256"] != file_sha(out / "split.json"):
        raise ValueError("Unvoiced power model or split changed")
    with np.load(model, allow_pickle=False) as q:
        return {k: q[k] for k in q.files}


def controls(text, seed, model):
    phones, spans, base, subharm = base_control(text, seed)
    variants = {"baseline": base, **{name: base.copy() for name in MODES[1:]}}
    relative = DB_PER_NEPER * log_level(base.log_env)[:, 0]
    if not np.any(base.voiced):
        return variants, subharm, 0
    anchor = float(np.median(relative[base.voiced]))
    predicted = design(phone_contexts(phones), model["keys"]) @ model["weights"]
    profiles = dict(zip(model["symbols"], model["median"]))
    changed = 0
    for i, ((a, b), phone) in enumerate(zip(spans, phones)):
        name = phone["ipa"]
        if name not in profiles or b-a < 4 or base.voiced[a:b].any():
            continue
        n = b-a
        old = relative[a:b]
        target = predicted[i] + anchor
        adjustment = {"phone_level": interpolate_knots((profiles[name] + anchor)[:, None], n)[:, 0] - old,
                      "context_level": np.full(n, float(target.mean() - old.mean())),
                      "context_curve": interpolate_knots(target[:, None], n)[:, 0] - old}
        edge = edge_window(n)
        for label, db in adjustment.items():
            delta = (STRENGTH / DB_PER_NEPER) * np.clip(db, -CAP_DB, CAP_DB) * edge
            variants[label].log_env[a:b] += delta[:, None]
        changed += int(np.sum(edge > 0.))
    for name, ctrl in variants.items():
        if not np.array_equal(ctrl.log_env[base.voiced], base.log_env[base.voiced]):
            raise ValueError(f"{name} altered voiced frames")
    return variants, subharm, changed


def evaluate(root):
    out = root / "unvoiced_energy"
    model = load(root)
    cases = reserve(root)["heldout"]
    for case in cases:
        seed = seed_for(case["id"])
        variants, subharm, changed = controls(case["text"], seed, model)
        folder = out / "wavs" / case["id"]
        for name, ctrl in variants.items():
            save_wave(folder / f"{name}.wav", render(ctrl, seed, subharm))
        case["changed_frames"] = changed
    write_json(out / "generated.json", {"rows": cases, "model_sha256": file_sha(out / "model.npz")})
    rows = []
    for case in cases:
        source = decode(speech_file(case["id"]))
        ref = mel_frames(visible_wave(source), SR)
        folder = out / "wavs" / case["id"]
        values = {name: pcm_distance(ref, folder / f"{name}.wav") for name in MODES}
        rows.append({**case, "db": values})
    write_json(out / "result.json", {"rows": rows})
    print(f"Scored {len(rows)} pure-text UV level trials", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "score", "quality", "speaker", "text"))
    parser.add_argument("--out", default=OUT, type=Path)
    parser.add_argument("--text")
    parser.add_argument("--wav", type=Path)
    args = parser.parse_args()
    if args.action == "text":
        if not args.text or args.wav is None:
            parser.error("new audio requires --text and --wav")
        seed = seed_for(args.text)
        options, source, _ = controls(args.text, seed, load(args.out))
        save_wave(args.wav, render(options["context_curve"], seed, source))
    elif args.action == "quality":
        quality(args.out / "unvoiced_energy", modes=MODES)
    elif args.action == "speaker":
        similarity(args.out / "unvoiced_energy", modes=("baseline", "context_curve"))
    else:
        {"fit": fit, "score": evaluate}[args.action](args.out)
