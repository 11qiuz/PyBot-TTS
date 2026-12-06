"""Freeze, synthesize, and score the English M17 vowel-trajectory study."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, N_CEP, SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.larynx.synth import log_env_to_cep

from .m14_probe import put_on_clock, seed_for
from .m14_ruler import decode
from .m15_lj import align, analyze, file_sha, load_aligner, save_wave, speech_file
from .m15_lj_data import DB_PER_NEPER, LJ, N_KNOTS, STAGE11, TOKENS, read_json, words, write_json
from .m15_lj_model import render
from .m16_inventory import spectral_distance
from .m16_spectral_model import FREQ, edge_window, prominence
from .m16_study import M15, OUT as M16, freeze as freeze_m16, frozen_model, pcm_distance
from .m17_trajectory import POOL_SIZE, STRENGTH, SYSTEMS, Inventory, Selector, measure_inventory


OUT = EXP_DIR / "samples/m17_vowel_trajectory"


def rank(uid):
    return sha256(("m17-vowel-trajectory/" + uid).encode()).digest()


def freeze(out):
    path = out / "split.json"
    m16 = freeze_m16(M16)
    cuts = (M15 / "split.json", M16 / "split.json", M16 / "detail_followup/split.json")
    source_hashes = [file_sha(p) for p in cuts]
    if path.is_file():
        split = read_json(path)
        if split["earlier_split_sha256"] != source_hashes or split["stage11_sha256"] != file_sha(STAGE11):
            raise ValueError("Previous splits or baseline assets changed")
        return split
    excluded = {words(r["text"]) for r in read_json(STAGE11)["utterances"]}
    for old_path in cuts:
        old = read_json(old_path)
        excluded.update(words(r["text"]) for phase in ("dev", "heldout") for r in old.get(phase, ()))
        excluded.update(r["words"] for r in old.get("repeats", ()))
    transcripts = {}
    for line in (LJ / "metadata.csv").read_text(encoding="utf-8").splitlines():
        uid, original, normalized = line.split("|")
        transcripts[uid] = (normalized or original).strip()
    count = Counter(words(v) for v in transcripts.values())
    group = {"short": [], "long": []}
    for uid in sorted(transcripts, key=rank):
        text = transcripts[uid]
        key = words(text)
        n = len(key.split())
        if uid.startswith("LJ050-") or key in excluded or count[key] != 1 or not 6 <= n <= 16:
            continue
        if not re.fullmatch(r"[A-Z][A-Za-z', \-]*\.", text) or text.count(",") > 1:
            continue
        items = group["short" if n <= 10 else "long"]
        if len(items) < 12:
            items.append({"id": uid, "text": text})
        if sum(map(len, group.values())) == 24:
            break
    cases = group["short"] + group["long"]
    if len(cases) != 24 or any(not speech_file(r["id"]).is_file() for r in cases):
        raise ValueError("Missing new independent LJSpeech prompts")
    split = {"schema": "m17-lj-trajectories-v1", "fit_ids": m16["fit_ids"], "heldout": cases,
             "earlier_split_sha256": source_hashes, "stage11_sha256": file_sha(STAGE11),
             "strength": STRENGTH, "pool_size": POOL_SIZE}
    write_json(path, split)
    return split


def build(out):
    split = freeze(out)
    _, model_info = frozen_model(M16)
    inv = measure_inventory(split["fit_ids"])
    inv.save(out / "inventory.npz")
    data = {"model_sha256": model_info["model_sha256"], "split_sha256": file_sha(out / "split.json"),
            "inventory_sha256": file_sha(out / "inventory.npz"), "tokens_sha256": file_sha(TOKENS),
            "vowels": len(inv.cep), "recordings": len(set(inv.utterance.tolist())),
            "pool_size": POOL_SIZE, "strength": STRENGTH}
    write_json(out / "build.json", data)
    print(data, flush=True)


def selector(out):
    model, info = frozen_model(M16)
    recipe = read_json(out / "build.json")
    if (recipe["model_sha256"] != info["model_sha256"] or recipe["split_sha256"] != file_sha(out / "split.json")
            or recipe["inventory_sha256"] != file_sha(out / "inventory.npz") or recipe["strength"] != STRENGTH
            or recipe["pool_size"] != POOL_SIZE):
        raise ValueError("M17 inventory or predictor changed")
    return Selector(model, Inventory.load(out / "inventory.npz"))


def generate(out):
    split = freeze(out)
    reader = selector(out)
    for case in split["heldout"]:
        seed = seed_for(case["id"])
        controls, subharm = reader.controls(case["text"], seed)
        lengths = set()
        for name, ctrl in controls.items():
            wave = render(ctrl, seed, subharm)
            lengths.add(len(wave))
            save_wave(out / "wavs" / case["id"] / f"{name}.wav", wave)
        if len(lengths) != 1:
            raise ValueError("Text variants changed the sample count")
    manifest = {"build_sha256": file_sha(out / "build.json"), "rows": split["heldout"], "modes": SYSTEMS}
    write_json(out / "generated.json", manifest)
    print(f"Synthesized {len(split['heldout']) * len(SYSTEMS)} WAVs before reading references", flush=True)


def audit_inventory(reader, entries, prediction, plans, ref_spans, real, seed):
    rows = []
    cep = log_env_to_cep(real.log_env, n_cep=N_CEP)[:, 1:]
    rng = np.random.default_rng(seed)
    for j, (entry, plan) in enumerate(zip(entries, plans)):
        if plan is None:
            continue
        _, vowel = entry
        a, b = ref_spans[vowel.phone]
        if b-a < N_KNOTS or real.voiced[a:b].mean() < .70:
            continue
        phases = np.arange(N_KNOTS + 1) * (b-a) // N_KNOTS
        target = np.stack([cep[a+s:a+t].mean(axis=0) for s, t in zip(phases, phases[1:])])
        pools = plan["pools"]
        all_ids = pools["all"]
        width = min(POOL_SIZE, len(all_ids))
        pools["random32"] = rng.choice(all_ids, width, replace=False)
        distance = spectral_distance(reader.data.cep[all_ids, :, 1:].astype(np.float32), target)
        results = {name: float(np.min(distance[np.searchsorted(all_ids, indices)])) for name, indices in pools.items()}
        results.update({"prediction": float(spectral_distance(prediction[j, :, 1:], target)),
                        "chosen_context": float(spectral_distance(plan["context"][:, 1:], target)),
                        "chosen_trajectory": float(spectral_distance(plan["trajectory"][:, 1:], target)),
                        "averaged_trajectory": float(spectral_distance(plan["average"][:, 1:], target))})
        rows.append({"db": results, "candidates_per_shortlist": width,
                     "best_anywhere_index": int(all_ids[np.argmin(distance)]),
                     "selected_index": plan["trajectory_source"]})
    if not rows:
        raise ValueError("M17 found no voiced vowels for an inventory comparison")
    names = rows[0]["db"].keys()
    return {"views": len(rows), "db": {k: float(np.mean([r["db"][k] for r in rows])) for k in names}, "tokens": rows}


def contrast(controls, spans, ref_spans, real, entries):
    band = (FREQ >= 220.) & (FREQ <= 3500.)
    region = np.zeros(len(real.voiced), dtype=bool)
    for _, vowel in entries:
        a, b = ref_spans[vowel.phone]
        if b-a >= N_KNOTS:
            region[a:b] = edge_window(b-a) > .99
    old = put_on_clock(controls["baseline"], spans, real, ref_spans)
    matching = region & real.voiced & old.voiced
    if not np.any(matching):
        raise ValueError("Missing central voiced frames")
    mapped = {name: put_on_clock(value, spans, real, ref_spans) for name, value in controls.items()}
    levels = {}
    for name, ctrl in {**mapped, "human": real}.items():
        y = prominence(ctrl.log_env[matching])[:, band]
        levels[name] = float(DB_PER_NEPER * np.mean(np.sqrt(np.mean(y*y, axis=1))))
    return {"frames": int(matching.sum()), "db": levels}


def score(out, limit):
    manifest = read_json(out / "generated.json")
    build_sha = file_sha(out / "build.json")
    if manifest["build_sha256"] != build_sha or manifest["rows"] != freeze(out)["heldout"]:
        raise ValueError("M17 recordings do not match the frozen test and model")
    if any(not (out / "wavs" / r["id"] / f"{m}.wav").is_file() for r in manifest["rows"] for m in SYSTEMS):
        raise FileNotFoundError("Some frozen text variants are missing")
    reader = selector(out)
    aligner = load_aligner()
    done, pending = {}, []
    for case in manifest["rows"]:
        path = out / "scored" / f"{case['id']}.json"
        prior = read_json(path) if path.is_file() else {}
        if prior.get("build_sha256") == build_sha:
            done[case["id"]] = prior["row"]
        else:
            pending.append(case)
    for case in pending[:limit]:
        uid = case["id"]
        seed = seed_for(uid)
        text = case["text"]
        phones, spans, _, subharm, entries, predicted, plans = reader.plan(text, seed, audit=True)
        original = decode(speech_file(uid))
        real = analyze(original)
        reference_spans = align(aligner, original, real, phones)
        folder = out / "wavs" / uid
        save_wave(folder / "human.wav", original)
        save_wave(folder / "c0.wav", render(real, seed, subharm))
        reference = mel_frames(visible_wave(original), SR)
        distances = {name: pcm_distance(reference, folder / f"{name}.wav") for name in (*SYSTEMS, "c0")}
        controls, _ = reader.controls(text, seed)
        row = {**case, "db": distances, "parameter_audit": audit_inventory(reader, entries, predicted, plans, reference_spans, real, seed),
               "prominence": contrast(controls, spans, reference_spans, real, entries)}
        write_json(out / "scored" / f"{uid}.json", {"build_sha256": build_sha, "row": row})
        done[uid] = row
    print(f"Scored {len(done)} of {len(manifest['rows'])} frozen texts", flush=True)
    if len(done) == len(manifest["rows"]):
        rows = [done[r["id"]] for r in manifest["rows"]]
        write_json(out / "result.json", {"build_sha256": build_sha, "rows": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "generate", "score", "quality", "speaker", "text"))
    parser.add_argument("--out", default=OUT, type=Path)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--text")
    parser.add_argument("--wav", type=Path)
    parser.add_argument("--mode", choices=SYSTEMS, default="trajectory")
    args = parser.parse_args()
    if args.action == "text":
        if not args.text or args.wav is None:
            parser.error("text synthesis requires --text and --wav")
        seed = seed_for(args.text)
        controls, subharm = selector(args.out).controls(args.text, seed)
        save_wave(args.wav, render(controls[args.mode], seed, subharm))
    elif args.action == "score":
        if args.batch is not None and args.batch < 1:
            parser.error("scoring batch must contain at least one text")
        score(args.out, args.batch)
    elif args.action in ("quality", "speaker"):
        from .m16_check import quality, similarity
        if args.action == "quality":
            quality(args.out, modes=(*SYSTEMS, "c0", "human"))
        else:
            similarity(args.out, modes=("baseline", "m16_coarse", "trajectory", "average", "centered"))
    else:
        {"build": build, "generate": generate}[args.action](args.out)


if __name__ == "__main__":
    main()
