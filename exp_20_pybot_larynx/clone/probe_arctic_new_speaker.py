"""Frozen BDL/RMS output calibration tested on readers outside recipe selection."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.prepare_bdl_rms_audio import CACHE
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import (
    build_model, evaluate, load_json, write_json,
)
from exp_20_pybot_larynx.clone.profile import extract_clone_profile_from_wavs
from pybot_webui import engine


ROOT = data.OUT.parent / "arctic_new_speaker"
SHOTS = (3, 12, 72)


def normalize(text):
    return " ".join(text.casefold().split()).strip()


def prepare(speaker):
    folder = ROOT / speaker
    folder.mkdir(parents=True, exist_ok=True)
    used = {normalize(i["text"]) for i in data.load_manifest()["items"]}
    basis = load_json(data.REPO / "exp_20_pybot_larynx/crossling/en_donor_basis_summary.json")
    assert speaker not in basis["donors"] and speaker not in data.SPEAKERS
    table = pq.ParquetFile(next(CACHE.glob(f"{speaker}-*.parquet")))
    all_rows = table.read(columns=["file", "text"]).to_pylist()
    texts = {}
    for r in all_rows:
        sid = Path(r["file"]).stem.split("-")[-1]
        line = normalize(r["text"])
        if sid.startswith("b") and line and line not in used:
            texts[sid] = r["text"].strip()
            used.add(line)
    rng = np.random.default_rng(20261130)
    order = list(rng.permutation(sorted(texts)))
    assert len(order) >= 102
    test, enrollment = order[:30], order[30:102]
    keep = set(enrollment + test)
    items = []
    for batch in table.iter_batches(batch_size=24, columns=["file", "audio"]):
        for row in batch.to_pylist():
            sid = Path(row["file"]).stem.split("-")[-1]
            if sid in keep:
                audio = folder / f"{speaker}_{sid}.wav"
                audio.write_bytes(row["audio"]["bytes"])
                items.append(dict(speaker=speaker, sentence=sid, text=texts[sid],
                                  path=str(audio.relative_to(data.REPO))))
    assert len(items) == len(keep) and len({normalize(i["text"]) for i in items}) == len(keep)
    result = dict(speaker=speaker, donors=sorted(basis["donors"]), n_available=len(texts), items=items,
                  test=test, enrollment=enrollment, rule="new b-series texts excluding all prior BDL/RMS "
                  "enrollment and test texts, drop duplicates, sorted IDs, fixed seed and 30 test/72 enrollment")
    write_json(folder / "split.json", result)


def experiment(speaker, n):
    folder = ROOT / speaker
    split = load_json(folder / "split.json")
    train, test = split["enrollment"][:n], split["test"]
    assert len(set(train)) == n and len(test) == 30 and set(train).isdisjoint(test)
    items = {(r["speaker"], r["sentence"]): r for r in split["items"]}
    lock = load_json(data.OUT.parent / "arctic_output_calibration" / "locked.json")
    assert lock["mode"] == "dynamic"
    output = folder / f"n{n}"
    output.mkdir(parents=True, exist_ok=True)
    profile = extract_clone_profile_from_wavs([data.REPO / items[speaker,s]["path"] for s in train],
                                              name=speaker, profile_id=speaker)
    (output / "profile.json").write_text(profile.to_json(), encoding="utf8")
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    model = build_model(studio, profile, items, speaker, train, "output")
    model.save(output / "correction.npz")
    rows = evaluate(studio, profile, items, speaker, test, model, [lock["mode"]], "test", output=output)
    summary = {}
    draws = np.random.default_rng(20261130).integers(len(test), size=(8000, len(test)))
    for key in ("scores", "below_6khz_db"):
        base = np.array([r[key]["studio"] for r in rows])
        candidate = np.array([r[key]["dynamic"] for r in rows])
        gain = base - candidate
        summary[key] = dict(studio=base.mean(), calibrated=candidate.mean(), gain=gain.mean(),
                            gain_ci95=np.quantile(gain[draws].mean(1), [.025,.975]).tolist(),
                            improved=int((gain > 0).sum()))
    write_json(output / "result.json", dict(speaker=speaker, shots=n, train=train, test=test,
                                           enrollment_seconds=sum(duration(data.REPO / items[speaker,s]["path"]) for s in train),
                                           method="frozen output-target dynamic model; profile and regression both see the same n enrollment clips",
                                           summary=summary, rows=rows))
    print(n, summary, flush=True)


def duration(path):
    import wave
    with wave.open(str(path)) as audio:
        return audio.getnframes() / audio.getframerate()


def summarize(speaker):
    folder = ROOT / speaker
    legacy = load_json(data.REPO / "legacy/exp_v12_prosody/gmm_alignments_v12.json")
    old_readers = Counter(uid.split("_")[0] for uid in legacy["en_train"])
    results = [load_json(folder / f"n{n}" / "result.json") for n in SHOTS]
    assert all(r["test"] == results[0]["test"] for r in results)
    assert all(r["train"] == results[-1]["train"][:r["shots"]] for r in results)
    write_json(folder / "summary.json", dict(
        speaker=speaker, choice="fixed BDL/RMS output-target dynamic calibration at strength 1",
        english_primary_bank="LJSpeech", english_basis_donors=load_json(folder / "split.json")["donors"],
        legacy_v12_train_speakers=dict(old_readers), legacy_v12_train_count_for_reader=old_readers[speaker],
        test_texts=results[0]["test"], enrollment="nested; same n clips for both Studio profile and dynamic fit at each n",
        comparison="same speaker / same test text / same enrollment size. 95% intervals resample 30 text IDs "
                   "only; just one nested draw of enrollment IDs per speaker.",
        per_shot={r["shots"]: dict(seconds=r["enrollment_seconds"], **r["summary"]) for r in results}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("speaker")
    parser.add_argument("part", choices=("prepare", "run", "summary"))
    parser.add_argument("--shots", type=int, choices=SHOTS)
    args = parser.parse_args()
    if args.part == "prepare":
        prepare(args.speaker)
    elif args.part == "summary":
        summarize(args.speaker)
    else:
        if args.shots is None:
            parser.error("run requires --shots")
        experiment(args.speaker, args.shots)
