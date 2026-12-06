"""Reserve fresh M14 follow-up transcripts and unpack the selected local ARCTIC WAVs."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import re

import pyarrow.parquet as pq

from exp_20_pybot_larynx import EXP_DIR, REPO_ROOT
from exp_20_pybot_larynx.acoustics.knowledge import get_splits, load_v15_index_cached
from exp_20_pybot_larynx.clone.build_bdl_rms_split import CACHE, arctic_index
from exp_20_pybot_larynx.clone.paired_timbre_data import _legacy_split_ids

from .m14_data import BZNSYP, CORPORA, EN_FIT_SPEAKERS, PAIRED, Case, arctic_case, corpus, normalized
from .m14_localize import FOLLOWUP
from .m14_probe import write_json


SPLIT = FOLLOWUP / "split.json"


def order(items, source):
    return sorted(items, key=lambda k: sha256(f"PyBotTTS/M14/followup/{source}/{k}".encode()).digest())


def arctic_file(speaker):
    files = sorted(CACHE.glob(f"{speaker}-*.parquet"))
    if len(files) != 1:
        raise FileNotFoundError(f"Expected one local ARCTIC file for {speaker}")
    return pq.ParquetFile(files[0])


def english_plan(old, unavailable):
    speakers = {"bdl", "slt", "rms", *EN_FIT_SPEAKERS}
    records = {
        sp: {
            arctic_index(row["file"]): row["text"].strip()
            for row in arctic_file(sp).read(columns=["file", "text"]).to_pylist()
        } for sp in sorted(speakers)
    }
    previous = json.loads((PAIRED / "split.json").read_text(encoding="utf-8"))
    unavailable.update(normalized(t) for t in previous["texts"].values())
    unavailable.update(normalized(records["bdl"][uid]) for uid in _legacy_split_ids(records["bdl"], records["rms"]))
    old_eval = json.loads((EXP_DIR / "eval_sets/xling_v1.json").read_text(encoding="utf-8"))
    for speaker in ("bdl", "rms"):
        for group in ("enroll_en", "heldout_real_en"):
            unavailable.update(normalized(row["text"]) for row in old_eval["targets"][speaker][group])

    common = set.intersection(*(set(table) for table in records.values()))
    chosen = []
    for uid in order(common, "en"):
        text = records["bdl"][uid]
        key = normalized(text)
        if key in unavailable or not re.fullmatch(r"[A-Za-z][A-Za-z ',;\-]+\.", text):
            continue
        if not 5 <= len(text.split()) <= 15 or any(normalized(table[uid]) != key for table in records.values()):
            continue
        if uid.startswith("a") and int(uid[1:]) <= 40:
            continue
        chosen.append(uid)
        unavailable.add(key)
        if len(chosen) == 164:
            break
    if len(chosen) != 164:
        raise ValueError(f"Needed 164 distinct ARCTIC texts, got {len(chosen)}")

    def new_case(speaker, uid):
        wav = FOLLOWUP / "corpus" / speaker / f"{uid}.wav"
        return arctic_case(speaker, uid, records[speaker][uid], wav)

    test = [new_case("bdl" if i % 2 == 0 else "slt", uid) for i, uid in enumerate(chosen[:20])]
    more = [new_case(EN_FIT_SPEAKERS[i % len(EN_FIT_SPEAKERS)], uid) for i, uid in enumerate(chosen[20:])]
    return more, test


def chinese_plan(old, unavailable):
    zh_train, zh_dev, _ = get_splits()
    metas = load_v15_index_cached()["train_utt_metas"]

    def bz_case(uid, row):
        return Case("zh", "bznsyp", uid, row["text"], BZNSYP / "Wave" / f"{uid}.wav", "BZNSYP onset/rime")

    def ssb_cases(speaker):
        tag = speaker.lower()
        root = CORPORA / f"zh_male_{tag}"
        records = json.loads((root / f"alignments_{tag}.json").read_text(encoding="utf-8"))["zh_train"]
        return (
            Case("zh", speaker, uid, records[uid]["text"].rstrip("。") + "。", root / "wav" / f"{uid}.wav",
                 "AISHELL GMM-HMM onset/rime")
            for uid in order(records, tag)
        )

    def take(pool, count):
        result = []
        for case in pool:
            key = normalized(case.text)
            if key in unavailable or not 8 <= len(key) <= 25 or any(c in case.text for c in "？！!?"):
                continue
            if not case.wav.is_file():
                raise FileNotFoundError(case.wav)
            result.append(case)
            unavailable.add(key)
            if len(result) == count:
                return result
        raise ValueError(f"Only found {len(result)} of {count} Mandarin samples")

    test = take((bz_case(uid, metas[uid]) for uid in order(zh_dev, "bz-holdout")), 10) + take(ssb_cases("SSB0139"), 10)
    more = take((bz_case(uid, metas[uid]) for uid in order(zh_train, "bz-fit")), 40) + take(ssb_cases("SSB0073"), 40)
    return more, test


def serialize(case):
    row = asdict(case)
    row["wav"] = case.wav.relative_to(REPO_ROOT).as_posix()
    return row


def prepare(old):
    if SPLIT.is_file():
        return json.loads(SPLIT.read_text(encoding="utf-8"))
    occupied = {normalized(c.text) for c in (*old.train, *old.dev, *old.test, old.regression)}
    occupied.update(normalized(text) for texts in old.reference_texts.values() for text in texts)
    extra_zh, test_zh = chinese_plan(old, occupied)
    extra_en, test_en = english_plan(old, occupied)
    doc = {
        "additional_training": [serialize(case) for case in (*extra_zh, *extra_en)],
        "heldout": [serialize(case) for case in (*test_zh, *test_en)],
        "prior_training": [case.key for case in old.train],
        "development": [case.key for case in old.dev],
    }
    write_json(SPLIT, doc)
    return doc


def followup_corpus():
    old = corpus()
    doc = prepare(old)

    def cases(key):
        return tuple(Case(**{**row, "wav": REPO_ROOT / row["wav"]}) for row in doc[key])

    additional, test = cases("additional_training"), cases("heldout")
    used = {normalized(c.text) for c in (*old.train, *old.dev, *old.test, old.regression, *additional)}
    used.update(normalized(t) for texts in old.reference_texts.values() for t in texts)
    new = {normalized(c.text) for c in test}
    if len(test) != 40 or len(new) != 40 or new & used:
        raise ValueError("Follow-up test transcripts are not distinct from fitting, development and the older test")
    if doc["prior_training"] != [c.key for c in old.train] or doc["development"] != [c.key for c in old.dev]:
        raise ValueError("The previous M14 split changed after reserving the follow-up")
    return replace(old, train=old.train + additional, test=test)


def materialize(cases):
    needed = {}
    audio_root = FOLLOWUP / "corpus"
    for case in cases:
        if case.wav.is_file():
            continue
        if not case.wav.is_relative_to(audio_root):
            raise FileNotFoundError(case.wav)
        needed.setdefault(case.speaker, {})[case.uid] = case.wav
    for sp, wanted in needed.items():
        for batch in arctic_file(sp).iter_batches(columns=["file", "audio"], batch_size=64):
            for row in batch.to_pylist():
                path = wanted.pop(arctic_index(row["file"]), None)
                if path is None:
                    continue
                payload = row["audio"]["bytes"]
                if payload is None or payload[:4] != b"RIFF":
                    raise ValueError(f"Expected a WAV payload for {path.stem}")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.with_suffix(".tmp").write_bytes(payload)
                path.with_suffix(".tmp").replace(path)
            if not wanted:
                break
        if wanted:
            raise FileNotFoundError(f"Missing {sp} recordings: {sorted(wanted)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-audio", action="store_true")
    args = parser.parse_args()
    data = followup_corpus()
    for key, cases in (("training", data.train), ("development", data.dev), ("heldout", data.test)):
        print(key, dict(Counter(c.lang for c in cases)), len({normalized(c.text) for c in cases}), "distinct transcripts")
    if args.train_audio:
        materialize(data.train)


if __name__ == "__main__":
    main()
