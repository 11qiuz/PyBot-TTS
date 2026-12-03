"""Freeze parallel English timbre research splits using transcript metadata only.

Run `python -m exp_20_pybot_larynx.clone.paired_timbre_data` to materialize
the selected original mono WAVs. Enrollment consumers receive WAV paths only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

import pyarrow.parquet as pq

from .build_bdl_rms_split import CACHE, EXCLUDED_IDX_MAX, N_ENROLL, N_TEST, SEED, arctic_index


EXP = Path(__file__).resolve().parents[1]
OUT = EXP / "samples" / "paired_timbre" / "data"
DEFAULT_AUDIO_DIR = OUT / "wav"
SPEAKERS = {"train": ("aew", "clb", "jmk", "ksp", "lnh", "slt"),
            "dev": ("ahw", "slp"), "test": ("bdl", "rms")}
COUNTS = {"train_enroll": 12, "train": 24, "dev_enroll": 12, "dev": 8,
          "test_enroll": 12, "test": 20, "judge": 12}
VERSION = "paired_timbre_arctic_v1"


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def _legacy_split_ids(bdl: dict, rms: dict) -> set[str]:
    """Replay the metadata-only historical 200/40 BDL/RMS selection verbatim."""
    paired = sorted(sid for sid in bdl.keys() & rms.keys() if bdl[sid] == rms[sid])
    counts = Counter(bdl[sid] for sid in paired)
    pool = [sid for sid in paired if counts[bdl[sid]] == 1
            and not (sid.startswith("a") and int(sid[1:]) <= EXCLUDED_IDX_MAX + 1)]
    random.Random(SEED).shuffle(pool)
    return set(pool[:N_ENROLL + N_TEST])


def build_split(cache: Path = CACHE) -> dict:
    """Create the same split from the pinned corpus before reading any audio."""
    tables = {}
    for speakers in SPEAKERS.values():
        for speaker in speakers:
            path = next(cache.glob(f"{speaker}-*.parquet"))
            rows = pq.ParquetFile(path).read(columns=["file", "text"]).to_pylist()
            tables[speaker] = {arctic_index(r["file"]): r["text"].strip() for r in rows}
            if len(rows) != len(tables[speaker]):
                raise ValueError(f"Duplicate source identifiers for {speaker}")

    raw = tables["bdl"]
    counts = {s: Counter(map(_norm, table.values())) for s, table in tables.items()}
    locked = json.loads((EXP / "eval_sets" / "xling_v1.json").read_text("utf8"))
    prior = {_norm(item["text"]) for s in SPEAKERS["test"]
             for group in ("enroll_en", "heldout_real_en")
             for item in locked["targets"][s][group]}
    prior.update(_norm(raw[sid]) for sid in _legacy_split_ids(raw, tables["rms"]))
    common = set.intersection(*(set(t) for t in tables.values()))
    candidates = []
    for sid in sorted(common):
        text = _norm(raw[sid])
        if not text or text in prior or (sid.startswith("a") and int(sid[1:]) <= 40):
            continue
        if all(_norm(table[sid]) == text and counts[s][text] == 1
               for s, table in tables.items()):
            candidates.append(sid)
    candidates.sort(key=lambda sid: hashlib.sha256(f"{VERSION}:{sid}".encode()).digest())
    if len(candidates) < sum(COUNTS.values()):
        raise ValueError(f"Found only {len(candidates)} distinct parallel texts")
    ids = {}
    start = 0
    for role, count in COUNTS.items():
        ids[role] = candidates[start:start + count]
        start += count
    texts = {sid: raw[sid] for seq in ids.values() for sid in seq}
    assert len({_norm(t) for t in texts.values()}) == sum(COUNTS.values())
    return {
        "version": VERSION,
        "source": "MikhailT/cmu-arctic@b88ad416e092c4dfdffc6071f4b8e2d057a160f9",
        "speakers": {role: list(speakers) for role, speakers in SPEAKERS.items()},
        "ids": ids,
        "texts": texts,
        "available_parallel_prompts": len(candidates),
        "exclusions": [
            "historical BDL/RMS 200 enrollment and 40 test transcripts",
            "xling_v1 BDL/RMS enrollment and heldout real transcripts",
            "first 40 classic prompts and duplicates under normalized transcript keys",
        ],
    }


def materialize(split: dict, out: Path = DEFAULT_AUDIO_DIR, cache: Path = CACHE) -> Path:
    """Write unchanged PCM WAV bytes to out/speaker/sid.wav; return absolute root."""
    out = Path(out).resolve()
    for role, speakers in split["speakers"].items():
        roles = [role, f"{role}_enroll"]
        if role in ("dev", "test"):
            roles.append("judge")
        needed = {sid for r in roles for sid in split["ids"][r]}
        for speaker in speakers:
            directory = out / speaker
            directory.mkdir(parents=True, exist_ok=True)
            path = next(cache.glob(f"{speaker}-*.parquet"))
            written = set()
            for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["file", "audio"]):
                for row in batch.to_pylist():
                    sid = arctic_index(row["file"])
                    if sid in needed:
                        wav = directory / f"{sid}.wav"
                        blob = row["audio"]["bytes"]
                        if blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
                            raise ValueError(f"Unexpected original WAV encoding in {path.name}: {sid}")
                        if not wav.is_file() or wav.read_bytes() != blob:
                            wav.write_bytes(blob)
                        written.add(sid)
            if written != needed:
                raise ValueError(f"Missing {speaker} recordings for {sorted(needed - written)}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    split = build_split(args.cache)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "split.json"
    manifest.write_text(json.dumps(split, indent=2) + "\n", encoding="utf8")
    print(f"Locked {len(split['texts'])} unique prompts at {manifest}", flush=True)
    audio = materialize(split, args.out / "wav", args.cache)
    print(f"Materialized recordings at {audio}", flush=True)


if __name__ == "__main__":
    main()
