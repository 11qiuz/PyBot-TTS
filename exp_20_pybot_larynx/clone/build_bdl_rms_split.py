"""Fix the BDL/RMS bilingually-shared text split: 200 enrollment + 40 test.

Both readers recorded the CMU Arctic prompt set, so a sentence index means the same
words for both. Anything a previous acoustic table or benchmark already consumed is
excluded before the split, because a table that has seen a sentence would let a
text-only render leak that sentence into its own evaluation.

Exclusions, all recorded in the output manifest:
  * ids 0000-0039 for both speakers: the `legacy/exp_v8_data` corpus, the Stage-9B
    articulation table's held-out convention (`bdl_0030..0039`) and the v9-v12
    benchmark panels (`bdl_0030`, `rms_0007`) all draw from this block;
  * any Arctic prompt whose text is duplicated elsewhere in the prompt set, so a
    held sentence cannot appear word-for-word under another index;
  * ids missing from either reader (bdl has 1131 rows, rms 1132).

The remaining pool is shuffled with a fixed seed and cut 200/40, so the split is
reproducible and identical for both speakers.

    python -m exp_20_pybot_larynx.clone.build_bdl_rms_split
"""
from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parent.parent.parent
CACHE = Path(r"C:\Users\MECHREVO\.cache\huggingface\hub\datasets--MikhailT--cmu-arctic"
             r"\snapshots\b88ad416e092c4dfdffc6071f4b8e2d057a160f9\data")
OUT = REPO / "exp_20_pybot_larynx" / "samples" / "bdl_rms_bilingual"
SPEAKERS = ("bdl", "rms")
N_ENROLL, N_TEST = 200, 40
SEED = 20261128
EXCLUDED_IDX_MAX = 39  # set-a ids 0000..0039 inclusive


def arctic_index(filename: str) -> str:
    """Canonical sentence id, e.g. `bdl-a0001.wav` -> `a0001`.

    Arctic ships two prompt sets per reader (`a` = the 1132 classic prompts, `b` =
    the 539 extended ones) and each set numbers from 1, so the letter has to stay in
    the key. The repo's older `bdl_0000` ids only ever referred to set `a`.
    """
    stem = Path(filename).stem          # bdl-a0001
    return stem.split("-", 1)[1]        # a0001


def numeric_index(sid: str) -> int:
    return int(sid[1:]) - 1


def load_prompt_table():
    rows = {}
    for spk in SPEAKERS:
        p = next(CACHE.glob(f"{spk}-*.parquet"))
        table = pq.ParquetFile(p).read(columns=["file", "text"]).to_pylist()
        rows[spk] = {arctic_index(r["file"]): r["text"].strip() for r in table}
        print(f"{spk}: {len(table)} rows, index range {min(rows[spk])}..{max(rows[spk])}")
    return rows


def main():
    rows = load_prompt_table()
    common = sorted(set(rows["bdl"]) & set(rows["rms"]))
    print(f"common indices: {len(common)}")

    # Same index must carry the same prompt text; otherwise the pairing is broken.
    mismatched = [i for i in common if rows["bdl"][i] != rows["rms"][i]]
    print(f"index/text mismatches: {len(mismatched)}")
    if mismatched:
        print("  e.g.", mismatched[:5], [rows["bdl"][i] for i in mismatched[:2]])

    text_owners = {}
    for i in common:
        if rows["bdl"][i] != rows["rms"][i]:
            continue
        text_owners.setdefault(rows["bdl"][i], []).append(i)

    reasons = {"missing_in_one_reader": [], "text_mismatch": [], "legacy_block_a0001_a0040": [],
               "duplicate_prompt_text": []}
    all_idx = sorted(set(rows["bdl"]) | set(rows["rms"]))
    for i in all_idx:
        if i not in rows["bdl"] or i not in rows["rms"]:
            reasons["missing_in_one_reader"].append(i)
        elif rows["bdl"][i] != rows["rms"][i]:
            reasons["text_mismatch"].append(i)
        elif i.startswith("a") and numeric_index(i) <= EXCLUDED_IDX_MAX:
            reasons["legacy_block_a0001_a0040"].append(i)
        elif len(text_owners.get(rows["bdl"][i], [])) > 1:
            reasons["duplicate_prompt_text"].append(i)

    excluded = set().union(*reasons.values())
    pool = [i for i in all_idx if i not in excluded]
    print()
    for k, v in reasons.items():
        print(f"  excluded {k}: {len(v)}")
    print(f"usable pool: {len(pool)} (need {N_ENROLL + N_TEST})")
    if len(pool) < N_ENROLL + N_TEST:
        raise SystemExit("pool too small")

    import random
    rng = random.Random(SEED)
    shuffled = pool[:]
    rng.shuffle(shuffled)
    enroll = sorted(shuffled[:N_ENROLL])
    test = sorted(shuffled[N_ENROLL:N_ENROLL + N_TEST])

    assert not set(enroll) & set(test)
    assert set(enroll) | set(test) <= set(pool)

    out = {
        "schema": 1,
        "source": "hf:MikhailT/cmu-arctic",
        "speakers": list(SPEAKERS),
        "seed": SEED,
        "n_enroll": len(enroll),
        "n_test": len(test),
        "paired_by": "arctic prompt index (same words for both readers)",
        "exclusion_policy": {
            "legacy_block_a0001_a0040": "legacy/exp_v8_data corpus, Stage-9B held-out convention "
                                        "(bdl_0030..0039) and v9-v12 benchmark panels (bdl_0030, rms_0007) "
                                        "all draw on prompt set a, ids 0000..0039",
            "duplicate_prompt_text": "prompt text repeated under another index",
            "text_mismatch": "same index carries different words for the two readers",
            "missing_in_one_reader": "index absent from one reader",
        },
        "n_excluded": {k: len(v) for k, v in reasons.items()},
        "excluded_indices": {k: v for k, v in reasons.items()},
        "pool_size": len(pool),
        "enroll_indices": enroll,
        "test_indices": test,
        "enroll_texts": {str(i): rows["bdl"][i] for i in enroll},
        "test_texts": {str(i): rows["bdl"][i] for i in test},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "split.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf8")
    print()
    print(f"enroll {len(enroll)}: {enroll[:8]} ... {enroll[-4:]}")
    print(f"test   {len(test)}: {test}")
    print("written:", OUT / "split.json")


if __name__ == "__main__":
    main()
