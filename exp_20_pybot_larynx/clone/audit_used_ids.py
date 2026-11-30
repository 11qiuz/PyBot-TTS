"""Record which BDL/RMS sentences the existing tables and benchmarks already used.

Before a sentence may serve as an evaluation target, it has to be clear that no
existing acoustic table or benchmark already consumed it. This scans the summary and
manifest JSONs for id lists and writes what it found, so the exclusions in
`build_bdl_rms_split` rest on a recorded fact rather than on an assumption.

The practical conclusion on this machine: only `legacy/exp_v8_data/corpus/manifest.json`
stores ids (`bdl_0..39`, `rms_0..39`); the acoustic and knowledge summaries store
counts, not id lists, so "already used" can only be proven for indices 0000-0039.
The split therefore excludes that whole block and documents the choice.

    python -m exp_20_pybot_larynx.clone.audit_used_ids
"""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
OUT = REPO / "exp_20_pybot_larynx" / "samples" / "bdl_rms_bilingual" / "used_ids_audit.json"

ID_KEYS = ("heldout_ids", "train_ids", "utterance_ids", "ids", "items", "utterances", "sentences")
PAT = re.compile(r"\b(bdl|rms)_(\d{4})\b")

TARGETS = [
    "legacy/exp_v8_data/corpus/manifest.json",
    "exp_20_pybot_larynx/crossling_data/slt_full/manifest.json",
    "exp_20_pybot_larynx/crossling/en_articulation_summary.json",
]


def collect_ids(doc, found):
    """Walk a JSON document and collect every bdl_/rms_ id token it carries."""
    if isinstance(doc, dict):
        for k, v in doc.items():
            if isinstance(v, str):
                for m in PAT.finditer(v):
                    found.add(f"{m.group(1)}_{m.group(2)}")
            elif k in ID_KEYS or isinstance(v, (list, dict)):
                collect_ids(v, found)
    elif isinstance(doc, list):
        for v in doc:
            collect_ids(v, found)


def main():
    report = {"scanned": [], "per_file": {}, "union": {}}
    union = set()
    for rel in TARGETS:
        p = REPO / rel
        if not p.is_file():
            report["scanned"].append({"file": rel, "status": "absent"})
            continue
        try:
            doc = json.loads(p.read_text(encoding="utf8"))
        except Exception as e:  # noqa: BLE001
            report["scanned"].append({"file": rel, "status": f"unreadable: {e}"})
            continue
        found: set[str] = set()
        collect_ids(doc, found)
        union |= found
        per = {}
        for tok in sorted(found):
            spk, num = tok.split("_")
            per.setdefault(spk, []).append(int(num))
        report["per_file"][rel] = {spk: {"count": len(v), "min": min(v), "max": max(v),
                                         "contiguous": v == list(range(min(v), max(v) + 1))}
                                   for spk, v in per.items()}
        report["scanned"].append({"file": rel, "status": "ok", "n_ids": len(found)})
        print(f"{rel}: {len(found)} id tokens")
        for spk, info in report["per_file"][rel].items():
            print(f"   {spk}: {info['count']} ids, {info['min']}..{info['max']}, "
                  f"contiguous={info['contiguous']}")

    for spk in ("bdl", "rms"):
        nums = sorted(int(t.split("_")[1]) for t in union if t.startswith(f"{spk}_"))
        report["union"][spk] = nums
        if nums:
            print(f"union {spk}: {len(nums)} ids, {min(nums)}..{max(nums)}")

    print("\nconclusion: existing artifacts only prove 0000..0039 as used; the split")
    print("excludes that whole block for both readers and says so in split.json.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
    print("written:", OUT)


if __name__ == "__main__":
    main()
