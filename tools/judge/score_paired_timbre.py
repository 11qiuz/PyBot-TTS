"""Score a two-speaker timbre swap using independent real-voice references.

Run from the repo with python -m tools.judge.score_paired_timbre MANIFEST --out OUTPUT.
The manifest supplies baseline, enrollment_ids, references by speaker, and items.
Each reference has uid and wav. Each item adds speaker and variant. Relative paths
are resolved against the manifest. Optional text and enrollment_texts can identify
duplicate transcripts with different corpus IDs.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from .judge_cli import JudgeModels, _bootstrap_ci, _l2_norm, load_audio_16k_mono, normalize_for_cer


def _uid(value: str) -> str:
    result = value.strip().lower().removeprefix("arctic_")
    if not result:
        raise ValueError("Empty utterance ID")
    return result


def _text(value: str) -> str:
    return "".join(normalize_for_cer(value))


def _estimate(values) -> dict:
    vals = list(values)
    interval = _bootstrap_ci(vals)
    return {
        "n": len(vals),
        "mean": round(float(np.mean(vals)), 6),
        "ci95": [round(v, 6) for v in interval],
    }


def _validate(doc: dict, baseline: str) -> None:
    references = doc["references"]
    if len(references) != 2 or not all(references.values()):
        raise ValueError("Expected independent references for exactly two speakers")
    enrollment = {_uid(value) for value in doc["enrollment_ids"]}
    if not enrollment:
        raise ValueError("Supply IDs of all enrollment utterances")
    ref_ids = {_uid(row["uid"]) for rows in references.values() for row in rows}
    test_ids = {_uid(row["uid"]) for row in doc["items"]}
    partitions = {"enrollment": enrollment, "references": ref_ids, "test": test_ids}
    ref_texts = {_text(row.get("text", "")) for rows in references.values() for row in rows}
    test_texts = {_text(row.get("text", "")) for row in doc["items"]}
    text_partitions = {
        "enrollment": {_text(t) for t in doc.get("enrollment_texts", [])},
        "references": ref_texts,
        "test": test_texts,
    }
    for left, right in (("enrollment", "references"), ("references", "test"), ("enrollment", "test")):
        ids = partitions[left] & partitions[right]
        texts = (text_partitions[left] & text_partitions[right]) - {""}
        if ids or texts:
            raise ValueError(f"Overlap between {left} and {right}: {sorted(ids)} {sorted(texts)}")
    for speaker, rows in references.items():
        if len({_uid(row["uid"]) for row in rows}) != len(rows):
            raise ValueError(f"Duplicate reference for {speaker}")
    paired = defaultdict(set)
    for item in doc["items"]:
        key = item["variant"], _uid(item["uid"])
        speaker = item["speaker"]
        if speaker not in references or speaker in paired[key]:
            raise ValueError(f"Unexpected or duplicate target for {key}: {speaker}")
        paired[key].add(speaker)
    if baseline not in {variant for variant, _ in paired}:
        raise ValueError(f"Missing baseline variant {baseline}")
    for key, targets in paired.items():
        if targets != references.keys():
            raise ValueError(f"Incomplete speaker swap: {key}")


def score_manifest(path: Path, baseline: str | None = None) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    baseline = baseline or doc["baseline"]
    _validate(doc, baseline)
    model = JudgeModels(load_asr=False)

    @lru_cache(maxsize=None)
    def embedding(wav: Path) -> np.ndarray:
        value = model.embed(load_audio_16k_mono(wav))
        if not np.all(np.isfinite(value)):
            raise ValueError(f"Non-finite embedding: {wav}")
        return value

    references = doc["references"]
    speakers = sorted(references)
    centers = {}
    reference_paths = set()
    for speaker, reference in references.items():
        paths = [(path.parent / row["wav"]).resolve() for row in reference]
        if reference_paths.intersection(paths) or len(set(paths)) != len(paths):
            raise ValueError("Reference audio must be unique")
        reference_paths.update(paths)
        centers[speaker] = _l2_norm(np.mean([embedding(wav) for wav in paths], axis=0))

    scores = defaultdict(dict)
    items = []
    for row in doc["items"]:
        wav = (path.parent / row["wav"]).resolve()
        if wav in reference_paths:
            raise ValueError(f"Item included in reference gallery: {wav}")
        target = row["speaker"]
        rival = next(s for s in speakers if s != target)
        emb = embedding(wav)
        own = float(emb @ centers[target])
        other = float(emb @ centers[rival])
        values = {"target_sim": own, "other_sim": other, "margin": own - other}
        key = (row["variant"], _uid(row["uid"]))
        scores[key][target] = values
        items.append({**row, **{k: round(v, 6) for k, v in values.items()}})

    by_variant = defaultdict(dict)
    for (variant, uid), targets in sorted(scores.items()):
        margins = [targets[s]["margin"] for s in speakers]
        # Positive when the timbre change moves the output toward the requested speaker.
        # This is the change in signed preference along the same two-centroid axis.
        by_variant[variant][uid] = {
            "target_sim": np.mean([targets[s]["target_sim"] for s in speakers]),
            "margin": np.mean(margins),
            "switch_margin": sum(margins),
            "both_identified": float(min(margins) > 0.0),
        }

    summaries = {}
    per_text = []
    for variant, rows in by_variant.items():
        uids = sorted(rows)
        ref_variant = doc.get("variant_baselines", {}).get(variant, baseline)
        if ref_variant not in by_variant:
            raise ValueError(f"Unknown comparison baseline {ref_variant}")
        base_rows = by_variant[ref_variant]
        shared = sorted(rows.keys() & base_rows.keys())
        if not shared:
            raise ValueError(f"No shared text with baseline {ref_variant}: {variant}")
        aggregate = {
            field: _estimate(rows[uid][field] for uid in uids)
            for field in rows[uids[0]]
        }
        aggregate["by_speaker"] = {}
        differences = {
            field: _estimate(rows[u][field] - base_rows[u][field] for u in shared)
            for field in rows[uids[0]]
        }
        differences["by_speaker"] = {}
        for speaker in speakers:
            aggregate["by_speaker"][speaker] = {}
            differences["by_speaker"][speaker] = {}
            for field in ("target_sim", "other_sim", "margin"):
                aggregate["by_speaker"][speaker][field] = _estimate(
                    scores[variant, u][speaker][field] for u in uids
                )
                differences["by_speaker"][speaker][field] = _estimate(
                    scores[variant, u][speaker][field] - scores[ref_variant, u][speaker][field]
                    for u in shared
                )
        aggregate["paired_delta"] = {"baseline": ref_variant, **differences}
        summaries[variant] = aggregate
        for uid, metrics in rows.items():
            per_text.append({"variant": variant, "uid": uid, **{k: round(float(v), 6) for k, v in metrics.items()}})
    return {
        "model": "speechbrain/spkrec-ecapa-voxceleb",
        "reference_counts": {s: len(references[s]) for s in speakers},
        "reference_center_cosine": round(float(centers[speakers[0]] @ centers[speakers[1]]), 6),
        "bootstrap": {"unit": "paired utterance", "resamples": 2000, "seed": 2026},
        "switch_margin_definition": "sum of the two target-minus-other margins for the same text",
        "variants": summaries,
        "paired_texts": per_text,
        "items": items,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--baseline", help="Default comparison variant (otherwise read from manifest)")
    args = parser.parse_args()
    result = score_manifest(args.manifest, args.baseline)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    for variant, summary in result["variants"].items():
        print(variant, "target", summary["target_sim"]["mean"], "margin", summary["margin"]["mean"],
              "swap", summary["switch_margin"]["mean"], "n", summary["switch_margin"]["n"])


if __name__ == "__main__":
    main()
