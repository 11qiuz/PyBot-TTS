"""Fetch CAiRE/ASCEND splits and export 24 kHz PCM16 bilingual ground-truth speakers."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.crossling.fetch_bilingual_corpus import (
    _active_rms_db,
    _decode_audio_field_to_24k,
)
from exp_v5_eval.metrics import check_wav_sanity, compute_f0_hnr_metrics
from exp_v8_data.fetch_corpus import _write_pcm16_wav

HF_CACHE_DIR = Path(r"D:\ZaWu\PyBotTTS\.cache\hf\hub")
ASCEND_DIR = EXP_DIR / "crossling_data" / "ascend"
XLING_DIR = ASCEND_DIR / "xling"
PARQUET_DIR = ASCEND_DIR / "parquet"


def download_ascend_parquets(cache_dir: Path = HF_CACHE_DIR) -> list[Path]:
    """Download all parquet files for CAiRE/ASCEND into D: cache + local symlink/copy."""
    os.environ.setdefault("HF_HOME", str(cache_dir.parent))
    from huggingface_hub import HfApi, hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    files = api.list_repo_files("CAiRE/ASCEND", repo_type="dataset")
    pq_files = sorted(f for f in files if f.endswith(".parquet"))
    if not pq_files:
        raise RuntimeError(f"No parquet files found in CAiRE/ASCEND: {files}")
    out_paths: list[Path] = []
    for rel in pq_files:
        local = Path(
            hf_hub_download(
                "CAiRE/ASCEND",
                rel,
                repo_type="dataset",
                cache_dir=str(cache_dir),
            )
        )
        dst = PARQUET_DIR / Path(rel).name
        if not dst.exists() or dst.stat().st_size != local.stat().st_size:
            shutil.copy2(local, dst)
        out_paths.append(dst)
    return out_paths


def _clean_text_ok(txt: str, lang: str) -> bool:
    s = txt.strip()
    if not s:
        return False
    if "[" in s or "]" in s or "<" in s or ">" in s:
        return False
    if lang == "zh":
        # Pure-zh: must have Chinese characters and no multi-letter English runs
        return bool(re.search(r"[\u4e00-\u9fff]", s)) and not bool(re.search(r"[A-Za-z]{2,}", s))
    if lang == "en":
        # Pure-en: must have English words and no CJK characters
        return bool(re.search(r"[A-Za-z]{2,}", s)) and not bool(re.search(r"[\u4e00-\u9fff]", s))
    return True


def build_ascend_xling(
    *,
    min_zh_s: float = 40.0,
    min_en_utts: int = 15,
    min_dur_s: float = 1.5,
    max_dur_s: float = 10.0,
    min_hnr_db: float = 8.5,
    force_download: bool = False,
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    if force_download or not list(PARQUET_DIR.glob("*.parquet")):
        pq_paths = download_ascend_parquets()
    else:
        pq_paths = sorted(PARQUET_DIR.glob("*.parquet"))

    rows: list[dict[str, Any]] = []
    for p in pq_paths:
        split_name = p.stem.split("-")[0]
        tbl = pq.read_table(p).to_pylist()
        for r in tbl:
            r["_split"] = split_name
            rows.append(r)

    if not rows:
        raise RuntimeError("CAiRE/ASCEND parquet tables are empty.")

    sample_keys = sorted(rows[0].keys())
    print(f"[ascend] Loaded {len(rows)} rows from {len(pq_paths)} parquets; columns={sample_keys}")

    by_spk_lang: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        lang = str(r.get("language", "")).strip().lower()
        if lang not in ("zh", "en", "mixed"):
            continue
        spk = str(r.get("original_speaker_id", "")).strip()
        if not spk:
            continue
        dur = float(r.get("duration", 0.0) or 0.0)
        if not (min_dur_s <= dur <= max_dur_s):
            continue
        txt = str(r.get("transcription", "")).strip()
        if not _clean_text_ok(txt, lang):
            continue
        by_spk_lang[(spk, lang)].append(r)

    all_spks = sorted({spk for spk, _ in by_spk_lang}, key=lambda s: (len(s), s))
    qualifying: list[dict[str, Any]] = []
    for spk in all_spks:
        zh_rows = by_spk_lang[(spk, "zh")]
        en_rows = by_spk_lang[(spk, "en")]
        zh_dur = sum(float(r["duration"]) for r in zh_rows)
        if zh_dur >= min_zh_s and len(en_rows) >= min_en_utts:
            qualifying.append(
                {
                    "speaker_id": spk,
                    "n_zh_raw": len(zh_rows),
                    "zh_dur_raw": round(zh_dur, 2),
                    "n_en_raw": len(en_rows),
                }
            )

    print(f"[ascend] Pre-filter qualifying speakers ({len(qualifying)}): {qualifying}")
    if not qualifying:
        raise RuntimeError("No ASCEND speakers satisfy raw pure-zh >= 40s and pure-en >= 15 utts.")

    # Decode and validate candidate speakers (prefer spk 17 + opposite gender)
    # Sort spk "17" first, then by min(zh_dur, en_count) descending.
    qualifying.sort(key=lambda d: (0 if d["speaker_id"] == "17" else 1, -min(d["n_en_raw"], int(d["zh_dur_raw"]))))

    validated: list[dict[str, Any]] = []
    for cand in qualifying:
        spk = cand["speaker_id"]
        clean_zh: list[tuple[dict[str, Any], np.ndarray, dict[str, Any]]] = []
        clean_en: list[tuple[dict[str, Any], np.ndarray, dict[str, Any]]] = []

        for lang, bucket in (("zh", clean_zh), ("en", clean_en)):
            cands = sorted(by_spk_lang[(spk, lang)], key=lambda r: (str(r.get("_split", "")), str(r.get("id", ""))))
            for r in cands:
                x24, _ = _decode_audio_field_to_24k(r["audio"])
                dur = len(x24) / float(SR)
                if dur < min_dur_s:
                    continue
                san = check_wav_sanity(x24, SR, expected_sr=SR, min_duration_s=1.0)
                if not san.get("ok", False):
                    continue
                m = compute_f0_hnr_metrics(x24, sr=SR)
                if not m or m.get("hnr_db_median") is None or m.get("f0_median_hz") is None:
                    continue
                if float(m["hnr_db_median"]) < min_hnr_db:
                    continue
                bucket.append((r, x24, m))

        zh_dur_clean = sum(len(x) / float(SR) for _, x, _ in clean_zh)
        if zh_dur_clean < min_zh_s or len(clean_en) < min_en_utts:
            print(f"[ascend] spk {spk} failed clean check: zh={zh_dur_clean:.1f}s ({len(clean_zh)}), en={len(clean_en)}")
            continue

        all_f0 = [float(m["f0_median_hz"]) for _, _, m in (clean_zh + clean_en)]
        med_f0 = float(np.median(all_f0))
        gender_hint = "female" if med_f0 >= 165.0 else "male"
        validated.append(
            {
                "speaker_id": spk,
                "gender_hint": gender_hint,
                "f0_median_hz": round(med_f0, 2),
                "zh_dur_s": round(zh_dur_clean, 2),
                "n_zh": len(clean_zh),
                "n_en": len(clean_en),
                "clean_zh": clean_zh,
                "clean_en": clean_en,
            }
        )
        print(f"[ascend] spk {spk} OK: gender~{gender_hint} f0={med_f0:.1f}Hz zh={zh_dur_clean:.1f}s({len(clean_zh)}) en={len(clean_en)}")
        # Stop early once we have both a male and a female (including 17 if qualifying)
        genders = {v["gender_hint"] for v in validated}
        has_17 = any(v["speaker_id"] == "17" for v in validated)
        if len(validated) >= 2 and len(genders) >= 2 and (has_17 or cand["speaker_id"] != "17"):
            break

    if len(validated) < 2:
        raise RuntimeError(f"Only found {len(validated)} clean qualifying speakers; need 2.")

    # Select 2 speakers: include 17 if valid, plus opposite gender if available
    chosen: list[dict[str, Any]] = []
    spk17 = [v for v in validated if v["speaker_id"] == "17"]
    if spk17:
        chosen.append(spk17[0])
        opp = [v for v in validated if v["speaker_id"] != "17" and v["gender_hint"] != spk17[0]["gender_hint"]]
        chosen.append(opp[0] if opp else [v for v in validated if v["speaker_id"] != "17"][0])
    else:
        chosen.append(validated[0])
        opp = [v for v in validated[1:] if v["gender_hint"] != validated[0]["gender_hint"]]
        chosen.append(opp[0] if opp else validated[1])

    XLING_DIR.mkdir(parents=True, exist_ok=True)
    summary_speakers: list[dict[str, Any]] = []
    for spk_info in chosen:
        spk = spk_info["speaker_id"]
        spk_dir = XLING_DIR / f"spk_{spk}"
        spk_dir.mkdir(parents=True, exist_ok=True)
        clips_meta: list[dict[str, Any]] = []
        for lang, bucket in (("zh", spk_info["clean_zh"]), ("en", spk_info["clean_en"])):
            for idx, (r, x24, m) in enumerate(bucket):
                uid = str(r.get("id", f"{idx:05d}"))
                split = str(r.get("_split", ""))
                fname = f"ascend_spk{spk}_{lang}_{split}_{uid}.wav"
                wpath = spk_dir / fname
                _write_pcm16_wav(wpath, x24, sr=SR)
                clips_meta.append(
                    {
                        "id": f"{split}_{uid}",
                        "speaker_id": spk,
                        "split": split,
                        "language": lang,
                        "text": str(r["transcription"]).strip(),
                        "duration_s": round(len(x24) / float(SR), 3),
                        "f0_median_hz": round(float(m["f0_median_hz"]), 2),
                        "hnr_db": round(float(m["hnr_db_median"]), 2),
                        "rms_dbfs": round(_active_rms_db(x24), 2),
                        "wav": str(wpath.relative_to(EXP_DIR.parent)).replace("\\", "/"),
                    }
                )
        meta_doc = {
            "schema": 1,
            "source": "hf:CAiRE/ASCEND",
            "speaker_id": spk,
            "gender_hint": spk_info["gender_hint"],
            "f0_median_hz": spk_info["f0_median_hz"],
            "n_zh": spk_info["n_zh"],
            "zh_dur_s": spk_info["zh_dur_s"],
            "n_en": spk_info["n_en"],
            "clips": clips_meta,
        }
        (spk_dir / "metadata.json").write_text(
            json.dumps(meta_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        summary_speakers.append(
            {k: v for k, v in meta_doc.items() if k != "clips"} | {"dir": str(spk_dir)}
        )

    out_summary = {"schema": 1, "speakers": summary_speakers}
    (XLING_DIR / "summary.json").write_text(
        json.dumps(out_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return out_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch CAiRE/ASCEND and export 24kHz bilingual ground truth")
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args(argv)
    summary = build_ascend_xling(force_download=bool(args.force_download))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
