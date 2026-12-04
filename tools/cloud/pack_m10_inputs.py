#!/usr/bin/env python3
"""Package minimal ZH+EN M10 benchmark prompts and 24 kHz mono enrollment WAVs for Kaggle upload.

Reads ONLY frozen `exp_20_pybot_larynx/eval_sets/xling_v1.json` and
`exp_20_pybot_larynx/samples/paired_timbre/data/split.json`, resamples enrollment WAVs
to 24 kHz mono PCM_16, and writes a clean private Kaggle dataset bundle into
`D:/ZaWu/PyBotTTS/.cache/kaggle_upload/pybot-m10-eval-inputs/`.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
XLING_EVAL_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "xling_v1.json"
PAIRED_TIMBRE_SPLIT_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "paired_timbre" / "data" / "split.json"
PAIRED_TIMBRE_WAV_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "paired_timbre" / "data" / "wav"
DEFAULT_OUT_DIR = Path(r"D:\ZaWu\PyBotTTS\.cache\kaggle_upload\pybot-m10-eval-inputs")
TARGET_SR = 24000


def _resolve_repo_path(p: str) -> Path:
    cand = Path(p)
    return cand if cand.is_absolute() else (REPO_ROOT / cand)


def _resample_24k_mono(src: Path, dst: Path) -> float:
    wav, sr = sf.read(str(src), dtype="float64", always_2d=False)
    arr = np.asarray(wav, dtype=np.float64)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1)
    if int(sr) != TARGET_SR and arr.size > 0:
        frac = Fraction(TARGET_SR, int(sr)).limit_denominator(256)
        arr = resample_poly(arr, frac.numerator, frac.denominator)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 0.98:
        arr = arr * (0.98 / peak)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), np.asarray(arr, dtype=np.float32), TARGET_SR, subtype="PCM_16")
    return float(len(arr)) / float(TARGET_SR)


def pack_inputs(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    kaggle_username: str = "<KAGGLE_USERNAME>",
    include_sf_seam_refs: bool = False,
) -> dict[str, Any]:
    xling = json.loads(XLING_EVAL_JSON.read_text(encoding="utf-8"))
    split = json.loads(PAIRED_TIMBRE_SPLIT_JSON.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    refs_dir = out_dir / "refs"

    xling_targets_out: dict[str, Any] = {}
    xling_items: list[dict[str, Any]] = []
    copied_wavs: list[Path] = []
    total_dur_s = 0.0

    for spk in ("ascend_17", "ascend_2", "bdl", "rms", "sparkle"):
        t_obj = xling["targets"][spk]
        enroll_key = "enroll_zh" if "enroll_zh" in t_obj else ("enroll_en" if "enroll_en" in t_obj else "refs_zh")
        enroll_entries = []
        for idx, e in enumerate(t_obj[enroll_key]):
            src = _resolve_repo_path(str(e["wav"]))
            if not src.is_file():
                raise FileNotFoundError(f"Missing xling enrollment WAV for {spk}: {src}")
            eid = str(e.get("id") or f"{spk}_{idx:02d}")
            rel_dst = Path("refs") / "xling" / spk / f"{eid}.wav"
            dur_s = _resample_24k_mono(src, out_dir / rel_dst)
            total_dur_s += dur_s
            copied_wavs.append(out_dir / rel_dst)
            enroll_entries.append(
                {
                    "id": eid,
                    "wav": rel_dst.as_posix(),
                    "text": str(e.get("text", "")),
                    "lang": str(e.get("lang", t_obj.get("enroll_lang", "zh"))),
                    "duration_s": round(dur_s, 3),
                }
            )

        xling_targets_out[spk] = {
            "speaker_id": spk,
            "enroll_lang": str(t_obj.get("enroll_lang", "zh")),
            "enroll": enroll_entries,
        }
        for lang_key, lang in (("synth_texts_zh", "zh"), ("synth_texts_en", "en")):
            for it in t_obj.get(lang_key, []):
                xling_items.append(
                    {
                        "id": f"{spk}_{lang}_{it['id']}",
                        "speaker": spk,
                        "lang": lang,
                        "text_id": str(it["id"]),
                        "text": str(it["text"]),
                        "enroll_lang": str(t_obj.get("enroll_lang", "zh")),
                    }
                )

    if include_sf_seam_refs:
        sf_refs = []
        for idx, e in enumerate(xling.get("sf_seam", {}).get("real_refs", [])):
            src = _resolve_repo_path(str(e["wav"]))
            if not src.is_file():
                continue
            eid = str(e.get("id") or f"sf_{idx:02d}")
            rel_dst = Path("refs") / "sf_seam" / f"{eid}.wav"
            dur_s = _resample_24k_mono(src, out_dir / rel_dst)
            total_dur_s += dur_s
            copied_wavs.append(out_dir / rel_dst)
            sf_refs.append({"id": eid, "wav": rel_dst.as_posix(), "text": str(e.get("text", "")), "duration_s": round(dur_s, 3)})
        xling_targets_out["sf_seam"] = {"speaker_id": "sf_seam", "enroll_lang": "mixed", "enroll": sf_refs}

    # paired_timbre locked test (bdl, rms x 20 texts, 12 enrollment WAVs each)
    pt_enroll: dict[str, list[dict[str, Any]]] = {}
    for spk in split["speakers"]["test"]:
        rows = []
        for uid in split["ids"]["test_enroll"]:
            src = PAIRED_TIMBRE_WAV_DIR / spk / f"{uid}.wav"
            if not src.is_file():
                raise FileNotFoundError(f"Missing paired_timbre enrollment WAV: {src}")
            rel_dst = Path("refs") / "paired_timbre" / spk / f"{uid}.wav"
            dur_s = _resample_24k_mono(src, out_dir / rel_dst)
            total_dur_s += dur_s
            copied_wavs.append(out_dir / rel_dst)
            rows.append(
                {
                    "id": str(uid),
                    "wav": rel_dst.as_posix(),
                    "text": str(split["texts"].get(str(uid), "")),
                    "lang": "en",
                    "duration_s": round(dur_s, 3),
                }
            )
        pt_enroll[spk] = rows

    pt_items = [
        {"uid": str(uid), "text": str(split["texts"][str(uid)]), "lang": "en"}
        for uid in split["ids"]["test"]
    ]

    bundle = {
        "schema": "pybot_m10_eval_inputs_v1",
        "target_sr": TARGET_SR,
        "fixed_texts_zh": [
            {"id": f"fixed_zh_{i:02d}", "lang": "zh", "text": str(t)}
            for i, t in enumerate(xling["fixed_texts_zh"])
        ],
        "fixed_texts_en": [
            {"id": f"fixed_en_{i:02d}", "lang": "en", "text": str(t)}
            for i, t in enumerate(xling["fixed_texts_en"])
        ],
        "sf_seam_mixed": [
            {"id": str(it["id"]), "lang": str(it.get("lang", "mixed")), "text": str(it["text"])}
            for it in xling["sf_seam"]["texts"]
        ],
        "xling_targets": xling_targets_out,
        "xling_items": xling_items,
        "paired_timbre": {
            "version": str(split.get("version", "paired_timbre_arctic_v1")),
            "speakers": list(split["speakers"]["test"]),
            "enroll": pt_enroll,
            "test_items": pt_items,
        },
    }
    prompts_path = out_dir / "prompts_m10.json"
    prompts_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    uname = str(kaggle_username or "<KAGGLE_USERNAME>").strip()
    ds_meta = {
        "title": "PyBot-TTS M10 ZH+EN Eval Inputs",
        "id": f"{uname}/pybot-m10-eval-inputs",
        "licenses": [{"name": "other"}],
        "isPrivate": True,
    }
    meta_path = out_dir / "dataset-metadata.json"
    meta_path.write_text(json.dumps(ds_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    total_bytes = prompts_path.stat().st_size + meta_path.stat().st_size + sum(p.stat().st_size for p in copied_wavs)
    summary = {
        "out_dir": str(out_dir),
        "n_ref_wavs": len(copied_wavs),
        "total_ref_dur_s": round(total_dur_s, 2),
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 3),
        "n_xling_items": len(xling_items),
        "n_sf_seam": len(bundle["sf_seam_mixed"]),
        "n_fixed_zh": len(bundle["fixed_texts_zh"]),
        "n_fixed_en": len(bundle["fixed_texts_en"]),
        "n_paired_timbre_texts": len(pt_items),
        "dataset_id": ds_meta["id"],
    }
    print(f"[pack_m10_inputs] Packed {summary['n_ref_wavs']} refs ({summary['total_ref_dur_s']}s, {summary['total_mb']} MB) -> {out_dir}")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Package M10 Kaggle eval inputs (ZH+EN prompts & 24kHz refs)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--kaggle-username", type=str, default=os.environ.get("KAGGLE_USERNAME", "<KAGGLE_USERNAME>"))
    ap.add_argument("--include-sf-seam-refs", action="store_true")
    args = ap.parse_args(argv)
    pack_inputs(
        out_dir=args.out_dir,
        kaggle_username=args.kaggle_username,
        include_sf_seam_refs=bool(args.include_sf_seam_refs),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
