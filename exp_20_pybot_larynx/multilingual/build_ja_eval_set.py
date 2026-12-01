#!/usr/bin/env python3
"""Freeze zero-leakage `eval_sets/ja_v1.json` and export 24 kHz WAVs for held-out eval."""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import resample_poly
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_ROOT = Path(r"D:\ZaWu\PyBotTTS\.cache\ja_corpora")
XLING_V1_PATH = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "xling_v1.json"
DEFAULT_OUT_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "ja_v1.json"

TARGET_SR = 24000
_STYLE_PREF = {
    "sad": 0,
    "happy": 1,
    "surprise": 2,
    "disgust": 3,
    "fear": 4,
    "anger": 5,
}

FIXED_XLING_JA_TEXTS: list[str] = [
    "今日はいい天気ですね。",
    "雨が降ってきました。",
    "命を大切にしてください。",
    "新しい本を買いました。",
    "桜の花が咲いています。",
    "すき焼きを食べましょう。",
    "図書館で静かに勉強します。",
    "ちょっと待ってくださいね。",
    "さっき学校へ行きました。",
    "東京から大阪まで新幹線で行きます。",
    "お父さんは毎日コーヒーを飲みます。",
    "明日の会議は何時からですか？",
    "この電車は渋谷に止まりますか？",
    "どうぞよろしくお願いします。",
    "昨日はありがとうございました。",
]

FIXED_SF_JA_SEAM_TEXTS: list[str] = [
    "今天去東京駅坐新干线。",
    "她说ありがとう然后转身离开了。",
    "这首歌的メロディ非常温柔。",
    "我在カフェ点了一杯热拿铁。",
    "周末想和朋友一起去看さくら。",
    "请帮我查一下明天的天気予報。",
    "刚才路过コンビニ顺便买了点心。",
    "这部アニメ的配乐让人印象深刻。",
    "老师说[ja]おはようございます[/ja]，大家立刻坐好了。",
    "他在信的最后写了[ja]また会いましょう[/ja]。",
    "门口的牌子上写着[ja]本日休業[/ja]四个大字。",
    "她笑着回答[ja]大丈夫ですよ[/ja]，别担心。",
    "活动开场时主持人用日语说了[ja]ようこそ東京へ[/ja]。",
    "电脑屏幕上突然弹出[ja]接続が完了しました[/ja]的提示。",
    "节目结束前他向观众鞠躬说[ja]本当にありがとうございました[/ja]。",
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _sha256_texts(items: list[str]) -> str:
    return _sha256_bytes("\n".join(items).encode("utf-8"))


def _decode_resample_24k(wav_bytes: bytes) -> tuple[np.ndarray, float, float]:
    x, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    if int(sr) != TARGET_SR:
        frac = Fraction(TARGET_SR, int(sr)).limit_denominator(100)
        x = resample_poly(x.astype(np.float64), frac.numerator, frac.denominator).astype(np.float32)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 0.98:
        x = (x * (0.98 / peak)).astype(np.float32)
        peak = 0.98
    rms = float(np.sqrt(np.mean(np.square(x.astype(np.float64))))) if x.size else 0.0
    return x, rms, peak


def _save_wav_24k(path: Path, x: np.ndarray) -> tuple[float, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, TARGET_SR, subtype="PCM_16")
    dur = float(len(x)) / float(TARGET_SR)
    return round(dur, 3), _sha256_file(path)


def _build_jsut_heldout(cache_root: Path, eval_wav_dir: Path) -> tuple[list[str], list[dict[str, Any]], int]:
    excluded_ids = [f"BASIC5000_{i:04d}" for i in range(4901, 5001)]
    excluded_set = set(excluded_ids)
    keep_ids = {f"BASIC5000_{i:04d}" for i in range(4901, 5001, 2)}  # 50 evenly spaced

    jsut_dir = cache_root / "jsut_parquet"
    lab_dir = cache_root / "jsut_lab"
    matched_total = 0
    rows_by_id: dict[str, dict[str, Any]] = {}

    for p in sorted(jsut_dir.glob("*.parquet")):
        tbl = pq.read_table(p, columns=["audio", "transcription"])
        audios = tbl["audio"].to_pylist()
        texts = tbl["transcription"].to_pylist()
        for audio, text in zip(audios, texts):
            ap = str((audio or {}).get("path") or "")
            m = re.search(r"(BASIC5000_\d{4})", ap)
            if not m:
                continue
            uid = m.group(1)
            if (lab_dir / f"{uid}.lab").is_file():
                matched_total += 1
            if uid in keep_ids:
                x, _rms, _peak = _decode_resample_24k(audio["bytes"])
                wav_path = eval_wav_dir / "jsut" / f"{uid}.wav"
                dur_s, sha = _save_wav_24k(wav_path, x)
                rows_by_id[uid] = {
                    "id": uid,
                    "text": str(text).strip(),
                    "ref_wav": str(wav_path),
                    "duration_s": dur_s,
                    "sha256": sha,
                }

    if matched_total < 4900:
        raise AssertionError(f"Expected >= 4900 JSUT rows paired to .lab files, got {matched_total}")
    jsut_heldout = [rows_by_id[k] for k in sorted(rows_by_id.keys())]
    if len(jsut_heldout) != 50:
        raise AssertionError(f"Expected 50 jsut_heldout items, got {len(jsut_heldout)}")
    for item in jsut_heldout:
        if item["id"] not in excluded_set:
            raise AssertionError(f"jsut_heldout id {item['id']} missing from excluded_train_ids")
    return excluded_ids, jsut_heldout, matched_total


def _build_multi_ja_targets(
    cache_root: Path,
    eval_wav_dir: Path,
    jsut_heldout: list[dict[str, Any]],
) -> dict[str, Any]:
    jvnv_dir = cache_root / "multi_ja_parquet"
    candidates: dict[str, list[dict[str, Any]]] = {spk: [] for spk in ("F1", "F2", "M1", "M2")}

    for p in sorted(jvnv_dir.glob("*.parquet")):
        tbl = pq.read_table(p, columns=["audio", "speaker_id", "style", "session"])
        for audio, spk, sty, ses in zip(
            tbl["audio"].to_pylist(),
            tbl["speaker_id"].to_pylist(),
            tbl["style"].to_pylist(),
            tbl["session"].to_pylist(),
        ):
            spk_s = str(spk)
            if spk_s not in candidates or str(ses) != "regular":
                continue
            wav_bytes = (audio or {}).get("bytes")
            if not wav_bytes:
                continue
            x, rms, peak = _decode_resample_24k(wav_bytes)
            dur = float(len(x)) / float(TARGET_SR)
            if not (2.0 <= dur <= 9.0) or rms < 0.015 or peak > 0.99:
                continue
            ap = str((audio or {}).get("path") or "")
            stem = Path(ap).stem if ap else f"{spk_s}_{sty}_{len(candidates[spk_s]):04d}"
            candidates[spk_s].append(
                {
                    "id": stem,
                    "style": str(sty),
                    "session": str(ses),
                    "duration_s": dur,
                    "rms": rms,
                    "wav_24k": x,
                }
            )

    test_sentences = [{"id": it["id"], "text": it["text"]} for it in jsut_heldout[:15]]
    targets: dict[str, Any] = {}
    for spk in ("F1", "F2", "M1", "M2"):
        pool = candidates[spk]
        if len(pool) < 22:
            raise AssertionError(f"JVNV speaker {spk} only has {len(pool)} clean regular clips (need >= 22)")
        # Sort by style calm preference then deterministic id, then evenly interleave enroll vs ref_test
        pool.sort(key=lambda r: (_STYLE_PREF.get(r["style"], 9), r["id"]))
        top = pool[:32]
        enroll_picks: list[dict[str, Any]] = []
        enroll_dur = 0.0
        ref_test_picks: list[dict[str, Any]] = []
        for idx, row in enumerate(top):
            if idx % 2 == 0 and len(enroll_picks) < 10 and enroll_dur < 52.0:
                enroll_picks.append(row)
                enroll_dur += row["duration_s"]
            elif len(ref_test_picks) < 14:
                ref_test_picks.append(row)
        # Top up enroll if < 35s
        for row in top:
            if row in enroll_picks or row in ref_test_picks:
                continue
            if enroll_dur < 35.0 and len(enroll_picks) < 12:
                enroll_picks.append(row)
                enroll_dur += row["duration_s"]

        enroll_ids = {r["id"] for r in enroll_picks}
        ref_ids = {r["id"] for r in ref_test_picks}
        if enroll_ids & ref_ids:
            raise AssertionError(f"Overlap between enroll and ref_test for {spk}")

        enroll_meta = []
        for row in enroll_picks:
            out_wav = eval_wav_dir / "jvnv" / spk / "enroll" / f"{row['id']}.wav"
            dur_s, sha = _save_wav_24k(out_wav, row["wav_24k"])
            enroll_meta.append(
                {
                    "id": row["id"],
                    "wav": str(out_wav),
                    "style": row["style"],
                    "duration_s": dur_s,
                    "sha256": sha,
                }
            )

        ref_meta = []
        for row in ref_test_picks:
            out_wav = eval_wav_dir / "jvnv" / spk / "ref_test" / f"{row['id']}.wav"
            dur_s, sha = _save_wav_24k(out_wav, row["wav_24k"])
            ref_meta.append(
                {
                    "id": row["id"],
                    "wav": str(out_wav),
                    "style": row["style"],
                    "duration_s": dur_s,
                    "sha256": sha,
                }
            )

        targets[spk] = {
            "speaker_id": spk,
            "gender": "female" if spk.startswith("F") else "male",
            "enroll_lang": "ja",
            "enroll_dur_s": round(sum(r["duration_s"] for r in enroll_meta), 3),
            "enroll_wavs": enroll_meta,
            "ref_test_wavs": ref_meta,
            "test_sentences": test_sentences,
        }
        print(
            f"[multi_ja] {spk} ({targets[spk]['gender']}): enroll={len(enroll_meta)} "
            f"({targets[spk]['enroll_dur_s']:.1f}s), ref_test={len(ref_meta)}",
            flush=True,
        )
    return targets


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    cache_root: Path = args.cache_root
    eval_wav_dir = cache_root / "eval_wavs"

    excluded_ids, jsut_heldout, matched_total = _build_jsut_heldout(cache_root, eval_wav_dir)
    print(f"[jsut] matched_to_lab={matched_total}/5000 ({matched_total / 50.0:.2f}%), heldout={len(jsut_heldout)}", flush=True)

    multi_ja = _build_multi_ja_targets(cache_root, eval_wav_dir, jsut_heldout)

    xling_v1 = json.loads(XLING_V1_PATH.read_text(encoding="utf-8"))
    sparkle_refs_zh = xling_v1["targets"]["sparkle"]["refs_zh"]
    for ref in sparkle_refs_zh:
        p = REPO_ROOT / ref["wav"]
        if not p.is_file():
            raise FileNotFoundError(f"Missing sparkle ref wav: {p}")

    payload = {
        "schema": 1,
        "name": "ja_v1",
        "seed": 2026,
        "jsut_lab_matched_count": matched_total,
        "excluded_train_ids": excluded_ids,
        "text_list_hashes": {
            "xling_zh_to_ja_sha256": _sha256_texts(FIXED_XLING_JA_TEXTS),
            "sf_ja_seam_sha256": _sha256_texts(FIXED_SF_JA_SEAM_TEXTS),
        },
        "jsut_heldout": jsut_heldout,
        "multi_ja_targets": multi_ja,
        "xling_zh_to_ja": {
            "speaker_id": "sparkle",
            "enroll_lang": "zh",
            "enroll_wavs": sparkle_refs_zh,
            "texts_ja": FIXED_XLING_JA_TEXTS,
        },
        "sf_ja_seam": {
            "speaker_id": "sparkle_or_sf",
            "texts_zh_ja": FIXED_SF_JA_SEAM_TEXTS,
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    text_out = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    args.out_json.write_text(text_out, encoding="utf-8")
    digest = _sha256_bytes(text_out.encode("utf-8"))
    print(f"[frozen] {args.out_json} (SHA-256: {digest})", flush=True)


if __name__ == "__main__":
    main()
