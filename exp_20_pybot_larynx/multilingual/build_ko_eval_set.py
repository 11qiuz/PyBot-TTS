#!/usr/bin/env python3
"""Freeze zero-leakage `eval_sets/ko_v1.json` and export 24 kHz WAVs for held-out eval."""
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
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.judge.seam_metrics import _estimate_window_f0_hz  # noqa: E402

CACHE_ROOT = Path(r"D:\ZaWu\PyBotTTS\.cache\ko_corpora")
XLING_V1_PATH = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "xling_v1.json"
DEFAULT_OUT_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "ko_v1.json"

TARGET_SR = 24000

FIXED_XLING_KO_TEXTS: list[str] = [
    "오늘 날씨가 정말 좋네요.",
    "비가 조금씩 내리기 시작했어요.",
    "새로 산 책이 아주 재미있어요.",
    "봄에는 벚꽃이 예쁘게 핍니다.",
    "도서관에서 조용히 공부해요.",
    "잠시만 기다려 주세요.",
    "아침에 일찍 학교에 갔어요.",
    "서울에서 부산까지 기차로 가요.",
    "어머니는 매일 따뜻한 차를 마십니다.",
    "내일 회의는 몇 시에 시작하나요?",
    "이 지하철은 강남역에 서나요?",
    "앞으로도 잘 부탁드립니다.",
    "어제는 정말 감사했습니다.",
    "주말에 친구와 함께 영화를 보려고 해요.",
    "건강을 항상 소중히 챙기세요.",
]

FIXED_SF_KO_SEAM_TEXTS: list[str] = [
    "今天去서울역坐地铁真方便。",
    "她笑着说了声감사합니다然后离开了。",
    "这首배경음악的旋律非常温柔。",
    "我在카페点了一杯热美式。",
    "周末想和朋友一起去看벚꽃。",
    "请帮我查一下明天的일기예보。",
    "刚才路过편의점顺便买了点心。",
    "这部드라마的配乐让人印象深刻。",
    "老师说[ko]안녕하세요[/ko]，大家立刻安静下来。",
    "他在信的最后写了[ko]다음에 또 만나요[/ko]。",
    "门口的牌子上写着[ko]오늘 휴무[/ko]几个大字。",
    "她温柔地回答[ko]괜찮아요[/ko]，让我们别担心。",
    "活动开场时主持人用韩语说了[ko]환영합니다[/ko]。",
    "电脑屏幕上突然弹出[ko]연결이 완료되었습니다[/ko]的提示。",
    "节目结束前他向观众鞠躬说[ko]정말 고맙습니다[/ko]。",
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


def _estimate_clip_f0_hz(x_24k: np.ndarray) -> float:
    win_n = int(0.040 * TARGET_SR)
    if len(x_24k) < win_n:
        return 0.0
    starts = np.linspace(0, len(x_24k) - win_n, num=min(12, max(1, len(x_24k) // win_n)), dtype=int)
    vals: list[float] = []
    for s in starts:
        f0 = _estimate_window_f0_hz(x_24k[s : s + win_n], TARGET_SR, fmin=70.0, fmax=420.0, voicing_thresh=0.45)
        if np.isfinite(f0) and 70.0 <= f0 <= 420.0:
            vals.append(float(f0))
    return float(np.median(vals)) if vals else 0.0


def _shard_tag(path: Path) -> str:
    m = re.search(r"(\d+)$", path.stem)
    return m.group(1) if m else path.stem


def _build_kss_heldout(cache_root: Path, eval_wav_dir: Path) -> tuple[list[str], list[dict[str, Any]], int]:
    kss_dir = cache_root / "kss_parquet"
    shards = sorted(kss_dir.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No KSS parquet files in {kss_dir}")

    tail_shard = shards[-1]
    tail_tag = _shard_tag(tail_shard)
    total_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in shards)

    tbl = pq.read_table(tail_shard, columns=["audio", "original_script", "expanded_script"])
    n_tail = tbl.num_rows
    if n_tail < 100:
        raise AssertionError(f"Expected >= 100 rows in tail shard {tail_shard.name}, got {n_tail}")

    start_row = n_tail - 100
    excluded_ids = [f"KSS_{tail_tag}_{i:04d}" for i in range(start_row, n_tail)]
    keep_indices = set(range(start_row, n_tail, 2))  # 50 evenly spaced

    audios = tbl["audio"].to_pylist()
    orig_texts = tbl["original_script"].to_pylist()
    exp_texts = tbl["expanded_script"].to_pylist()

    js_heldout: list[dict[str, Any]] = []
    for idx in sorted(keep_indices):
        uid = f"KSS_{tail_tag}_{idx:04d}"
        x, _rms, _peak = _decode_resample_24k(audios[idx]["bytes"])
        wav_path = eval_wav_dir / "kss" / f"{uid}.wav"
        dur_s, sha = _save_wav_24k(wav_path, x)
        js_heldout.append(
            {
                "id": uid,
                "text": str(orig_texts[idx] or "").strip(),
                "expanded_text": str(exp_texts[idx] or orig_texts[idx] or "").strip(),
                "ref_wav": str(wav_path),
                "duration_s": dur_s,
                "sha256": sha,
            }
        )

    if len(js_heldout) != 50 or len(excluded_ids) != 100:
        raise AssertionError(f"Expected 50 heldout / 100 excluded, got {len(js_heldout)} / {len(excluded_ids)}")
    return excluded_ids, js_heldout, total_rows


def _build_multi_ko_targets(
    cache_root: Path,
    eval_wav_dir: Path,
    kss_heldout: list[dict[str, Any]],
) -> dict[str, Any]:
    zeroth_dir = cache_root / "zeroth_test_parquet"
    shards = sorted(zeroth_dir.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No Zeroth parquet files in {zeroth_dir}")

    by_spk: dict[str, list[dict[str, Any]]] = {}
    for p in shards:
        tbl = pq.read_table(p, columns=["id", "speaker_id", "audio", "text"])
        for uid, spk, audio, txt in zip(
            tbl["id"].to_pylist(),
            tbl["speaker_id"].to_pylist(),
            tbl["audio"].to_pylist(),
            tbl["text"].to_pylist(),
        ):
            wav_bytes = (audio or {}).get("bytes")
            if not wav_bytes:
                continue
            x, rms, peak = _decode_resample_24k(wav_bytes)
            dur = float(len(x)) / float(TARGET_SR)
            if not (1.8 <= dur <= 14.0) or rms < 0.012 or peak > 0.99:
                continue
            spk_s = str(spk)
            f0_med = _estimate_clip_f0_hz(x)
            by_spk.setdefault(spk_s, []).append(
                {
                    "id": str(uid),
                    "text": str(txt or "").strip(),
                    "duration_s": dur,
                    "rms": rms,
                    "f0_med": f0_med,
                    "wav_24k": x,
                }
            )

    eligible: list[tuple[str, str, float, list[dict[str, Any]]]] = []
    for spk_s, pool in sorted(by_spk.items()):
        if len(pool) < 22:
            continue
        f0s = [r["f0_med"] for r in pool if r["f0_med"] > 50.0]
        spk_f0 = float(np.median(f0s)) if f0s else 180.0
        gender = "male" if spk_f0 < 165.0 else "female"
        eligible.append((spk_s, gender, spk_f0, pool))

    females = sorted([x for x in eligible if x[1] == "female"], key=lambda r: -len(r[3]))
    males = sorted([x for x in eligible if x[1] == "male"], key=lambda r: -len(r[3]))
    chosen = females[:2] + males[:2]
    if len(chosen) < 4:
        used_spks = {c[0] for c in chosen}
        rem = sorted([x for x in eligible if x[0] not in used_spks], key=lambda r: -len(r[3]))
        chosen.extend(rem[: 4 - len(chosen)])
    if len(chosen) < 4:
        raise AssertionError(f"Need 4 Zeroth speakers with >= 22 clean clips, found {len(chosen)}")

    test_sentences = [{"id": it["id"], "text": it["text"]} for it in kss_heldout[:15]]
    targets: dict[str, Any] = {}
    for spk_s, gender, spk_f0, pool in chosen:
        pool.sort(key=lambda r: (abs(r["duration_s"] - 4.5), r["id"]))
        top = pool[:30]
        enroll_picks: list[dict[str, Any]] = []
        ref_test_picks: list[dict[str, Any]] = []
        enroll_dur = 0.0
        for idx, row in enumerate(top):
            if idx % 2 == 0 and len(enroll_picks) < 10 and enroll_dur < 52.0:
                enroll_picks.append(row)
                enroll_dur += row["duration_s"]
            elif len(ref_test_picks) < 14:
                ref_test_picks.append(row)
        for row in top:
            if row in enroll_picks or row in ref_test_picks:
                continue
            if enroll_dur < 35.0 and len(enroll_picks) < 12:
                enroll_picks.append(row)
                enroll_dur += row["duration_s"]

        if {r["id"] for r in enroll_picks} & {r["id"] for r in ref_test_picks}:
            raise AssertionError(f"Overlap between enroll and ref_test for {spk_s}")

        enroll_meta = []
        for row in enroll_picks:
            out_wav = eval_wav_dir / "zeroth" / spk_s / "enroll" / f"{row['id']}.wav"
            dur_s, sha = _save_wav_24k(out_wav, row["wav_24k"])
            enroll_meta.append(
                {
                    "id": row["id"],
                    "wav": str(out_wav),
                    "text": row["text"],
                    "duration_s": dur_s,
                    "sha256": sha,
                }
            )

        ref_meta = []
        for row in ref_test_picks:
            out_wav = eval_wav_dir / "zeroth" / spk_s / "ref_test" / f"{row['id']}.wav"
            dur_s, sha = _save_wav_24k(out_wav, row["wav_24k"])
            ref_meta.append(
                {
                    "id": row["id"],
                    "wav": str(out_wav),
                    "text": row["text"],
                    "duration_s": dur_s,
                    "sha256": sha,
                }
            )

        targets[spk_s] = {
            "speaker_id": spk_s,
            "gender": gender,
            "est_f0_hz": round(spk_f0, 1),
            "enroll_lang": "ko",
            "enroll_dur_s": round(sum(r["duration_s"] for r in enroll_meta), 3),
            "enroll_wavs": enroll_meta,
            "ref_test_wavs": ref_meta,
            "test_sentences": test_sentences,
        }
        print(
            f"[multi_ko] zeroth_{spk_s} ({gender}, F0={spk_f0:.1f}Hz): enroll={len(enroll_meta)} "
            f"({targets[spk_s]['enroll_dur_s']:.1f}s), ref_test={len(ref_meta)}",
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

    excluded_ids, kss_heldout, total_rows = _build_kss_heldout(cache_root, eval_wav_dir)
    print(f"[kss] total_rows={total_rows}, excluded={len(excluded_ids)}, heldout={len(kss_heldout)}", flush=True)

    multi_ko = _build_multi_ko_targets(cache_root, eval_wav_dir, kss_heldout)

    xling_v1 = json.loads(XLING_V1_PATH.read_text(encoding="utf-8"))
    sparkle_refs_zh = xling_v1["targets"]["sparkle"]["refs_zh"]
    for ref in sparkle_refs_zh:
        p = REPO_ROOT / ref["wav"]
        if not p.is_file():
            raise FileNotFoundError(f"Missing sparkle ref wav: {p}")

    payload = {
        "schema": 1,
        "name": "ko_v1",
        "seed": 2026,
        "kss_downloaded_rows": total_rows,
        "excluded_train_ids": excluded_ids,
        "text_list_hashes": {
            "xling_zh_to_ko_sha256": _sha256_texts(FIXED_XLING_KO_TEXTS),
            "sf_ko_seam_sha256": _sha256_texts(FIXED_SF_KO_SEAM_TEXTS),
        },
        "kss_heldout": kss_heldout,
        "multi_ko_targets": multi_ko,
        "xling_zh_to_ko": {
            "speaker_id": "sparkle",
            "enroll_lang": "zh",
            "enroll_wavs": sparkle_refs_zh,
            "texts_ko": FIXED_XLING_KO_TEXTS,
        },
        "sf_ko_seam": {
            "speaker_id": "sf_or_sparkle",
            "texts_zh_ko": FIXED_SF_KO_SEAM_TEXTS,
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    text_out = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    args.out_json.write_text(text_out, encoding="utf-8")
    digest = _sha256_bytes(text_out.encode("utf-8"))
    print(f"[frozen] {args.out_json} (SHA-256: {digest})", flush=True)


if __name__ == "__main__":
    main()
