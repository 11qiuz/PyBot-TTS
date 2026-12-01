"""Fetch, filter, decode, and split clean Mandarin studio Welt clips via HuggingFace datasets-server.

Uses `simon3000/starrail-voice` filter API (`speaker='Welt'`), filters to clean
Chinese studio dialogue lines, downloads the pre-extracted WAVs in parallel,
decodes/normalizes to 24 kHz mono PCM16 (-20 dBFS active RMS), and produces a
strict zero-text-overlap split: test (15 incl. VO_ZH_Archive_Welt_1), dev (8),
and enroll (all remaining clean lines).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx.acoustics.build_stage7_male_studio import _active_rms_norm_24k
from exp_20_pybot_larynx.clone.build_welt_tier3_v2_ab import WELT_REF_DIR
from exp_20_pybot_larynx.frontend.prosody_rules import predict_prosody_rules
from exp_v5_arch import crossling_frontend as cf

OUT_DIR = EXP_DIR / "crossling_data" / "zh_welt_studio"
RAW_INDEX_PATH = OUT_DIR / "welt_raw_index.json"
RAW_CLIPS_DIR = OUT_DIR / "raw_audio"
WAV_DIR = OUT_DIR / "wav24k"
MANIFEST_PATH = OUT_DIR / "manifest_welt_studio.json"

PROXY_URL = "http://127.0.0.1:7892"
SR = 24000

_QUOTE_STRIP_RE = re.compile(r"[「」『』“”‘’《》\s]+")
_ALLOWED_RE = re.compile(r"^[\u4e00-\u9fff，。？！、；：…—•·]+$")
_HANZI_RE = re.compile(r"[\u4e00-\u9fff]")


def _clean_text(raw: str) -> str:
    txt = re.sub(r"<[^>]+>", "", raw or "")
    txt = _QUOTE_STRIP_RE.sub("", txt)
    txt = txt.replace("•", "，").replace("·", "")
    txt = re.sub(r"…+", "，", txt)
    txt = re.sub(r"—+", "，", txt)
    txt = re.sub(r"，+", "，", txt).strip("，")
    return txt


def _is_good_text(raw_txt: str) -> tuple[bool, str, str]:
    if not raw_txt or any(c in raw_txt for c in "{<>#[]()（）") or re.search(r"[A-Za-z0-9]", raw_txt):
        return False, "", ""
    cleaned = _clean_text(raw_txt)
    if not cleaned or not _ALLOWED_RE.match(cleaned):
        return False, "", ""
    hanzi = "".join(_HANZI_RE.findall(cleaned))
    if not (6 <= len(hanzi) <= 60):
        return False, "", ""
    return True, cleaned, hanzi


def step_download(proxy: str = PROXY_URL, force: bool = False) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_CLIPS_DIR.mkdir(parents=True, exist_ok=True)

    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": proxy, "https": proxy})
    )

    candidates: list[dict] = []
    seen_igf: set[str] = set()
    for spk in ("Welt",):
        offset = 0
        while True:
            qs = urllib.parse.urlencode({
                "dataset": "simon3000/starrail-voice",
                "config": "default",
                "split": "train",
                "where": f"\"speaker\"='{spk}'",
                "offset": offset,
                "length": 100,
            })
            url = f"https://datasets-server.huggingface.co/filter?{qs}"
            d = None
            for att in range(4):
                try:
                    with opener.open(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r:
                        d = json.loads(r.read().decode("utf-8"))
                    break
                except Exception as exc:
                    print(f"[download] retry {att + 1}/4 for filter offset={offset}: {exc}", flush=True)
                    time.sleep(2.0 * (att + 1))
            if d is None:
                raise RuntimeError(f"Filter API failed after retries for offset={offset}")
            rows = d.get("rows", [])
            print(f"[download] spk={spk} offset={offset}: got {len(rows)} / total={d.get('num_rows_total')}", flush=True)
            if not rows:
                break
            for item in rows:
                rw = item["row"]
                if "Chinese" not in (rw.get("language") or ""):
                    continue
                ok, cleaned, hanzi = _is_good_text(rw.get("transcription") or "")
                if not ok:
                    continue
                igf = rw.get("ingame_filename") or f"row_{item['row_idx']}"
                if igf in seen_igf:
                    continue
                au = (rw.get("audio") or [None])[0]
                if not au or not au.get("src"):
                    continue
                seen_igf.add(igf)
                stem_raw = Path(igf).stem
                uid = re.sub(r"[^A-Za-z0-9_]", "_", f"welt_hf_{item['row_idx']}_{stem_raw}")
                candidates.append({
                    "id": uid,
                    "speaker_tag": spk,
                    "ingame_filename": igf,
                    "raw_text": rw.get("transcription") or "",
                    "punct_text": cleaned,
                    "hanzi": hanzi,
                    "src_url": au["src"],
                })
            offset += len(rows)
            if len(rows) < 100 or offset >= int(d.get("num_rows_total") or 0):
                break

    def _dl_one(it: dict) -> dict:
        dst = RAW_CLIPS_DIR / f"{it['id']}.wav"
        if dst.exists() and dst.stat().st_size > 2048 and not force:
            return {**it, "raw_path": str(dst.resolve())}
        tmp = dst.with_suffix(".wav.part")
        w_opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
        for att in range(3):
            try:
                rq = urllib.request.Request(it["src_url"], headers={"User-Agent": "Mozilla/5.0"})
                with w_opener.open(rq, timeout=30) as r, open(tmp, "wb") as f:
                    f.write(r.read())
                if tmp.stat().st_size > 2048:
                    os.replace(tmp, dst)
                    return {**it, "raw_path": str(dst.resolve())}
            except Exception as exc:
                if att == 2:
                    raise RuntimeError(f"Failed downloading {it['id']}: {exc}") from exc
                time.sleep(0.8 * (att + 1))
        raise RuntimeError(f"Empty download: {it['id']}")

    saved: list[dict] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_dl_one, c) for c in candidates]
        for fut in as_completed(futs):
            saved.append(fut.result())

    saved.sort(key=lambda x: x["id"])
    RAW_INDEX_PATH.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[download] downloaded {len(saved)} clean studio Welt clips -> {RAW_INDEX_PATH}")
    return RAW_INDEX_PATH


def step_decode_and_split(force: bool = False) -> Path:
    if not RAW_INDEX_PATH.exists():
        raise FileNotFoundError(f"Missing {RAW_INDEX_PATH}. Run --download first.")
    if force and WAV_DIR.exists():
        for p in WAV_DIR.glob("*.wav"):
            p.unlink()
    WAV_DIR.mkdir(parents=True, exist_ok=True)

    raw_items = json.loads(RAW_INDEX_PATH.read_text(encoding="utf-8"))
    anchor_path = WELT_REF_DIR / "VO_ZH_Archive_Welt_1.wav"
    anchor_entry = {
        "id": "VO_ZH_Archive_Welt_1",
        "ingame_filename": "VO_ZH_Archive_Welt_1.wav",
        "raw_text": "你好，我是瓦尔特·杨。遇到任何困难，欢迎随时来找我。",
        "punct_text": "你好，我是瓦尔特·杨。遇到任何困难，欢迎随时来找我。",
        "hanzi": "你好我是瓦尔特杨遇到任何困难欢迎随时来找我",
        "raw_path": str(anchor_path.resolve()),
    }
    raw_items = [anchor_entry] + raw_items

    rejects = {"g2p": 0, "audio_sanity": 0, "dup": 0}
    seen_hanzi: set[str] = set()
    clean: list[dict] = []

    for it in raw_items:
        hanzi = it["hanzi"]
        if hanzi in seen_hanzi:
            rejects["dup"] += 1
            continue
        cleaned = it["punct_text"]
        try:
            pro = predict_prosody_rules(cleaned)
            units = pro.get("units") or []
            u_hz = "".join(u.get("hanzi", "") for u in units)
            py = [u["pinyin"] for u in units]
            if len(u_hz) != len(hanzi) or len(py) != len(hanzi):
                rejects["g2p"] += 1
                continue
            for p in py:
                cf.pinyin_to_ipa(p)
        except Exception:
            rejects["g2p"] += 1
            continue

        raw_p = Path(it["raw_path"])
        raw_wav, orig_sr = sf.read(raw_p, dtype="float32")
        if not np.all(np.isfinite(raw_wav)) or len(raw_wav) < int(0.45 * orig_sr):
            rejects["audio_sanity"] += 1
            continue
        y24, pre_rms_db, act_dur = _active_rms_norm_24k(raw_wav, orig_sr, target_db=-20.0)
        sec_per_syl = act_dur / len(hanzi)
        if pre_rms_db < -48.0 or act_dur < 0.45 or not (0.10 <= sec_per_syl <= 0.72):
            rejects["audio_sanity"] += 1
            continue

        seen_hanzi.add(hanzi)
        out_wav = WAV_DIR / f"{it['id']}.wav"
        if force or not out_wav.exists():
            sf.write(out_wav, y24, SR, subtype="PCM_16")

        clean.append({
            "id": it["id"],
            "speaker": "Welt",
            "text": hanzi,
            "punct_text": cleaned,
            "pinyin": py,
            "path": str(out_wav.resolve()),
            "samples": int(len(y24)),
            "sr": SR,
            "dur_s": round(len(y24) / SR, 4),
            "active_dur_s": round(act_dur, 4),
            "n_hanzi": len(hanzi),
            "orig_sr": int(orig_sr),
        })

    anchor = [u for u in clean if u["id"] == "VO_ZH_Archive_Welt_1"]
    rest = sorted([u for u in clean if u["id"] != "VO_ZH_Archive_Welt_1"], key=lambda u: (u["n_hanzi"], u["id"]))

    n_test_extra = 15 - len(anchor)
    n_dev = 8
    pick_idxs = np.linspace(1, len(rest) - 2, n_test_extra + n_dev, dtype=int).tolist()
    test_ids = {u["id"] for u in anchor}
    dev_ids: set[str] = set()
    for pos, idx in enumerate(pick_idxs):
        uid = rest[idx]["id"]
        if pos % 3 == 1 and len(dev_ids) < n_dev:
            dev_ids.add(uid)
        elif len(test_ids) < 15:
            test_ids.add(uid)
        else:
            dev_ids.add(uid)

    enroll_utts = [u for u in rest if u["id"] not in test_ids and u["id"] not in dev_ids]
    dev_utts = [u for u in rest if u["id"] in dev_ids]
    test_utts = [u for u in clean if u["id"] in test_ids]

    assert len(test_utts) == 15 and len(dev_utts) == 8
    assert not ({u["text"] for u in enroll_utts} & {u["text"] for u in test_utts})
    assert not ({u["text"] for u in enroll_utts} & {u["text"] for u in dev_utts})

    manifest = {
        "speaker": "Welt",
        "sr": SR,
        "n_total_clean": len(clean),
        "n_enroll": len(enroll_utts),
        "n_dev": len(dev_utts),
        "n_test": len(test_utts),
        "rejects": rejects,
        "enroll": enroll_utts,
        "dev": dev_utts,
        "test": test_utts,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[decode] clean={len(clean)} | enroll={len(enroll_utts)} dev={len(dev_utts)} test={len(test_utts)} | rejects={rejects}"
    )
    return MANIFEST_PATH


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--decode", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--proxy", default=PROXY_URL)
    args = ap.parse_args()
    if args.download:
        step_download(proxy=args.proxy, force=args.force)
    if args.decode:
        step_decode_and_split(force=args.force)


if __name__ == "__main__":
    main()
