"""Build single-speaker 48 kHz studio Chinese male Stage 7 KB + native prosody (Tier 3 v3).

Replaces the dual-speaker AISHELL-3 (SSB0073 + SSB0139) patchwork base with a
100% single-speaker 48 kHz studio Mandarin baritone (Neuvillette, VA 桑毓泽),
with fixed post-alignment obstruent ``f_split`` refinement and native male
Stage 7 Two-Pass Xu-Coarticulation prosody tables.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = EXP_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from exp_20_pybot_larynx.frontend.prosody_rules import predict_prosody_rules
from exp_v5_arch import crossling_frontend as cf

SR = 24000
TARGET_RMS_DBFS = -20.0
QUOTE_CHARS_RE = re.compile(r"[「」『』“”‘’《》\s]+")
ALLOWED_TEXT_RE = re.compile(r"^[\u4e00-\u9fff，。？！、；：…—]+$")
HANZI_RE = re.compile(r"[\u4e00-\u9fff]")

RAW_DIR = EXP_DIR / "crossling_data" / "zh_male_neuvillette"
ZIP_PATH = RAW_DIR / "Neuvillette.zip"
WAV_DIR = RAW_DIR / "wav24k"
MANIFEST_PATH = RAW_DIR / "manifest_neuvillette.json"
CACHE_PATH = RAW_DIR / "neuvillette_feats_cache.pkl"
ALIGN_RAW_PATH = RAW_DIR / "alignments_neuvillette_raw.json"
ALIGN_PATH = RAW_DIR / "alignments_neuvillette_refined.json"
PROSODY_RECORDS_PATH = RAW_DIR / "male_prosody_records.pkl"

NEUVILLETTE_URL = (
    "https://huggingface.co/datasets/simon3000/genshin-voice/resolve/main/"
    "speaker-archives/Chinese/501-plus/Neuvillette.zip"
)
PROXY_URL = "http://127.0.0.1:7892"
MIN_ZIP_BYTES = 450_000_000


def _resolve_cdn_url(url: str, opener: urllib.request.OpenerDirector) -> tuple[str, int, bool]:
    """Resolve HF resolve redirect once and return (final_url, content_length, accept_ranges)."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with opener.open(req, timeout=30) as resp:
        final_url = resp.geturl()
        length = int(resp.headers.get("Content-Length", "0") or 0)
        accepts_ranges = "bytes" in (resp.headers.get("Accept-Ranges", "") or "").lower()
        return final_url, length, accepts_ranges


def _download_single_stream(final_url: str, opener: urllib.request.OpenerDirector, part: Path, expected_len: int) -> None:
    req = urllib.request.Request(final_url, headers={"User-Agent": "Mozilla/5.0"})
    with opener.open(req, timeout=60) as resp, open(part, "wb") as f:
        done = 0
        t0 = time.time()
        last_log = t0
        while True:
            buf = resp.read(1 << 20)
            if not buf:
                break
            f.write(buf)
            done += len(buf)
            now = time.time()
            if now - last_log >= 5.0:
                pct = f"{100.0 * done / expected_len:.1f}%" if expected_len > 0 else f"{done / 1e6:.1f} MB"
                spd = (done / 1e6) / max(1e-3, now - t0)
                print(f"  progress: {pct} ({done / 1e6:.1f} MB @ {spd:.2f} MB/s)")
                last_log = now


def step_download(proxy: str = PROXY_URL, force: bool = False, workers: int = 12) -> Path:
    """Download Neuvillette.zip via local proxy using parallel byte-range streams."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.exists() and not force:
        sz = ZIP_PATH.stat().st_size
        if sz >= MIN_ZIP_BYTES and zipfile.is_zipfile(ZIP_PATH):
            print(f"[download] already present and valid: {ZIP_PATH} ({sz / 1e6:.1f} MB)")
            return ZIP_PATH
        print(f"[download] existing zip incomplete/invalid ({sz} B), re-downloading...")

    part = RAW_DIR / "Neuvillette.zip.part"
    if part.exists() and force:
        part.unlink()

    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": proxy, "https": proxy})
    )
    print(f"[download] resolving CDN URL via {proxy} ...")
    final_url, total_len, accepts_ranges = _resolve_cdn_url(NEUVILLETTE_URL, opener)
    print(f"[download] target size={total_len / 1e6:.1f} MB, accept_ranges={accepts_ranges}")

    t0 = time.time()
    if accepts_ranges and total_len > 10_000_000 and workers > 1:
        chunk_dir = RAW_DIR / "_dl_chunks"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        chunk_size = 8 * 1024 * 1024  # 8 MB per chunk
        ranges: list[tuple[int, int, int]] = []
        idx = 0
        pos = 0
        while pos < total_len:
            end = min(total_len - 1, pos + chunk_size - 1)
            ranges.append((idx, pos, end))
            pos = end + 1
            idx += 1

        bytes_done = [0]
        lock = threading.Lock()
        last_log = [t0]

        def fetch_chunk(item: tuple[int, int, int]) -> Path:
            c_idx, start, end = item
            expected = end - start + 1
            c_path = chunk_dir / f"chunk_{c_idx:04d}.bin"
            if c_path.exists() and c_path.stat().st_size == expected:
                with lock:
                    bytes_done[0] += expected
                return c_path
            c_tmp = chunk_dir / f"chunk_{c_idx:04d}.tmp"
            for attempt in range(4):
                try:
                    w_opener = urllib.request.build_opener(
                        urllib.request.ProxyHandler({"http": proxy, "https": proxy})
                    )
                    req = urllib.request.Request(
                        final_url,
                        headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={start}-{end}"},
                    )
                    with w_opener.open(req, timeout=45) as resp, open(c_tmp, "wb") as f:
                        got = 0
                        while True:
                            buf = resp.read(256 * 1024)
                            if not buf:
                                break
                            f.write(buf)
                            got += len(buf)
                            with lock:
                                bytes_done[0] += len(buf)
                                now = time.time()
                                if now - last_log[0] >= 5.0:
                                    spd = (bytes_done[0] / 1e6) / max(1e-3, now - t0)
                                    pct = 100.0 * bytes_done[0] / total_len
                                    print(
                                        f"  progress: {pct:.1f}% ({bytes_done[0] / 1e6:.1f}/{total_len / 1e6:.1f} MB @ {spd:.2f} MB/s)",
                                        flush=True,
                                    )
                                    last_log[0] = now
                    if got == expected:
                        os.replace(c_tmp, c_path)
                        return c_path
                    raise IOError(f"chunk {c_idx} short read: {got} != {expected}")
                except Exception as exc:
                    if attempt == 3:
                        raise RuntimeError(f"chunk {c_idx} failed after retries: {exc}") from exc
                    time.sleep(1.5 * (attempt + 1))
            raise RuntimeError(f"chunk {c_idx} unreachable")

        print(f"[download] fetching {len(ranges)} x 8 MB chunks with {workers} workers...")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(fetch_chunk, r) for r in ranges]
            for fut in as_completed(futs):
                fut.result()

        print(f"[download] assembling chunks -> {part}")
        with open(part, "wb") as out_f:
            for c_idx, _, _ in ranges:
                c_path = chunk_dir / f"chunk_{c_idx:04d}.bin"
                with open(c_path, "rb") as cf:
                    shutil.copyfileobj(cf, out_f, length=4 * 1024 * 1024)
        shutil.rmtree(chunk_dir, ignore_errors=True)
    else:
        _download_single_stream(final_url, opener, part, total_len)

    sz = part.stat().st_size
    if sz < MIN_ZIP_BYTES or not zipfile.is_zipfile(part):
        raise RuntimeError(f"Downloaded file invalid or too small: {part} ({sz} B)")
    os.replace(part, ZIP_PATH)
    print(f"[download] verified zip in {time.time() - t0:.1f}s: {ZIP_PATH} ({sz / 1e6:.1f} MB)")
    return ZIP_PATH


def _active_rms_norm_24k(x48: np.ndarray, orig_sr: int, target_db: float = TARGET_RMS_DBFS) -> tuple[np.ndarray, float, float]:
    """Resample studio audio to 24 kHz and active-RMS normalize to target_db.

    Returns (wav_24k_float32, pre_rms_db, active_dur_s).
    """
    if x48.ndim > 1:
        x48 = np.mean(x48, axis=1)
    x48 = np.asarray(x48, dtype=np.float32)
    x48 = x48 - float(np.mean(x48))

    if orig_sr == SR:
        x = x48
    elif orig_sr == 48000:
        x = resample_poly(x48, 1, 2).astype(np.float32)
    else:
        from math import gcd
        g = gcd(SR, orig_sr)
        x = resample_poly(x48, SR // g, orig_sr // g).astype(np.float32)

    pre_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    pre_rms_db = 20.0 * float(np.log10(max(pre_rms, 1e-8)))

    # Compute RMS on active 20 ms frames (>= -35 dB relative to peak frame)
    win = int(0.020 * SR)
    n_f = len(x) // win
    if n_f >= 4:
        frames = x[: n_f * win].reshape(n_f, win)
        frm_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        pk_frm = float(np.percentile(frm_rms, 98))
        act_mask = frm_rms >= max(1e-5, pk_frm * 0.03)
        act_dur = float(np.sum(act_mask) * win / SR)
        act_rms = float(np.sqrt(np.mean(frm_rms[act_mask] ** 2))) if np.any(act_mask) else pre_rms
    else:
        act_dur = len(x) / SR
        act_rms = pre_rms

    target_lin = 10.0 ** (target_db / 20.0)
    gain = min(target_lin / max(act_rms, 1e-6), 8.0)
    y = x * gain
    peak = float(np.max(np.abs(y)))
    if peak > 0.96:
        y = y * (0.96 / peak)
    return y.astype(np.float32), pre_rms_db, act_dur


def step_decode_and_manifest(force: bool = False) -> Path:
    """Filter Neuvillette corpus, validate G2P+IPA, decode to 24 kHz WAVs, write manifest."""
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"Missing corpus zip: {ZIP_PATH}. Run --download-only first.")
    if force and WAV_DIR.exists():
        shutil.rmtree(WAV_DIR)
    WAV_DIR.mkdir(parents=True, exist_ok=True)

    utterances: list[dict] = []
    rejects: dict[str, int] = {
        "empty": 0,
        "bad_chars": 0,
        "len_range": 0,
        "g2p_mismatch": 0,
        "missing_wav": 0,
        "audio_sanity": 0,
        "speaking_rate": 0,
    }
    used_stems: set[str] = set()

    t0 = time.time()
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        wav_lookup = {n.lower(): n for n in zf.namelist() if n.lower().endswith(".wav")}
        json_names = sorted(n for n in zf.namelist() if n.lower().endswith(".json"))

        for jname in json_names:
            meta = json.loads(zf.read(jname).decode("utf-8"))
            raw_txt = (meta.get("transcription") or "").strip()
            if not raw_txt:
                rejects["empty"] += 1
                continue

            cleaned = QUOTE_CHARS_RE.sub("", raw_txt)
            # Collapse repeated middle ellipsis e.g. …… -> …
            cleaned = re.sub(r"…+", "…", cleaned)
            if not cleaned or not ALLOWED_TEXT_RE.match(cleaned):
                rejects["bad_chars"] += 1
                continue

            hanzi_only = "".join(HANZI_RE.findall(cleaned))
            if not (4 <= len(hanzi_only) <= 48):
                rejects["len_range"] += 1
                continue

            try:
                pro = predict_prosody_rules(cleaned)
                units = pro.get("units") or []
                u_hanzi = "".join(u.get("hanzi", "") for u in units)
                py_list = [u["pinyin"] for u in units]
                if len(u_hanzi) != len(hanzi_only) or len(py_list) != len(hanzi_only):
                    rejects["g2p_mismatch"] += 1
                    continue
                for py in py_list:
                    cf.pinyin_to_ipa(py)
            except Exception:
                rejects["g2p_mismatch"] += 1
                continue

            wav_key = jname[:-5].lower() + ".wav"
            wav_member = wav_lookup.get(wav_key)
            if not wav_member:
                rejects["missing_wav"] += 1
                continue

            audio_raw, orig_sr = sf.read(io.BytesIO(zf.read(wav_member)), dtype="float32")
            if not np.all(np.isfinite(audio_raw)) or len(audio_raw) < int(0.45 * orig_sr):
                rejects["audio_sanity"] += 1
                continue

            y24, pre_rms_db, act_dur = _active_rms_norm_24k(audio_raw, orig_sr)
            raw_dur = len(y24) / SR
            sec_per_syl = act_dur / len(hanzi_only)
            if pre_rms_db < -48.0 or act_dur < 0.35 or not (0.10 <= sec_per_syl <= 0.65):
                rejects["speaking_rate" if pre_rms_db >= -48.0 and act_dur >= 0.35 else "audio_sanity"] += 1
                continue

            stem = Path(jname).stem
            in_game = Path(meta.get("inGameFilename") or "").stem
            utt_id = f"neu_{in_game}_{stem}" if in_game else f"neu_{stem}"
            utt_id = re.sub(r"[^A-Za-z0-9_]", "_", utt_id)
            while utt_id in used_stems:
                utt_id = f"{utt_id}_dup"
            used_stems.add(utt_id)

            out_wav = WAV_DIR / f"{utt_id}.wav"
            if force or not out_wav.exists():
                sf.write(out_wav, y24, SR, subtype="PCM_16")

            utterances.append(
                {
                    "id": utt_id,
                    "speaker": "Neuvillette",
                    "text": hanzi_only,
                    "punct_text": cleaned,
                    "pinyin": py_list,
                    "path": str(out_wav.resolve()),
                    "samples": int(len(y24)),
                    "sr": SR,
                    "dur_s": round(raw_dur, 4),
                    "active_dur_s": round(act_dur, 4),
                    "sec_per_syl": round(sec_per_syl, 4),
                    "orig_sr": int(orig_sr),
                }
            )

    utterances.sort(key=lambda u: u["id"])
    manifest = {
        "speaker": "Neuvillette",
        "sr": SR,
        "n_utterances": len(utterances),
        "total_dur_s": round(sum(u["dur_s"] for u in utterances), 2),
        "rejects": rejects,
        "utterances": utterances,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[decode] kept {len(utterances)} utts ({manifest['total_dur_s'] / 60:.1f} min) "
        f"in {time.time() - t0:.1f}s | rejects={rejects}"
    )
    return MANIFEST_PATH


def _select_held20(utterances: list[dict]) -> list[str]:
    """Deterministically pick 20 stratified utterance IDs for zero-leakage held-out validation."""
    ranked = sorted(utterances, key=lambda u: (len(u["text"]), u["id"]))
    n = len(ranked)
    step = n / 20.0
    ids = [ranked[min(n - 1, int((i + 0.5) * step))]["id"] for i in range(20)]
    return sorted(ids)


_FRIC_AFFRIC_UV = {"s", "sh", "x", "q", "c", "ch", "f"}
_STOP_H_UV = {"p", "t", "k", "h"}
_UNASP_AFFRIC = {"z", "zh", "j"}
_ALL_UV_OBST = _FRIC_AFFRIC_UV | _STOP_H_UV | _UNASP_AFFRIC


def _refine_obstruent_f_split_post_align(doc: dict, cache_map: dict) -> tuple[dict, dict]:
    """Fix legacy premature-break obstruent f_split across zh_train and zh_heldout."""
    import copy
    refined = copy.deepcopy(doc)

    raw_stats: dict[str, list[float]] = {}
    new_stats: dict[str, list[float]] = {}

    for bucket_name in ("zh_train", "zh_heldout", "zh_all"):
        bucket = refined.get(bucket_name) or {}
        for uid, uentry in bucket.items():
            fe = cache_map.get(uid)
            if fe is None:
                continue
            voi = np.asarray(fe["voiced"], dtype=bool)
            log_env = np.asarray(fe["log_env_f16"], dtype=np.float64)
            bap = np.asarray(fe["bap"], dtype=np.float64)
            lf_db = 8.6858896 * np.mean(log_env[:, 4:36], axis=1)
            hf_db = 8.6858896 * np.mean(log_env[:, 107:342], axis=1)
            ap_mean = np.mean(bap[:, 1:], axis=1) if bap.ndim == 2 and bap.shape[1] > 1 else np.zeros(len(voi))
            n_tot = len(voi)

            for syl in uentry.get("syllables", []):
                o = syl.get("onset", "")
                if not o:
                    continue
                s0 = int(syl["syl_start"])
                s1 = min(n_tot, int(syl["syl_end"]))
                dur = s1 - s0
                old_sp = int(syl.get("f_split", 0))
                if bucket_name != "zh_all":
                    raw_stats.setdefault(o, []).append(old_sp * 5.0)

                if o not in _ALL_UV_OBST or dur < 8:
                    new_sp = max(2, min(dur - 3, old_sp)) if dur >= 6 else old_sp
                    syl["f_split"] = int(new_sp)
                    if bucket_name != "zh_all":
                        new_stats.setdefault(o, []).append(new_sp * 5.0)
                    continue

                if o in _FRIC_AFFRIC_UV:
                    min_sp = min(6, max(3, dur // 5))
                    max_sp = min(dur - 4, 48)
                elif o in _STOP_H_UV:
                    min_sp = min(5, max(3, dur // 5))
                    max_sp = min(dur - 4, 42)
                else:
                    min_sp = min(4, max(2, dur // 6))
                    max_sp = min(dur - 4, 34)

                if max_sp <= min_sp:
                    syl["f_split"] = int(min_sp)
                    if bucket_name != "zh_all":
                        new_stats.setdefault(o, []).append(min_sp * 5.0)
                    continue

                seg_voi = voi[s0:s1]
                seg_lf = lf_db[s0:s1]
                seg_hf = hf_db[s0:s1]
                seg_ap = ap_mean[s0:s1]
                pk_lf = float(np.percentile(seg_lf, 90)) if dur > 0 else 0.0

                # 1. Locate start of actual unvoiced/fricative/burst core (skip 0..4fr prior voiced overhang)
                uv_flags = (~seg_voi) | ((seg_ap > -5.5) & ((seg_hf - seg_lf) > -10.0))
                scan_lim = min(max_sp, max(8, dur // 2))
                uv_hits = np.where(uv_flags[:scan_lim])[0]
                uv_start = int(uv_hits[0]) if uv_hits.size > 0 else 0

                # 2. Scan from uv_start + 2 (clamped >= min_sp) for sustained vowel voicing onset
                scan_from = max(min_sp, min(max_sp, uv_start + 2))
                chosen = None
                for r in range(scan_from, max_sp + 1):
                    v0 = bool(seg_voi[r])
                    v1 = bool(seg_voi[min(dur - 1, r + 1)])
                    v2 = True if (r + 2 >= dur - 1) else bool(seg_voi[r + 2])
                    if not (v0 and v1 and v2):
                        continue
                    lf_ok = seg_lf[r] >= pk_lf - 16.0
                    if not lf_ok and r < max_sp - 2:
                        continue
                    # For strong sibilants/fricatives, skip pure unvoiced noise still peaking > LF
                    if o in _FRIC_AFFRIC_UV and (seg_hf[r] - seg_lf[r]) > 4.0 and seg_ap[r] > -3.5 and r < max_sp - 1:
                        continue
                    chosen = r
                    break

                if chosen is None:
                    # Try relaxed search (any 2-frame voicing run inside [min_sp, max_sp])
                    for r in range(min_sp, max_sp + 1):
                        if seg_voi[r] and seg_voi[min(dur - 1, r + 1)]:
                            chosen = r
                            break
                if chosen is None:
                    chosen = max(min_sp, min(max_sp, old_sp if old_sp >= min_sp else min(max_sp, max(min_sp, dur // 3))))

                syl["f_split"] = int(chosen)
                if bucket_name != "zh_all":
                    new_stats.setdefault(o, []).append(chosen * 5.0)

    return refined, {"raw": raw_stats, "refined": new_stats}


def step_align(force: bool = False) -> Path:
    """Train zero-leakage GMM-HMM aligner on Neuvillette corpus & apply fixed obstruent f_split."""
    import pickle
    from legacy.exp_v14_fluent_zh_tts.align_v14 import train_and_align_ssb0502_v14

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST_PATH}. Run --decode first.")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    held20 = _select_held20(manifest["utterances"])
    print(f"[align] selected held20 ({len(held20)} utts): {held20[:4]} ... {held20[-2:]}")

    if CACHE_PATH.exists() and force:
        CACHE_PATH.unlink()

    if ALIGN_RAW_PATH.exists() and CACHE_PATH.exists() and not force:
        print(f"[align] reusing existing raw GMM-HMM alignments: {ALIGN_RAW_PATH}")
        doc = json.loads(ALIGN_RAW_PATH.read_text(encoding="utf-8"))
    else:
        t0 = time.time()
        doc = train_and_align_ssb0502_v14(
            manifest_path=MANIFEST_PATH,
            cache_path=CACHE_PATH,
            out_align_path=ALIGN_RAW_PATH,
            n_em=5,
            extra_exclude_ids=set(held20),
        )
        print(f"[align] GMM-HMM finished in {time.time() - t0:.1f}s; loading cache for fixed f_split...")

    with open(CACHE_PATH, "rb") as f:
        cache_raw = pickle.load(f)
    cache_map = cache_raw.get("items", cache_raw)

    refined, stats = _refine_obstruent_f_split_post_align(doc, cache_map)
    refined["held20_ids"] = held20
    ALIGN_PATH.write_text(json.dumps(refined, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("[align] onset f_split median ms (raw -> refined):")
    for o in sorted(stats["refined"].keys()):
        raw_vals = stats["raw"].get(o, [])
        new_vals = stats["refined"][o]
        r_med = float(np.median(raw_vals)) if raw_vals else 0.0
        n_med = float(np.median(new_vals)) if new_vals else 0.0
        print(f"  {o:3s} (n={len(new_vals):4d}): {r_med:5.1f} ms -> {n_med:5.1f} ms")
    print(f"[align] wrote refined alignments: {ALIGN_PATH}")
    return ALIGN_PATH


_CANONICAL_FINALS_FALLBACKS: dict[str, tuple[str, ...]] = {
    "ueng": ("ong", "eng", "uen"),
    "eng": ("en", "ong"),
    "iii": ("ii", "i"),
    "ii": ("iii", "i"),
    "io": ("o", "ou", "ie"),
    "yai": ("ai", "ia"),
    "van": ("uan", "ian"),
    "ve": ("ie", "ei"),
    "vn": ("in", "uen"),
    "v": ("i", "u"),
    "iong": ("ong", "in"),
    "er": ("e", "a"),
    "uei": ("ei", "ui"),
    "uen": ("en", "un"),
    "iou": ("ou", "iu"),
}

_CANONICAL_FINAL_SET = (
    "a", "ai", "an", "ang", "ao", "e", "ei", "en", "eng", "er",
    "i", "ia", "ian", "iang", "iao", "ie", "in", "ing", "iong", "iou", "ir", "iz",
    "o", "ong", "ou", "u", "ua", "uai", "uan", "uang", "uei", "uen", "ueng", "uo",
    "v", "van", "ve", "vn",
)


def step_build_kb(max_workers: int = 8) -> dict:
    """Build 100% pure single-speaker Neuvillette Stage 7 male KB + prosody records."""
    import copy
    import pickle
    from collections import defaultdict
    from concurrent.futures import ProcessPoolExecutor
    from exp_20_pybot_larynx.acoustics.build_stage5_knowledge import _build_medoid_table_s5
    from exp_20_pybot_larynx.acoustics.build_stage7_knowledge import (
        D_ACOUSTIC_FEAT_S7,
        N_COARSE_CEP_S7,
        _fit_ridge,
        _pack_protos,
        _pack_weights,
        extract_stage7_acoustic_features,
    )
    from exp_20_pybot_larynx.acoustics.build_stage7_male_knowledge import (
        N_BAP,
        N_CEP,
        N_FINAL_BINS_S2,
        N_ONSET_BINS_S2,
        OUT_KB_PATH,
        OUT_SUMMARY_PATH,
        _extract_male_utt_v2,
        _male_worker_init,
        _pack_medoid_dict,
    )
    from exp_20_pybot_larynx.acoustics.knowledge_stage2 import MedoidGroup, _load_medoid_table
    from exp_20_pybot_larynx.acoustics.knowledge_stage7 import (
        AcousticKnowledgeStage7,
        classify_final_group,
        classify_onset_place,
    )

    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"

    if not ALIGN_PATH.exists():
        raise FileNotFoundError(f"Missing refined alignments: {ALIGN_PATH}. Run --align first.")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    meta_by_id = {u["id"]: u for u in manifest["utterances"]}
    align_doc = json.loads(ALIGN_PATH.read_text(encoding="utf-8"))
    held20_set = set(align_doc.get("held20_ids") or list((align_doc.get("zh_heldout") or {}).keys()))

    def _make_tasks(bucket: dict[str, dict]) -> list[tuple]:
        out = []
        for uid in sorted(bucket.keys()):
            entry = bucket[uid]
            m = meta_by_id.get(uid)
            if not m:
                continue
            syl_list = []
            for s in entry["syllables"]:
                pm = float(s.get("pause_after_ms", 0.0))
                brk = 3 if pm >= 200.0 else (2 if pm >= 25.0 else 0)
                s_start = int(s["syl_start"])
                f_sp = int(s["f_split"])
                s_end = int(s["syl_end"])
                syl_list.append((
                    str(s["hanzi"]), str(s["onset"]), str(s["final"]), int(s["tone"]),
                    s_start, s_start + f_sp, s_end, pm, brk,
                ))
            if syl_list:
                out.append((
                    "Neuvillette",
                    uid,
                    str(m["punct_text"]),
                    str(m["path"]),
                    int(entry["trim_start_sample"]),
                    int(entry["trim_stop_sample"]),
                    syl_list,
                    None,
                ))
        return out

    train_tasks = _make_tasks(align_doc["zh_train"])
    held_tasks = _make_tasks(align_doc.get("zh_heldout") or {})
    all_tasks = train_tasks + held_tasks
    n_train = len(train_tasks)
    print(
        f"[build-kb] extracting V9+UnsmoothedUV tokens for {n_train} train + {len(held_tasks)} heldout utts...",
        flush=True,
    )

    t0 = time.perf_counter()
    utt_log_refs, utt_f0_meds = [], []
    sil_cep_sum = np.zeros(N_CEP, dtype=np.float64)
    sil_bap_sum = np.zeros(N_BAP, dtype=np.float64)
    sil_tot = 0

    onset_frac_list: dict[str, list[float]] = defaultdict(list)
    onset_ms_list: dict[str, list[float]] = defaultdict(list)
    onset_uv_list: dict[str, list[float]] = defaultdict(list)
    on_cep_l, on_bap_l, on_vp_l = [], [], []
    on_prev_l, on_next_l, on_pos_l, on_dur_l, on_f0_l = [], [], [], [], []
    on_of_idx: dict[str, list[int]] = defaultdict(list)
    on_grp_idx: dict[str, list[int]] = defaultdict(list)
    on_only_idx: dict[str, list[int]] = defaultdict(list)

    fi_cep_l, fi_bap_l, fi_vp_l = [], [], []
    fi_prev_l, fi_next_l, fi_pos_l, fi_dur_l, fi_f0_l = [], [], [], [], []
    fin_oft_all: dict[str, list[int]] = defaultdict(list)
    fin_oft_clean: dict[str, list[int]] = defaultdict(list)
    fin_pft_all: dict[str, list[int]] = defaultdict(list)
    fin_pft_clean: dict[str, list[int]] = defaultdict(list)
    fin_ft_all: dict[str, list[int]] = defaultdict(list)
    fin_ft_clean: dict[str, list[int]] = defaultdict(list)
    fin_f_all: dict[str, list[int]] = defaultdict(list)
    fin_f_clean: dict[str, list[int]] = defaultdict(list)

    train_recs: dict[str, dict] = {}
    held_recs: dict[str, dict] = {}
    n_fin_total = 0
    n_fin_clean = 0

    with ProcessPoolExecutor(max_workers=max_workers, initializer=_male_worker_init) as ex:
        for idx_done, res in enumerate(ex.map(_extract_male_utt_v2, all_tasks, chunksize=16), 1):
            raw_uid = res["uid"].split("/", 1)[1]
            rec_item = {
                "text": res["text"],
                "utt_f0_med": float(res["utt_f0_med"]),
                "syls": res["syl_records"],
            }
            if raw_uid in held20_set:
                held_recs[raw_uid] = rec_item
            else:
                train_recs[raw_uid] = rec_item
                utt_log_refs.append(res["utt_log_ref"])
                utt_f0_meds.append(res["utt_f0_med"])
                sc = int(res["sil_cnt"])
                if sc > 0:
                    sil_cep_sum += sc * res["sil_cep"]
                    sil_bap_sum += sc * res["sil_bap"]
                    sil_tot += sc

                for o, f, fg, prev_id, next_id, pos_id, o_ms, o_frac, uv_frac, f0_st, oc, ob, ov in res["onset_tokens"]:
                    oi = len(on_cep_l)
                    on_cep_l.append(oc); on_bap_l.append(ob); on_vp_l.append(ov)
                    on_prev_l.append(prev_id); on_next_l.append(next_id); on_pos_l.append(pos_id)
                    on_dur_l.append(o_ms); on_f0_l.append(f0_st)
                    on_of_idx[f"{o}|{f}"].append(oi)
                    on_grp_idx[f"{o}|{fg}"].append(oi)
                    on_only_idx[o].append(oi)
                    onset_frac_list[o].append(o_frac)
                    onset_ms_list[o].append(o_ms)
                    if uv_frac >= 0.0:
                        onset_uv_list[o].append(uv_frac)

                for o, place, f, t, prev_id, next_id, pos_id, dur_ms, f0_st, fc, fb, fv, is_clean in res["final_tokens"]:
                    fi = len(fi_cep_l)
                    n_fin_total += 1
                    fi_cep_l.append(fc); fi_bap_l.append(fb); fi_vp_l.append(fv)
                    fi_prev_l.append(prev_id); fi_next_l.append(next_id); fi_pos_l.append(pos_id)
                    fi_dur_l.append(dur_ms); fi_f0_l.append(f0_st)
                    fin_oft_all[f"{o}|{f}|{t}"].append(fi)
                    fin_pft_all[f"{place}|{f}|{t}"].append(fi)
                    fin_ft_all[f"{f}|{t}"].append(fi)
                    fin_f_all[f].append(fi)
                    if is_clean:
                        n_fin_clean += 1
                        fin_oft_clean[f"{o}|{f}|{t}"].append(fi)
                        fin_pft_clean[f"{place}|{f}|{t}"].append(fi)
                        fin_ft_clean[f"{f}|{t}"].append(fi)
                        fin_f_clean[f].append(fi)

            if idx_done % 200 == 0 or idx_done == len(all_tasks):
                print(f"  extracted {idx_done}/{len(all_tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    speaker_f0_med_hz = float(np.median(utt_f0_meds))
    with open(PROSODY_RECORDS_PATH, "wb") as f:
        pickle.dump(
            {
                "speaker_f0_med_hz": speaker_f0_med_hz,
                "held20_ids": sorted(held20_set),
                "train_records": train_recs,
                "held_records": held_recs,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    print(
        f"[build-kb] clean finals kept: {n_fin_clean}/{n_fin_total} ({100.0 * n_fin_clean / max(1, n_fin_total):.1f}%) | "
        f"speaker_f0_med_hz={speaker_f0_med_hz:.2f} Hz",
        flush=True,
    )

    fin_oft_idx = {k: (fin_oft_clean[k] if len(fin_oft_clean[k]) >= 1 else v) for k, v in fin_oft_all.items()}
    fin_pft_idx = {k: (fin_pft_clean[k] if len(fin_pft_clean[k]) >= 1 else v) for k, v in fin_pft_all.items()}
    fin_ft_idx = {k: (fin_ft_clean[k] if len(fin_ft_clean[k]) >= 1 else v) for k, v in fin_ft_all.items()}
    fin_f_idx = {k: (fin_f_clean[k] if len(fin_f_clean[k]) >= 1 else v) for k, v in fin_f_all.items()}

    missing_finals = [f for f in _CANONICAL_FINAL_SET if len(fin_f_idx.get(f, [])) == 0]
    sparse_finals = [f for f in _CANONICAL_FINAL_SET if 0 < len(fin_f_idx.get(f, [])) < 2]
    print(
        f"[build-kb] canonical final coverage: {len(_CANONICAL_FINAL_SET) - len(missing_finals)}/{len(_CANONICAL_FINAL_SET)} "
        f"| missing={missing_finals} | single_tok={sparse_finals}",
        flush=True,
    )

    sil_cep64 = (sil_cep_sum / max(1, sil_tot)).astype(np.float32)
    sil_bap6 = (sil_bap_sum / max(1, sil_tot)).astype(np.float32)
    on_cep = np.stack(on_cep_l, axis=0).astype(np.float16)
    on_bap = np.stack(on_bap_l, axis=0).astype(np.float16)
    on_vp = np.stack(on_vp_l, axis=0).astype(np.float16)
    on_prev = np.array(on_prev_l, dtype=np.int8)
    on_next = np.array(on_next_l, dtype=np.int8)
    on_pos = np.array(on_pos_l, dtype=np.int8)
    on_dur = np.array(on_dur_l, dtype=np.float32)
    on_f0 = np.array(on_f0_l, dtype=np.float32)

    fi_cep = np.stack(fi_cep_l, axis=0).astype(np.float16)
    fi_bap = np.stack(fi_bap_l, axis=0).astype(np.float16)
    fi_vp = np.stack(fi_vp_l, axis=0).astype(np.float16)
    fi_prev = np.array(fi_prev_l, dtype=np.int8)
    fi_next = np.array(fi_next_l, dtype=np.int8)
    fi_pos = np.array(fi_pos_l, dtype=np.int8)
    fi_dur = np.array(fi_dur_l, dtype=np.float32)
    fi_f0 = np.array(fi_f0_l, dtype=np.float32)

    payload: dict[str, np.ndarray] = {}
    t_on_of, _ = _build_medoid_table_s5("on_of", on_of_idx, on_cep, on_bap, on_vp, on_prev, on_next, on_pos, on_dur, on_f0, N_ONSET_BINS_S2, k_max=6)
    t_on_grp, _ = _build_medoid_table_s5("on_grp", on_grp_idx, on_cep, on_bap, on_vp, on_prev, on_next, on_pos, on_dur, on_f0, N_ONSET_BINS_S2, k_max=5)
    t_on_only, _ = _build_medoid_table_s5("on_only", on_only_idx, on_cep, on_bap, on_vp, on_prev, on_next, on_pos, on_dur, on_f0, N_ONSET_BINS_S2, k_max=6)
    t_fin_oft, _ = _build_medoid_table_s5("fin_oft", fin_oft_idx, fi_cep, fi_bap, fi_vp, fi_prev, fi_next, fi_pos, fi_dur, fi_f0, N_FINAL_BINS_S2, k_max=8, compute_gv=True)
    t_fin_pft, _ = _build_medoid_table_s5("fin_pft", fin_pft_idx, fi_cep, fi_bap, fi_vp, fi_prev, fi_next, fi_pos, fi_dur, fi_f0, N_FINAL_BINS_S2, k_max=6)
    t_fin_ft, _ = _build_medoid_table_s5("fin_ft", fin_ft_idx, fi_cep, fi_bap, fi_vp, fi_prev, fi_next, fi_pos, fi_dur, fi_f0, N_FINAL_BINS_S2, k_max=6)
    t_fin_f, _ = _build_medoid_table_s5("fin_f", fin_f_idx, fi_cep, fi_bap, fi_vp, fi_prev, fi_next, fi_pos, fi_dur, fi_f0, N_FINAL_BINS_S2, k_max=4)

    m_on_of = _load_medoid_table(t_on_of, "on_of")
    m_on_grp = _load_medoid_table(t_on_grp, "on_grp")
    m_on_only = _load_medoid_table(t_on_only, "on_only")
    m_fin_oft = _load_medoid_table(t_fin_oft, "fin_oft")
    m_fin_pft = _load_medoid_table(t_fin_pft, "fin_pft")
    m_fin_ft = _load_medoid_table(t_fin_ft, "fin_ft")
    m_fin_f = _load_medoid_table(t_fin_f, "fin_f")
    gv_map: dict[str, np.ndarray] = {
        str(k): v.astype(np.float64)
        for k, v in zip(t_fin_oft.pop("fin_gv_oft_keys"), t_fin_oft.pop("fin_gv_oft_std"))
    }

    # Pure within-Neuvillette phonetic sibling completion ONLY for rare zero-count canonical finals (ZERO BZNSYP!)
    for mf in missing_finals:
        for cand in _CANONICAL_FINALS_FALLBACKS.get(mf, ("e", "a")):
            if cand in m_fin_f:
                src_g = m_fin_f[cand]
                m_fin_f[mf] = copy.deepcopy(src_g)
                for tt in (1, 2, 3, 4, 5):
                    ft_src = f"{cand}|{tt}"
                    ft_dst = f"{mf}|{tt}"
                    if ft_src in m_fin_ft and ft_dst not in m_fin_ft:
                        m_fin_ft[ft_dst] = copy.deepcopy(m_fin_ft[ft_src])
                print(f"  [pure-male fallback] fin_f {mf} <- Neuvillette {cand}", flush=True)
                break

    for tbl in (
        _pack_medoid_dict("on_of", m_on_of),
        _pack_medoid_dict("on_grp", m_on_grp),
        _pack_medoid_dict("on_only", m_on_only),
        _pack_medoid_dict("fin_oft", m_fin_oft),
        _pack_medoid_dict("fin_pft", m_fin_pft),
        _pack_medoid_dict("fin_ft", m_fin_ft),
        _pack_medoid_dict("fin_f", m_fin_f),
    ):
        payload.update(tbl)

    gv_keys = sorted(gv_map.keys())
    max_gvk = max((len(k) for k in gv_keys), default=1)
    gv_mat = np.stack([gv_map[k] for k in gv_keys], axis=0)
    payload["fin_gv_oft_keys"] = np.array(gv_keys, dtype=f"<U{max_gvk}")
    payload["fin_gv_oft_std"] = gv_mat.astype(np.float16)
    payload["fin_gv_glob"] = np.median(gv_mat, axis=0).astype(np.float16)

    # 100% pure native Neuvillette onset & final prototypes
    f_end_acc: dict[str, list[np.ndarray]] = defaultdict(list)
    f_start_acc: dict[str, list[np.ndarray]] = defaultdict(list)
    o_start_acc: dict[str, list[np.ndarray]] = defaultdict(list)
    gi = 0
    oi = 0
    for uid in sorted(train_recs.keys()):
        rec = train_recs[uid]
        for s in rec["syls"]:
            o, f = s[2], s[3]
            f_end_acc[f].append(fi_cep[gi, -1, 1:9].astype(np.float64))
            f_start_acc[f].append(fi_cep[gi, 0, 1:9].astype(np.float64))
            if o and s[6] > 0 and oi < len(on_cep):
                o_start_acc[o].append(on_cep[oi, 0, 1:9].astype(np.float64))
                oi += 1
            gi += 1

    f_end_proto = {k: np.mean(v, axis=0) for k, v in f_end_acc.items()}
    f_start_proto = {k: np.mean(v, axis=0) for k, v in f_start_acc.items()}
    o_start_proto = {k: np.mean(v, axis=0) for k, v in o_start_acc.items()}
    for mf in missing_finals:
        for cand in _CANONICAL_FINALS_FALLBACKS.get(mf, ("e", "a")):
            if cand in f_end_proto:
                f_end_proto.setdefault(mf, f_end_proto[cand].copy())
                f_start_proto.setdefault(mf, f_start_proto[cand].copy())
                break
    payload.update(_pack_protos("f_end_proto", f_end_proto))
    payload.update(_pack_protos("f_start_proto", f_start_proto))
    payload.update(_pack_protos("o_start_proto", o_start_proto))

    assert gi == n_fin_total, f"Final token count mismatch: {gi} != {n_fin_total}"
    X_fin = np.empty((gi, D_ACOUSTIC_FEAT_S7), dtype=np.float32)
    X_on = np.empty((oi, D_ACOUSTIC_FEAT_S7), dtype=np.float32)
    on_by_of: dict[str, list[int]] = defaultdict(list)
    on_by_og: dict[str, list[int]] = defaultdict(list)
    on_by_o: dict[str, list[int]] = defaultdict(list)

    gi = 0
    oi = 0
    for uid in sorted(train_recs.keys()):
        syls = train_recs[uid]["syls"]
        ns = len(syls)
        for si, s in enumerate(syls):
            _, _, o, f, t, dur_ms, on_ms, _, _, f3_st, _, pos_id, brk, pause_ms = s
            is_p = (si == 0 or pos_id == 0)
            is_n = (si == ns - 1 or pos_id == 2)
            row = extract_stage7_acoustic_features(
                prev_final="SIL" if is_p else syls[si - 1][3],
                prev_tone=0 if is_p else int(syls[si - 1][4]),
                next_onset="SIL" if is_n else syls[si + 1][2],
                next_final="SIL" if is_n else syls[si + 1][3],
                next_tone=0 if is_n else int(syls[si + 1][4]),
                pos_id=pos_id,
                dur_ms=dur_ms,
                on_ms=on_ms,
                f3_st=f3_st,
                brk=brk,
                pause_prev_ms=999.0 if is_p else float(syls[si - 1][13]),
                pause_after_ms=999.0 if is_n else pause_ms,
                f_end_proto=f_end_proto,
                o_start_proto=o_start_proto,
                f_start_proto=f_start_proto,
            )
            X_fin[gi] = row
            if o and on_ms > 0 and oi < len(on_cep):
                X_on[oi] = row
                on_by_of[f"{o}|{f}"].append(oi)
                on_by_og[f"{o}|{classify_final_group(f)}"].append(oi)
                on_by_o[o].append(oi)
                oi += 1
            gi += 1

    c_dim = N_COARSE_CEP_S7
    Y_fin = fi_cep[:, :, :c_dim].reshape(gi, N_FINAL_BINS_S2 * c_dim)
    w_ft = {k: _fit_ridge(X_fin, Y_fin, idxs, lam=28.0) for k, idxs in fin_ft_idx.items() if len(idxs) >= 1}
    w_pft = {}
    for k, idxs in fin_pft_idx.items():
        if len(idxs) >= 8:
            _, f_p, t_p = k.split("|", 2)
            w_pft[k] = _fit_ridge(X_fin, Y_fin, idxs, lam=20.0, prior_W=w_ft.get(f"{f_p}|{t_p}"))
    w_oft, d_oft = {}, {}
    for k, idxs in fin_oft_idx.items():
        o_p, f_p, t_p = k.split("|", 2)
        parent = w_pft.get(f"{classify_onset_place(o_p)}|{f_p}|{t_p}", w_ft.get(f"{f_p}|{t_p}"))
        if len(idxs) >= 10:
            w_oft[k] = _fit_ridge(X_fin, Y_fin, idxs, lam=14.0, prior_W=parent)
        elif parent is not None and len(idxs) >= 1:
            arr = np.asarray(idxs, dtype=np.int64)
            res_y = Y_fin[arr].astype(np.float64) - (X_fin[arr].astype(np.float64) @ parent)
            d_oft[k] = ((len(idxs) / (len(idxs) + 5.0)) * np.mean(res_y, axis=0)).reshape(N_FINAL_BINS_S2, c_dim)

    # Pure single-speaker Ridge for ALL 21 onsets (obstruents AND sonorants!) from Neuvillette
    Y_on = on_cep[:, :, :c_dim].reshape(oi, N_ONSET_BINS_S2 * c_dim)
    w_on_o = {k: _fit_ridge(X_on, Y_on, idxs, lam=26.0) for k, idxs in on_by_o.items() if len(idxs) >= 1}
    w_on_og = {}
    for k, idxs in on_by_og.items():
        o_p = k.split("|", 1)[0]
        if len(idxs) >= 8:
            w_on_og[k] = _fit_ridge(X_on, Y_on, idxs, lam=18.0, prior_W=w_on_o.get(o_p))
    w_on_of, d_on_of = {}, {}
    for k, idxs in on_by_of.items():
        o_p, f_p = k.split("|", 1)
        parent = w_on_og.get(f"{o_p}|{classify_final_group(f_p)}", w_on_o.get(o_p))
        if len(idxs) >= 8:
            w_on_of[k] = _fit_ridge(X_on, Y_on, idxs, lam=12.0, prior_W=parent)
        elif parent is not None and len(idxs) >= 1:
            arr = np.asarray(idxs, dtype=np.int64)
            res_y = Y_on[arr].astype(np.float64) - (X_on[arr].astype(np.float64) @ parent)
            d_on_of[k] = ((len(idxs) / (len(idxs) + 5.0)) * np.mean(res_y, axis=0)).reshape(N_ONSET_BINS_S2, c_dim)

    Y_bap = fi_bap.reshape(gi, N_FINAL_BINS_S2 * N_BAP)
    w_bap_ft = {k: _fit_ridge(X_fin, Y_bap, idxs, lam=28.0) for k, idxs in fin_ft_idx.items() if len(idxs) >= 1}
    for mf in missing_finals:
        for cand in _CANONICAL_FINALS_FALLBACKS.get(mf, ("e", "a")):
            for tt in (1, 2, 3, 4, 5):
                if f"{cand}|{tt}" in w_ft and f"{mf}|{tt}" not in w_ft:
                    w_ft[f"{mf}|{tt}"] = w_ft[f"{cand}|{tt}"].copy()
                if f"{cand}|{tt}" in w_bap_ft and f"{mf}|{tt}" not in w_bap_ft:
                    w_bap_ft[f"{mf}|{tt}"] = w_bap_ft[f"{cand}|{tt}"].copy()

    for prefix, wmap in (
        ("w_ft", w_ft),
        ("w_pft", w_pft),
        ("w_oft", w_oft),
        ("d_oft", d_oft),
        ("w_on_o", w_on_o),
        ("w_on_og", w_on_og),
        ("w_on_of", w_on_of),
        ("d_on_of", d_on_of),
        ("w_bap_ft", w_bap_ft),
    ):
        payload.update(_pack_weights(prefix, wmap))

    on_g_idx = int(np.argmin(np.sum((on_cep[:, :, 1:40].astype(np.float32) - np.mean(on_cep[:, :, 1:40].astype(np.float32), axis=0)[None, :, :]) ** 2, axis=(1, 2))))
    payload["on_glob_cep"] = on_cep[on_g_idx].astype(np.float16)
    payload["on_glob_bap"] = on_bap[on_g_idx].astype(np.float16)
    payload["on_glob_vp"] = on_vp[on_g_idx].astype(np.float16)
    fi_g_idx = int(np.argmin(np.sum((fi_cep[:, :, 1:40].astype(np.float32) - np.mean(fi_cep[:, :, 1:40].astype(np.float32), axis=0)[None, :, :]) ** 2, axis=(1, 2))))
    payload["fin_glob_cep"] = fi_cep[fi_g_idx].astype(np.float16)
    payload["fin_glob_bap"] = fi_bap[fi_g_idx].astype(np.float16)
    payload["fin_glob_vp"] = fi_vp[fi_g_idx].astype(np.float16)

    on_keys = sorted(onset_frac_list.keys())
    max_ok = max((len(k) for k in on_keys), default=1)
    payload["onset_frac_keys"] = np.array(on_keys, dtype=f"<U{max_ok}")
    payload["onset_frac_vals"] = np.array([float(np.median(onset_frac_list[k])) for k in on_keys], dtype=np.float32)
    payload["onset_ms_vals"] = np.array([float(np.median(onset_ms_list[k])) for k in on_keys], dtype=np.float32)

    uv_keys = sorted(onset_uv_list.keys())
    max_uvk = max((len(k) for k in uv_keys), default=1)
    payload["onset_uv_keys"] = np.array(uv_keys, dtype=f"<U{max_uvk}")
    payload["onset_uv_vals"] = np.array([float(np.median(onset_uv_list[k])) for k in uv_keys], dtype=np.float32)

    payload["sil_cep64"] = sil_cep64
    payload["sil_bap6"] = sil_bap6
    payload["speaker_f0_med_hz"] = np.array([speaker_f0_med_hz], dtype=np.float32)
    payload["ref_log_amp"] = np.array([float(np.median(utt_log_refs))], dtype=np.float32)
    payload["n_train_utts"] = np.array([n_train], dtype=np.int32)
    payload["c_dim"] = np.array([c_dim], dtype=np.int32)
    payload["is_trueenv"] = np.array([0], dtype=np.int32)

    OUT_KB_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_kb = OUT_KB_PATH.with_suffix(".npz.tmp")
    with open(tmp_kb, "wb") as f:
        np.savez_compressed(f, **payload)
    os.replace(tmp_kb, OUT_KB_PATH)

    kb7_m = AcousticKnowledgeStage7.load(OUT_KB_PATH)
    assert kb7_m.n_train_utts == n_train and not kb7_m.is_trueenv

    summary = {
        "speaker": "Neuvillette (48 kHz studio)",
        "tier": "tier3_v3",
        "ml_weights_mb": 0.0,
        "n_train_utts": n_train,
        "n_heldout_utts": len(held_recs),
        "is_trueenv": False,
        "single_speaker_pure": True,
        "clean_finals": f"{n_fin_clean}/{n_fin_total}",
        "missing_finals_filled_within_spk": missing_finals,
        "n_on_o_ridge": len(w_on_o),
        "n_fin_oft": len(m_fin_oft),
        "n_w_oft": len(w_oft),
        "ref_log_amp": round(float(payload["ref_log_amp"][0]), 4),
        "npz_size_mb": round(OUT_KB_PATH.stat().st_size / (1024 * 1024), 2),
        "speaker_f0_med_hz": round(float(payload["speaker_f0_med_hz"][0]), 2),
        "build_time_s": round(time.perf_counter() - t0, 2),
    }
    OUT_SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[build-kb] Saved pure studio Male Stage 7 KB v3:", json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def step_build_prosody(n_tritones: int = 125, n_folds: int = 5) -> dict:
    """Train native male Two-Pass Xu-Coarticulation prosody tables on zh_train & tune on held20."""
    import math
    import pickle
    from collections import Counter, defaultdict
    from exp_20_pybot_larynx.acoustics.knowledge_stage7 import STAGE7_MALE_KNOWLEDGE_PATH, AcousticKnowledgeStage7
    from exp_20_pybot_larynx.frontend.build_prosody_stage7 import _solve_ridge_stats
    from exp_20_pybot_larynx.frontend.prosody_stage7 import (
        DEFAULT_FINALS_VOCAB,
        DEFAULT_ONSETS_VOCAB,
        PROSODY_S7_MALE_SUMMARY_PATH,
        PROSODY_S7_MALE_TABLES_PATH,
        ProsodyStage7Model,
        clear_stage7_prosody_cache,
        compute_unit_context_s7,
        extract_prosody_stage7_pass1_features,
        extract_prosody_stage7_pass2_features,
        predict_prosody_stage7,
    )

    if not PROSODY_RECORDS_PATH.exists():
        raise FileNotFoundError(f"Missing {PROSODY_RECORDS_PATH}. Run --build-kb first.")

    t0 = time.perf_counter()
    with open(PROSODY_RECORDS_PATH, "rb") as f:
        pdata = pickle.load(f)
    kb7_m = AcousticKnowledgeStage7.load(STAGE7_MALE_KNOWLEDGE_PATH)

    train_recs: dict[str, dict] = pdata["train_records"]
    held_recs: dict[str, dict] = pdata["held_records"]

    aligned = []
    tritone_cnt: Counter[tuple[int, int, int]] = Counter()
    onset_set: set[str] = set(DEFAULT_ONSETS_VOCAB)
    final_set: set[str] = set(DEFAULT_FINALS_VOCAB)
    dur_acc: dict[tuple[int, int, int, int, int], list[float]] = defaultdict(list)
    uv_ofg_acc: dict[str, list[float]] = defaultdict(list)
    uv_o_acc: dict[str, list[float]] = defaultdict(list)

    for uid in sorted(train_recs.keys()):
        rec = train_recs[uid]
        syls = rec["syls"]
        try:
            pro = predict_prosody_rules(rec["text"], kb7_m, style="auto")
        except Exception:
            continue
        units = pro["units"]
        if len(units) != len(syls):
            continue
        ctxs = compute_unit_context_s7(units)
        fold_id = len(aligned) % n_folds
        aligned.append((fold_id, uid, units, ctxs, syls))
        for u, c, sr_row in zip(units, ctxs, syls):
            tritone_cnt[(c["pt"], c["t"], c["nt"])] += 1
            onset_set.add(c["o"])
            if c["f"]:
                final_set.add(c["f"])
            real_dur = float(sr_row[5])
            d_log = math.log(max(30.0, real_dur) / max(60.0, float(u["duration_ms"])))
            dur_acc[(c["om_id"], c["fg_id"], c["t"], c["wpos_id"], c["brk_ge2"])].append(d_log)
            uv_f = float(sr_row[7])
            if c["o"] and uv_f >= 0.0:
                uv_ofg_acc[f"{c['o']}|{c['fg']}"].append(uv_f)
                uv_o_acc[c["o"]].append(uv_f)

    tritone_vocab = [k for k, _ in tritone_cnt.most_common(n_tritones)]
    tritone_map = {k: i for i, k in enumerate(tritone_vocab)}
    onsets_vocab = sorted(onset_set)
    onset_map = {k: i for i, k in enumerate(onsets_vocab)}
    finals_vocab = sorted(final_set)
    final_map = {k: i for i, k in enumerate(finals_vocab)}

    n_tot = sum(len(x[2]) for x in aligned)
    d1 = extract_prosody_stage7_pass1_features(
        aligned[0][2], ctxs=aligned[0][3], tritone_map=tritone_map, n_tritones=len(tritone_vocab),
        onset_map=onset_map, n_onsets=len(onsets_vocab), final_map=final_map, n_finals=len(finals_vocab),
    ).shape[1]

    X1_all = np.empty((n_tot, d1), dtype=np.float64)
    Y_f3_res = np.empty((n_tot, 3), dtype=np.float64)
    Y_dur = np.empty(n_tot, dtype=np.float64)
    Y_ondur = np.empty(n_tot, dtype=np.float64)
    M_ondur = np.zeros(n_tot, dtype=bool)
    Y_gain = np.empty(n_tot, dtype=np.float64)
    Fold_ids = np.empty(n_tot, dtype=np.int32)
    Base_f3_all = np.empty((n_tot, 3), dtype=np.float64)
    Utt_slices = []

    cursor = 0
    for fold_id, _uid, units, ctxs, syls in aligned:
        nu = len(units)
        X1_all[cursor : cursor + nu] = extract_prosody_stage7_pass1_features(
            units, ctxs=ctxs, tritone_map=tritone_map, n_tritones=len(tritone_vocab),
            onset_map=onset_map, n_onsets=len(onsets_vocab), final_map=final_map, n_finals=len(finals_vocab),
        )
        Fold_ids[cursor : cursor + nu] = fold_id
        c0s = [float(row[10]) for row in syls]
        c0_med = float(np.median(c0s)) if c0s else 0.0
        for j, (u, row) in enumerate(zip(units, syls)):
            gi = cursor + j
            p3 = np.asarray(u["f0_3pt_st"], dtype=np.float64)
            r3 = np.asarray(row[9], dtype=np.float64)
            Base_f3_all[gi] = p3
            Y_f3_res[gi] = np.clip(r3 - p3, -9.0, 9.0)
            Y_dur[gi] = float(np.clip(math.log(max(30.0, float(row[5])) / max(60.0, float(u["duration_ms"]))), -0.85, 0.85))
            real_on = float(row[6])
            pred_on = float(u.get("onset_ms", 0.0))
            if ctxs[j]["o"] and real_on >= 5.0 and pred_on >= 5.0:
                Y_ondur[gi] = float(np.clip(math.log(real_on / pred_on), -0.85, 0.85))
                M_ondur[gi] = True
            else:
                Y_ondur[gi] = 0.0
            real_rel_db = (float(row[10]) - c0_med) * 0.383
            Y_gain[gi] = float(np.clip(real_rel_db - float(u.get("gain_db", 0.0)), -5.5, 5.5))
        Utt_slices.append((fold_id, cursor, cursor + nu, units, ctxs))
        cursor += nu
    assert cursor == n_tot

    x1_mean = np.mean(X1_all, axis=0)
    x1_std = np.std(X1_all, axis=0)
    x1_mean[0] = 0.0
    x1_std[0] = 1.0
    x1_std = np.where(x1_std < 1e-4, 1.0, x1_std)
    Z1_all = (X1_all - x1_mean[None, :]) / x1_std[None, :]
    Z1_all[:, 0] = 1.0

    XtX_1 = Z1_all.T @ Z1_all
    XtY_f3 = Z1_all.T @ Y_f3_res
    XtY_dur = Z1_all.T @ Y_dur
    XtY_gain = Z1_all.T @ Y_gain
    Z1_on = Z1_all[M_ondur]
    XtX_on = Z1_on.T @ Z1_on
    XtY_on = Z1_on.T @ Y_ondur[M_ondur]

    fold_XtX, fold_XtY = [], []
    for k in range(n_folds):
        mk = Fold_ids == k
        Zk = Z1_all[mk]
        fold_XtX.append(Zk.T @ Zk)
        fold_XtY.append(Zk.T @ Y_f3_res[mk])

    p1_lams = (30.0, 100.0, 300.0, 1000.0, 3000.0)
    w_f0_p1_grid, oof_p1_by_lam = {}, {}
    for lam in p1_lams:
        w_f0_p1_grid[lam] = _solve_ridge_stats(XtX_1, XtY_f3, lam)
        oof = np.empty_like(Y_f3_res)
        for k in range(n_folds):
            mk = Fold_ids == k
            wk = _solve_ridge_stats(XtX_1 - fold_XtX[k], XtY_f3 - fold_XtY[k], lam)
            oof[mk] = Z1_all[mk] @ wk
        oof_p1_by_lam[lam] = oof

    w_dur_grid = {lam: _solve_ridge_stats(XtX_1, XtY_dur, lam) for lam in (100.0, 300.0, 1000.0, 3000.0, 10000.0)}
    w_on_grid = {lam: _solve_ridge_stats(XtX_on, XtY_on, lam) for lam in (50.0, 150.0, 500.0, 1500.0)}
    w_gain_grid = {lam: _solve_ridge_stats(XtX_1, XtY_gain, lam) for lam in (50.0, 150.0, 500.0, 1500.0)}

    dur_k = sorted(dur_acc.keys())
    dur_v = [float(np.clip((len(dur_acc[k]) / (len(dur_acc[k]) + 20.0)) * float(np.mean(dur_acc[k])), -0.25, 0.25)) for k in dur_k]
    dur_ctx_map = dict(zip(dur_k, dur_v))

    uv_o_med = {o: float(np.clip(np.median(vals), 0.25, 0.96)) for o, vals in uv_o_acc.items()}
    uv_ofg_map = {}
    for k, vals in uv_ofg_acc.items():
        o_p = k.split("|", 1)[0]
        prior = uv_o_med.get(o_p, 0.78)
        ws = len(vals) / (len(vals) + 10.0)
        uv_ofg_map[k] = float(np.clip(ws * float(np.median(vals)) + (1.0 - ws) * prior, 0.25, 0.96))

    # Build zero-leakage held20 tuning items
    dev_items = []
    for uid in sorted(held_recs.keys()):
        rec = held_recs[uid]
        syls = rec["syls"]
        try:
            pro_r = predict_prosody_rules(rec["text"], kb7_m, style="auto")
        except Exception:
            continue
        units_r = pro_r["units"]
        if len(units_r) != len(syls):
            continue
        ctxs_r = compute_unit_context_s7(units_r)
        X1_d = extract_prosody_stage7_pass1_features(
            units_r, ctxs=ctxs_r, tritone_map=tritone_map, n_tritones=len(tritone_vocab),
            onset_map=onset_map, n_onsets=len(onsets_vocab), final_map=final_map, n_finals=len(finals_vocab),
        )
        Z1_d = (X1_d - x1_mean[None, :]) / x1_std[None, :]
        Z1_d[:, 0] = 1.0
        c0s = [float(row[10]) for row in syls]
        c0_med = float(np.median(c0s)) if c0s else 0.0
        dev_items.append({
            "uid": uid,
            "text": rec["text"],
            "units_rule": units_r,
            "ctxs": ctxs_r,
            "Z1": Z1_d,
            "base_f3": np.array([u["f0_3pt_st"] for u in units_r], dtype=np.float64),
            "base_dur": np.array([float(u["duration_ms"]) for u in units_r], dtype=np.float64),
            "base_on": np.array([float(u.get("onset_ms", 0.0)) for u in units_r], dtype=np.float64),
            "base_gain": np.array([float(u.get("gain_db", 0.0)) for u in units_r], dtype=np.float64),
            "d_ctx": np.array([dur_ctx_map.get((c["om_id"], c["fg_id"], c["t"], c["wpos_id"], c["brk_ge2"]), 0.0) for c in ctxs_r], dtype=np.float64),
            "real_f3": np.array([row[9] for row in syls], dtype=np.float64),
            "real_dur": np.array([float(row[5]) for row in syls], dtype=np.float64),
            "real_on": np.array([float(row[6]) for row in syls], dtype=np.float64),
            "has_on": np.array([bool(ctxs_r[j]["o"] and float(syls[j][6]) >= 5.0) for j in range(len(syls))], dtype=bool),
            "real_rel_db": np.array([(float(row[10]) - c0_med) * 0.383 for row in syls], dtype=np.float64),
        })

    rule_metrics = {
        "f0_3pt_mae": round(float(np.mean([np.mean(np.abs(it["base_f3"] - it["real_f3"])) for it in dev_items])), 4),
        "dur_mae_ms": round(float(np.mean([np.mean(np.abs(it["base_dur"] - it["real_dur"])) for it in dev_items])), 3),
        "ondur_mae_ms": round(float(np.mean([np.mean(np.abs(it["base_on"][it["has_on"]] - it["real_on"][it["has_on"]])) for it in dev_items if np.any(it["has_on"])])), 3),
        "gain_mae_db": round(float(np.mean([np.mean(np.abs(it["base_gain"] - it["real_rel_db"])) for it in dev_items])), 4),
    }
    print(f"[build-prosody] held20 ({len(dev_items)} utts) Rules baseline: {rule_metrics}", flush=True)

    best_f0 = None
    for lam_p1 in p1_lams:
        oof_df1 = oof_p1_by_lam[lam_p1]
        for w_p1_fit in (0.60, 0.75, 0.90):
            p1_tot_oof = Base_f3_all + w_p1_fit * oof_df1
            X2_all = np.empty((n_tot, 34), dtype=np.float64)
            for _fid, c0_i, c1_i, u_list, c_list in Utt_slices:
                X2_all[c0_i:c1_i] = extract_prosody_stage7_pass2_features(u_list, p1_tot_oof[c0_i:c1_i], ctxs=c_list)
            x2_mean = np.mean(X2_all, axis=0)
            x2_std = np.std(X2_all, axis=0)
            x2_mean[0] = 0.0
            x2_std[0] = 1.0
            x2_std = np.where(x2_std < 1e-4, 1.0, x2_std)
            Z2_all = (X2_all - x2_mean[None, :]) / x2_std[None, :]
            Z2_all[:, 0] = 1.0
            XtX_2 = Z2_all.T @ Z2_all
            XtY_2 = Z2_all.T @ (Y_f3_res - w_p1_fit * oof_df1)

            W1 = w_f0_p1_grid[lam_p1]
            dev_p1, dev_Z2 = [], []
            for it in dev_items:
                df1_d = it["Z1"] @ W1
                p1_d = it["base_f3"] + w_p1_fit * df1_d
                X2_d = extract_prosody_stage7_pass2_features(it["units_rule"], p1_d, ctxs=it["ctxs"])
                Z2_d = (X2_d - x2_mean[None, :]) / x2_std[None, :]
                Z2_d[:, 0] = 1.0
                dev_p1.append(df1_d)
                dev_Z2.append(Z2_d)

            for lam_p2 in (30.0, 100.0, 500.0, 2000.0):
                W2 = _solve_ridge_stats(XtX_2, XtY_2, lam_p2)
                for w_p2 in (0.0, 0.45, 0.70, 0.90):
                    maes = []
                    for idx_d, it in enumerate(dev_items):
                        df = np.clip(w_p1_fit * dev_p1[idx_d] + w_p2 * (dev_Z2[idx_d] @ W2), -6.0, 6.0)
                        maes.append(float(np.mean(np.abs((it["base_f3"] + df) - it["real_f3"]))))
                    mae = float(np.mean(maes))
                    if best_f0 is None or mae < best_f0["mae"]:
                        best_f0 = {
                            "mae": round(mae, 4), "lam_p1": lam_p1, "w_p1": w_p1_fit,
                            "lam_p2": lam_p2, "w_p2": w_p2, "W1": W1, "x2_mean": x2_mean, "x2_std": x2_std, "W2": W2,
                        }

    best_dur = None
    for lam_d, W_d in w_dur_grid.items():
        preds_d = [it["Z1"] @ W_d for it in dev_items]
        for w_d in (0.35, 0.55, 0.75, 0.95):
            for w_dc in (0.0, 0.25, 0.45):
                errs = [
                    float(np.mean(np.abs(np.clip(it["base_dur"] * np.exp(np.clip(w_d * preds_d[i] + w_dc * it["d_ctx"], -0.35, 0.35)), 60.0, 380.0) - it["real_dur"])))
                    for i, it in enumerate(dev_items)
                ]
                mae = float(np.mean(errs))
                if best_dur is None or mae < best_dur["mae"]:
                    best_dur = {"mae": round(mae, 3), "lam": lam_d, "w_dur": w_d, "w_dur_ctx": w_dc, "W": W_d}

    best_on = None
    for lam_o, W_o in w_on_grid.items():
        preds_o = [it["Z1"] @ W_o for it in dev_items]
        for w_o in (0.25, 0.45, 0.65, 0.85):
            errs = []
            for i, it in enumerate(dev_items):
                ho = it["has_on"]
                if not np.any(ho):
                    continue
                ol = np.clip(w_o * preds_o[i][ho], -0.35, 0.35)
                pon = np.clip(it["base_on"][ho] * np.exp(ol), 12.0, np.minimum(200.0, it["real_dur"][ho] - 20.0))
                errs.append(float(np.mean(np.abs(pon - it["real_on"][ho]))))
            mae = float(np.mean(errs))
            if best_on is None or mae < best_on["mae"]:
                best_on = {"mae": round(mae, 3), "lam": lam_o, "w_ondur": w_o, "W": W_o}

    best_gain = None
    for lam_g, W_g in w_gain_grid.items():
        preds_g = [it["Z1"] @ W_g for it in dev_items]
        for w_g in (0.20, 0.40, 0.65, 0.85):
            errs, stds = [], []
            for i, it in enumerate(dev_items):
                pg = np.clip(it["base_gain"] + np.clip(w_g * preds_g[i], -3.0, 3.0), -5.5, 5.5)
                errs.append(float(np.mean(np.abs(pg - it["real_rel_db"]))))
                if len(pg) >= 2:
                    stds.append(float(np.std(pg)))
            gstd = float(np.median(stds))
            if gstd < 1.50:
                continue
            mae = float(np.mean(errs))
            if best_gain is None or mae < best_gain["mae"]:
                best_gain = {"mae": round(mae, 4), "std": round(gstd, 4), "lam": lam_g, "w_gain": w_g, "W": W_g}
    if best_gain is None:
        best_gain = {"mae": rule_metrics["gain_mae_db"], "std": 0.0, "lam": 500.0, "w_gain": 0.20, "W": w_gain_grid[500.0]}

    assert best_f0 is not None and best_dur is not None and best_on is not None
    weights = {
        "w_f0_p1": float(best_f0["w_p1"]),
        "w_f0_p2": float(best_f0["w_p2"]),
        "w_dur": float(best_dur["w_dur"]),
        "w_dur_ctx": float(best_dur["w_dur_ctx"]),
        "w_ondur": float(best_on["w_ondur"]),
        "w_gain": float(best_gain["w_gain"]),
        "w_uv": 1.0,
    }
    uv_ofg_keys = sorted(uv_ofg_map.keys())
    uv_o_keys = sorted(uv_o_med.keys())
    max_on = max((len(x) for x in onsets_vocab), default=1)
    max_fi = max((len(x) for x in finals_vocab), default=1)
    max_ofg = max((len(x) for x in uv_ofg_keys), default=1)
    max_o = max((len(x) for x in uv_o_keys), default=1)

    PROSODY_S7_MALE_TABLES_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = PROSODY_S7_MALE_TABLES_PATH.with_suffix(".npz.tmp")
    with open(tmp_p, "wb") as f:
        np.savez_compressed(
            f,
            tritone_vocab=np.array(tritone_vocab, dtype=np.int16) if tritone_vocab else np.zeros((0, 3), dtype=np.int16),
            onsets_vocab=np.array(onsets_vocab, dtype=f"<U{max_on}"),
            finals_vocab=np.array(finals_vocab, dtype=f"<U{max_fi}"),
            x1_mean=x1_mean.astype(np.float32),
            x1_std=x1_std.astype(np.float32),
            w_f0_p1=best_f0["W1"].astype(np.float32),
            x2_mean=best_f0["x2_mean"].astype(np.float32),
            x2_std=best_f0["x2_std"].astype(np.float32),
            w_f0_p2=best_f0["W2"].astype(np.float32),
            w_dur=best_dur["W"].astype(np.float32),
            w_ondur=best_on["W"].astype(np.float32),
            w_gain=best_gain["W"].astype(np.float32),
            dur_ctx_keys=np.array(dur_k, dtype=np.int16) if dur_k else np.zeros((0, 5), dtype=np.int16),
            dur_ctx_vals=np.array(dur_v, dtype=np.float32),
            onset_uv_ofg_keys=np.array(uv_ofg_keys, dtype=f"<U{max_ofg}") if uv_ofg_keys else np.array([], dtype="<U1"),
            onset_uv_ofg_vals=np.array([uv_ofg_map[k] for k in uv_ofg_keys], dtype=np.float32),
            onset_uv_o_keys=np.array(uv_o_keys, dtype=f"<U{max_o}") if uv_o_keys else np.array([], dtype="<U1"),
            onset_uv_o_vals=np.array([uv_o_med[k] for k in uv_o_keys], dtype=np.float32),
            weight_keys=np.array(list(weights.keys()), dtype="<U16"),
            weight_vals=np.array(list(weights.values()), dtype=np.float32),
            matched_utts=np.array([len(aligned)], dtype=np.int32),
        )
    os.replace(tmp_p, PROSODY_S7_MALE_TABLES_PATH)
    clear_stage7_prosody_cache()

    # Verify auto-routing picks PROSODY_S7_MALE_TABLES_PATH via predict_prosody_stage7
    mdl = ProsodyStage7Model(PROSODY_S7_MALE_TABLES_PATH)
    assert mdl.loaded
    e2e_f3, e2e_dur, e2e_on, e2e_g = [], [], [], []
    for it in dev_items:
        p7 = predict_prosody_stage7(it["text"], kb7_m)["units"]
        f3_7 = np.array([u["f0_3pt_st"] for u in p7], dtype=np.float64)
        dur_7 = np.array([float(u["duration_ms"]) for u in p7], dtype=np.float64)
        on_7 = np.array([float(u.get("onset_ms", 0.0)) for u in p7], dtype=np.float64)
        g_7 = np.array([float(u.get("gain_db", 0.0)) for u in p7], dtype=np.float64)
        e2e_f3.append(float(np.mean(np.abs(f3_7 - it["real_f3"]))))
        e2e_dur.append(float(np.mean(np.abs(dur_7 - it["real_dur"]))))
        ho = it["has_on"]
        if np.any(ho):
            e2e_on.append(float(np.mean(np.abs(on_7[ho] - it["real_on"][ho]))))
        e2e_g.append(float(np.mean(np.abs(g_7 - it["real_rel_db"]))))

    summary = {
        "matched_train_utts": len(aligned),
        "held20_utts": len(dev_items),
        "rules_baseline": rule_metrics,
        "male_stage7_held20": {
            "f0_3pt_mae": round(float(np.mean(e2e_f3)), 4),
            "dur_mae_ms": round(float(np.mean(e2e_dur)), 3),
            "ondur_mae_ms": round(float(np.mean(e2e_on)), 3),
            "gain_mae_db": round(float(np.mean(e2e_g)), 4),
        },
        "weights": weights,
        "npz_kb": round(PROSODY_S7_MALE_TABLES_PATH.stat().st_size / 1024.0, 1),
        "build_time_s": round(time.perf_counter() - t0, 2),
    }
    PROSODY_S7_MALE_SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[build-prosody] Saved Native Male Prosody v3:", json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def step_build_profile() -> dict:
    """Rebuild analyzer-matched base_speaker_profile_male.json from pure Neuvillette KB + prosody."""
    from dataclasses import replace as dc_replace
    from numpy.fft import rfftfreq
    from exp_20_pybot_larynx.acoustics.build_stage7_male_knowledge import (
        _MALE_CAL_TEXTS,
        N_FFT,
        OUT_PROFILE_PATH,
        _rms_norm,
    )
    from exp_20_pybot_larynx.rules import default_stage5_rules
    from exp_20_pybot_larynx.acoustics.knowledge_stage7 import (
        DEFAULT_UV_LEVEL_BOOST_DB_S7,
        STAGE7_MALE_KNOWLEDGE_PATH,
        AcousticKnowledgeStage7,
    )
    from exp_20_pybot_larynx.clone.profile import (
        _populate_source_trueharm_fields,
        extract_clone_profile,
        extract_clone_profile_from_wavs,
        load_base_male_speaker_profile,
        normalize_env_shared_band,
        save_voiced_pool,
        voiced_pool_path_for,
    )
    from exp_20_pybot_larynx.frontend.prosody_stage7 import clear_stage7_prosody_cache
    from exp_20_pybot_larynx.arbiter import Arbiter
    from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
    from pybot_webui.crossling import build_zh_run_control
    from pybot_webui.presets import VoiceParams

    clear_stage7_prosody_cache()
    kb_m = AcousticKnowledgeStage7.load(STAGE7_MALE_KNOWLEDGE_PATH)
    align_doc = json.loads(ALIGN_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    wav_by_id = {u["id"]: Path(u["path"]) for u in manifest["utterances"]}
    train_wavs = sorted(wav_by_id[uid] for uid in align_doc["zh_train"].keys() if uid in wav_by_id)
    pick_dry = [train_wavs[i] for i in np.linspace(0, len(train_wavs) - 1, min(60, len(train_wavs)), dtype=int)]

    dry_prof = extract_clone_profile_from_wavs(pick_dry, name="Neuvillette-Dry", profile_id="zh_male_neuvillette_dry")
    coh_m = dry_prof.reconstruct_coherent_phasor()

    arbiter = Arbiter()
    rules5 = default_stage5_rules()
    freqs = rfftfreq(N_FFT, 1.0 / SR)
    waves, ctrl_envs, ctrl_baps, ctrl_f0s, ctrl_vidxs = [], [], [], [], []

    for idx_u, txt in enumerate(_MALE_CAL_TEXTS):
        vp = VoiceParams(seed=7300 + idx_u)
        ctrl, _ = build_zh_run_control(txt, f"male_studio_cal_{idx_u}", kb_m, arbiter, rules5, vp)
        vm = ctrl.voiced & (ctrl.f0_hz > 40.0)
        if np.any(vm):
            ctrl_envs.append(normalize_env_shared_band(ctrl.log_env[vm], freqs))
            ctrl_baps.append(np.clip(ctrl.bap[vm], 0.004, 0.985))
            ctrl_f0s.append(ctrl.f0_hz[vm])
            ctrl_vidxs.append(np.flatnonzero(vm).astype(np.int32))
        wav = synthesize_larynx_v2(
            ctrl,
            glottal_mode="dynamic_coherent",
            coherent_phasor=coh_m,
            uv_level_boost_db=DEFAULT_UV_LEVEL_BOOST_DB_S7,
            seed=7300 + idx_u,
        )
        waves.append(_rms_norm(wav, target_dbfs=-20.0))

    prof_m = extract_clone_profile(
        waves,
        name="Neuvillette-Studio (Stage7 Male Base v5)",
        profile_id="zh_male_stage7_v5",
        orig_sr_hint=SR,
        include_codebook=False,
    )
    prof_m = _populate_source_trueharm_fields(
        prof_m, ctrl_envs, ctrl_baps, ctrl_f0s, max_kv=128, ctrl_v_indices=ctrl_vidxs,
    )
    prof_m = dc_replace(
        prof_m,
        glottal_phase_re=list(dry_prof.glottal_phase_re),
        glottal_phase_im=list(dry_prof.glottal_phase_im),
        glottal_phase_frames=int(dry_prof.glottal_phase_frames),
    )
    tmp_pr = OUT_PROFILE_PATH.with_suffix(".json.tmp")
    tmp_pr.write_text(prof_m.to_json(), encoding="utf-8")
    os.replace(tmp_pr, OUT_PROFILE_PATH)
    if prof_m.voiced_pool is not None:
        save_voiced_pool(voiced_pool_path_for(OUT_PROFILE_PATH), prof_m.voiced_pool)
    load_base_male_speaker_profile.cache_clear()

    meta = {
        "profile_id": prof_m.profile_id,
        "dry_f0_hz": dry_prof.f0_median_hz,
        "cal_f0_hz": prof_m.f0_median_hz,
        "cal_f14_hz": prof_m.true_f14_hz,
        "cal_mel_q32_std": round(float(np.std(prof_m.true_env_mel_q32)), 4) if prof_m.true_env_mel_q32 else 0.0,
        "cal_rate_hz": prof_m.syllable_rate_hz,
        "cal_pause_ms": prof_m.mean_pause_ms,
    }
    print("[build-profile] Saved analyzer-matched male base profile v3:", json.dumps(meta, ensure_ascii=False), flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Build studio male Stage 7 KB + prosody (Tier 3 v3)")
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--force-download", action="store_true")
    ap.add_argument("--proxy", default=PROXY_URL)
    ap.add_argument("--decode", action="store_true")
    ap.add_argument("--force-decode", action="store_true")
    ap.add_argument("--align", action="store_true")
    ap.add_argument("--force-align", action="store_true")
    ap.add_argument("--build-kb", action="store_true")
    ap.add_argument("--build-prosody", action="store_true")
    ap.add_argument("--build-profile", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.download_only:
        step_download(proxy=args.proxy, force=args.force_download)
    if args.decode:
        step_decode_and_manifest(force=args.force_decode)
    if args.align:
        step_align(force=args.force_align)
    if args.build_kb:
        step_build_kb(max_workers=args.workers)
    if args.build_prosody:
        step_build_prosody()
    if args.build_profile:
        step_build_profile()


if __name__ == "__main__":
    main()
