"""Build crisp broadcast Chinese Male Stage 7 base from AISHELL-3 Northern baritones (Tier 3 v6).

Zero neural networks (0.0 MB ML weights). Replaces the theatrical 1,065-utterance
Neuvillette game-acting base (5-EM blind GMM-HMM alignment) with 6 directly
auditioned, accent-free Northern studio broadcast male speakers (~2,700 utterances)
featuring:
- 44.1 kHz studio recordings resampled to 24 kHz PCM_16 (-20.0 dBFS active RMS)
- Gold human-annotated `.interval` Praat TextGrid phone boundaries (BZNSYP parity)
- Gold `#1/#2/#3/#4` prosody labels and tone-sandhi pinyin from `prosody.txt`
- Pure-DSP 4-formant PCHIP vocal-tract alignment + smooth cepstral LTAS (q<=16)
  mapping twin speakers onto Anchor `SSB1863` without spectral blurring
- Native Two-Pass Xu-Coarticulation prosody tables & analyzer-matched base profile
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import copy
from dataclasses import replace as dc_replace
import io
import json
import math
import os
from pathlib import Path
import pickle
import re
import shutil
import struct
import sys
import time
from typing import Any
import urllib.request
import zlib

import numpy as np
from scipy.fft import rfftfreq
import soundfile as sf

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = EXP_DIR.parent
LEGACY_ROOT = ROOT_DIR / "legacy"
for _p in (str(ROOT_DIR), str(LEGACY_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, N_CEP, N_FFT, SR  # noqa: E402
from exp_20_pybot_larynx.acoustics import build_stage7_male_studio as bms  # noqa: E402
from exp_20_pybot_larynx.acoustics.build_knowledge import _bin_segment  # noqa: E402
from exp_20_pybot_larynx.acoustics.build_stage5_knowledge import _build_medoid_table_s5  # noqa: E402
from exp_20_pybot_larynx.acoustics.build_stage7_knowledge import (  # noqa: E402
    D_ACOUSTIC_FEAT_S7,
    N_COARSE_CEP_S7,
    _fit_ridge,
    _pack_protos,
    _pack_weights,
    extract_stage7_acoustic_features,
)
from exp_20_pybot_larynx.acoustics.build_stage7_male_knowledge import (  # noqa: E402
    _MALE_CAL_TEXTS,
    N_FINAL_BINS_S2,
    N_ONSET_BINS_S2,
    OUT_KB_PATH,
    OUT_PROFILE_PATH,
    OUT_SUMMARY_PATH,
    _male_worker_init,
    _pack_medoid_dict,
)
from exp_20_pybot_larynx.acoustics.knowledge import normalize_of  # noqa: E402
from exp_20_pybot_larynx.acoustics.knowledge_stage2 import (  # noqa: E402
    _load_medoid_table,
    encode_next_place,
    encode_prev_fg,
)
from exp_20_pybot_larynx.acoustics.knowledge_stage7 import (  # noqa: E402
    DEFAULT_UV_LEVEL_BOOST_DB_S7,
    STAGE7_MALE_KNOWLEDGE_PATH,
    AcousticKnowledgeStage7,
    classify_final_group,
    classify_onset_manner,
    classify_onset_place,
)
from exp_20_pybot_larynx.arbiter import NEPER_TO_DB, OBSTRUENT_MANNERS, Arbiter  # noqa: E402
from exp_20_pybot_larynx.clone.adapter import _warp_log_env_3formant  # noqa: E402
from exp_20_pybot_larynx.clone.profile import (  # noqa: E402
    _populate_source_trueharm_fields,
    extract_clone_profile,
    load_base_male_speaker_profile,
    normalize_env_shared_band,
    save_voiced_pool,
    voiced_pool_path_for,
)
from exp_20_pybot_larynx.frontend.prosody_stage7 import clear_stage7_prosody_cache  # noqa: E402
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep  # noqa: E402
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2  # noqa: E402
from exp_20_pybot_larynx.rules import default_stage5_rules  # noqa: E402
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm  # noqa: E402
from exp_v15_bznsyp_tts.index_bznsyp_v15 import (  # noqa: E402
    _normalize_bz_pinyin,
    _parse_interval_file,
    _parse_prosody_text,
    read_bznsyp_wav_24k,
)
from pybot_webui.crossling import build_zh_run_control  # noqa: E402
from pybot_webui.presets import VoiceParams  # noqa: E402

ANCHOR_SPEAKER = "SSB1863"
N_ONSET_BINS_V7 = 8
N_FINAL_BINS_V7 = 14
N_COARSE_CEP_V7 = 16
_BAP_CAL_6 = np.array([0.40, 0.42, 0.55, 0.75, 0.86, 0.92], dtype=np.float64)


def _build_broadcast_studio_eq(sr: int = SR, n_fft: int = N_FFT) -> np.ndarray:
    """Smooth log-frequency studio condenser presence EQ (Neper) correcting AISHELL-3 room-mic roll-off."""
    freqs = rfftfreq(n_fft, 1.0 / sr)
    log2f = np.log2(np.maximum(freqs, 60.0))
    knot_hz = np.array([60.0, 180.0, 450.0, 900.0, 1600.0, 3000.0, 4500.0, 7000.0, 9500.0, 11500.0, 12000.0])
    knot_db = np.array([-1.8, -1.8, 0.0, 0.0, 1.5, 2.8, 2.6, 1.5, 0.4, 0.0, 0.0])
    eq_db = np.interp(log2f, np.log2(knot_hz), knot_db)
    return (eq_db / NEPER_TO_DB).astype(np.float64)


_BROADCAST_STUDIO_EQ = _build_broadcast_studio_eq()
BROADCAST_SPEAKERS: tuple[str, ...] = (
    "SSB1863",
    "SSB0784",
    "SSB0273",
    "SSB0966",
    "SSB0394",
    "SSB0590",
)

RAW_DIR = EXP_DIR / "crossling_data" / "zh_male_broadcast"
WAV24_DIR = RAW_DIR / "wav24k"
MANIFEST_PATH = RAW_DIR / "manifest_broadcast.json"
PROSODY_RECORDS_PATH = RAW_DIR / "broadcast_prosody_records.pkl"

MODELSCOPE_OSS_TREE_URL = "https://www.modelscope.cn/api/v1/datasets/speech_tts/AISHELL-3/oss/tree?Root="
DEFAULT_CD_CACHE_PATHS: tuple[Path, ...] = (
    RAW_DIR / "aishell3_cd.pkl",
    Path(
        r"C:\Users\MECHREVO\.gemini\antigravity\brain\0b2ea666-4202-465b-852b-4e56ad0854c1\scratch\aishell3_cd.pkl"
    ),
)

_ALL_UV_OBST = bms._ALL_UV_OBST


def _get_aishell3_oss_url_and_size() -> tuple[str, int]:
    req = urllib.request.Request(MODELSCOPE_OSS_TREE_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        info = json.loads(resp.read().decode("utf-8"))["Data"][0]
    return str(info["Url"]), int(info["Size"])


def _fetch_range(url: str, start: int, end: int, retries: int = 4) -> bytes:
    last_err: Exception | None = None
    for att in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={start}-{end}"},
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            if len(data) == (end - start + 1):
                return data
            raise IOError(f"Short range read: {len(data)} != {end - start + 1}")
        except Exception as exc:
            last_err = exc
            time.sleep(0.6 * (att + 1))
    raise RuntimeError(f"Range {start}-{end} failed after {retries} attempts: {last_err}")


def _load_or_fetch_cd(zurl: str, zsize: int) -> dict[str, tuple[int, int, int, int]]:
    for cand in DEFAULT_CD_CACHE_PATHS:
        if cand.is_file():
            with open(cand, "rb") as f:
                data = pickle.load(f)
            if "entries" in data and len(data["entries"]) > 10000:
                print(f"[download] Loaded cached AISHELL-3 Central Directory: {cand} ({len(data['entries'])} entries)", flush=True)
                return data["entries"]

    print("[download] Fetching AISHELL-3 ZIP64 Central Directory via HTTP Range...", flush=True)
    tail = _fetch_range(zurl, max(0, zsize - 65536), zsize - 1)
    eocd_pos = tail.rfind(b"PK\x05\x06")
    _, cd_size, cd_off = struct.unpack_from("<HII", tail, eocd_pos + 10)
    if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
        loc_pos = tail.rfind(b"PK\x06\x07")
        z64_off = struct.unpack_from("<Q", tail, loc_pos + 8)[0]
        z64 = _fetch_range(zurl, z64_off, z64_off + 55)
        _, cd_size, cd_off = struct.unpack_from("<QQQ", z64, 32)

    cd = _fetch_range(zurl, cd_off, cd_off + cd_size - 1)
    entries: dict[str, tuple[int, int, int, int]] = {}
    pos = 0
    while pos + 46 <= len(cd):
        if cd[pos : pos + 4] != b"PK\x01\x02":
            break
        cm, _, _, _, csz, usz, fn_l, ex_l, cm_l, _, _, _, off = struct.unpack_from("<HHHIIIHHHHHII", cd, pos + 10)
        fn = cd[pos + 46 : pos + 46 + fn_l].decode("utf-8", errors="replace")
        ex = cd[pos + 46 + fn_l : pos + 46 + fn_l + ex_l]
        if off == 0xFFFFFFFF or csz == 0xFFFFFFFF or usz == 0xFFFFFFFF:
            ep = 0
            while ep + 4 <= len(ex):
                eid, esz = struct.unpack_from("<HH", ex, ep)
                if eid == 1:
                    oe = ep + 4
                    if usz == 0xFFFFFFFF:
                        usz = struct.unpack_from("<Q", ex, oe)[0]
                        oe += 8
                    if csz == 0xFFFFFFFF:
                        csz = struct.unpack_from("<Q", ex, oe)[0]
                        oe += 8
                    if off == 0xFFFFFFFF:
                        off = struct.unpack_from("<Q", ex, oe)[0]
                        oe += 8
                    break
                ep += 4 + esz
        entries[fn] = (cm, csz, usz, off)
        pos += 46 + fn_l + ex_l + cm_l

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with open(RAW_DIR / "aishell3_cd.pkl", "wb") as f:
        pickle.dump({"entries": entries}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[download] Cached Central Directory ({len(entries)} entries)", flush=True)
    return entries


def _read_zip_member(zurl: str, name: str, meta: tuple[int, int, int, int]) -> bytes:
    cm, csz, _usz, off = meta
    raw = _fetch_range(zurl, off, off + 30 + len(name.encode("utf-8")) + 256 + csz - 1)
    fn_l, ex_l = struct.unpack_from("<HH", raw, 26)
    data = raw[30 + fn_l + ex_l : 30 + fn_l + ex_l + csz]
    return zlib.decompress(data, -15) if cm == 8 else data


def step_download(speakers: tuple[str, ...] = BROADCAST_SPEAKERS, workers: int = 12) -> None:
    """Range-extract WAV (resampled to 24k PCM16), .interval, and prosody.txt for 6 speakers."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    WAV24_DIR.mkdir(parents=True, exist_ok=True)

    zurl, zsize = _get_aishell3_oss_url_and_size()
    entries = _load_or_fetch_cd(zurl, zsize)

    todo_meta: list[tuple[str, str, Path]] = []
    todo_wavs: list[tuple[str, str, Path]] = []
    for spk in speakers:
        spk_dir = RAW_DIR / spk
        (spk_dir / "interval").mkdir(parents=True, exist_ok=True)
        (spk_dir / "prosody").mkdir(parents=True, exist_ok=True)
        prefix = f"aishell3/{spk}/"
        for fn in entries:
            if not fn.startswith(prefix) or fn.endswith("/"):
                continue
            rel = fn[len(prefix) :]
            if fn.endswith(".txt") or fn.endswith(".interval"):
                dst = spk_dir / rel
                if not (dst.is_file() and dst.stat().st_size > 16):
                    todo_meta.append((fn, rel, dst))
            elif fn.endswith(".wav"):
                uid = Path(fn).stem
                dst = WAV24_DIR / f"{uid}.wav"
                if not (dst.is_file() and dst.stat().st_size > 1024):
                    todo_wavs.append((fn, uid, dst))

    print(f"[download] Pending text/interval={len(todo_meta)}, pending wav24k={len(todo_wavs)}", flush=True)

    def _do_meta(item: tuple[str, str, Path]) -> str:
        fn, _rel, dst = item
        dst.parent.mkdir(parents=True, exist_ok=True)
        raw = _read_zip_member(zurl, fn, entries[fn])
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, dst)
        return fn

    def _do_wav(item: tuple[str, str, Path]) -> tuple[str, bool]:
        fn, uid, dst = item
        raw = _read_zip_member(zurl, fn, entries[fn])
        audio_raw, orig_sr = sf.read(io.BytesIO(raw), dtype="float32")
        if not np.all(np.isfinite(audio_raw)) or len(audio_raw) < int(0.35 * orig_sr):
            return uid, False
        y24, _pre_db, act_dur = bms._active_rms_norm_24k(audio_raw, int(orig_sr))
        if act_dur < 0.30:
            return uid, False
        tmp = dst.with_suffix(".wav.tmp")
        sf.write(tmp, y24, SR, subtype="PCM_16", format="WAV")
        os.replace(tmp, dst)
        return uid, True

    t0 = time.perf_counter()
    if todo_meta:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_do_meta, it) for it in todo_meta]
            for idx_m, fut in enumerate(as_completed(futs), 1):
                fut.result()
                if idx_m % 500 == 0 or idx_m == len(todo_meta):
                    print(f"  [meta] {idx_m}/{len(todo_meta)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    if todo_wavs:
        ok_n = 0
        bad_n = 0
        t1 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_do_wav, it) for it in todo_wavs]
            for idx_w, fut in enumerate(as_completed(futs), 1):
                _uid, ok = fut.result()
                if ok:
                    ok_n += 1
                else:
                    bad_n += 1
                if idx_w % 250 == 0 or idx_w == len(todo_wavs):
                    print(
                        f"  [wav24k] {idx_w}/{len(todo_wavs)} ok={ok_n} skip={bad_n} ({time.perf_counter() - t1:.1f}s)",
                        flush=True,
                    )
    print("[download] Finished broadcast AISHELL-3 extraction.", flush=True)


def _select_held30_no_overlap(utterances: list[dict[str, Any]], speakers: tuple[str, ...]) -> list[str]:
    """Pick 30 stratified held-out utterances (5 per speaker) ensuring zero text overlap with training."""
    text_counts = Counter(u["text"] for u in utterances)
    held_ids: list[str] = []
    held_texts: set[str] = set()
    for spk in speakers:
        pool = [
            u for u in utterances
            if u["speaker"] == spk and text_counts[u["text"]] == 1 and 6 <= len(u["text"]) <= 22
        ]
        if len(pool) < 5:
            pool = [u for u in utterances if u["speaker"] == spk and u["text"] not in held_texts]
        pool.sort(key=lambda u: (len(u["text"]), u["id"]))
        idxs = np.linspace(len(pool) * 0.1, len(pool) * 0.9, min(5, len(pool))).astype(int)
        for ix in idxs:
            cand = pool[int(ix)]
            if cand["text"] not in held_texts:
                held_ids.append(cand["id"])
                held_texts.add(cand["text"])
    return sorted(held_ids)


def _normalize_aishell_pinyin(py: str) -> tuple[str, str, int] | None:
    p = py.strip().lower()
    if p.startswith("yv"):
        p = "yu" + p[2:]
    return _normalize_bz_pinyin(p)


def step_parse(speakers: tuple[str, ...] = BROADCAST_SPEAKERS) -> Path:
    """Parse gold `.interval` + `prosody.txt` for 6 broadcast males into `manifest_broadcast.json`."""
    t0 = time.perf_counter()
    rejects: Counter[str] = Counter()
    utterances: list[dict[str, Any]] = []

    for spk in speakers:
        spk_dir = RAW_DIR / spk
        ptxt_path = spk_dir / "prosody" / "prosody.txt"
        if not ptxt_path.is_file():
            raise FileNotFoundError(f"Missing {ptxt_path}; run --download first.")
        raw_lines = [ln for ln in ptxt_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]

        for idx in range(0, len(raw_lines) - 1, 2):
            line_a = raw_lines[idx]
            if "\t" not in line_a:
                rejects["bad_prosody_line"] += 1
                continue
            uid, ptext = line_a.split("\t", 1)
            uid = uid.strip()
            pys = raw_lines[idx + 1].strip().split()
            clean_text, h_entries = _parse_prosody_text(ptext)

            if len(h_entries) != len(pys) or not (4 <= len(pys) <= 40):
                rejects["len_mismatch_or_range"] += 1
                continue
            parsed_pys = [_normalize_aishell_pinyin(py) for py in pys]
            if any(p is None for p in parsed_pys):
                rejects["pinyin_parse_fail"] += 1
                continue

            wav_p = WAV24_DIR / f"{uid}.wav"
            iv_p = spk_dir / "interval" / f"{uid}.interval"
            if not wav_p.is_file():
                rejects["missing_wav"] += 1
                continue
            if not iv_p.is_file():
                rejects["missing_interval"] += 1
                continue

            iv_syls = _parse_interval_file(iv_p)
            if iv_syls is None or len(iv_syls) != len(pys):
                rejects["interval_mismatch"] += 1
                continue

            info = sf.info(str(wav_p))
            n_samples = int(info.frames)
            wav_dur_s = float(n_samples) / float(SR)

            # Duration & timestamp sanity check
            bad_dur = False
            for iv in iv_syls:
                d_ms = (iv["end_s"] - iv["start_s"]) * 1000.0
                if d_ms < 35.0 or d_ms > 750.0 or iv["end_s"] > wav_dur_s + 0.05:
                    bad_dur = True
                    break
            if bad_dur:
                rejects["dur_sanity"] += 1
                continue

            first_s = iv_syls[0]["start_s"]
            last_e = iv_syls[-1]["end_s"]
            trim_start_sample = max(0, int(round((first_s - 0.040) * SR)))
            trim_stop_sample = min(n_samples, int(round((last_e + 0.040) * SR)))
            n_trim_fr = max(1, (trim_stop_sample - trim_start_sample) // HOP)
            if n_trim_fr < 20:
                rejects["trim_too_short"] += 1
                continue

            syl_rows: list[dict[str, Any]] = []
            for si, (he, py, (o, f, tone), iv) in enumerate(zip(h_entries, pys, parsed_pys, iv_syls)):  # type: ignore[arg-type]
                s_start = max(0, int(round((iv["start_s"] * SR - trim_start_sample) / HOP)))
                s_end = min(n_trim_fr, max(s_start + 1, int(round((iv["end_s"] * SR - trim_start_sample) / HOP))))
                dur_fr = s_end - s_start
                if not o:
                    f_sp = 0
                else:
                    raw_sp = int(round((iv["split_s"] * SR - trim_start_sample) / HOP)) - s_start
                    min_sp = 2 if (o in _ALL_UV_OBST and dur_fr >= 6) else 1
                    max_sp = max(min_sp, dur_fr - 3 if dur_fr >= 6 else dur_fr - 1)
                    f_sp = max(min_sp, min(max_sp, raw_sp))
                syl_rows.append({
                    "index": si,
                    "hanzi": he["ch"],
                    "pinyin": py.strip().lower(),
                    "onset": str(o),
                    "final": str(f),
                    "tone": int(tone),
                    "break": int(he["break"]),
                    "punct_after": str(he["punct"]),
                    "syl_start": int(s_start),
                    "f_split": int(f_sp),
                    "syl_end": int(s_end),
                    "dur_ms": round(dur_fr * 5.0, 2),
                    "pause_after_ms": round(float(iv["pause_after_ms"]), 2),
                })

            utterances.append({
                "id": uid,
                "speaker": spk,
                "text": clean_text,
                "punct_text": _reconstruct_punct_text(h_entries),
                "path": str(wav_p.resolve()),
                "samples": n_samples,
                "trim_start_sample": int(trim_start_sample),
                "trim_stop_sample": int(trim_stop_sample),
                "n_frames": int(n_trim_fr),
                "dur_s": round((trim_stop_sample - trim_start_sample) / float(SR), 4),
                "syllables": syl_rows,
            })

    utterances.sort(key=lambda u: u["id"])
    held30_ids = _select_held30_no_overlap(utterances, speakers)
    held_texts = {u["text"] for u in utterances if u["id"] in set(held30_ids)}
    # Verify zero text overlap by dropping any accidental duplicate of held30 from train pool
    before_n = len(utterances)
    utterances = [u for u in utterances if (u["id"] in set(held30_ids) or u["text"] not in held_texts)]
    if len(utterances) != before_n:
        rejects["held_text_dedup"] = before_n - len(utterances)

    spk_counts = Counter(u["speaker"] for u in utterances)
    doc = {
        "schema": 1,
        "anchor_speaker": ANCHOR_SPEAKER,
        "speakers": list(speakers),
        "n_utterances": len(utterances),
        "total_dur_s": round(sum(u["dur_s"] for u in utterances), 2),
        "speaker_counts": dict(spk_counts),
        "rejects": dict(rejects),
        "held30_ids": held30_ids,
        "utterances": utterances,
    }
    MANIFEST_PATH.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[parse] kept {len(utterances)} utts ({doc['total_dur_s'] / 60:.1f} min) in {time.perf_counter() - t0:.1f}s "
        f"| per_spk={dict(spk_counts)} | rejects={dict(rejects)}",
        flush=True,
    )
    return MANIFEST_PATH


def _reconstruct_punct_text(h_entries: list[dict[str, Any]]) -> str:
    out: list[str] = []
    for i, e in enumerate(h_entries):
        out.append(e["ch"])
        p = str(e.get("punct") or "")
        brk = int(e.get("break", 0))
        if p:
            out.append(p)
        elif brk >= 3 and i < len(h_entries) - 1:
            out.append("，")
    txt = "".join(out)
    if txt and txt[-1] not in "，。？！；：":
        txt += "。"
    return txt


def _stats_for_spk_worker(args: tuple[str, list[dict[str, Any]], int]) -> tuple[str, list[float], np.ndarray, float]:
    _male_worker_init()

    spk_name, u_list, n_sample = args
    idxs = np.linspace(0, len(u_list) - 1, min(n_sample, len(u_list)), dtype=int)
    waves = []
    v_envs = []
    f0s = []
    for ix in idxs:
        u = u_list[int(ix)]
        x_full = read_bznsyp_wav_24k(Path(u["path"]))
        ts, te = int(u["trim_start_sample"]), int(u["trim_stop_sample"])
        xa = _rms_norm(x_full[ts:te] if te > ts + 240 else x_full, target_dbfs=-20.0)
        waves.append(xa)
        log_env, f0_hz, voiced, _bap6 = analyze_true_harmonic_env(xa, sr=SR, bap_scale=1.0)
        vm = voiced & (f0_hz > 50.0)
        if np.any(vm):
            v_envs.append(log_env[vm])
            f0s.append(f0_hz[vm])
    prof = extract_clone_profile(waves, name=spk_name, profile_id=spk_name, orig_sr_hint=SR, include_codebook=False)
    envs_cat = np.concatenate(v_envs, axis=0)
    f0_med = float(np.median(np.concatenate(f0s))) if f0s else 142.0
    print(f"  [tract-align] {spk_name}: n={len(waves)} f0={f0_med:.1f}Hz f14={[round(x,0) for x in prof.true_f14_hz]}", flush=True)
    return spk_name, list(prof.true_f14_hz), envs_cat, f0_med


def _compute_speaker_tract_alignment(
    utts_by_spk: dict[str, list[dict[str, Any]]],
    anchor_spk: str = ANCHOR_SPEAKER,
    n_sample: int = 24,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray] | None], dict[str, np.ndarray | None], dict[str, Any]]:
    """Compute 4-formant PCHIP warp knots & smooth cepstral LTAS residual aligning each twin speaker -> Anchor."""
    freqs = rfftfreq(N_FFT, 1.0 / SR)
    norm_band = (freqs >= 250.0) & (freqs <= 7200.0)
    ltas_band = (freqs >= 150.0) & (freqs <= 7200.0)

    spk_items = [(spk, utts_by_spk[spk], n_sample) for spk in sorted(utts_by_spk.keys())]
    spk_stats: dict[str, tuple[list[float], np.ndarray, float]] = {}
    with ProcessPoolExecutor(max_workers=min(6, len(spk_items)), initializer=_male_worker_init) as ex:
        for spk_name, f14, envs_cat, f0_med in ex.map(_stats_for_spk_worker, spk_items):
            spk_stats[spk_name] = (f14, envs_cat, f0_med)

    anchor_f14, anchor_envs, anchor_f0 = spk_stats[anchor_spk]
    anchor_norm_mean = np.mean(anchor_envs - np.mean(anchor_envs[:, norm_band], axis=1, keepdims=True), axis=0)

    warp_map: dict[str, tuple[np.ndarray, np.ndarray] | None] = {anchor_spk: None}
    eq_map: dict[str, np.ndarray | None] = {anchor_spk: None}
    diag: dict[str, Any] = {
        anchor_spk: {"f0_med_hz": round(anchor_f0, 2), "f14_hz": [round(float(x), 1) for x in anchor_f14]}
    }

    for spk in sorted(utts_by_spk.keys()):
        if spk == anchor_spk:
            continue
        twin_f14, twin_envs, twin_f0 = spk_stats[spk]
        # Map twin formants -> Anchor formants via 4-formant PCHIP (ratios clamped to [0.88, 1.12])
        if len(anchor_f14) == 4 and len(twin_f14) == 4:
            src_f = np.array(twin_f14, dtype=np.float64)
            ratios = np.clip(np.asarray(anchor_f14, dtype=np.float64) / np.maximum(src_f, 100.0), 0.88, 1.12)
            dst_f = src_f * ratios
            src_knots = np.array([0.0, src_f[0], src_f[1], src_f[2], src_f[3], 7500.0, 12000.0], dtype=np.float64)
            out_knots = np.array([0.0, dst_f[0], dst_f[1], dst_f[2], dst_f[3], 7500.0, 12000.0], dtype=np.float64)
            # Enforce strictly increasing knots
            if np.all(np.diff(src_knots) > 25.0) and np.all(np.diff(out_knots) > 25.0):
                warp_map[spk] = (out_knots, src_knots)
                warped_envs = _warp_log_env_3formant(twin_envs, out_knots, src_knots, sr=SR, n_fft=N_FFT)
            else:
                warp_map[spk] = None
                warped_envs = twin_envs
        else:
            warp_map[spk] = None
            warped_envs = twin_envs

        twin_norm_mean = np.mean(warped_envs - np.mean(warped_envs[:, norm_band], axis=1, keepdims=True), axis=0)
        raw_delta = (anchor_norm_mean - np.mean(anchor_norm_mean[ltas_band])) - (
            twin_norm_mean - np.mean(twin_norm_mean[ltas_band])
        )
        cep17 = log_env_to_cep(raw_delta[None, :], n_cep=17)
        sm = cep_to_log_env(cep17, n_bins=N_BINS)[0]
        taper_lo = np.clip((freqs - 80.0) / 80.0, 0.0, 1.0)
        taper_hi = np.where(freqs > 8500.0, np.clip(1.0 - (freqs - 8500.0) / 2000.0, 0.0, 1.0), 1.0)
        eq_delta = np.clip(sm, -0.55, 0.55) * taper_lo * taper_hi
        eq_map[spk] = eq_delta
        diag[spk] = {
            "f0_med_hz": round(twin_f0, 2),
            "f14_hz": [round(float(x), 1) for x in twin_f14],
            "eq_rms_np": round(float(np.sqrt(np.mean(eq_delta[ltas_band] ** 2))), 4),
        }

    return warp_map, eq_map, diag


def _extract_broadcast_utt_v2(
    task_full: tuple[
        str,
        str,
        str,
        str,
        int,
        int,
        list[tuple[Any, ...]],
        tuple[np.ndarray, np.ndarray] | None,
        np.ndarray | None,
    ],
) -> dict[str, Any]:
    """Worker extracting TrueHarmEnv 8/14-bin tokens with 4F-PCHIP warp + LTAS + studio presence EQ."""
    _male_worker_init()

    spk, uid, text, wav_rel, trim_s, trim_e, syls, warp_knots, eq_delta = task_full
    wav_p = Path(wav_rel)
    if not wav_p.is_absolute():
        wav_p = ROOT_DIR / wav_p
    x24_full = read_bznsyp_wav_24k(wav_p)
    xa_raw = x24_full[trim_s:trim_e] if trim_e > trim_s + 240 else x24_full
    xa = _rms_norm(xa_raw, target_dbfs=-20.0)

    log_env_raw, f0_hz, voiced, bap6_raw = analyze_true_harmonic_env(xa, sr=SR, bap_scale=1.0)
    log_env = log_env_raw.copy()
    bap6 = bap6_raw.copy()

    n_fr = len(f0_hz)
    v_mask = voiced & (f0_hz > 50.0)
    if np.any(v_mask):
        bap6[v_mask] = np.clip(bap6[v_mask] * _BAP_CAL_6[None, :], 0.004, 0.985)
    if warp_knots is not None and np.any(v_mask):
        out_k, src_k = warp_knots
        log_env[v_mask] = _warp_log_env_3formant(log_env[v_mask], out_k, src_k, sr=SR, n_fft=N_FFT)
    if eq_delta is not None:
        if np.any(v_mask):
            log_env[v_mask] = log_env[v_mask] + eq_delta[None, :]
        if np.any(~v_mask):
            log_env[~v_mask] = log_env[~v_mask] + (0.5 * eq_delta)[None, :]
    if np.any(v_mask):
        log_env[v_mask] = log_env[v_mask] + _BROADCAST_STUDIO_EQ[None, :]
    if np.any(~v_mask):
        log_env[~v_mask] = log_env[~v_mask] + (0.5 * _BROADCAST_STUDIO_EQ)[None, :]

    utt_log_ref = float(np.median(np.mean(log_env[v_mask, 1:257], axis=1))) if np.any(v_mask) else -4.3
    utt_f0_med = float(np.median(f0_hz[v_mask])) if np.any(v_mask) else 142.0

    log_env_norm = log_env - utt_log_ref
    cep64 = log_env_to_cep(log_env_norm, n_cep=N_CEP).astype(np.float16)
    bap6_f16 = bap6.astype(np.float16)
    v_f16 = voiced.astype(np.float16)
    ref_f0 = max(50.0, utt_f0_med)

    active_mask = np.zeros(n_fr, dtype=bool)
    onset_tokens: list[tuple[Any, ...]] = []
    final_tokens: list[tuple[Any, ...]] = []
    syl_records: list[tuple[Any, ...]] = []

    norm_syls = []
    for hz, raw_o, raw_f, tone, start_fr, split_abs_fr, end_fr, pause_ms, brk in syls:
        o, f = normalize_of(raw_o, raw_f)
        norm_syls.append((hz, o, f, int(tone), int(start_fr), int(split_abs_fr), int(end_fr), float(pause_ms), int(brk)))

    n_s = len(norm_syls)
    for si, (hz, o, f, t, start_fr, split_abs_fr, end_fr, pause_ms, brk) in enumerate(norm_syls):
        a = max(0, min(n_fr - 1, start_fr))
        b = max(a + 1, min(n_fr, end_fr))
        sp = max(a, min(b - 1, split_abs_fr))
        active_mask[a:b] = True

        if si == 0 or (a - norm_syls[si - 1][6]) >= 3 or norm_syls[si - 1][7] >= 25.0:
            prev_fg = "SIL"
        else:
            prev_fg = classify_final_group(norm_syls[si - 1][2])

        if si == n_s - 1 or pause_ms >= 25.0 or (norm_syls[si + 1][4] - b) >= 3:
            next_pl = "SIL"
        else:
            next_pl = classify_onset_place(norm_syls[si + 1][1])

        pos_id = 0 if prev_fg == "SIL" else (2 if next_pl == "SIL" else 1)
        prev_id = encode_prev_fg(prev_fg)
        next_id = encode_next_place(next_pl)
        dur_ms = float(b - a) * 5.0
        o_ms = float(max(0, sp - a)) * 5.0
        v_sub = v_mask[a:b]
        f0_st = float(12.0 * np.log2(np.median(f0_hz[a:b][v_sub]) / ref_f0)) if np.any(v_sub) else 0.0

        on_uv_frac = -1.0
        is_obs = classify_onset_manner(o) in OBSTRUENT_MANNERS if o else False
        if o and sp > a:
            on_c = _bin_segment(cep64[a:sp].astype(np.float32), N_ONSET_BINS_V7).astype(np.float16)
            on_b = _bin_segment(bap6_f16[a:sp].astype(np.float32), N_ONSET_BINS_V7).astype(np.float16)
            on_v = _bin_segment(v_f16[a:sp].astype(np.float32), N_ONSET_BINS_V7).astype(np.float16)
            o_frac = float(sp - a) / float(max(1, b - a))
            on_uv_frac = float(np.mean(~voiced[a:sp]))
            onset_tokens.append((o, f, classify_final_group(f), prev_id, next_id, pos_id, o_ms, o_frac, on_uv_frac, f0_st, on_c, on_b, on_v))
            f_a = sp
        else:
            f_a = a

        if is_obs and b > f_a:
            vf_rel = np.where(v_mask[f_a:b])[0]
            if len(vf_rel) > 0:
                f_a_trim = f_a + int(vf_rel[0])
                if (b - f_a_trim) >= 4:
                    f_a = f_a_trim

        f3_st = (0.0, 0.0, 0.0)
        cep0_mean = 0.0
        if b > f_a:
            fi_c = _bin_segment(cep64[f_a:b].astype(np.float32), N_FINAL_BINS_V7).astype(np.float16)
            fi_b = _bin_segment(bap6_f16[f_a:b].astype(np.float32), N_FINAL_BINS_V7).astype(np.float16)
            fi_v = _bin_segment(v_f16[f_a:b].astype(np.float32), N_FINAL_BINS_V7).astype(np.float16)
            cep0_mean = float(np.mean(fi_c[:, 0].astype(np.float32)))
            v_frac_fin = float(np.mean(v_mask[f_a:b]))
            is_clean_final = not ((dur_ms < 55.0) or (dur_ms > 550.0) or (t != 5 and (b - f_a) >= 6 and v_frac_fin < 0.55))
            final_tokens.append((o, classify_onset_place(o), f, t, prev_id, next_id, pos_id, dur_ms, f0_st, fi_c, fi_b, fi_v, is_clean_final))
            vf_idx = np.where(v_mask[f_a:b])[0]
            if len(vf_idx) >= 2:
                u_v = vf_idx.astype(np.float64) / float(max(1, (b - f_a) - 1))
                st_v = 12.0 * np.log2(f0_hz[f_a:b][vf_idx] / ref_f0)
                p3 = np.interp([0.20, 0.50, 0.80], u_v, st_v)
                f3_st = (round(float(p3[0]), 3), round(float(p3[1]), 3), round(float(p3[2]), 3))
            elif len(vf_idx) == 1:
                val = round(float(12.0 * np.log2(f0_hz[f_a:b][vf_idx[0]] / ref_f0)), 3)
                f3_st = (val, val, val)
            else:
                f3_st = (round(f0_st, 3), round(f0_st, 3), round(f0_st, 3))

        syl_records.append((si, hz, o, f, t, dur_ms, o_ms, on_uv_frac, f0_st, f3_st, cep0_mean, pos_id, brk, pause_ms))

    sil_mask = ~active_mask
    if np.any(sil_mask):
        sil_cep = np.mean(cep64[sil_mask].astype(np.float32), axis=0, dtype=np.float64)
        sil_bap = np.mean(bap6_f16[sil_mask].astype(np.float32), axis=0, dtype=np.float64)
        sil_cnt = int(np.sum(sil_mask))
    else:
        sil_cep = np.zeros(N_CEP, dtype=np.float64)
        sil_bap = np.ones(N_BAP, dtype=np.float64) * 0.95
        sil_cnt = 0

    return {
        "uid": f"{spk}/{uid}",
        "text": text,
        "utt_log_ref": utt_log_ref,
        "utt_f0_med": utt_f0_med,
        "onset_tokens": onset_tokens,
        "final_tokens": final_tokens,
        "syl_records": syl_records,
        "sil_cep": sil_cep,
        "sil_bap": sil_bap,
        "sil_cnt": sil_cnt,
    }


def step_build_kb(max_workers: int = 8) -> dict[str, Any]:
    """Build Broadcast Male Stage 7 KB (`knowledge_stage7_male.npz`) + prosody records."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"

    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Missing {MANIFEST_PATH}; run --parse first.")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    utts = manifest["utterances"]
    held30_set = set(manifest["held30_ids"])

    train_by_spk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for u in utts:
        if u["id"] not in held30_set:
            train_by_spk[u["speaker"]].append(u)

    print(f"[build-kb] Computing 4-formant PCHIP + LTAS alignment -> Anchor {ANCHOR_SPEAKER}...", flush=True)
    warp_map, eq_map, align_diag = _compute_speaker_tract_alignment(train_by_spk, anchor_spk=ANCHOR_SPEAKER)
    print("[build-kb] Tract alignment diagnostics:", json.dumps(align_diag, ensure_ascii=False), flush=True)

    tasks = []
    for u in utts:
        spk = u["speaker"]
        syl_list = []
        for s in u["syllables"]:
            pm = float(s.get("pause_after_ms", 0.0))
            brk = max(int(s.get("break", 0)), 3 if pm >= 200.0 else (2 if pm >= 25.0 else 0))
            s0 = int(s["syl_start"])
            f_sp = int(s["f_split"])
            s1 = int(s["syl_end"])
            syl_list.append((
                str(s["hanzi"]), str(s["onset"]), str(s["final"]), int(s["tone"]),
                s0, s0 + f_sp, s1, pm, brk,
            ))
        if syl_list:
            tasks.append((
                spk,
                u["id"],
                str(u["punct_text"]),
                str(u["path"]),
                int(u["trim_start_sample"]),
                int(u["trim_stop_sample"]),
                syl_list,
                warp_map.get(spk),
                eq_map.get(spk),
            ))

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

    train_recs: dict[str, dict[str, Any]] = {}
    held_recs: dict[str, dict[str, Any]] = {}
    n_fin_total = 0
    n_fin_clean = 0
    n_train = 0

    print(f"[build-kb] Extracting V9+UnsmoothedUV tokens for {len(tasks)} broadcast utts...", flush=True)
    with ProcessPoolExecutor(max_workers=max_workers, initializer=_male_worker_init) as ex:
        for idx_done, res in enumerate(ex.map(_extract_broadcast_utt_v2, tasks, chunksize=16), 1):
            spk_u, raw_uid = res["uid"].split("/", 1)
            rec_item = {
                "text": res["text"],
                "utt_f0_med": float(res["utt_f0_med"]),
                "syls": res["syl_records"],
            }
            if raw_uid in held30_set:
                held_recs[raw_uid] = rec_item
            else:
                n_train += 1
                train_recs[raw_uid] = rec_item
                if spk_u == ANCHOR_SPEAKER:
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

            if idx_done % 400 == 0 or idx_done == len(tasks):
                print(f"  extracted {idx_done}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    speaker_f0_med_hz = float(np.median(utt_f0_meds))
    with open(PROSODY_RECORDS_PATH, "wb") as f:
        pickle.dump(
            {
                "speaker_f0_med_hz": speaker_f0_med_hz,
                "held20_ids": sorted(held30_set),
                "train_records": train_recs,
                "held_records": held_recs,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    fin_oft_idx = {k: (fin_oft_clean[k] if len(fin_oft_clean[k]) >= 1 else v) for k, v in fin_oft_all.items()}
    fin_pft_idx = {k: (fin_pft_clean[k] if len(fin_pft_clean[k]) >= 1 else v) for k, v in fin_pft_all.items()}
    fin_ft_idx = {k: (fin_ft_clean[k] if len(fin_ft_clean[k]) >= 1 else v) for k, v in fin_ft_all.items()}
    fin_f_idx = {k: (fin_f_clean[k] if len(fin_f_clean[k]) >= 1 else v) for k, v in fin_f_all.items()}

    missing_finals = [f for f in bms._CANONICAL_FINAL_SET if len(fin_f_idx.get(f, [])) == 0]
    sparse_finals = [f for f in bms._CANONICAL_FINAL_SET if 0 < len(fin_f_idx.get(f, [])) < 2]
    print(
        f"[build-kb] clean finals kept: {n_fin_clean}/{n_fin_total} ({100.0 * n_fin_clean / max(1, n_fin_total):.1f}%) "
        f"| anchor_f0_med={speaker_f0_med_hz:.2f} Hz | canonical={len(bms._CANONICAL_FINAL_SET) - len(missing_finals)}/{len(bms._CANONICAL_FINAL_SET)} "
        f"missing={missing_finals} single_tok={sparse_finals}",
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
    t_on_of, _ = _build_medoid_table_s5("on_of", on_of_idx, on_cep, on_bap, on_vp, on_prev, on_next, on_pos, on_dur, on_f0, N_ONSET_BINS_V7, k_max=8)
    t_on_grp, _ = _build_medoid_table_s5("on_grp", on_grp_idx, on_cep, on_bap, on_vp, on_prev, on_next, on_pos, on_dur, on_f0, N_ONSET_BINS_V7, k_max=6)
    t_on_only, _ = _build_medoid_table_s5("on_only", on_only_idx, on_cep, on_bap, on_vp, on_prev, on_next, on_pos, on_dur, on_f0, N_ONSET_BINS_V7, k_max=6)
    t_fin_oft, _ = _build_medoid_table_s5("fin_oft", fin_oft_idx, fi_cep, fi_bap, fi_vp, fi_prev, fi_next, fi_pos, fi_dur, fi_f0, N_FINAL_BINS_V7, k_max=10, compute_gv=True)
    t_fin_pft, _ = _build_medoid_table_s5("fin_pft", fin_pft_idx, fi_cep, fi_bap, fi_vp, fi_prev, fi_next, fi_pos, fi_dur, fi_f0, N_FINAL_BINS_V7, k_max=8)
    t_fin_ft, _ = _build_medoid_table_s5("fin_ft", fin_ft_idx, fi_cep, fi_bap, fi_vp, fi_prev, fi_next, fi_pos, fi_dur, fi_f0, N_FINAL_BINS_V7, k_max=6)
    t_fin_f, _ = _build_medoid_table_s5("fin_f", fin_f_idx, fi_cep, fi_bap, fi_vp, fi_prev, fi_next, fi_pos, fi_dur, fi_f0, N_FINAL_BINS_V7, k_max=5)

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

    for mf in missing_finals:
        for cand in bms._CANONICAL_FINALS_FALLBACKS.get(mf, ("e", "a")):
            if cand in m_fin_f:
                m_fin_f[mf] = copy.deepcopy(m_fin_f[cand])
                for tt in (1, 2, 3, 4, 5):
                    ft_src, ft_dst = f"{cand}|{tt}", f"{mf}|{tt}"
                    if ft_src in m_fin_ft and ft_dst not in m_fin_ft:
                        m_fin_ft[ft_dst] = copy.deepcopy(m_fin_ft[ft_src])
                print(f"  [broadcast fallback] fin_f {mf} <- {cand}", flush=True)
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

    f_end_acc: dict[str, list[np.ndarray]] = defaultdict(list)
    f_start_acc: dict[str, list[np.ndarray]] = defaultdict(list)
    o_start_acc: dict[str, list[np.ndarray]] = defaultdict(list)
    gi = 0
    oi = 0
    for uid in sorted(train_recs.keys()):
        for s in train_recs[uid]["syls"]:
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
        for cand in bms._CANONICAL_FINALS_FALLBACKS.get(mf, ("e", "a")):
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

    c_dim = N_COARSE_CEP_V7
    Y_fin = fi_cep[:, :, :c_dim].reshape(gi, N_FINAL_BINS_V7 * c_dim)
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
            d_oft[k] = ((len(idxs) / (len(idxs) + 5.0)) * np.mean(res_y, axis=0)).reshape(N_FINAL_BINS_V7, c_dim)

    Y_on = on_cep[:, :, :c_dim].reshape(oi, N_ONSET_BINS_V7 * c_dim)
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
            d_on_of[k] = ((len(idxs) / (len(idxs) + 5.0)) * np.mean(res_y, axis=0)).reshape(N_ONSET_BINS_V7, c_dim)

    Y_bap = fi_bap.reshape(gi, N_FINAL_BINS_V7 * N_BAP)
    w_bap_ft = {k: _fit_ridge(X_fin, Y_bap, idxs, lam=28.0) for k, idxs in fin_ft_idx.items() if len(idxs) >= 1}
    for mf in missing_finals:
        for cand in bms._CANONICAL_FINALS_FALLBACKS.get(mf, ("e", "a")):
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
    payload["is_trueenv"] = np.array([1], dtype=np.int32)

    OUT_KB_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_kb = OUT_KB_PATH.with_suffix(".npz.tmp")
    with open(tmp_kb, "wb") as f:
        np.savez_compressed(f, **payload)
    os.replace(tmp_kb, OUT_KB_PATH)

    kb7_m = AcousticKnowledgeStage7.load(OUT_KB_PATH)
    assert kb7_m.n_train_utts == n_train and kb7_m.is_trueenv
    assert kb7_m.n_onset_bins == N_ONSET_BINS_V7 and kb7_m.n_final_bins == N_FINAL_BINS_V7

    summary = {
        "speaker": f"AISHELL-3 Broadcast North Baritones (Anchor {ANCHOR_SPEAKER}, 6 spks)",
        "tier": "tier3_v7_trueenv_broadcast",
        "ml_weights_mb": 0.0,
        "n_train_utts": n_train,
        "n_heldout_utts": len(held_recs),
        "is_trueenv": True,
        "n_onset_bins": N_ONSET_BINS_V7,
        "n_final_bins": N_FINAL_BINS_V7,
        "c_dim": c_dim,
        "gold_interval_aligned": True,
        "clean_finals": f"{n_fin_clean}/{n_fin_total}",
        "missing_finals_filled_within_pool": missing_finals,
        "canonical_finals": f"{len(bms._CANONICAL_FINAL_SET) - len(missing_finals)}/{len(bms._CANONICAL_FINAL_SET)}",
        "n_on_o_ridge": len(w_on_o),
        "n_fin_oft": len(m_fin_oft),
        "n_w_oft": len(w_oft),
        "ref_log_amp": round(float(payload["ref_log_amp"][0]), 4),
        "npz_size_mb": round(OUT_KB_PATH.stat().st_size / (1024 * 1024), 2),
        "speaker_f0_med_hz": round(float(payload["speaker_f0_med_hz"][0]), 2),
        "tract_alignment": align_diag,
        "build_time_s": round(time.perf_counter() - t0, 2),
    }
    OUT_SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[build-kb] Saved Broadcast Male Stage 7 KB v6:", json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def step_build_prosody() -> dict[str, Any]:
    """Train native broadcast male prosody tables on train_records & tune on held30."""
    orig_prp = bms.PROSODY_RECORDS_PATH
    try:
        bms.PROSODY_RECORDS_PATH = PROSODY_RECORDS_PATH
        return bms.step_build_prosody()
    finally:
        bms.PROSODY_RECORDS_PATH = orig_prp


def step_build_profile() -> dict[str, Any]:
    """Rebuild analyzer-matched base_speaker_profile_male.json + pool from Anchor SSB1863 + Broadcast KB."""
    clear_stage7_prosody_cache()
    kb_m = AcousticKnowledgeStage7.load(STAGE7_MALE_KNOWLEDGE_PATH)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    held_set = set(manifest["held30_ids"])
    anchor_wavs = sorted(
        Path(u["path"]) for u in manifest["utterances"]
        if u["speaker"] == ANCHOR_SPEAKER and u["id"] not in held_set
    )
    pick_dry = [anchor_wavs[i] for i in np.linspace(0, len(anchor_wavs) - 1, min(30, len(anchor_wavs)), dtype=int)]
    dry_waves = []
    for p in pick_dry:
        x, _sr = sf.read(str(p), dtype="float64")
        dry_waves.append(_rms_norm(x, target_dbfs=-20.0))

    dry_prof = extract_clone_profile(
        dry_waves, name=f"{ANCHOR_SPEAKER}-Dry", profile_id=f"zh_male_{ANCHOR_SPEAKER.lower()}_dry",
        orig_sr_hint=SR, include_codebook=False,
    )
    coh_m = dry_prof.reconstruct_coherent_phasor()

    arbiter = Arbiter()
    rules5 = default_stage5_rules()
    freqs = rfftfreq(N_FFT, 1.0 / SR)
    waves, ctrl_envs, ctrl_baps, ctrl_f0s, ctrl_vidxs = [], [], [], [], []

    for idx_u, txt in enumerate(_MALE_CAL_TEXTS):
        vp = VoiceParams(seed=7600 + idx_u)
        ctrl, _ = build_zh_run_control(txt, f"male_bcast_cal_{idx_u}", kb_m, arbiter, rules5, vp)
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
            seed=7600 + idx_u,
        )
        waves.append(_rms_norm(wav, target_dbfs=-20.0))

    prof_m = extract_clone_profile(
        waves,
        name="Broadcast-Mandarin-Male (Stage7 v7 TrueHarmEnv)",
        profile_id="zh_male_stage7_v7_broadcast",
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
        "dry_anchor_f0_hz": dry_prof.f0_median_hz,
        "cal_f0_hz": prof_m.f0_median_hz,
        "cal_f14_hz": prof_m.true_f14_hz,
        "cal_mel_q32_std": round(float(np.std(prof_m.true_env_mel_q32)), 4) if prof_m.true_env_mel_q32 else 0.0,
        "cal_rate_hz": prof_m.syllable_rate_hz,
        "cal_pause_ms": prof_m.mean_pause_ms,
    }
    print("[build-profile] Saved Broadcast Male base profile v6:", json.dumps(meta, ensure_ascii=False), flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Build AISHELL-3 Broadcast Male Stage 7 KB + prosody (Tier 3 v6)")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--parse", action="store_true")
    ap.add_argument("--build-kb", action="store_true")
    ap.add_argument("--build-prosody", action="store_true")
    ap.add_argument("--build-profile", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dl-workers", type=int, default=12)
    args = ap.parse_args()

    if args.all:
        args.download = args.parse = args.build_kb = args.build_prosody = args.build_profile = True
    if args.download:
        step_download(workers=args.dl_workers)
    if args.parse:
        step_parse()
    if args.build_kb:
        step_build_kb(max_workers=args.workers)
    if args.build_prosody:
        step_build_prosody()
    if args.build_profile:
        step_build_profile()


if __name__ == "__main__":
    main()
