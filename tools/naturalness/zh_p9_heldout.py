"""Stage P9 Phase 0: Freeze dev + heldout target sets with 10s/30s/60s nested ref tiers and zero-leakage audits."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, REPO_ROOT, SR
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm
from exp_v5_eval.metrics import check_wav_sanity

from .en_nat_p4_welt_demo import STORY_PAIRS
from .m15_lj_data import read_json, write_json
from .zh_nat_p6_bank import (
    BROADCAST_MANIFEST,
    SSB0073_MANIFEST,
    SSB0139_MANIFEST,
    WELT_MANIFEST,
    collect_p6_zh_excluded_texts,
    load_p6_zh_eval_texts,
    normalize_zh_cjk,
)
from .zh_p7_eigenvtract_prior import AISHELL3_SUBSET_DIR, get_excluded_speakers_set
from .zh_p7_highorder_clone import SSB0005_DIR
from .zh_p7_phase3_eval import FORBIDDEN_SPEAKERS

OUT_ROOT = EXP_DIR / "samples" / "zh_nat_p9"
REFS_DIR = OUT_ROOT / "refs"
MANIFEST_PATH = OUT_ROOT / "heldout_manifest.json"
GATE_SUMMARY_PATH = REPO_ROOT / "docs" / "gates" / "zh_nat_p9" / "heldout_manifest_summary.md"

AISHELL3_P9_CACHE = REPO_ROOT.parent / ".cache" / "aishell3_p9_heldout"
NEUVILLETTE_MANIFEST = EXP_DIR / "crossling_data" / "zh_male_neuvillette" / "manifest_neuvillette.json"
ASCEND_SPK17_DIR = EXP_DIR / "crossling_data" / "ascend" / "xling" / "spk_17"
SPARKLE_REFS_DIR = EXP_DIR / "samples" / "zh_nat_p6" / "baseline_refs" / "sparkle"

AISHELL3_HF_WAV_TMPL = "https://huggingface.co/datasets/shenyunhang/AISHELL-3/resolve/main/train/wav/{spk}/{wav}"
AISHELL3_HF_TREE_TMPL = "https://huggingface.co/api/datasets/shenyunhang/AISHELL-3/tree/main/train/wav/{spk}"
DEFAULT_PROXY = "http://127.0.0.1:7892"

NEW_AISHELL3_FEMALES: tuple[dict[str, str], ...] = (
    {"target": "ssb0578", "spk": "SSB0578", "accent": "north", "age_group": "B"},
    {"target": "ssb1125", "spk": "SSB1125", "accent": "south", "age_group": "B"},
)

REF_TIERS_S: tuple[int, ...] = (10, 30, 60)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_aishell3_content_map(content_path: Path = AISHELL3_SUBSET_DIR / "content.txt") -> dict[str, str]:
    """Parse AISHELL-3 `content.txt` (`SSBxxxx.wav\\t汉 han4 字 zi4 ...`) into `{stem: hanzi_text}`."""
    tmap: dict[str, str] = {}
    if not content_path.is_file():
        return tmap
    for line in content_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line_s = line.strip()
        if not line_s:
            continue
        parts = line_s.split(None, 1)
        if len(parts) != 2:
            continue
        uid = Path(parts[0].strip()).stem
        toks = parts[1].strip().split()
        if len(toks) >= 2 and all(re.search(r"[a-zA-Z]+\d$", t) for t in toks[1::2][:4]):
            txt = "".join(toks[0::2])
        else:
            txt = parts[1].strip()
        if uid and txt:
            tmap[uid] = txt
    return tmap


def _to_24k_norm_pcm16(src: Path, dst: Path) -> tuple[float, float]:
    """Read audio, convert to 24 kHz mono `-20 dBFS` PCM16 WAV, and return `(dur_s, f0_med_hz)`."""
    w, sr_in = sf.read(str(src), dtype="float64")
    if w.ndim > 1:
        w = np.mean(w, axis=1)
    if int(sr_in) != SR and len(w) > 0:
        g = math.gcd(SR, int(sr_in))
        w = resample_poly(w, SR // g, int(sr_in) // g)
    w24 = _rms_norm(np.asarray(w, dtype=np.float64), target_dbfs=-20.0)
    if not check_wav_sanity(w24, SR)["ok"]:
        raise RuntimeError(f"Audio sanity failed for {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), np.clip(w24, -0.99, 0.99).astype(np.float32), SR, subtype="PCM_16")
    _, f0, voi, _ = analyze_true_harmonic_env(w24, sr=SR)
    vm = voi & (f0 > 50.0)
    f0_med = float(np.median(f0[vm])) if np.any(vm) else 0.0
    return float(len(w24)) / float(SR), f0_med


def fetch_aishell3_female_speaker(
    spk: str,
    *,
    n_clips: int = 45,
    cache_root: Path = AISHELL3_P9_CACHE,
    proxy_url: str | None = None,
    log=print,
) -> Path:
    """Fetch `n_clips` clean WAVs for an unused AISHELL-3 female speaker into `cache_root/<spk>/`."""
    p7_spks = {p.name.lower() for p in (AISHELL3_SUBSET_DIR / "wav").iterdir() if p.is_dir()} if (AISHELL3_SUBSET_DIR / "wav").is_dir() else set()
    excl_spks = get_excluded_speakers_set() | {s.lower() for s in FORBIDDEN_SPEAKERS} | p7_spks
    if spk.lower() in excl_spks:
        raise ValueError(f"Speaker {spk} is in excluded/prior set!")

    spk_dir = cache_root / spk
    spk_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(spk_dir.glob(f"{spk}*.wav"))
    if len(existing) >= n_clips and (spk_dir / "transcripts.json").is_file():
        return spk_dir

    import requests

    px = proxy_url or os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or DEFAULT_PROXY
    proxies = {"http": px, "https": px} if px else None
    tmap = _load_aishell3_content_map()

    tree_url = AISHELL3_HF_TREE_TMPL.format(spk=spk)
    r = requests.get(tree_url, proxies=proxies, timeout=20)
    r.raise_for_status()
    entries = [row["path"] for row in r.json() if str(row.get("path", "")).endswith(".wav")]
    entries.sort()

    selected: list[str] = []
    transcripts: dict[str, str] = {}
    if (spk_dir / "transcripts.json").is_file():
        transcripts = read_json(spk_dir / "transcripts.json")

    for rel_p in entries:
        fname = Path(rel_p).name
        stem = Path(fname).stem
        txt = tmap.get(stem, "")
        if not txt or len(normalize_zh_cjk(txt)) < 4:
            continue
        selected.append(fname)
        if len(selected) >= n_clips:
            break

    if len(selected) < min(30, n_clips):
        raise RuntimeError(f"Too few transcribed clips found for {spk}: {len(selected)}")

    log(f"[P9-Heldout] Fetching {len(selected)} WAVs for {spk} -> {spk_dir}...", flush=True)
    for idx, fname in enumerate(selected, start=1):
        dst = spk_dir / fname
        if not dst.is_file() or dst.stat().st_size < 1000:
            url = AISHELL3_HF_WAV_TMPL.format(spk=spk, wav=fname)
            resp = requests.get(url, proxies=proxies, timeout=30)
            resp.raise_for_status()
            dst.write_bytes(resp.content)
        transcripts[Path(fname).stem] = tmap[Path(fname).stem]
        if idx % 15 == 0 or idx == len(selected):
            log(f"  [{spk}] {idx}/{len(selected)}", flush=True)

    write_json(spk_dir / "transcripts.json", transcripts)
    return spk_dir


def _build_nested_ref_tiers(
    clips: list[dict[str, Any]],
    *,
    tiers_s: tuple[int, ...] = REF_TIERS_S,
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """Build nested `10s ⊂ 30s ⊂ 60s` reference tiers from ordered clip records."""
    tiers_out: dict[str, dict[str, Any]] = {}
    used_ids: set[str] = set()
    chosen: list[dict[str, Any]] = []
    cum_s = 0.0
    idx = 0
    for target_s in tiers_s:
        while idx < len(clips) and (cum_s < float(target_s) or len(chosen) == 0):
            c = clips[idx]
            idx += 1
            chosen.append(c)
            used_ids.add(str(c["id"]))
            cum_s += float(c["dur_s"])
        capped = cum_s < float(target_s) - 0.5
        tiers_out[f"{target_s}s"] = {
            "target_s": int(target_s),
            "actual_dur_s": round(cum_s, 3),
            "capped": bool(capped),
            "n_clips": len(chosen),
            "clips": [
                {
                    "id": str(c["id"]),
                    "wav": str(c["mat_wav"]),
                    "dur_s": round(float(c["dur_s"]), 4),
                    "text": str(c.get("text") or ""),
                    "sha256": str(c["sha256"]),
                }
                for c in chosen
            ],
        }
    return tiers_out, used_ids


def _pick_f5_prompt(ref_10s_clips: list[dict[str, Any]], fallback_clips: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the cleanest 3.5-8.5s single utterance for F5 teacher prompting (strictly inside ref pool)."""
    pool = list(ref_10s_clips) + [c for c in fallback_clips if c["id"] not in {x["id"] for x in ref_10s_clips}]
    best = None
    best_score = -1e9
    for c in pool:
        d = float(c["dur_s"])
        # Prefer 4.0 - 7.5s, fallback to closest to 5.0s
        if 3.8 <= d <= 8.2:
            sc = 100.0 - abs(d - 5.2)
        else:
            sc = -abs(d - 5.0)
        if str(c.get("text") or "").strip():
            sc += 5.0
        if sc > best_score:
            best_score = sc
            best = c
    assert best is not None
    txt = str(best.get("text") or "").strip()
    return {
        "id": str(best["id"]),
        "wav": str(best["wav"] if "wav" in best else best["mat_wav"]),
        "dur_s": round(float(best["dur_s"]), 4),
        "text": txt,
        "needs_whisper_asr": not bool(txt),
        "sha256": str(best["sha256"]),
    }


def _materialize_clip_list(
    target_id: str,
    rows: list[dict[str, Any]],
    *,
    refs_dir: Path = REFS_DIR,
) -> list[dict[str, Any]]:
    """Materialize source clips into 24 kHz mono `-20 dBFS` PCM16 WAVs and compute durations, F0, sha256."""
    tgt_dir = refs_dir / target_id
    tgt_dir.mkdir(parents=True, exist_ok=True)
    out: list[dict[str, Any]] = []
    for r in rows:
        src = Path(str(r["src_path"]))
        if not src.is_file():
            continue
        cid = str(r["id"])
        dst = tgt_dir / f"{cid}.wav"
        if not dst.is_file() or dst.stat().st_size < 1000:
            dur_s, f0_med = _to_24k_norm_pcm16(src, dst)
        else:
            w, sr = sf.read(str(dst), dtype="float64")
            dur_s = float(len(w)) / float(sr)
            _, f0, voi, _ = analyze_true_harmonic_env(w, sr=sr)
            vm = voi & (f0 > 50.0)
            f0_med = float(np.median(f0[vm])) if np.any(vm) else 0.0
        out.append(
            {
                "id": cid,
                "src_path": str(src),
                "mat_wav": str(dst),
                "dur_s": round(dur_s, 4),
                "f0_med_hz": round(f0_med, 2),
                "text": str(r.get("text") or "").strip(),
                "sha256": _sha256_file(dst),
            }
        )
    return out


def _collect_raw_candidates(
    *,
    aishell3_cache: Path = AISHELL3_P9_CACHE,
    excluded_texts: set[str],
    log=print,
) -> dict[str, dict[str, Any]]:
    """Gather candidate clip lists and optional real-bank pools for all 4 dev + 6 heldout targets."""
    tmap = _load_aishell3_content_map()
    targets: dict[str, dict[str, Any]] = {}

    # 1. Dev: welt
    wm = read_json(WELT_MANIFEST)
    w_enroll = [
        {"id": str(r["id"]), "src_path": str(r["path"]), "text": str(r.get("punct_text") or r.get("text") or "")}
        for r in wm.get("enroll", [])
        if Path(str(r["path"])).is_file()
    ]
    w_eval = [
        {"id": str(r["id"]), "src_path": str(r["path"]), "text": str(r.get("punct_text") or r.get("text") or "")}
        for r in (wm.get("dev", []) + wm.get("test", []))
        if Path(str(r["path"])).is_file()
    ]
    targets["welt"] = {
        "split": "dev",
        "gender": "male",
        "policy": "male_s16",
        "default_bank": "studio_zh_male_500",
        "foil": "ssb0073",
        "style": "game_dubbing",
        "corpus": "zh_welt_studio",
        "ref_cands": w_enroll[:20],
        "eval_cands": w_eval[:12],
        "real_bank_pool": [],
    }

    # 2. Dev: ssb0073
    m73 = read_json(SSB0073_MANIFEST)
    u73 = [
        {"id": str(r["id"]), "src_path": str(r["path"]), "text": str(r.get("text") or "")}
        for r in m73.get("utterances", [])
        if Path(str(r["path"])).is_file() and 2.1 <= float(r.get("duration_s", 0.0)) <= 6.5
    ]
    targets["ssb0073"] = {
        "split": "dev",
        "gender": "male",
        "policy": "male_s16",
        "default_bank": "f5_zh_male_v2_500",
        "foil": "welt",
        "style": "read_aishell3",
        "corpus": "zh_male_ssb0073",
        "ref_cands": u73[:20],
        "eval_cands": u73[20:32],
        "real_bank_pool": [],
    }

    # 3. Dev: sparkle (only 12 clips / 21.96s available locally -> leave-one-out for L0/L1)
    sp_wavs = sorted(SPARKLE_REFS_DIR.glob("*.wav"))
    sp_rows = [{"id": f"sparkle_{p.stem}", "src_path": str(p), "text": ""} for p in sp_wavs]
    targets["sparkle"] = {
        "split": "dev",
        "gender": "female",
        "policy": "female_sf",
        "default_bank": "f5_zh_female_500",
        "foil": "ssb0005",
        "style": "game_dubbing",
        "corpus": "sparkle_refs",
        "leave_one_out": True,
        "ref_cands": sp_rows,
        "eval_cands": sp_rows,
        "real_bank_pool": [],
    }

    # 4. Dev: ssb0005
    s5_wavs = sorted(SSB0005_DIR.glob("*.wav"))
    s5_rows = [
        {"id": p.stem, "src_path": str(p), "text": tmap.get(p.stem, "")}
        for p in s5_wavs
    ]
    targets["ssb0005"] = {
        "split": "dev",
        "gender": "female",
        "policy": "female_sf",
        "default_bank": "f5_zh_female_500",
        "foil": "sparkle",
        "style": "read_aishell3",
        "corpus": "SSB0005",
        "ref_cands": s5_rows[:12],
        "eval_cands": s5_rows[12:20],
        "real_bank_pool": [],
    }

    # 5. Heldout: ssb0139 (AISHELL-3 male, sufficient data for L4r real bank)
    m139 = read_json(SSB0139_MANIFEST)
    u139_all = [
        {"id": str(r["id"]), "src_path": str(r["path"]), "text": str(r.get("text") or "")}
        for r in m139.get("utterances", [])
        if Path(str(r["path"])).is_file()
    ]
    u139_ref = [u for u in u139_all if 3.2 <= sf.info(u["src_path"]).duration <= 6.2]
    ref_ids_139 = {u["id"] for u in u139_ref[:18]}
    rem_139 = [u for u in u139_all if u["id"] not in ref_ids_139]
    eval_139 = rem_139[:12]
    used_139 = ref_ids_139 | {u["id"] for u in eval_139}
    used_norms_139 = {normalize_zh_cjk(u["text"]) for u in u139_ref[:18] + eval_139}
    pool_139 = [
        u
        for u in u139_all
        if u["id"] not in used_139
        and normalize_zh_cjk(u["text"])
        and normalize_zh_cjk(u["text"]) not in excluded_texts
        and normalize_zh_cjk(u["text"]) not in used_norms_139
    ]
    targets["ssb0139"] = {
        "split": "heldout",
        "gender": "male",
        "policy": "male_s16",
        "default_bank": "f5_zh_male_v2_500",
        "foil": "ssb0966",
        "style": "read_aishell3",
        "corpus": "zh_male_ssb0139",
        "ref_cands": u139_ref[:18],
        "eval_cands": eval_139,
        "real_bank_pool": pool_139,
    }

    # 6. Heldout: ssb0966 (AISHELL-3 male, sufficient data for L4r real bank)
    mb = read_json(BROADCAST_MANIFEST)
    u966_all = [
        {
            "id": str(r["id"]),
            "src_path": str(r["path"]),
            "text": str(r.get("punct_text") or r.get("text") or ""),
        }
        for r in mb.get("utterances", [])
        if (str(r.get("speaker", "")) == "SSB0966" or str(r.get("id", "")).startswith("SSB0966"))
        and Path(str(r["path"])).is_file()
    ]
    u966_ref = [u for u in u966_all if 3.0 <= sf.info(u["src_path"]).duration <= 6.2]
    ref_ids_966 = {u["id"] for u in u966_ref[:18]}
    rem_966 = [u for u in u966_all if u["id"] not in ref_ids_966]
    eval_966 = rem_966[:12]
    used_966 = ref_ids_966 | {u["id"] for u in eval_966}
    used_norms_966 = {normalize_zh_cjk(u["text"]) for u in u966_ref[:18] + eval_966}
    pool_966 = [
        u
        for u in u966_all
        if u["id"] not in used_966
        and normalize_zh_cjk(u["text"])
        and normalize_zh_cjk(u["text"]) not in excluded_texts
        and normalize_zh_cjk(u["text"]) not in used_norms_966
    ]
    targets["ssb0966"] = {
        "split": "heldout",
        "gender": "male",
        "policy": "male_s16",
        "default_bank": "f5_zh_male_v2_500",
        "foil": "ssb0139",
        "style": "read_aishell3",
        "corpus": "zh_male_broadcast:SSB0966",
        "ref_cands": u966_ref[:18],
        "eval_cands": eval_966,
        "real_bank_pool": pool_966,
    }

    # 7 & 8. Heldout: 2 brand-new AISHELL-3 female speakers (fetched cleanly)
    for idx_f, spec in enumerate(NEW_AISHELL3_FEMALES):
        spk = spec["spk"]
        tgt = spec["target"]
        foil_tgt = NEW_AISHELL3_FEMALES[1 - idx_f]["target"]
        spk_dir = fetch_aishell3_female_speaker(spk, n_clips=45, cache_root=aishell3_cache, log=log)
        tr_map = read_json(spk_dir / "transcripts.json") if (spk_dir / "transcripts.json").is_file() else {}
        wavs = sorted(spk_dir.glob(f"{spk}*.wav"))
        rows = [
            {
                "id": p.stem,
                "src_path": str(p),
                "text": str(tr_map.get(p.stem) or tmap.get(p.stem) or ""),
                "dur": float(sf.info(str(p)).duration),
            }
            for p in wavs
        ]
        ref_pref = [r for r in rows if 3.2 <= r["dur"] <= 6.5]
        other = [r for r in rows if r["id"] not in {x["id"] for x in ref_pref[:20]}]
        ref_cands = ref_pref[:20] if len(ref_pref) >= 18 else rows[:20]
        ref_set = {x["id"] for x in ref_cands}
        eval_cands = [r for r in rows if r["id"] not in ref_set][:12]
        targets[tgt] = {
            "split": "heldout",
            "gender": "female",
            "policy": "female_sf",
            "default_bank": "f5_zh_female_500",
            "foil": foil_tgt,
            "style": f"read_aishell3_{spec['accent']}",
            "corpus": f"aishell3_p9_heldout:{spk}",
            "ref_cands": ref_cands,
            "eval_cands": eval_cands,
            "real_bank_pool": [],
        }

    # 9. Heldout: neuvillette (non-read game dubbing male, sufficient data for L4r real bank)
    mn = read_json(NEUVILLETTE_MANIFEST)
    neu_all = [
        {
            "id": str(r["id"]),
            "src_path": str(r["path"]),
            "text": str(r.get("punct_text") or r.get("text") or ""),
        }
        for r in mn.get("utterances", [])
        if Path(str(r["path"])).is_file()
    ]
    neu_ref = [u for u in neu_all if 3.5 <= sf.info(u["src_path"]).duration <= 7.0]
    ref_ids_neu = {u["id"] for u in neu_ref[:16]}
    rem_neu = [u for u in neu_all if u["id"] not in ref_ids_neu and 2.5 <= sf.info(u["src_path"]).duration <= 8.0]
    eval_neu = rem_neu[:12]
    used_neu = ref_ids_neu | {u["id"] for u in eval_neu}
    used_norms_neu = {normalize_zh_cjk(u["text"]) for u in neu_ref[:16] + eval_neu}
    pool_neu = [
        u
        for u in neu_all
        if u["id"] not in used_neu
        and normalize_zh_cjk(u["text"])
        and normalize_zh_cjk(u["text"]) not in excluded_texts
        and normalize_zh_cjk(u["text"]) not in used_norms_neu
    ]
    targets["neuvillette"] = {
        "split": "heldout",
        "gender": "male",
        "policy": "male_s16",
        "default_bank": "studio_zh_male_500",
        "foil": "ssb0139",
        "style": "game_dubbing",
        "corpus": "zh_male_neuvillette",
        "ref_cands": neu_ref[:16],
        "eval_cands": eval_neu,
        "real_bank_pool": pool_neu[:500],
    }

    # 10. Heldout: ascend_spk17 (non-read conversational Mandarin female)
    asc_wavs = sorted(ASCEND_SPK17_DIR.glob("*_zh_*.wav"))
    asc_rows = [
        {
            "id": p.stem,
            "src_path": str(p),
            "text": "",
            "dur": float(sf.info(str(p)).duration),
        }
        for p in asc_wavs
        if 1.8 <= sf.info(str(p)).duration <= 8.0
    ]
    asc_ref = sorted([r for r in asc_rows if r["dur"] >= 3.2], key=lambda x: x["id"])[:22]
    asc_ref_ids = {r["id"] for r in asc_ref}
    asc_eval = [r for r in asc_rows if r["id"] not in asc_ref_ids][:12]
    targets["ascend_spk17"] = {
        "split": "heldout",
        "gender": "female",
        "policy": "female_sf",
        "default_bank": "f5_zh_female_500",
        "foil": "ssb0578",
        "style": "conversational_ascend",
        "corpus": "ascend_xling:spk_17",
        "ref_cands": asc_ref,
        "eval_cands": asc_eval,
        "real_bank_pool": [],
    }

    return targets


def freeze_heldout_manifest(
    *,
    manifest_path: Path = MANIFEST_PATH,
    gate_summary_path: Path = GATE_SUMMARY_PATH,
    refs_dir: Path = REFS_DIR,
    aishell3_cache: Path = AISHELL3_P9_CACHE,
    log=print,
) -> dict[str, Any]:
    """Freeze dev (4) + heldout (6) targets with 10s/30s/60s nested tiers and zero-leakage audits."""
    t0 = time.perf_counter()
    dev10, r1_20 = load_p6_zh_eval_texts()
    excluded_texts = set(collect_p6_zh_excluded_texts())
    for _, txt in dev10 + r1_20:
        nrm = normalize_zh_cjk(txt)
        if nrm:
            excluded_texts.add(nrm)
    for zh, _ in STORY_PAIRS:
        nrm = normalize_zh_cjk(zh)
        if nrm:
            excluded_texts.add(nrm)

    raw_targets = _collect_raw_candidates(aishell3_cache=aishell3_cache, excluded_texts=excluded_texts, log=log)

    targets_doc: dict[str, Any] = {}
    audit_errors: list[str] = []

    for tgt, spec in raw_targets.items():
        log(f"[P9-Heldout] Materializing {tgt} ({spec['split']})...", flush=True)
        leave_one_out = bool(spec.get("leave_one_out", False))
        mat_refs = _materialize_clip_list(tgt, spec["ref_cands"], refs_dir=refs_dir)
        tiers, used_ref_ids = _build_nested_ref_tiers(mat_refs, tiers_s=REF_TIERS_S)
        # Keep only clips actually included in 60s tier for strict tracking
        tier60_ids = {c["id"] for c in tiers["60s"]["clips"]}
        ref_clips_used = [c for c in mat_refs if c["id"] in tier60_ids]

        if leave_one_out:
            mat_eval = list(mat_refs)
        else:
            eval_filtered = [r for r in spec["eval_cands"] if str(r["id"]) not in tier60_ids]
            mat_eval = _materialize_clip_list(tgt, eval_filtered, refs_dir=refs_dir)

        f5_prompt = _pick_f5_prompt(tiers["10s"]["clips"], ref_clips_used)
        f0_vals = [float(c["f0_med_hz"]) for c in (ref_clips_used + mat_eval) if float(c["f0_med_hz"]) > 40.0]
        f0_med = float(np.median(f0_vals)) if f0_vals else 0.0

        # Strict disjointness check
        if not leave_one_out:
            eval_ids = {c["id"] for c in mat_eval}
            overlap_ids = tier60_ids & eval_ids
            if overlap_ids:
                audit_errors.append(f"{tgt}: ref60/eval_real id overlap={sorted(overlap_ids)}")
            ref_norms = {normalize_zh_cjk(c["text"]) for c in ref_clips_used if c.get("text")}
            eval_norms = {normalize_zh_cjk(c["text"]) for c in mat_eval if c.get("text")}
            if ref_norms & eval_norms:
                audit_errors.append(f"{tgt}: ref60/eval_real text overlap={len(ref_norms & eval_norms)}")

        # Real-bank pool audit (for L4r)
        pool_rows = list(spec.get("real_bank_pool") or [])
        for row in pool_rows:
            nrm = normalize_zh_cjk(row.get("text", ""))
            if nrm in excluded_texts:
                audit_errors.append(f"{tgt}: real_bank_pool leaked excluded text {nrm[:12]}")
                break

        targets_doc[tgt] = {
            "target": tgt,
            "split": spec["split"],
            "gender": spec["gender"],
            "policy": spec["policy"],
            "default_bank": spec["default_bank"],
            "foil": spec["foil"],
            "style": spec["style"],
            "corpus": spec["corpus"],
            "f0_med_hz": round(f0_med, 2),
            "leave_one_out_eval": leave_one_out,
            "ref_tiers": tiers,
            "f5_prompt": f5_prompt,
            "eval_real": [
                {
                    "id": str(c["id"]),
                    "wav": str(c["mat_wav"]),
                    "dur_s": round(float(c["dur_s"]), 4),
                    "text": str(c.get("text") or ""),
                    "sha256": str(c["sha256"]),
                }
                for c in mat_eval
            ],
            "real_bank_pool": [
                {
                    "id": str(r["id"]),
                    "path": str(r["src_path"]),
                    "text": str(r["text"]),
                }
                for r in pool_rows
            ],
            "n_real_bank_pool": len(pool_rows),
        }

    # Verify nested tiers invariant
    for tgt, td in targets_doc.items():
        ids10 = [c["id"] for c in td["ref_tiers"]["10s"]["clips"]]
        ids30 = [c["id"] for c in td["ref_tiers"]["30s"]["clips"]]
        ids60 = [c["id"] for c in td["ref_tiers"]["60s"]["clips"]]
        if not (set(ids10) <= set(ids30) <= set(ids60)):
            audit_errors.append(f"{tgt}: ref_tiers not strictly nested!")

    # Verify heldout speakers were never in P7 prior subset or dev targets
    p7_prior_spks = {p.name.lower() for p in (AISHELL3_SUBSET_DIR / "wav").iterdir() if p.is_dir()} if (AISHELL3_SUBSET_DIR / "wav").is_dir() else set()
    dev_targets = {k for k, v in targets_doc.items() if v["split"] == "dev"}
    heldout_targets = {k for k, v in targets_doc.items() if v["split"] == "heldout"}
    for ht in heldout_targets:
        if ht in p7_prior_spks or ht in dev_targets:
            audit_errors.append(f"{ht}: heldout speaker overlaps P7 prior or dev targets!")

    if audit_errors:
        raise RuntimeError("Heldout freeze audit failed: " + "; ".join(audit_errors))

    excl_spks_p1 = sorted(
        get_excluded_speakers_set()
        | {s.lower() for s in FORBIDDEN_SPEAKERS}
        | dev_targets
        | heldout_targets
        | {"ssb1863", "bznsyp", "sf", "sf_bilingual"}
    )

    manifest = {
        "schema": "zh-nat-p9-heldout-manifest-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "build_time_s": round(time.perf_counter() - t0, 2),
        "ref_tiers_s": list(REF_TIERS_S),
        "n_dev_targets": len(dev_targets),
        "n_heldout_targets": len(heldout_targets),
        "audits": {
            "nested_tiers_ok": True,
            "ref_eval_disjoint_ok": True,
            "real_pool_zero_leakage_ok": True,
            "heldout_not_in_p7_prior_ok": True,
            "n_excluded_texts": len(excluded_texts),
        },
        "excluded_speakers_for_phase1": excl_spks_p1,
        "targets": targets_doc,
    }
    write_json(manifest_path, manifest)

    # Write pure-text gate summary markdown
    lines = [
        "# Stage P9 冻结开发集与留出集清单（10s / 30s / 60s 参考分档）",
        "",
        f"- 生成时间：`{manifest['generated_at']}`",
        f"- 零泄漏审计：`nested_tiers_ok=True`, `ref_eval_disjoint_ok=True`, `real_pool_zero_leakage_ok=True`, `heldout_not_in_p7_prior_ok=True`",
        f"- 排除文本总数：`{len(excluded_texts)}`；Phase 1 平行语料池锁定排除说话人数：`{len(excl_spks_p1)}`",
        "",
        "| 目标 | 分割 | 性别 / 路由 | 风格 / 来源 | F0 中位 (Hz) | 10s 实长 (条) | 30s 实长 (条) | 60s 实长 (条) | `eval_real` 条数 | `real_bank_pool` (L4r) | `f5_prompt` (sha256前10) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for tgt, td in targets_doc.items():
        t10 = td["ref_tiers"]["10s"]
        t30 = td["ref_tiers"]["30s"]
        t60 = td["ref_tiers"]["60s"]
        cap30 = " (cap)" if t30["capped"] else ""
        cap60 = " (cap)" if t60["capped"] else ""
        loo = " (LOO)" if td["leave_one_out_eval"] else ""
        fp = td["f5_prompt"]
        lines.append(
            f"| `{tgt}` | `{td['split']}` | {td['gender']} / `{td['policy']}` | {td['style']} | "
            f"{td['f0_med_hz']:.1f} | {t10['actual_dur_s']:.1f}s ({t10['n_clips']}) | "
            f"{t30['actual_dur_s']:.1f}s{cap30} ({t30['n_clips']}) | "
            f"{t60['actual_dur_s']:.1f}s{cap60} ({t60['n_clips']}) | "
            f"{len(td['eval_real'])}{loo} | {td['n_real_bank_pool']} | "
            f"`{fp['id']}` (`{fp['sha256'][:10]}`) |"
        )
    gate_summary_path.parent.mkdir(parents=True, exist_ok=True)
    gate_summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"[P9-Heldout] Wrote {manifest_path} & {gate_summary_path} in {manifest['build_time_s']}s", flush=True)
    return manifest


def verify_heldout_manifest(manifest_path: Path = MANIFEST_PATH) -> dict[str, Any]:
    """Verify integrity, sha256 hashes, disjointness, and nested tiers of a frozen manifest."""
    doc = read_json(manifest_path)
    targets = doc.get("targets") or {}
    errors: list[str] = []
    n_files = 0
    for tgt, td in targets.items():
        tiers = td["ref_tiers"]
        ids10 = [c["id"] for c in tiers["10s"]["clips"]]
        ids30 = [c["id"] for c in tiers["30s"]["clips"]]
        ids60 = [c["id"] for c in tiers["60s"]["clips"]]
        if not (set(ids10) <= set(ids30) <= set(ids60)):
            errors.append(f"{tgt}: non-nested ref tiers")
        if not td.get("leave_one_out_eval", False):
            ev_ids = {c["id"] for c in td["eval_real"]}
            if set(ids60) & ev_ids:
                errors.append(f"{tgt}: ref60/eval_real overlap")
        for c in tiers["60s"]["clips"] + td["eval_real"]:
            p = Path(c["wav"])
            if not p.is_file():
                errors.append(f"{tgt}: missing wav {p}")
                continue
            if _sha256_file(p) != c["sha256"]:
                errors.append(f"{tgt}: sha256 mismatch for {p}")
            n_files += 1
        fp_p = Path(td["f5_prompt"]["wav"])
        if not fp_p.is_file() or _sha256_file(fp_p) != td["f5_prompt"]["sha256"]:
            errors.append(f"{tgt}: f5_prompt missing or sha256 mismatch")
    return {"ok": len(errors) == 0, "n_targets": len(targets), "n_files_checked": n_files, "errors": errors}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage P9 heldout & dev target manifest builder")
    parser.add_argument("action", choices=("freeze", "verify"))
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    args = parser.parse_args(argv)
    if args.action == "freeze":
        freeze_heldout_manifest(manifest_path=args.manifest)
        res = verify_heldout_manifest(args.manifest)
        if not res["ok"]:
            raise RuntimeError(f"Verification failed: {res['errors']}")
        print(f"[P9-Heldout] Verified {res['n_targets']} targets, {res['n_files_checked']} files.")
    else:
        res = verify_heldout_manifest(args.manifest)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if not res["ok"]:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
