"""Stage P6: Pure-Mandarin Single-Speaker Male & Female 0.0 MB Banks + Cloning Baseline Diagnosis.

Prepares strict zero-leakage 500-utterance dual-gender inputs (`f5_zh_male_500` anchored
on clean AISHELL-3 `SSB0139`, `f5_zh_female_500` anchored on BZNSYP) for offline Colab
F5-TTS distillation, and runs a controlled Chinese cloning objective diagnosis comparing
real human enrollment vs `studio`, `s13_default`, `deep_habit`, `auto_multiregister`,
and `sparkle` with vs without a voiced pool.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import replace as dc_replace
from datetime import datetime, timezone
import html as html_lib
import io
import json
import math
from pathlib import Path
import re
import time
from typing import Any
from unittest.mock import patch

import numpy as np
from scipy.fft import rfftfreq
from scipy.signal import resample_poly
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, HOP, N_BAP, N_BINS, N_CEP, N_FFT, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    _populate_source_trueharm_fields,
    extract_clone_profile,
    extract_clone_profile_from_wavs,
    load_voiced_pool,
    normalize_env_shared_band,
    save_voiced_pool,
)
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from exp_20_pybot_larynx.multilingual import knowledge_ipa_native as _kn
from exp_20_pybot_larynx.multilingual import renderer as _mr
from exp_20_pybot_larynx.multilingual.build_male_multilingual_kb import _stratify_and_select_tokens
from exp_20_pybot_larynx.multilingual.build_zhen_multiregister_bases import (
    _analyze_one_utt_task,
    _extract_tokens_from_warped_rec,
    _pack_zhen_kb,
    _raw_rec_to_analyzed,
    _worker_init_threads,
)
from exp_20_pybot_larynx.multilingual.fetch_multispk_scaling_corpora import load_locked_exclusions
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import MultilingualIPAKnowledge
from exp_v11_align_gmm.gmm_hmm_aligner import _train_and_align_gmm
from exp_v5_eval.metrics import check_wav_sanity
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm
from pybot_webui.engine import LarynxStudioEngine

from .en_nat_p4_welt_demo import STORY_PAIRS
from .en_nat_p5_female_bank import _is_valid_audio_bytes
from .en_nat_step1 import STUDIO_SEED
from .en_nat_step2_clone_ab import _band_stats_wav, _l2_norm, _to_16k
from .en_nat_step3_diag import (
    _longest_internal_unvoiced_gap_frames,
    _synth_s13,
    _voiced_f0_stats,
    make_isolated_contrast_profile,
)
from .m15_lj_data import read_json, write_json

OUT_ROOT = EXP_DIR / "samples" / "zh_nat_p6"
DEFAULT_UPLOAD_DIR = REPO_ROOT.parent / ".cache" / "colab_inputs" / "pybot-p6-zh-inputs"
DEFAULT_F5_DIR = REPO_ROOT.parent / ".cache" / "cloud_out" / "p6_f5_zh_dual_teacher"
BANKS: tuple[str, ...] = ("f5_zh_male_500", "f5_zh_female_500")
BZNSYP_ROOT = REPO_ROOT / "legacy" / "exp_v15_bznsyp_tts" / "bznsyp_data" / "BZNSYP"
SSB0139_MANIFEST = EXP_DIR / "crossling_data" / "zh_male_ssb0139" / "manifest_ssb0139.json"
SSB0073_MANIFEST = EXP_DIR / "crossling_data" / "zh_male_ssb0073" / "manifest_ssb0073.json"
BROADCAST_MANIFEST = EXP_DIR / "crossling_data" / "zh_male_broadcast" / "manifest_broadcast.json"
WELT_MANIFEST = EXP_DIR / "crossling_data" / "zh_welt_studio" / "manifest_welt_studio.json"
SPARKLE_DIR = EXP_DIR / "samples_stage13_multilingual" / "sparkle_demo"

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_PROSODY_MARK_RE = re.compile(r"#[1-4]")
_DISALLOWED_ZH_TEXT_RE = re.compile(r"[A-Za-z0-9ａ-ｚＡ-Ｚ０-９/\\@#*]")
_NUM_SPAN_RE = re.compile(r"[0-9零〇一二两三四五六七八九十百千万亿]+")
_ZH_PURE_DIGITS = {"零": "0", "〇": "0", "一": "1", "二": "2", "三": "3", "四": "4", "五": "5", "六": "6", "七": "7", "八": "8", "九": "9"}
_ZH_DIGIT_VALS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_ZH_SMALL_UNITS = {"十": 10, "百": 100, "千": 1000}
_UNSET = object()


def normalize_zh_cjk(text: str) -> str:
    """Canonical CJK-only normalization for Mandarin overlap auditing & CER."""
    return "".join(_CJK_RE.findall(str(text or "")))


def _parse_zh_under_10k(sec: str, prev_big_unit: int = 0) -> int | None:
    if not sec:
        return 0 if prev_big_unit else None
    if re.fullmatch(r"[0-9]+", sec):
        val = int(sec)
        if prev_big_unit in (10000, 100000000) and len(sec) == 1 and val > 0:
            return val * (prev_big_unit // 10)
        return val
    tokens = re.findall(r"[0-9]+|.", sec)
    total = 0
    cur: int | None = None
    last_unit = prev_big_unit if prev_big_unit else 1000000000
    saw_zero = False
    for tok in tokens:
        if tok.isdigit():
            if cur is not None:
                return None
            cur = int(tok)
        elif tok in ("零", "〇"):
            saw_zero = True
            cur = None
        elif tok in _ZH_DIGIT_VALS:
            if cur is not None:
                return None
            cur = _ZH_DIGIT_VALS[tok]
        elif tok in _ZH_SMALL_UNITS:
            u = _ZH_SMALL_UNITS[tok]
            if u >= last_unit:
                return None
            if cur is None:
                if u == 10 and (total == 0 or saw_zero):
                    coef = 1
                else:
                    return None
            else:
                coef = cur
            total += coef * u
            cur = None
            last_unit = u
            saw_zero = False
        else:
            return None
    if cur is not None:
        if (not saw_zero) and last_unit in (100, 1000, 10000, 100000000) and 1 <= cur <= 9:
            total += cur * (last_unit // 10)
        else:
            total += cur
    return total


def _parse_zh_num_span(span: str) -> str:
    if len(span) <= 1 or re.fullmatch(r"[0-9]+", span):
        return span
    for i, ch in enumerate(span):
        if ch == "两" and (i + 1 >= len(span) or span[i + 1] not in "十百千万亿"):
            return span
    if not any(u in span for u in "十百千万亿"):
        if (len(span) >= 3 or any(z in span for z in "零〇")) and all(c in _ZH_PURE_DIGITS for c in span):
            return "".join(_ZH_PURE_DIGITS[c] for c in span)
        return span
    if span[0] in "百千万亿":
        return span
    if "亿" in span:
        parts = span.split("亿")
        if len(parts) != 2 or not parts[0]:
            return span
        hi = _parse_zh_num_span(parts[0]) if parts[0] not in ("零", "〇") else "0"
        if not hi.isdigit():
            return span
        lo_s = parts[1]
        if not lo_s:
            return str(int(hi) * 100000000)
        if lo_s[0] in ("零", "〇"):
            lo_val = _parse_zh_num_under_100m(lo_s.lstrip("零〇"), prev_unit=100000000, saw_zero=True)
        else:
            lo_val = _parse_zh_num_under_100m(lo_s, prev_unit=100000000, saw_zero=False)
        if lo_val is None or lo_val >= 100000000:
            return span
        return str(int(hi) * 100000000 + lo_val)
    val = _parse_zh_num_under_100m(span, prev_unit=0, saw_zero=False)
    return str(val) if val is not None else span


def _parse_zh_num_under_100m(span: str, *, prev_unit: int = 0, saw_zero: bool = False) -> int | None:
    if not span:
        return 0
    if "万" not in span:
        if saw_zero and re.fullmatch(r"[0-9]+|[零〇一二三四五六七八九]", span):
            return _parse_zh_under_10k("零" + span, prev_big_unit=prev_unit)
        return _parse_zh_under_10k(span, prev_big_unit=prev_unit)
    parts = span.split("万")
    if len(parts) != 2 or not parts[0]:
        return None
    hi = _parse_zh_under_10k(parts[0], prev_big_unit=0)
    if hi is None or hi <= 0:
        return None
    lo_s = parts[1]
    if not lo_s:
        return hi * 10000
    lo_zero = lo_s[0] in ("零", "〇")
    lo = _parse_zh_under_10k(lo_s.lstrip("零〇") if lo_zero else lo_s, prev_big_unit=0 if lo_zero else 10000)
    if lo is None or lo >= 10000:
        return None
    if lo_zero and lo >= 10:
        # e.g. 零八十三 -> exact value 83
        pass
    return hi * 10000 + lo


def canonicalize_zh_numerals(text: str) -> str:
    """Convert spoken/mixed Chinese numerals into canonical ASCII digits for CER scoring."""
    return _NUM_SPAN_RE.sub(lambda m: _parse_zh_num_span(m.group(0)), str(text or ""))


def normalize_zh_cer_text(text: str) -> list[str]:
    """Normalize Mandarin text for CER evaluation, equating Arabic and Chinese numerals."""
    from tools.judge.judge_cli import normalize_for_cer, to_simplified_zh

    cleaned = "".join(normalize_for_cer(to_simplified_zh(text)))
    return list(canonicalize_zh_numerals(cleaned))


def strip_bznsyp_prosody(raw: str) -> str:
    """Strip BZNSYP `#1..#4` break annotations while keeping natural punctuation."""
    s = _PROSODY_MARK_RE.sub("", str(raw or "")).strip()
    return re.sub(r"\s+", "", s)


def load_bznsyp_clean_entries(bznsyp_root: Path = BZNSYP_ROOT) -> list[dict[str, Any]]:
    """Load clean, pure-Mandarin punctuated utterances verified on disk in BZNSYP."""
    pros_p = bznsyp_root / "ProsodyLabeling" / "000001-010000.txt"
    wave_dir = bznsyp_root / "Wave"
    if not pros_p.is_file():
        raise FileNotFoundError(f"Missing BZNSYP ProsodyLabeling file: {pros_p}")

    out: list[dict[str, Any]] = []
    for line in pros_p.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("\t") or "\t" not in line:
            continue
        uid_s, raw_txt = line.split("\t", 1)
        uid = uid_s.strip()
        if not uid or not uid[0].isdigit():
            continue
        txt = strip_bznsyp_prosody(raw_txt)
        if _DISALLOWED_ZH_TEXT_RE.search(txt):
            continue
        norm = normalize_zh_cjk(txt)
        if not norm:
            continue
        wp = wave_dir / f"{uid}.wav"
        if not wp.is_file():
            continue
        out.append({"id": f"bznsyp_{uid}", "raw_id": uid, "text": txt, "norm": norm, "path": wp})
    return out


def _read_24k_pcm(path: Path) -> tuple[np.ndarray, float]:
    w, sr_in = sf.read(path, dtype="float64")
    if w.ndim > 1:
        w = np.mean(w, axis=1)
    dur_s = len(w) / float(max(1, int(sr_in)))
    if int(sr_in) != SR and len(w) > 0:
        g = math.gcd(SR, int(sr_in))
        w = resample_poly(w, SR // g, int(sr_in) // g)
    return _rms_norm(np.asarray(w, dtype=np.float64), target_dbfs=-20.0), float(dur_s)


def load_p6_zh_eval_texts(
    *,
    broadcast_manifest: Path = BROADCAST_MANIFEST,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Load frozen `ZH_DEV10` (10) and `ZH_R1_20` (10 short + 10 long) from broadcast `held30_ids`."""
    mb = read_json(broadcast_manifest)
    held_ids = set(str(x) for x in mb.get("held30_ids", []))
    by_id = {str(u["id"]): str(u.get("punct_text") or u.get("text") or "").strip() for u in mb["utterances"]}
    held_rows: list[tuple[str, str, int]] = []
    seen_norms: set[str] = set()
    for uid in sorted(held_ids):
        txt = by_id.get(uid, "")
        cjk = normalize_zh_cjk(txt)
        if not cjk or cjk in seen_norms:
            continue
        seen_norms.add(cjk)
        held_rows.append((uid, txt, len(cjk)))

    if len(held_rows) < 30:
        raise RuntimeError(f"Expected >= 30 unique held30 Chinese utterances, got {len(held_rows)}")

    dev10 = [(uid, txt) for uid, txt, _ in held_rows[:10]]
    rem20 = sorted(held_rows[10:30], key=lambda x: (x[2], x[0]))
    r1_20 = [(uid, txt) for uid, txt, _ in rem20]
    return dev10, r1_20


def collect_p6_zh_excluded_texts(
    *,
    broadcast_manifest: Path = BROADCAST_MANIFEST,
    welt_manifest: Path = WELT_MANIFEST,
    sparkle_dir: Path = SPARKLE_DIR,
) -> set[str]:
    """Collect normalized CJK strings locked out of Stage P6 Mandarin training & reference clips."""
    excl_raw = set(load_locked_exclusions().texts_raw)

    if broadcast_manifest.is_file():
        mb = read_json(broadcast_manifest)
        held_ids = set(str(x) for x in mb.get("held30_ids", []))
        for u in mb.get("utterances", []):
            if str(u.get("id")) in held_ids:
                excl_raw.add(str(u.get("punct_text") or u.get("text") or ""))

    if welt_manifest.is_file():
        wm = read_json(welt_manifest)
        for sec in ("enroll", "dev", "test"):
            for r in wm.get(sec, []):
                excl_raw.add(str(r.get("punct_text") or r.get("text") or ""))

    sp_mf = sparkle_dir / "sparkle_manifest.json"
    if sp_mf.is_file():
        sm = read_json(sp_mf)
        for r in sm.get("utterances", []):
            excl_raw.add(str(r.get("text") or ""))

    rows_dir = EXP_DIR / "samples" / "m14_naturalness" / "dev" / "rows"
    if rows_dir.is_dir():
        for rp in rows_dir.glob("*.json"):
            rd = read_json(rp)
            excl_raw.add(str(rd.get("text") or ""))

    for zh, _ in STORY_PAIRS:
        excl_raw.add(zh)

    norms = {normalize_zh_cjk(t) for t in excl_raw}
    norms.discard("")
    return norms


def prepare_p6_inputs(
    *,
    n_utts: int = 500,
    upload_dir: Path = DEFAULT_UPLOAD_DIR,
    out_root: Path = OUT_ROOT,
    bznsyp_root: Path = BZNSYP_ROOT,
    ssb0139_manifest: Path = SSB0139_MANIFEST,
    broadcast_manifest: Path = BROADCAST_MANIFEST,
    welt_manifest: Path = WELT_MANIFEST,
    sparkle_dir: Path = SPARKLE_DIR,
) -> dict[str, Any]:
    """Prepare zero-leakage dual-gender Mandarin F5-TTS Colab inputs (`ref_zh_male` + `ref_zh_female`)."""
    out_root.mkdir(parents=True, exist_ok=True)
    upload_dir.mkdir(parents=True, exist_ok=True)
    excluded = collect_p6_zh_excluded_texts(
        broadcast_manifest=broadcast_manifest,
        welt_manifest=welt_manifest,
        sparkle_dir=sparkle_dir,
    )

    m139 = read_json(ssb0139_manifest)
    male_ref: dict[str, Any] | None = None
    for row in m139["utterances"]:
        wp = Path(str(row["path"]))
        if not wp.is_file():
            continue
        txt = str(row["text"]).strip()
        norm = normalize_zh_cjk(txt)
        if not norm or norm in excluded:
            continue
        w24, dur_s = _read_24k_pcm(wp)
        if 4.0 <= dur_s <= 5.8 and check_wav_sanity(w24, SR)["ok"]:
            male_ref = {"id": str(row["id"]), "text": txt, "norm": norm, "dur_s": dur_s, "wav24": w24}
            break
    if male_ref is None:
        raise RuntimeError(f"No valid 4.0-5.8s male reference found in {ssb0139_manifest}")

    bz_entries = load_bznsyp_clean_entries(bznsyp_root)
    female_ref: dict[str, Any] | None = None
    for row in bz_entries:
        if row["norm"] == male_ref["norm"] or row["norm"] in excluded:
            continue
        if not (12 <= len(row["norm"]) <= 24):
            continue
        w24, dur_s = _read_24k_pcm(Path(row["path"]))
        if 4.2 <= dur_s <= 5.8 and check_wav_sanity(w24, SR)["ok"]:
            female_ref = {
                "id": row["id"],
                "text": row["text"],
                "norm": row["norm"],
                "dur_s": dur_s,
                "wav24": w24,
            }
            break
    if female_ref is None:
        raise RuntimeError(f"No valid 4.2-5.8s female reference found in {bznsyp_root}")

    ref_norms = {male_ref["norm"], female_ref["norm"]}
    candidates: list[dict[str, Any]] = []
    seen_norms: set[str] = set()
    for row in bz_entries:
        nrm = row["norm"]
        if nrm in excluded or nrm in ref_norms or nrm in seen_norms:
            continue
        if not (10 <= len(nrm) <= 26):
            continue
        seen_norms.add(nrm)
        candidates.append({"id": row["id"], "text": row["text"], "norm": nrm})

    if len(candidates) < n_utts:
        raise RuntimeError(f"Insufficient clean non-excluded BZNSYP candidates: {len(candidates)} < {n_utts}")

    ixs = np.linspace(0, len(candidates) - 1, n_utts, dtype=int)
    chosen = [candidates[int(ix)] for ix in ixs]
    chosen_norms = {x["norm"] for x in chosen}
    assert len(chosen_norms) == n_utts
    assert not ((chosen_norms | ref_norms) & excluded), "Zero-leakage violation in prepare_p6_inputs!"
    assert not (ref_norms & chosen_norms), "Reference sentence leaked into training prompts!"

    sf.write(str(upload_dir / "ref_zh_male.wav"), male_ref["wav24"].astype(np.float32), SR, subtype="PCM_16")
    sf.write(str(upload_dir / "ref_zh_female.wav"), female_ref["wav24"].astype(np.float32), SR, subtype="PCM_16")

    items = [{"id": x["id"], "text": x["text"]} for x in chosen]
    prompts_doc = {
        "schema": "pybot-p6-zh-inputs-v1",
        "subsets": {
            "f5_zh_male_500": {
                "ref_wav": "ref_zh_male.wav",
                "ref_id": male_ref["id"],
                "ref_text": male_ref["text"],
                "ref_duration_s": round(male_ref["dur_s"], 4),
                "items": items,
            },
            "f5_zh_female_500": {
                "ref_wav": "ref_zh_female.wav",
                "ref_id": female_ref["id"],
                "ref_text": female_ref["text"],
                "ref_duration_s": round(female_ref["dur_s"], 4),
                "items": [{"id": x["id"].replace("bznsyp_", "zhf_"), "text": x["text"]} for x in chosen],
            },
        },
    }
    write_json(upload_dir / "prompts_p6_zh.json", prompts_doc)

    audit = {
        "schema": "zh-nat-p6-split-audit-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_excluded_texts": len(excluded),
        "n_bznsyp_clean": len(bz_entries),
        "male_ref": {"id": male_ref["id"], "text": male_ref["text"], "duration_s": round(male_ref["dur_s"], 4)},
        "female_ref": {"id": female_ref["id"], "text": female_ref["text"], "duration_s": round(female_ref["dur_s"], 4)},
        "n_utts_per_gender": n_utts,
        "zero_overlap_verified": True,
        "upload_dir": str(upload_dir),
    }
    write_json(out_root / "split_audit.json", audit)
    return audit


def _decode_24k_mono_bytes(raw: bytes) -> tuple[np.ndarray, float]:
    w, sr_in = sf.read(io.BytesIO(raw), dtype="float64")
    if w.ndim > 1:
        w = np.mean(w, axis=1)
    dur_s = len(w) / float(max(1, int(sr_in)))
    if int(sr_in) != SR and len(w) > 0:
        g = math.gcd(SR, int(sr_in))
        w = resample_poly(w, SR // g, int(sr_in) // g)
    return np.asarray(w, dtype=np.float64), float(dur_s)


def _load_p6_f5_tasks(bank_name: str, *, f5_dir: Path = DEFAULT_F5_DIR) -> list[tuple[str, str, str, bytes]]:
    if bank_name not in BANKS:
        raise ValueError(f"Unsupported bank_name={bank_name!r}; expected {BANKS}")
    mf_p = f5_dir / "manifest.json"
    if not mf_p.is_file():
        raise FileNotFoundError(f"Missing Colab F5 manifest: {mf_p}")
    mf = read_json(mf_p)
    tasks: list[tuple[str, str, str, bytes]] = []
    for rec in mf["records"]:
        if rec.get("subset") != bank_name:
            continue
        wp = f5_dir / str(rec["wav"])
        if not wp.is_file():
            continue
        raw = wp.read_bytes()
        if _is_valid_audio_bytes(raw):
            tasks.append((str(rec["id"]), bank_name, str(rec["text"]), raw))
    if len(tasks) < 50:
        raise RuntimeError(f"Insufficient valid WAVs for {bank_name}: {len(tasks)}")
    return tasks


def _build_p6_source_profile(
    *,
    bank_name: str,
    kb_path: Path,
    dry_prof: VoiceCloneProfile,
    texts: list[str],
    out_dir: Path,
) -> dict[str, Any]:
    """Build synthesis-domain `{bank_name}_zh_profile.json` + `_zh_pool.npz` matching this P6 bank."""
    from exp_20_pybot_larynx.multilingual.renderer import build_multilingual_native_utterance

    kb = MultilingualIPAKnowledge.load(kb_path)
    coh = dry_prof.reconstruct_coherent_phasor()
    freqs = rfftfreq(N_FFT, 1.0 / SR)
    waves, ctrl_envs, ctrl_baps, ctrl_f0s, ctrl_vidxs = [], [], [], [], []

    for idx_u, raw_txt in enumerate(texts):
        seed = 9600 + idx_u
        ctrl, _ = build_multilingual_native_utterance(raw_txt, knowledge=kb, seam_params=None, seed=seed)
        vm = ctrl.voiced & (ctrl.f0_hz > 40.0)
        if np.any(vm):
            ctrl_envs.append(normalize_env_shared_band(ctrl.log_env[vm], freqs))
            ctrl_baps.append(np.clip(ctrl.bap[vm], 0.004, 0.985))
            ctrl_f0s.append(ctrl.f0_hz[vm])
            ctrl_vidxs.append(np.flatnonzero(vm).astype(np.int32))
        wav = synthesize_larynx_v2(
            ctrl,
            glottal_mode="dynamic_coherent",
            coherent_phasor=coh,
            uv_level_boost_db=0.35,
            seed=seed,
        )
        waves.append(_rms_norm(wav, target_dbfs=-20.0))

    prof = extract_clone_profile(
        waves,
        name=f"P6_{bank_name.upper()}_ZH_SOURCE",
        profile_id=f"p6_{bank_name}_zh",
        orig_sr_hint=SR,
        include_codebook=False,
    )
    prof = _populate_source_trueharm_fields(prof, ctrl_envs, ctrl_baps, ctrl_f0s, max_kv=32, ctrl_v_indices=ctrl_vidxs)
    prof = dc_replace(
        prof,
        glottal_phase_re=list(dry_prof.glottal_phase_re),
        glottal_phase_im=list(dry_prof.glottal_phase_im),
        glottal_phase_frames=int(dry_prof.glottal_phase_frames),
    )
    if prof.voiced_pool is None:
        raise RuntimeError(f"Failed to construct voiced_pool for {bank_name}")
    prof_p = out_dir / f"{bank_name}_zh_profile.json"
    pool_p = out_dir / f"{bank_name}_zh_pool.npz"
    prof_p.write_text(json.dumps(prof.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save_voiced_pool(pool_p, prof.voiced_pool)
    return {
        "profile_path": str(prof_p),
        "pool_path": str(pool_p),
        "f0_median_hz": prof.f0_median_hz,
        "pool_frames": int(len(prof.voiced_pool["next_idx"])),
    }


def _safe_analyze_zh_utt_task(
    task: tuple[str, str, str, float, str, np.ndarray, None],
) -> dict[str, Any] | None:
    try:
        return _analyze_one_utt_task(task)
    except (KeyError, ValueError):
        return None


def build_p6_zh_bank(
    bank_name: str,
    *,
    f5_dir: Path = DEFAULT_F5_DIR,
    out_root: Path = OUT_ROOT,
    workers: int = 6,
    log=print,
) -> dict[str, Any]:
    """Extract & pack one pure-Mandarin single-speaker 0.0 MB bank without cross-speaker warping."""
    t0 = time.perf_counter()
    bank_dir = out_root / bank_name
    bank_dir.mkdir(parents=True, exist_ok=True)
    raw_tasks = _load_p6_f5_tasks(bank_name, f5_dir=f5_dir)
    base_f0_hint = 135.0 if "male" in bank_name and "female" not in bank_name else 210.0

    ana_tasks: list[tuple[str, str, str, float, str, np.ndarray, None]] = []
    for uid, spk, txt, wav_bytes in raw_tasks:
        arr24, _ = _decode_24k_mono_bytes(wav_bytes)
        ana_tasks.append((uid, spk, "zh", base_f0_hint, txt, arr24, None))

    log(f"[P6-Build] Analyzing {len(ana_tasks)} Mandarin utterances for {bank_name} (workers={workers})...", flush=True)
    if int(workers) > 1 and len(ana_tasks) >= 8:
        with ProcessPoolExecutor(max_workers=int(workers), initializer=_worker_init_threads) as ex:
            raw_recs = [r for r in ex.map(_safe_analyze_zh_utt_task, ana_tasks, chunksize=12) if r is not None]
    else:
        raw_recs = [r for r in (_safe_analyze_zh_utt_task(t) for t in ana_tasks) if r is not None]

    recs = [_raw_rec_to_analyzed(r) for r in raw_recs]
    if len(recs) < 50:
        raise RuntimeError(f"Too few analyzed utterances for {bank_name}: {len(recs)}")

    ixs = np.linspace(0, len(recs) - 1, min(24, len(recs)), dtype=int)
    dry_waves = [_rms_norm(recs[int(ix)]["wav"].astype(np.float64), target_dbfs=-20.0) for ix in ixs]
    dry_prof = extract_clone_profile(dry_waves, name=f"P6_{bank_name.upper()}_DRY", profile_id=f"p6_{bank_name}_dry", orig_sr_hint=SR, include_codebook=False)
    dry_prof_p = bank_dir / f"{bank_name}_dry_profile.json"
    dry_prof_p.write_text(json.dumps(dry_prof.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    f0_vals, amp_vals = [], []
    for rec in recs:
        fe = rec["feats"]
        vm = fe.voiced & (fe.f0_hz > 50.0)
        if np.any(vm):
            f0_vals.append(float(np.median(fe.f0_hz[vm])))
            amp_vals.append(float(np.median(np.mean(fe.log_env[vm, 1:257], axis=1))))
    spk_f0 = float(np.median(f0_vals)) if f0_vals else float(dry_prof.f0_median_hz)
    ref_amp = float(np.median(amp_vals)) if amp_vals else -4.6

    warped_recs = [
        {
            "id": str(rec["id"]),
            "raw_id": str(rec["id"]),
            "speaker": str(rec["speaker"]),
            "wav": rec["wav"],
            "feats": rec["feats"],
            "bap6": rec["bap6"],
            "ipas": rec["ipas"],
            "plan_phones": rec["plan_phones"],
        }
        for rec in recs
    ]
    gmm, bounds_map = _train_and_align_gmm(warped_recs, n_em=4, sr=SR, hop=HOP)
    del gmm
    raw_tokens: list[dict[str, Any]] = []
    for wrec in warped_recs:
        bnds = bounds_map.get(wrec["id"])
        if bnds:
            raw_tokens.extend(_extract_tokens_from_warped_rec(wrec, "zh", bnds))

    picked = _stratify_and_select_tokens(raw_tokens, lang="zh", max_total_tokens=22000, max_per_ctx=48)
    sil_cep64 = np.zeros(N_CEP, dtype=np.float32)
    sil_cep64[0] = float((-16.0 - ref_amp) * math.sqrt(N_BINS))
    sil_bap6 = np.full(N_BAP, 0.99, dtype=np.float32)

    kb_path = bank_dir / f"knowledge_{bank_name}.npz"
    pack_info = _pack_zhen_kb(
        out_path=kb_path,
        tokens_by_lang={"zh": picked, "en": []},
        sil_cep64=sil_cep64,
        sil_bap6=sil_bap6,
        speaker_f0_med_hz=spk_f0,
        ref_log_amp=ref_amp,
        n_train_utts=len(recs),
        k_max=6,
    )
    prof_texts = [recs[int(ix)]["text"] for ix in ixs]
    src_info = _build_p6_source_profile(bank_name=bank_name, kb_path=kb_path, dry_prof=dry_prof, texts=prof_texts, out_dir=bank_dir)

    summary = {
        "schema": "zh-nat-p6-build-v1",
        "bank": bank_name,
        "ml_weights_mb": 0.0,
        "allow_pickle": False,
        "warped_to_other_speaker": False,
        "n_utts_used": len(recs),
        "n_raw_tokens": len(raw_tokens),
        "speaker_f0_med_hz": round(spk_f0, 2),
        "ref_log_amp": round(ref_amp, 4),
        "kb_path": str(kb_path),
        "dry_profile_path": str(dry_prof_p),
        **pack_info,
        "source_profile": src_info,
        "build_time_s": round(time.perf_counter() - t0, 2),
    }
    write_json(bank_dir / "build_summary.json", summary)
    log(
        f"[P6-Build-Done] {bank_name}: utts={len(recs)} tokens={pack_info['n_tokens']} "
        f"f0={spk_f0:.1f}Hz size={pack_info['npz_size_mb']}MB time={summary['build_time_s']}s",
        flush=True,
    )
    return summary


def _score_zh_arms(
    eng: LarynxStudioEngine,
    arms: list[dict[str, Any]],
    dev10: list[tuple[str, str]],
    ref_map: dict[str, list[Path]],
    human_stats: dict[str, Any],
    *,
    skip_judge: bool = False,
    log=print,
) -> tuple[dict[str, Any], dict[str, Any]]:
    real_native = _kn.build_multilingual_native_control
    judge_jobs: list[tuple[str, str, str, np.ndarray]] = []
    arm_dyn: dict[str, dict[str, Any]] = {}

    for spec in arms:
        key = spec.get("key") or f"{spec['speaker']}/{spec['arm']}"
        dyns, f0s, bases = [], [], set()
        dp_fallbacks = 0

        def _cap_dp(*args, **kwargs):
            nonlocal dp_fallbacks
            c0, st = real_native(*args, **kwargs)
            for ds in (st if isinstance(st, list) else []):
                dp_fallbacks += int(ds.get("hits", {}).get("fallback", 0))
            return c0, st

        with ExitStack() as stack:
            for cm in spec.get("patches") or ():
                stack.enter_context(cm)
            if spec["mode"] != "studio":
                stack.enter_context(patch("exp_20_pybot_larynx.multilingual.renderer.build_multilingual_native_control", _cap_dp))

            for uid, txt in dev10:
                if spec["mode"] == "studio":
                    rec = eng.synthesize_segment(
                        txt,
                        {"engine_mode": "studio", "clone_profile_id": spec["pid"], "clone_f0": True, "clone_rate": False, "seed": STUDIO_SEED},
                    )
                else:
                    rec = _synth_s13(
                        eng,
                        txt,
                        profile_id=spec["pid"],
                        base_voice_policy=spec["policy"],
                        quality_tier=str(spec.get("quality_tier") or "hq"),
                        deep_habit=bool(spec.get("deep_habit", False)),
                        clone_f0=bool(spec["pid"]),
                        clone_rate=False,
                    )
                if not check_wav_sanity(rec.samples, SR)["ok"]:
                    raise RuntimeError(f"WAV sanity failed for {key}/{uid}")
                bases.add(str(rec.base_id))
                if float(rec.f0_median_hz) > 40.0:
                    f0s.append(float(rec.f0_median_hz))
                dyns.append(_band_stats_wav(rec.samples))
                judge_jobs.append((key, uid, txt, _to_16k(rec.samples)))

        syn_f0 = float(np.median(f0s)) if f0s else 0.0
        tgt_f0 = float(human_stats[spec["speaker"]]["f0_med_hz"])
        df0 = round(12.0 * math.log2(syn_f0 / tgt_f0), 2) if (syn_f0 > 40.0 and tgt_f0 > 40.0) else 0.0
        clean_spec = {k: v for k, v in spec.items() if k != "patches"}
        arm_dyn[key] = {
            **clean_spec,
            "base_ids_used": sorted(bases),
            "dp_fallbacks": int(dp_fallbacks),
            "f0_med_hz": round(syn_f0, 2),
            "delta_f0_st": df0,
            "q8_24": round(float(np.mean([d["q8_24"] for d in dyns])), 3),
            "c1_7": {k: round(float(np.mean([d["c1_7"][k] for d in dyns])), 3) for k in ("temporal_std_db", "frame_flux_db")},
            "c8_23": {k: round(float(np.mean([d["c8_23"][k] for d in dyns])), 3) for k in ("temporal_std_db", "frame_flux_db")},
        }
        log(f"[P6-ZH-Eval] {key}: bases={sorted(bases)} fb={dp_fallbacks} f0={syn_f0:.1f}Hz c1..7={arm_dyn[key]['c1_7']['temporal_std_db']}", flush=True)

    judge_out: dict[str, Any] = {}
    human_sim: dict[str, Any] = {}
    if not skip_judge:
        from tools.judge.judge_cli import JudgeModels, _edit_distance, load_audio_16k_mono, normalize_for_cer, to_simplified_zh

        jm = JudgeModels(load_asr=True)
        centroids: dict[str, np.ndarray] = {}
        clip_embs: dict[str, list[np.ndarray]] = {}
        for sp, ps in ref_map.items():
            es = [jm.embed(load_audio_16k_mono(p)) for p in ps]
            clip_embs[sp] = es
            centroids[sp] = _l2_norm(np.mean(np.stack(es, axis=0), axis=0))
        for sp, es in clip_embs.items():
            foil = "ssb0073" if sp == "welt" else "welt"
            s_tgt = float(np.mean([float(np.dot(e, centroids[sp])) for e in es]))
            s_fl = float(np.mean([float(np.dot(e, centroids[foil])) for e in es]))
            human_sim[sp] = {"sim_target": round(s_tgt, 4), "sim_foil": round(s_fl, 4), "margin": round(s_tgt - s_fl, 4)}

        log(f"[P6-ZH-Judge] Scoring {len(judge_jobs)} Mandarin WAVs...", flush=True)
        embs = {(k, uid): jm.embed(w16) for k, uid, _, w16 in judge_jobs}
        with ThreadPoolExecutor(max_workers=6) as pool:
            asrs = dict(pool.map(lambda j: ((j[0], j[1]), jm.transcribe(j[3], "zh")), judge_jobs))

        for spec in arms:
            key = spec.get("key") or f"{spec['speaker']}/{spec['arm']}"
            tot_ed, tot_ref, raw_ed, raw_ref, s_tgt, s_fl = 0, 0, 0, 0, [], []
            utt_rows: list[dict[str, Any]] = []
            for jk, uid, ref_txt, _ in judge_jobs:
                if jk != key:
                    continue
                hyp_txt = asrs[(jk, uid)]
                r_seq = normalize_zh_cer_text(ref_txt)
                h_seq = normalize_zh_cer_text(hyp_txt)
                ed = _edit_distance(r_seq, h_seq)
                rr_seq = normalize_for_cer(to_simplified_zh(ref_txt))
                rh_seq = normalize_for_cer(to_simplified_zh(hyp_txt))
                red = _edit_distance(rr_seq, rh_seq)
                tot_ed += ed
                tot_ref += len(r_seq)
                raw_ed += red
                raw_ref += len(rr_seq)
                st = float(np.dot(embs[(jk, uid)], centroids[spec["speaker"]]))
                sfv = float(np.dot(embs[(jk, uid)], centroids[spec["foil"]]))
                s_tgt.append(st)
                s_fl.append(sfv)
                utt_rows.append({"id": uid, "ref": ref_txt, "hyp": hyp_txt, "edits": int(ed), "raw_edits": int(red)})
            mt, mf = float(np.mean(s_tgt)), float(np.mean(s_fl))
            utt_rows.sort(key=lambda x: (-x["edits"], -x["raw_edits"], x["id"]))
            judge_out[key] = {
                "cer": round(float(tot_ed / max(1, tot_ref)), 4),
                "total_edits": int(tot_ed),
                "total_ref_chars": int(tot_ref),
                "raw_cer": round(float(raw_ed / max(1, raw_ref)), 4),
                "raw_edits": int(raw_ed),
                "raw_ref_chars": int(raw_ref),
                "sim_target": round(mt, 4),
                "sim_foil": round(mf, 4),
                "margin": round(mt - mf, 4),
                "samples": utt_rows[:4],
            }

    return {k: {**arm_dyn[k], **judge_out.get(k, {})} for k in arm_dyn}, human_sim


def _run_stage_b_controls(eng: LarynxStudioEngine, tgt_prof: VoiceCloneProfile, *, base_policy: str, patches: list[Any]) -> dict[str, Any]:
    real_synth_v2 = _mr.synthesize_larynx_v2
    ctrl_txt = "今天天气真好，我们一起出去散散步吧。"
    pid_tmp = tgt_prof.profile_id
    f0_lo = make_isolated_contrast_profile(tgt_prof, profile_id=f"{pid_tmp}_f0_lo", f0_ratio=2.0 ** (-2.0 / 12.0))
    f0_hi = make_isolated_contrast_profile(tgt_prof, profile_id=f"{pid_tmp}_f0_hi", f0_ratio=2.0 ** (+2.0 / 12.0))
    rt_sl = make_isolated_contrast_profile(tgt_prof, profile_id=f"{pid_tmp}_rt_sl", rate_ratio=0.82)
    rt_fs = make_isolated_contrast_profile(tgt_prof, profile_id=f"{pid_tmp}_rt_fs", rate_ratio=1.18)
    with eng._clone_lock:
        for p in (f0_lo, f0_hi, rt_sl, rt_fs):
            eng._clone_profiles[p.profile_id] = p

    def _run_c(p_id: str = pid_tmp, **ov: Any):
        return _synth_s13(eng, ctrl_txt, profile_id=p_id, base_voice_policy=base_policy, quality_tier="hq", deep_habit=False, **ov)

    ctrl_box: list[Any] = []
    def _cap_v2(ctrl, *a, **kw):
        ctrl_box.append(ctrl)
        return real_synth_v2(ctrl, *a, **kw)

    with ExitStack() as stack:
        for cm in patches:
            stack.enter_context(cm)
        stack.enter_context(patch("exp_20_pybot_larynx.multilingual.renderer.synthesize_larynx_v2", _cap_v2))
        sp_d = {s: _run_c(speed=s).duration_s for s in (0.85, 1.0, 1.20)}
        ctrl_box.clear(); _run_c(pitch_shift_st=-3.0); f_m3 = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
        ctrl_box.clear(); _run_c(pitch_shift_st=3.0); f_p3 = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
        ctrl_box.clear(); _run_c(pitch_range=0.7); pr_l = _voiced_f0_stats(ctrl_box[-1])["f0_p90_p10_st"]
        ctrl_box.clear(); _run_c(pitch_range=1.3); pr_h = _voiced_f0_stats(ctrl_box[-1])["f0_p90_p10_st"]
        ctrl_box.clear(); rp06 = _run_c(pause_scale=0.6); g06 = _longest_internal_unvoiced_gap_frames(ctrl_box[-1])
        ctrl_box.clear(); rp16 = _run_c(pause_scale=1.6); g16 = _longest_internal_unvoiced_gap_frames(ctrl_box[-1])
        ctrl_box.clear(); _run_c(f0_lo.profile_id, clone_f0=False); cf0_l = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
        ctrl_box.clear(); _run_c(f0_hi.profile_id, clone_f0=False); cf0_h = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
        ctrl_box.clear(); _run_c(f0_lo.profile_id, clone_f0=True); cf1_l = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
        ctrl_box.clear(); _run_c(f0_hi.profile_id, clone_f0=True); cf1_h = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
        cr0_l = _run_c(rt_sl.profile_id, clone_rate=False).duration_s
        cr0_h = _run_c(rt_fs.profile_id, clone_rate=False).duration_s
        cr1_l = _run_c(rt_sl.profile_id, clone_rate=True).duration_s
        cr1_h = _run_c(rt_fs.profile_id, clone_rate=True).duration_s

    res = {
        "speed_ok": bool(sp_d[0.85] > sp_d[1.0] > sp_d[1.20]),
        "pitch_ok": bool(abs(12.0 * math.log2(f_p3 / f_m3) - 6.0) < 0.1),
        "range_ok": bool(pr_h > pr_l + 2.0),
        "pause_ok": bool(g16 > g06 and rp16.duration_s > rp06.duration_s),
        "clone_f0_off_ok": bool(abs(12.0 * math.log2(cf0_h / cf0_l)) < 0.05),
        "clone_f0_on_ok": bool(12.0 * math.log2(cf1_h / cf1_l) > 2.5),
        "clone_rate_off_ok": bool(abs(cr0_l - cr0_h) < 1e-3),
        "clone_rate_on_ok": bool(cr1_l > cr1_h * 1.15),
    }
    res["all_ok"] = bool(all(res.values()))
    return res


def _bank_patches(out_root: Path, bank_name: str, canon_base: str) -> list[Any]:
    bdir = out_root / bank_name
    kb = MultilingualIPAKnowledge.load(bdir / f"knowledge_{bank_name}.npz")
    dry_prof = VoiceCloneProfile.from_json((bdir / f"{bank_name}_dry_profile.json").read_text(encoding="utf-8"))
    src_prof = VoiceCloneProfile.from_json((bdir / f"{bank_name}_zh_profile.json").read_text(encoding="utf-8"))
    src_prof.voiced_pool = load_voiced_pool(bdir / f"{bank_name}_zh_pool.npz")
    coh = dry_prof.reconstruct_coherent_phasor()
    return [
        patch("exp_20_pybot_larynx.multilingual.renderer._resolve_base_choice", lambda *a, _c=canon_base, _b=bank_name, _k=kb, **kw: (_c, _b, "p6_eval", {}, {}, _k)),
        patch("exp_20_pybot_larynx.multilingual.renderer.get_coherent_phasor_for_base", lambda *a, _coh=coh, **kw: _coh),
        patch("exp_20_pybot_larynx.clone.xling_profile.load_base_source_profile", lambda *a, _sp=src_prof, **kw: _sp),
    ]


def eval_p6_zh_banks(*, out_root: Path = OUT_ROOT, skip_judge: bool = False, log=print) -> dict[str, Any]:
    """Evaluate `f5_zh_male_500` & `f5_zh_female_500` on `ZH_DEV10` + 8/8 controls vs baseline."""
    out_root.mkdir(parents=True, exist_ok=True)
    dev10, _ = load_p6_zh_eval_texts()
    ref_map = _materialize_baseline_refs(out_root)
    human_stats = {sp: _human_ref_acoustic_stats(ps) for sp, ps in ref_map.items()}

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    ssb73_prof = extract_clone_profile_from_wavs(ref_map["ssb0073"], name="p6_ssb0073", profile_id="p6_eval_ssb0073")
    sparkle_waves = [_read_24k_pcm(p)[0] for p in ref_map["sparkle"]]
    sparkle_pool_prof = extract_clone_profile(sparkle_waves, name="p6_sparkle_pool", profile_id="p6_sparkle_pool", orig_sr_hint=SR)
    with eng._clone_lock:
        eng._clone_profiles[ssb73_prof.profile_id] = ssb73_prof
        eng._clone_profiles[sparkle_pool_prof.profile_id] = sparkle_pool_prof
        welt_prof = eng._clone_profiles["hsr_welt_zh"]

    m_patches = _bank_patches(out_root, "f5_zh_male_500", "male")
    f_patches = _bank_patches(out_root, "f5_zh_female_500", "sf")

    arms: list[dict[str, Any]] = [
        {"speaker": "welt", "foil": "ssb0073", "arm": "p6_f5_male_500", "mode": "s13", "pid": "hsr_welt_zh", "policy": "male_s16", "deep_habit": False, "patches": m_patches},
        {"speaker": "welt", "foil": "ssb0073", "arm": "p6_f5_male_500_deep_habit", "mode": "s13", "pid": "hsr_welt_zh", "policy": "male_s16", "deep_habit": True, "patches": m_patches},
        {"speaker": "ssb0073", "foil": "welt", "arm": "p6_f5_male_500", "mode": "s13", "pid": "p6_eval_ssb0073", "policy": "male_s16", "deep_habit": False, "patches": m_patches},
        {"speaker": "sparkle", "foil": "welt", "arm": "p6_f5_female_500_nopool", "mode": "s13", "pid": "hsr_sparkle_zh", "policy": "female_sf", "deep_habit": False, "patches": f_patches},
        {"speaker": "sparkle", "foil": "welt", "arm": "p6_f5_female_500_with_pool", "mode": "s13", "pid": "p6_sparkle_pool", "policy": "female_sf", "deep_habit": False, "patches": f_patches},
        {"speaker": "sparkle", "foil": "welt", "arm": "p6_f5_female_500_with_pool_deep_habit", "mode": "s13", "pid": "p6_sparkle_pool", "policy": "female_sf", "deep_habit": True, "patches": f_patches},
    ]

    p6_arms, human_sim = _score_zh_arms(eng, arms, dev10, ref_map, human_stats, skip_judge=skip_judge, log=log)
    controls = {
        "f5_zh_male_500": _run_stage_b_controls(eng, welt_prof, base_policy="male_s16", patches=m_patches),
        "f5_zh_female_500": _run_stage_b_controls(eng, sparkle_pool_prof, base_policy="female_sf", patches=f_patches),
    }

    base_p = out_root / "baseline_diagnosis.json"
    base_arms = read_json(base_p).get("arms", {}) if base_p.is_file() else {}
    merged_arms = {**base_arms, **p6_arms}

    comp_doc = {
        "schema": "zh-nat-p6-comparison-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "human_reference": {sp: {**human_stats[sp], **human_sim.get(sp, {})} for sp in ref_map},
        "controls": controls,
        "arms": merged_arms,
    }
    write_json(out_root / "p6_comparison.json", comp_doc)

    md = [
        "# Stage P6 中文单说话人 F5 基座对比评测（`ZH_DEV10` · `0.0 MB` 权重）",
        "",
        f"- 可控性 Stage B (`8/8`): `f5_zh_male_500={controls['f5_zh_male_500']['all_ok']}`, `f5_zh_female_500={controls['f5_zh_female_500']['all_ok']}`",
        "",
        "| 目标 / 方案 | 底库 `base_id` | FB | `F0` (`Δst`) | `c1..7` std/flux | `CER` (`ed/chars`) | `sim_target` | `sim_foil` | `margin` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, r in merged_arms.items():
        cer_s = f"{r['cer']} ({r['total_edits']}/{r['total_ref_chars']})" if "cer" in r else "-"
        md.append(
            f"| `{key}` | `{','.join(r['base_ids_used'])}` | {r.get('dp_fallbacks', '-')} | {r['f0_med_hz']} (`{r['delta_f0_st']:+.2f}`) | "
            f"{r['c1_7']['temporal_std_db']}/{r['c1_7']['frame_flux_db']} | {cer_s} | "
            f"{r.get('sim_target', '-')} | {r.get('sim_foil', '-')} | {r.get('margin', '-')} |"
        )
    (out_root / "p6_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return comp_doc


@contextmanager
def _xling_override_patch(
    *,
    quality_tier: str | None = None,
    cfg: Any | None = None,
    timbre_field: Any = _UNSET,
    strength: float | None = None,
):
    from exp_20_pybot_larynx.clone import xling_profile as _xp

    real_fn = _xp.apply_xling_clone_to_control

    def _wrapped(*args, **kwargs):
        if quality_tier is not None:
            kwargs["quality_tier"] = quality_tier
        if cfg is not None:
            kwargs["cfg"] = cfg
        if timbre_field is not _UNSET:
            kwargs["timbre_field"] = timbre_field
        if strength is not None:
            kwargs["strength"] = float(strength)
        return real_fn(*args, **kwargs)

    with patch("exp_20_pybot_larynx.clone.xling_profile.apply_xling_clone_to_control", _wrapped):
        yield


@contextmanager
def _dp_prior_patch(prior_weight: float):
    real_fn = _mr.build_multilingual_native_utterance

    def _wrapped(*args, **kwargs):
        kwargs["prior_weight"] = float(prior_weight)
        return real_fn(*args, **kwargs)

    with patch("exp_20_pybot_larynx.multilingual.renderer.build_multilingual_native_utterance", _wrapped):
        yield


def _p6_ablation_arm_patches(
    out_root: Path,
    *,
    gender: str,
    arm_name: str,
    scaled_field: Any | None = None,
) -> tuple[str | None, str, str, list[Any]]:
    """Build `(pid, policy, quality_tier, patches)` for a named Stage P6 ablation config."""
    from exp_20_pybot_larynx.clone.xling_profile import XlingCloneConfig

    cfg_no_coral = XlingCloneConfig(mel_coral_ot=False)
    cfg_protect_f12 = XlingCloneConfig(
        mel_coral_same_d0=10,
        mel_coral_same_split_k=14,
        mel_coral_same_alpha_lo=0.06,
        mel_coral_same_alpha_hi=0.72,
    )
    cfg_base_ceil = XlingCloneConfig(ceiling="baseline", mel_coral_ot=False)

    if gender == "male":
        base_p = _bank_patches(out_root, "f5_zh_male_500", "male")
        pol = "male_s16"
        default_pid = "hsr_welt_zh"
    else:
        base_p = _bank_patches(out_root, "f5_zh_female_500", "sf")
        pol = "female_sf"
        default_pid = "p6_sparkle_pool"

    if arm_name in ("p6_full_hq", "p6_pool_full_hq"):
        return default_pid, pol, "hq", base_p
    if arm_name == "p6_nopool_full_hq":
        return "hsr_sparkle_zh", pol, "hq", base_p
    if arm_name in ("p6_hq_no_dp_prior", "p6_pool_no_dp_prior"):
        return default_pid, pol, "hq", [*base_p, _dp_prior_patch(0.0)]
    if arm_name in ("p6_v9_only_rt", "p6_pool_v9_only_rt"):
        return default_pid, pol, "realtime", [*base_p, _dp_prior_patch(0.0), _xling_override_patch(quality_tier="realtime", cfg=cfg_no_coral)]
    if arm_name == "p6_v9_base_ceil_rt":
        return default_pid, pol, "realtime", [*base_p, _dp_prior_patch(0.0), _xling_override_patch(quality_tier="realtime", cfg=cfg_base_ceil)]
    if arm_name in ("p6_v9_plus_coral_rt", "p6_pool_v9_plus_coral_rt"):
        return default_pid, pol, "realtime", [*base_p, _dp_prior_patch(0.0), _xling_override_patch(quality_tier="realtime")]
    if arm_name in ("p6_hq_no_expert", "p6_pool_hq_no_expert"):
        return default_pid, pol, "hq", [*base_p, _dp_prior_patch(0.0), _xling_override_patch(timbre_field=False)]
    if arm_name == "p6_hq_no_expert_no_coral":
        return default_pid, pol, "hq", [*base_p, _dp_prior_patch(0.0), _xling_override_patch(timbre_field=False, cfg=cfg_no_coral)]
    if arm_name == "p6_hq_scaled_field":
        return default_pid, pol, "hq", [*base_p, _dp_prior_patch(0.0), _xling_override_patch(timbre_field=scaled_field)]
    if arm_name in ("p6_hq_protect_f12", "p6_pool_hq_protect_f12"):
        return default_pid, pol, "hq", [*base_p, _dp_prior_patch(0.0), _xling_override_patch(timbre_field=False, cfg=cfg_protect_f12)]
    raise ValueError(f"Unknown P6 ablation arm: {arm_name!r}")


def _rank_ablation_arms(arms: dict[str, Any], speaker: str) -> list[dict[str, Any]]:
    ranked: list[dict[str, Any]] = []
    prefix = f"{speaker}/"
    for key, row in arms.items():
        if not key.startswith(prefix):
            continue
        arm = key.split("/", 1)[1]
        if arm.startswith("bare_") or arm.startswith("prod_") or "sim_target" not in row:
            continue
        score = (
            float(row["sim_target"])
            + 0.35 * float(row["margin"])
            - 0.80 * float(row["cer"])
            + 0.04 * float(row["c1_7"]["temporal_std_db"])
        )
        ranked.append({"key": key, "arm": arm, "score": round(score, 4), "cer": row["cer"], "sim_target": row["sim_target"], "margin": row["margin"]})
    ranked.sort(key=lambda x: x["score"], reverse=True)
    return ranked


def ablate_p6_zh_cloning(*, out_root: Path = OUT_ROOT, skip_judge: bool = False, log=print) -> dict[str, Any]:
    """Run local Mandarin stage-by-stage root-cause ablation with numeral-normalized CER."""
    from exp_20_pybot_larynx.clone.scaled_timbre_field import load_default_scaled_timbre_field

    out_root.mkdir(parents=True, exist_ok=True)
    dev10, _ = load_p6_zh_eval_texts()
    ref_map = _materialize_baseline_refs(out_root)
    human_stats = {sp: _human_ref_acoustic_stats(ps) for sp, ps in ref_map.items()}
    scaled_field = load_default_scaled_timbre_field()

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    ssb73_prof = extract_clone_profile_from_wavs(ref_map["ssb0073"], name="p6_ssb0073", profile_id="p6_eval_ssb0073")
    sparkle_waves = [_read_24k_pcm(p)[0] for p in ref_map["sparkle"]]
    sparkle_pool_prof = extract_clone_profile(sparkle_waves, name="p6_sparkle_pool", profile_id="p6_sparkle_pool", orig_sr_hint=SR)
    with eng._clone_lock:
        eng._clone_profiles[ssb73_prof.profile_id] = ssb73_prof
        eng._clone_profiles[sparkle_pool_prof.profile_id] = sparkle_pool_prof

    m_patches = _bank_patches(out_root, "f5_zh_male_500", "male")
    f_patches = _bank_patches(out_root, "f5_zh_female_500", "sf")

    arms: list[dict[str, Any]] = [
        # Group A: Bare uncloned bases (measure KB pronunciation CER without cloning transforms)
        {"speaker": "ssb0073", "foil": "welt", "arm": "bare_prod_male_s16", "mode": "s13", "pid": None, "policy": "male_s16", "quality_tier": "realtime", "deep_habit": False},
        {"speaker": "ssb0073", "foil": "welt", "arm": "bare_p6_f5_male_500", "mode": "s13", "pid": None, "policy": "male_s16", "quality_tier": "realtime", "deep_habit": False, "patches": m_patches},
        {"speaker": "sparkle", "foil": "welt", "arm": "bare_prod_sf", "mode": "s13", "pid": None, "policy": "female_sf", "quality_tier": "realtime", "deep_habit": False},
        {"speaker": "sparkle", "foil": "welt", "arm": "bare_p6_f5_female_500", "mode": "s13", "pid": None, "policy": "female_sf", "quality_tier": "realtime", "deep_habit": False, "patches": f_patches},
        # Group B: Production cloned references (re-scored with fixed numeral CER)
        {"speaker": "welt", "foil": "ssb0073", "arm": "prod_s13_male_s16", "mode": "s13", "pid": "hsr_welt_zh", "policy": "male_s16", "quality_tier": "hq", "deep_habit": False},
        {"speaker": "ssb0073", "foil": "welt", "arm": "prod_s13_male_s16", "mode": "s13", "pid": "p6_eval_ssb0073", "policy": "male_s16", "quality_tier": "hq", "deep_habit": False},
        {"speaker": "sparkle", "foil": "welt", "arm": "prod_s13_sf_nopool", "mode": "s13", "pid": "hsr_sparkle_zh", "policy": "female_sf", "quality_tier": "hq", "deep_habit": False},
        {"speaker": "sparkle", "foil": "welt", "arm": "prod_s13_sf_with_pool", "mode": "s13", "pid": "p6_sparkle_pool", "policy": "female_sf", "quality_tier": "hq", "deep_habit": False},
    ]

    for arm_name in (
        "p6_full_hq",
        "p6_hq_no_dp_prior",
        "p6_v9_only_rt",
        "p6_v9_base_ceil_rt",
        "p6_v9_plus_coral_rt",
        "p6_hq_no_expert",
        "p6_hq_no_expert_no_coral",
        "p6_hq_scaled_field",
        "p6_hq_protect_f12",
    ):
        pid, pol, qt, ps = _p6_ablation_arm_patches(out_root, gender="male", arm_name=arm_name, scaled_field=scaled_field)
        arms.append({"speaker": "welt", "foil": "ssb0073", "arm": arm_name, "mode": "s13", "pid": pid, "policy": pol, "quality_tier": qt, "deep_habit": False, "patches": ps})

    for arm_name in (
        "p6_full_hq",
        "p6_hq_no_dp_prior",
        "p6_v9_only_rt",
        "p6_hq_no_expert",
        "p6_hq_protect_f12",
    ):
        _, pol, qt, ps = _p6_ablation_arm_patches(out_root, gender="male", arm_name=arm_name, scaled_field=scaled_field)
        arms.append({"speaker": "ssb0073", "foil": "welt", "arm": arm_name, "mode": "s13", "pid": "p6_eval_ssb0073", "policy": pol, "quality_tier": qt, "deep_habit": False, "patches": ps})

    for arm_name in (
        "p6_nopool_full_hq",
        "p6_pool_full_hq",
        "p6_pool_no_dp_prior",
        "p6_pool_v9_only_rt",
        "p6_pool_v9_plus_coral_rt",
        "p6_pool_hq_no_expert",
        "p6_pool_hq_protect_f12",
    ):
        pid, pol, qt, ps = _p6_ablation_arm_patches(out_root, gender="female", arm_name=arm_name, scaled_field=scaled_field)
        arms.append({"speaker": "sparkle", "foil": "welt", "arm": arm_name, "mode": "s13", "pid": pid, "policy": pol, "quality_tier": qt, "deep_habit": False, "patches": ps})

    scored_arms, human_sim = _score_zh_arms(eng, arms, dev10, ref_map, human_stats, skip_judge=skip_judge, log=log)
    welt_ranked = _rank_ablation_arms(scored_arms, "welt")
    sparkle_ranked = _rank_ablation_arms(scored_arms, "sparkle")
    best_welt = welt_ranked[0]["arm"] if welt_ranked else "p6_hq_no_expert"
    best_sparkle = sparkle_ranked[0]["arm"] if sparkle_ranked else "p6_pool_hq_no_expert"

    doc = {
        "schema": "zh-nat-p6-ablation-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "best_welt_arm": best_welt,
        "best_sparkle_arm": best_sparkle,
        "rankings": {"welt": welt_ranked, "sparkle": sparkle_ranked},
        "human_reference": {sp: {**human_stats[sp], **human_sim.get(sp, {})} for sp in ref_map},
        "arms": scored_arms,
    }
    write_json(out_root / "zh_ablation.json", doc)

    md = [
        "# Stage P6 中文克隆分步根因消融（`ZH_DEV10` · 数字归一化 CER + 原始 CER）",
        "",
        f"- 推荐最优配置：`welt={best_welt}`, `sparkle={best_sparkle}`",
        "",
        "| 目标 / 方案 | 底库 | FB | `F0` (`Δst`) | `c1..7` std/flux | `CER_norm` (`ed/chars`) | `CER_raw` | `sim_target` | `sim_foil` | `margin` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, r in scored_arms.items():
        cer_n = f"{r['cer']} ({r['total_edits']}/{r['total_ref_chars']})" if "cer" in r else "-"
        cer_r = f"{r['raw_cer']} ({r['raw_edits']})" if "raw_cer" in r else "-"
        md.append(
            f"| `{key}` | `{','.join(r['base_ids_used'])}` | {r.get('dp_fallbacks', '-')} | {r['f0_med_hz']} (`{r['delta_f0_st']:+.2f}`) | "
            f"{r['c1_7']['temporal_std_db']}/{r['c1_7']['frame_flux_db']} | {cer_n} | {cer_r} | "
            f"{r.get('sim_target', '-')} | {r.get('sim_foil', '-')} | {r.get('margin', '-')} |"
        )
    (out_root / "zh_ablation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return doc


def _audio_data_uri(path: Path) -> str:
    return "data:audio/wav;base64," + __import__("base64").b64encode(path.read_bytes()).decode("ascii")


def build_p6_zh_preview_html(
    *,
    out_root: Path = OUT_ROOT,
    welt_best_arm: str | None = None,
    sparkle_best_arm: str | None = None,
    log=print,
) -> Path:
    """Generate standalone 6-paragraph Chinese *《看不见的女朋友》* 4-way audition HTML."""
    from exp_20_pybot_larynx.clone.scaled_timbre_field import load_default_scaled_timbre_field

    from .en_nat_p4_welt_demo import _build_welt_ref_preview, _synth_paras
    from .invisible_gf_zh_demo import _build_sparkle_ref_preview
    from .m14_probe import equalized_wavs

    out_root.mkdir(parents=True, exist_ok=True)
    wav_dir = out_root / "preview_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    ab_p = out_root / "zh_ablation.json"
    ab_doc = read_json(ab_p) if ab_p.is_file() else {}
    if not welt_best_arm:
        w_rank = [r["arm"] for r in ab_doc.get("rankings", {}).get("welt", []) if r.get("arm") not in ("p6_full_hq", "p6_hq_no_dp_prior")]
        welt_best_arm = w_rank[0] if w_rank else "p6_v9_only_rt"
    if not sparkle_best_arm:
        s_rank = [r["arm"] for r in ab_doc.get("rankings", {}).get("sparkle", []) if r.get("arm") not in ("p6_nopool_full_hq", "p6_pool_no_dp_prior")]
        sparkle_best_arm = s_rank[0] if s_rank else "p6_pool_full_hq"

    zh_ex = [zh for zh, _ in STORY_PAIRS[:6]]
    ref_map = _materialize_baseline_refs(out_root)
    scaled_field = load_default_scaled_timbre_field()

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    sparkle_waves = [_read_24k_pcm(p)[0] for p in ref_map["sparkle"]]
    sparkle_pool_prof = extract_clone_profile(sparkle_waves, name="p6_sparkle_pool", profile_id="p6_sparkle_pool", orig_sr_hint=SR)
    with eng._clone_lock:
        eng._clone_profiles[sparkle_pool_prof.profile_id] = sparkle_pool_prof

    welt_ref_p = wav_dir / "welt_ref_preview.wav"
    sparkle_ref_p = wav_dir / "sparkle_ref_preview.wav"
    welt_ref_dur = _build_welt_ref_preview(welt_ref_p)
    sparkle_ref_dur = _build_sparkle_ref_preview(sparkle_ref_p)

    m_patches = _bank_patches(out_root, "f5_zh_male_500", "male")
    f_patches = _bank_patches(out_root, "f5_zh_female_500", "sf")
    _, _, w_best_qt, w_best_patches = _p6_ablation_arm_patches(out_root, gender="male", arm_name=welt_best_arm, scaled_field=scaled_field)
    s_best_pid, _, s_best_qt, s_best_patches = _p6_ablation_arm_patches(out_root, gender="female", arm_name=sparkle_best_arm, scaled_field=scaled_field)

    def _run_pl(pid: str, policy: str, qt: str, patches: list[Any]) -> np.ndarray:
        pl = {
            "engine_mode": "multilingual_s13",
            "quality_tier": qt,
            "base_voice_policy": policy,
            "deep_habit": False,
            "clone_profile_id": pid,
            "clone_f0": True,
            "clone_rate": False,
        }
        with ExitStack() as stack:
            for cm in patches:
                stack.enter_context(cm)
            return _synth_paras(eng, zh_ex, pl)

    log(f"[P6-Preview] Synthesizing Welt (best={welt_best_arm}) & Sparkle (best={sparkle_best_arm})...", flush=True)
    raw_waves = {
        "welt_prod": _run_pl("hsr_welt_zh", "male_s16", "hq", []),
        "welt_p6_def": _run_pl("hsr_welt_zh", "male_s16", "hq", m_patches),
        "welt_p6_best": _run_pl("hsr_welt_zh", "male_s16", w_best_qt, w_best_patches),
        "sparkle_prod": _run_pl("hsr_sparkle_zh", "female_sf", "hq", []),
        "sparkle_p6_def": _run_pl("hsr_sparkle_zh", "female_sf", "hq", f_patches),
        "sparkle_p6_best": _run_pl(s_best_pid or "p6_sparkle_pool", "female_sf", s_best_qt, s_best_patches),
    }
    equalized_wavs(wav_dir, raw_waves, target_db=-20.0)
    uris = {"welt_ref": _audio_data_uri(welt_ref_p), "sparkle_ref": _audio_data_uri(sparkle_ref_p)}
    meta_stats: dict[str, dict[str, Any]] = {}
    for k in raw_waves:
        p = wav_dir / f"{k}.wav"
        arr, _ = sf.read(p, dtype="float64")
        if not check_wav_sanity(arr, SR)["ok"]:
            raise RuntimeError(f"Preview WAV sanity failed: {p}")
        bs = _band_stats_wav(arr)
        meta_stats[k] = {
            "duration_s": round(len(arr) / float(SR), 2),
            "c1_7_std": bs["c1_7"]["temporal_std_db"],
            "c1_7_flux": bs["c1_7"]["frame_flux_db"],
            "q8_24": bs["q8_24"],
        }
        uris[k] = _audio_data_uri(p)

    def _card(title: str, sub: str, uri_key: str, badge: str) -> str:
        st = meta_stats.get(uri_key)
        st_s = f" | {st['duration_s']}s | c1..7 std/flux={st['c1_7_std']}/{st['c1_7_flux']}" if st else ""
        return (
            f"<div class='card'><div class='row'><span class='badge'>{html_lib.escape(badge)}</span>"
            f"<b>{html_lib.escape(title)}</b><span class='meta'>{html_lib.escape(sub + st_s)}</span></div>"
            f"<audio controls preload='metadata' src='{uris[uri_key]}'></audio></div>"
        )

    ab_rows_html = []
    for k, r in (ab_doc.get("arms") or {}).items():
        ab_rows_html.append(
            "<tr>"
            f"<td><code>{html_lib.escape(k)}</code></td>"
            f"<td>{html_lib.escape(','.join(r.get('base_ids_used', [])))}</td>"
            f"<td>{r.get('f0_med_hz', '-')} ({r.get('delta_f0_st', 0):+.2f})</td>"
            f"<td>{r['c1_7']['temporal_std_db']}/{r['c1_7']['frame_flux_db']}</td>"
            f"<td>{r.get('cer', '-')} ({r.get('total_edits', '-')}/{r.get('total_ref_chars', '-')})</td>"
            f"<td>{r.get('sim_target', '-')}</td>"
            f"<td>{r.get('margin', '-')}</td>"
            "</tr>"
        )

    paras_html = "".join(f"<li>{html_lib.escape(t)}</li>" for t in zh_ex)
    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Stage P6 中文《看不见的女朋友》4路试听对比（Welt + Sparkle）</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f141a; color: #e6edf3; max-width: 980px; margin: 28px auto; padding: 0 18px; line-height: 1.55; }}
  h1, h2 {{ color: #79c0ff; }}
  .panel {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px; margin-bottom: 18px; }}
  .card {{ background: #0d1117; border: 1px solid #2b313a; border-radius: 8px; padding: 12px; margin: 10px 0; }}
  .row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 8px; }}
  .badge {{ background: #1f6feb; color: #fff; padding: 2px 8px; border-radius: 999px; font-size: 12px; }}
  .meta {{ color: #8b949e; font-size: 13px; }}
  audio {{ width: 100%; height: 38px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #2b313a; padding: 6px 8px; text-align: left; }}
  th {{ color: #79c0ff; }}
</style>
</head>
<body>
<h1>Stage P6 中文《看不见的女朋友》（前6段 · 等响度 -20 dBFS）</h1>
<p class="meta">生成时间：{datetime.now(timezone.utc).isoformat()} | 0.0 MB 运行时神经网络权重 | Welt 最优消融：<code>{html_lib.escape(welt_best_arm)}</code> | Sparkle 最优消融：<code>{html_lib.escape(sparkle_best_arm)}</code></p>

<div class="panel">
  <h2>一、瓦尔特·杨（Welt / hsr_welt_zh）</h2>
  {_card("真人原声参考（Welt 干声）", f"{welt_ref_dur}s", "welt_ref", "REF")}
  {_card("现役生产基线（male_s16 HQ）", "旧基座", "welt_prod", "PROD")}
  {_card("P6 新基座（f5_zh_male_500 默认 HQ）", "含默认 HQ 后处理", "welt_p6_def", "P6-DEF")}
  {_card(f"P6 新基座（最优消融：{welt_best_arm}）", f"quality_tier={w_best_qt}", "welt_p6_best", "P6-BEST")}
</div>

<div class="panel">
  <h2>二、花火（Sparkle / hsr_sparkle_zh）</h2>
  {_card("真人原声参考（Sparkle 干声）", f"{sparkle_ref_dur}s", "sparkle_ref", "REF")}
  {_card("现役生产基线（female_sf HQ）", "旧基座", "sparkle_prod", "PROD")}
  {_card("P6 新基座（f5_zh_female_500 默认 HQ）", "nopool", "sparkle_p6_def", "P6-DEF")}
  {_card(f"P6 新基座（最优消融：{sparkle_best_arm}）", f"quality_tier={s_best_qt}", "sparkle_p6_best", "P6-BEST")}
</div>

<div class="panel">
  <h2>三、ZH_DEV10 消融评测汇总（数字归一化 CER）</h2>
  <table>
    <thead><tr><th>方案</th><th>底库</th><th>F0 (Δst)</th><th>c1..7 std/flux</th><th>CER_norm (ed/ch)</th><th>sim_target</th><th>margin</th></tr></thead>
    <tbody>{''.join(ab_rows_html)}</tbody>
  </table>
</div>

<div class="panel">
  <h2>四、试听文本（前 6 段）</h2>
  <ol>{paras_html}</ol>
</div>
</body>
</html>
"""
    out_html = out_root / "p6_zh_preview.html"
    out_html.write_text(html_text, encoding="utf-8")
    log(f"[P6-Preview] Wrote {out_html} ({out_html.stat().st_size / (1024.0 * 1024.0):.2f} MB)", flush=True)
    return out_html


def _materialize_baseline_refs(out_root: Path) -> dict[str, list[Path]]:
    """Ensure local WAV enrollment directories for `welt`, `ssb0073`, and `sparkle` exist cleanly."""
    ref_dir = out_root / "baseline_refs"
    ref_dir.mkdir(parents=True, exist_ok=True)

    wm = read_json(WELT_MANIFEST)
    welt_cands = [r for r in wm["enroll"] if Path(str(r["path"])).is_file() and float(r["dur_s"]) >= 1.8]
    welt_ps = [Path(str(r["path"])) for r in welt_cands[:8]]
    if len(welt_ps) < 4:
        welt_ps = [Path(str(r["path"])) for r in wm["enroll"][:8] if Path(str(r["path"])).is_file()]

    m73 = read_json(SSB0073_MANIFEST)
    s73_cands = [r for r in m73["utterances"] if Path(str(r["path"])).is_file() and 2.1 <= float(r["duration_s"]) <= 5.5]
    ssb73_ps = [Path(str(r["path"])) for r in s73_cands[:8]]

    sp_dir = ref_dir / "sparkle"
    sp_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = SPARKLE_DIR / "sparkle_manifest.json"
    if not manifest_p.is_file():
        cached_sp = sorted(sp_dir.glob("*.wav"))
        if cached_sp:
            return {"welt": welt_ps, "ssb0073": ssb73_ps, "sparkle": cached_sp[:12]}
    sm = read_json(manifest_p)
    sp_cache: dict[Path, np.ndarray] = {}
    sparkle_ps: list[Path] = []
    for row in sm["utterances"]:
        if float(row["end_s"]) - float(row["start_s"]) < 1.2:
            continue
        dst = sp_dir / f"{row['id']}.wav"
        if not dst.is_file():
            wp = SPARKLE_DIR / str(row["wav_path"])
            if wp not in sp_cache:
                w24, _ = _read_24k_pcm(wp)
                sp_cache[wp] = w24
            full_w = sp_cache[wp]
            s0 = max(0, int(round(float(row["start_s"]) * SR)))
            s1 = min(len(full_w), int(round(float(row["end_s"]) * SR)))
            seg = _rms_norm(full_w[s0:s1], target_dbfs=-20.0)
            sf.write(str(dst), seg.astype(np.float32), SR, subtype="PCM_16")
        sparkle_ps.append(dst)
        if len(sparkle_ps) >= 12:
            break

    return {"welt": welt_ps, "ssb0073": ssb73_ps, "sparkle": sparkle_ps}


def _human_ref_acoustic_stats(paths: list[Path]) -> dict[str, Any]:
    f0s, dyns = [], []
    for p in paths:
        w24, _ = _read_24k_pcm(p)
        _, f0, voi, _ = analyze_true_harmonic_env(w24, sr=SR)
        vm = voi & (f0 > 50.0)
        if np.any(vm):
            f0s.extend(f0[vm].tolist())
        dyns.append(_band_stats_wav(w24))
    return {
        "n_clips": len(paths),
        "f0_med_hz": round(float(np.median(f0s)) if f0s else 0.0, 2),
        "q8_24": round(float(np.mean([d["q8_24"] for d in dyns])), 3),
        "c1_7": {k: round(float(np.mean([d["c1_7"][k] for d in dyns])), 3) for k in ("temporal_std_db", "frame_flux_db")},
        "c8_23": {k: round(float(np.mean([d["c8_23"][k] for d in dyns])), 3) for k in ("temporal_std_db", "frame_flux_db")},
    }


def diagnose_zh_baseline(
    *,
    out_root: Path = OUT_ROOT,
    skip_judge: bool = False,
    log=print,
) -> dict[str, Any]:
    """Run local Chinese cloning objective baseline (`welt`, `ssb0073`, `sparkle`) on `ZH_DEV10`."""
    out_root.mkdir(parents=True, exist_ok=True)
    dev10, _ = load_p6_zh_eval_texts()
    ref_map = _materialize_baseline_refs(out_root)
    human_stats = {sp: _human_ref_acoustic_stats(ps) for sp, ps in ref_map.items()}

    eng = LarynxStudioEngine()
    eng.ensure_ready()

    ssb73_prof = extract_clone_profile_from_wavs(ref_map["ssb0073"], name="p6_ssb0073", profile_id="p6_eval_ssb0073")
    sparkle_waves = [_read_24k_pcm(p)[0] for p in ref_map["sparkle"]]
    sparkle_pool_prof = extract_clone_profile(sparkle_waves, name="p6_sparkle_pool", profile_id="p6_sparkle_pool", orig_sr_hint=SR)
    with eng._clone_lock:
        eng._clone_profiles[ssb73_prof.profile_id] = ssb73_prof
        eng._clone_profiles[sparkle_pool_prof.profile_id] = sparkle_pool_prof

    arms: list[dict[str, Any]] = [
        {"speaker": "welt", "foil": "ssb0073", "arm": "studio_base", "mode": "studio", "pid": "hsr_welt_zh"},
        {"speaker": "welt", "foil": "ssb0073", "arm": "s13_male_s16", "mode": "s13", "pid": "hsr_welt_zh", "policy": "male_s16", "deep_habit": False},
        {"speaker": "welt", "foil": "ssb0073", "arm": "s13_male_s16_deep_habit", "mode": "s13", "pid": "hsr_welt_zh", "policy": "male_s16", "deep_habit": True},
        {"speaker": "welt", "foil": "ssb0073", "arm": "s13_multiregister", "mode": "s13", "pid": "hsr_welt_zh", "policy": "auto_multiregister", "deep_habit": False},
        {"speaker": "ssb0073", "foil": "welt", "arm": "studio_base", "mode": "studio", "pid": "p6_eval_ssb0073"},
        {"speaker": "ssb0073", "foil": "welt", "arm": "s13_male_s16", "mode": "s13", "pid": "p6_eval_ssb0073", "policy": "male_s16", "deep_habit": False},
        {"speaker": "ssb0073", "foil": "welt", "arm": "s13_multiregister", "mode": "s13", "pid": "p6_eval_ssb0073", "policy": "auto_multiregister", "deep_habit": False},
        {"speaker": "sparkle", "foil": "welt", "arm": "studio_base", "mode": "studio", "pid": "hsr_sparkle_zh"},
        {"speaker": "sparkle", "foil": "welt", "arm": "s13_sf_nopool", "mode": "s13", "pid": "hsr_sparkle_zh", "policy": "female_sf", "deep_habit": False},
        {"speaker": "sparkle", "foil": "welt", "arm": "s13_sf_with_pool", "mode": "s13", "pid": "p6_sparkle_pool", "policy": "female_sf", "deep_habit": False},
        {"speaker": "sparkle", "foil": "welt", "arm": "s13_sf_with_pool_deep_habit", "mode": "s13", "pid": "p6_sparkle_pool", "policy": "female_sf", "deep_habit": True},
        {"speaker": "sparkle", "foil": "welt", "arm": "s13_multiregister_with_pool", "mode": "s13", "pid": "p6_sparkle_pool", "policy": "auto_multiregister", "deep_habit": False},
    ]

    scored_arms, human_sim = _score_zh_arms(eng, arms, dev10, ref_map, human_stats, skip_judge=skip_judge, log=log)

    doc = {
        "schema": "zh-nat-p6-baseline-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "eval_set": "ZH_DEV10 (held30[0:10])",
        "human_reference": {sp: {**human_stats[sp], **human_sim.get(sp, {})} for sp in ref_map},
        "arms": scored_arms,
    }
    write_json(out_root / "baseline_diagnosis.json", doc)

    md = [
        "# Stage P6 中文克隆客观基线诊断（`ZH_DEV10` · 零神经网络权重）",
        "",
        "## 一、真人原声注册参考上界",
        "",
        "| 说话人 | 样本数 | 原声 `F0` | `c1..7` std/flux | `c8..23` std/flux | 自相似 `sim_target` | `sim_foil` | `margin` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sp, hr in doc["human_reference"].items():
        md.append(
            f"| `{sp}` | {hr['n_clips']} | {hr['f0_med_hz']} Hz | {hr['c1_7']['temporal_std_db']}/{hr['c1_7']['frame_flux_db']} | "
            f"{hr['c8_23']['temporal_std_db']}/{hr['c8_23']['frame_flux_db']} | {hr.get('sim_target', '-')} | "
            f"{hr.get('sim_foil', '-')} | {hr.get('margin', '-')} |"
        )
    md.extend([
        "",
        "## 二、现役合成路径分项对照",
        "",
        "| 目标 / 方案 | 底库 `base_id` | `F0` (`Δst`) | `c1..7` std/flux | `CER` (`ed/chars`) | `sim_target` | `sim_foil` | `margin` |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for key, r in doc["arms"].items():
        cer_s = f"{r['cer']} ({r['total_edits']}/{r['total_ref_chars']})" if "cer" in r else "-"
        md.append(
            f"| `{key}` | `{','.join(r['base_ids_used'])}` | {r['f0_med_hz']} (`{r['delta_f0_st']:+.2f}`) | "
            f"{r['c1_7']['temporal_std_db']}/{r['c1_7']['frame_flux_db']} | {cer_s} | "
            f"{r.get('sim_target', '-')} | {r.get('sim_foil', '-')} | {r.get('margin', '-')} |"
        )
    (out_root / "baseline_diagnosis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage P6 pure-Mandarin bank prep, build, evaluation & ablation.")
    ap.add_argument("action", choices=("prepare-inputs", "diagnose-baseline", "build", "eval-banks", "ablate-zh", "preview-html"))
    ap.add_argument("--n-utts", type=int, default=500)
    ap.add_argument("--bank", choices=("f5_zh_male_500", "f5_zh_female_500", "both"), default="both")
    ap.add_argument("--upload-dir", type=Path, default=DEFAULT_UPLOAD_DIR)
    ap.add_argument("--f5-dir", type=Path, default=DEFAULT_F5_DIR)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--welt-best", type=str, default=None)
    ap.add_argument("--sparkle-best", type=str, default=None)
    args = ap.parse_args()

    if args.action == "prepare-inputs":
        res = prepare_p6_inputs(n_utts=args.n_utts, upload_dir=args.upload_dir, out_root=args.out_root)
        print(f"[P6-Prepare] {res}", flush=True)
    elif args.action == "diagnose-baseline":
        diagnose_zh_baseline(out_root=args.out_root, skip_judge=args.skip_judge)
        print((args.out_root / "baseline_diagnosis.md").read_text(encoding="utf-8"), flush=True)
    elif args.action == "build":
        banks = BANKS if args.bank == "both" else (args.bank,)
        for b in banks:
            build_p6_zh_bank(b, f5_dir=args.f5_dir, out_root=args.out_root, workers=args.workers)
    elif args.action == "ablate-zh":
        ablate_p6_zh_cloning(out_root=args.out_root, skip_judge=args.skip_judge)
        print((args.out_root / "zh_ablation.md").read_text(encoding="utf-8"), flush=True)
    elif args.action == "preview-html":
        build_p6_zh_preview_html(out_root=args.out_root, welt_best_arm=args.welt_best, sparkle_best_arm=args.sparkle_best)
    else:
        eval_p6_zh_banks(out_root=args.out_root, skip_judge=args.skip_judge)
        print((args.out_root / "p6_comparison.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
