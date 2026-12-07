"""Stage P4: Equal-Size Single-Speaker Real vs Offline F5-TTS Teacher Bank Study.

Builds strictly 0.0 MB runtime neural-weight (`allow_pickle=False` `.npz`) pure-English
acoustic banks using the exact Stage 16 `MultilingualIPAKnowledge` extractor without
cross-accent pooling (`aew+jmk+ksp`) or cross-lingual Mandarin (`SSB1863`) vocal-tract
warping, and evaluates:
  1. `real_aew_500`: 500 utterances from single US male CMU-ARCTIC `aew`
  2. `f5_aew_500`:  same 500 `aew` texts synthesized offline by F5-TTS on Kaggle T4
  3. `f5_ljs_500`:  500 disjoint LJSpeech prose texts synthesized offline by F5-TTS

All banks are hard-asserted disjoint from `bdl`/`rms`, `DEV_KEYS`, `RULER-R1`, `m15_lj_prosody`,
and `collect_locked_exclusions()`, and evaluated against `Old_PyBot_Studio` and
`Stage16_Male_HQ` across `BDL DEV_KEYS (10)`, `BDL RULER-R1 (20)`, `RMS (10)`,
and delivery controllability.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace as dc_replace
from datetime import datetime, timezone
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
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, N_BAP, N_CEP, N_FFT, REPO_ROOT, SR
from exp_20_pybot_larynx.acoustics.build_stage7_knowledge import _fit_ridge, _pack_protos, _pack_weights
from exp_20_pybot_larynx.clone.build_bdl_rms_split import CACHE as ARCTIC_CACHE
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    _populate_source_trueharm_fields,
    extract_clone_profile,
    extract_clone_profile_from_wavs,
    load_voiced_pool,
    save_voiced_pool,
)
from exp_20_pybot_larynx.crossling.build_knowledge_en_stage10 import _build_medoid_table_en10, _filter_strict_indices
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_20_pybot_larynx.multilingual import knowledge_ipa_native as _kn
from exp_20_pybot_larynx.multilingual import renderer as _mr
from exp_20_pybot_larynx.multilingual.build_male_multilingual_kb import (
    _align_and_extract_en_speaker,
    _stratify_and_select_tokens,
    _worker_analyze_arctic_utt,
    _worker_init,
    collect_locked_exclusions,
    normalize_en_text,
)
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import (
    D_ACOUSTIC_FEAT_M,
    MultilingualIPAKnowledge,
    N_BINS_M,
    N_COARSE_CEP_M,
    extract_multilingual_acoustic_features,
)
from exp_20_pybot_larynx.multilingual.schema import (
    classify_universal_art_class,
    normalize_prosody_tag,
    strip_allophone_suffix,
)
from exp_v5_eval.metrics import check_wav_sanity
from exp_v9_timbre_v3.eq_decoupler import normalize_env_shared_band
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm
from pybot_webui.engine import LarynxStudioEngine

from .en_nat_step1 import DEV_KEYS, RULER_MANIFEST, STUDIO_SEED
from .en_nat_step2_clone_ab import _band_stats_wav, _l2_norm, _to_16k
from .en_nat_step3_diag import (
    DISJOINT_DEV_5_KEYS,
    PILOT_5_KEYS,
    _longest_internal_unvoiced_gap_frames,
    _mean_band_summary,
    _synth_s13,
    _voiced_f0_stats,
    band_stats_ctrl,
    make_isolated_contrast_profile,
)
from .en_nat_step3_gate20 import load_ruler_r1_cases
from .m15_lj_data import read_json, write_json

OUT_ROOT = EXP_DIR / "samples" / "en_nat_p4"
DEFAULT_UPLOAD_DIR = REPO_ROOT.parent / ".cache" / "kaggle_upload" / "pybot-p4-f5-inputs"
DEFAULT_F5_DIR = REPO_ROOT.parent / ".cache" / "cloud_out" / "p4_f5_en_teacher"
LJS_META_PATH = EXP_DIR / "crossling_data" / "ljspeech_raw" / "LJSpeech-1.1" / "metadata.csv"
M15_SPLIT_PATH = EXP_DIR / "samples" / "m15_lj_prosody" / "split.json"
BANKS: tuple[str, ...] = ("real_aew_500", "f5_aew_500", "f5_ljs_500")
_CLEAN_LJS_TEXT_RE = re.compile(r"^[A-Za-z ,'-]+\.$")


def collect_p4_excluded_texts() -> set[str]:
    """Collect normalized texts from all locked eval/dev/ruler/enrollment splits."""
    excl = collect_locked_exclusions()
    out: set[str] = set(excl.locked_en_texts_norm)
    mf = read_json(RULER_MANIFEST)
    for t in mf["trials"]:
        nt = normalize_en_text(t["text"])
        if nt:
            out.add(nt)
    short_c, long_c = load_ruler_r1_cases(speaker="bdl")
    for c in short_c + long_c:
        nt = normalize_en_text(c["text"])
        if nt:
            out.add(nt)
    if M15_SPLIT_PATH.is_file():
        sp = read_json(M15_SPLIT_PATH)
        for sec in ("dev", "heldout"):
            for item in sp.get(sec, []):
                nt = normalize_en_text(item.get("text", ""))
                if nt:
                    out.add(nt)
        for rp in sp.get("repeats", []):
            for tk in rp.get("takes", []):
                nt = normalize_en_text(tk.get("text", ""))
                if nt:
                    out.add(nt)
    return out


def _load_aew_parquet_rows() -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    shards = sorted(ARCTIC_CACHE.glob("aew-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No aew-*.parquet shards found in {ARCTIC_CACHE}")
    rows: list[dict[str, Any]] = []
    for sh in shards:
        rows.extend(pq.ParquetFile(sh).read(columns=["file", "text", "audio"]).to_pylist())
    return rows


def prepare_p4_inputs(
    *,
    n_utts: int = 500,
    upload_dir: Path = DEFAULT_UPLOAD_DIR,
    out_root: Path = OUT_ROOT,
) -> dict[str, Any]:
    """Build zero-leakage `aew_500`, independent `ref_aew.wav`, and `ljs_500` prompts for Kaggle."""
    excluded = collect_p4_excluded_texts()
    aew_rows = _load_aew_parquet_rows()

    clean_aew: list[dict[str, Any]] = []
    seen_norm: set[str] = set()
    for r in aew_rows:
        txt = str(r["text"]).strip()
        nt = normalize_en_text(txt)
        if not nt or nt in excluded or nt in seen_norm:
            continue
        seen_norm.add(nt)
        uid = Path(str(r["file"])).stem
        clean_aew.append({"id": f"aew_{uid}", "text": txt, "norm": nt, "audio_bytes": r["audio"]["bytes"]})

    if len(clean_aew) < n_utts + 50:
        raise RuntimeError(f"Insufficient disjoint aew rows: {len(clean_aew)} < {n_utts + 50}")

    aew_train = clean_aew[:n_utts]
    ref_pool = clean_aew[n_utts : n_utts + 150]
    best_ref = None
    best_dist = float("inf")
    for cand in ref_pool:
        arr, sr_c = sf.read(io.BytesIO(cand["audio_bytes"]), dtype="float64")
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1)
        dur = len(arr) / float(sr_c)
        if 4.0 <= dur <= 7.5:
            d = abs(dur - 5.5)
            if d < best_dist:
                best_dist = d
                best_ref = (cand, arr, int(sr_c), dur)
    if best_ref is None:
        raise RuntimeError("No suitable 4.0-7.5s independent reference clip found in aew[500:650]")
    ref_item, ref_arr, ref_sr, ref_dur = best_ref

    # Select n_utts disjoint LJSpeech fit sentences
    m15_sp = read_json(M15_SPLIT_PATH) if M15_SPLIT_PATH.is_file() else {}
    fit_ids = set(m15_sp.get("fit_ids", []))
    ljs_train: list[dict[str, str]] = []
    for line in LJS_META_PATH.read_text(encoding="utf-8").splitlines():
        parts = line.split("|")
        if len(parts) < 3:
            continue
        uid = parts[0].strip()
        txt = parts[2].strip()
        if fit_ids and uid not in fit_ids:
            continue
        if not _CLEAN_LJS_TEXT_RE.match(txt):
            continue
        n_words = len(txt.split())
        if not (7 <= n_words <= 18):
            continue
        nt = normalize_en_text(txt)
        if not nt or nt in excluded or nt in seen_norm:
            continue
        seen_norm.add(nt)
        ljs_train.append({"id": uid, "text": txt, "norm": nt})
        if len(ljs_train) >= n_utts:
            break
    if len(ljs_train) < n_utts:
        raise RuntimeError(f"Insufficient clean disjoint LJS sentences: {len(ljs_train)} < {n_utts}")

    # Assert zero leakage
    all_norms = {x["norm"] for x in aew_train} | {x["norm"] for x in ljs_train} | {ref_item["norm"]}
    assert not (all_norms & excluded), "Zero-leakage violation in prepare_p4_inputs!"
    assert ref_item["norm"] not in ({x["norm"] for x in aew_train} | {x["norm"] for x in ljs_train})

    # Write Kaggle input dataset
    upload_dir.mkdir(parents=True, exist_ok=True)
    if ref_sr != SR:
        from scipy.signal import resample_poly
        g = math.gcd(SR, ref_sr)
        ref_24 = resample_poly(ref_arr, SR // g, ref_sr // g)
    else:
        ref_24 = ref_arr
    ref_24 = _rms_norm(ref_24, target_dbfs=-20.0)
    sf.write(str(upload_dir / "ref_aew.wav"), ref_24.astype(np.float32), SR, subtype="PCM_16")

    prompts_doc = {
        "schema": "pybot-p4-f5-inputs-v1",
        "ref_wav": "ref_aew.wav",
        "ref_id": ref_item["id"],
        "ref_text": ref_item["text"],
        "ref_duration_s": round(ref_dur, 4),
        "subsets": {
            "f5_aew_500": [{"id": x["id"], "text": x["text"]} for x in aew_train],
            "f5_ljs_500": [{"id": x["id"], "text": x["text"]} for x in ljs_train],
        },
    }
    write_json(upload_dir / "prompts_p4.json", prompts_doc)
    write_json(
        upload_dir / "dataset-metadata.json",
        {
            "title": "PyBot-TTS P4 F5-TTS Teacher Inputs",
            "id": "qiuz11/pybot-p4-f5-inputs",
            "licenses": [{"name": "other"}],
            "isPrivate": True,
        },
    )

    audit = {
        "schema": "en-nat-p4-split-audit-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_excluded_texts": len(excluded),
        "ref_clip": {"id": ref_item["id"], "text": ref_item["text"], "duration_s": round(ref_dur, 4)},
        "n_aew_500": len(aew_train),
        "n_ljs_500": len(ljs_train),
        "zero_overlap_verified": True,
        "upload_dir": str(upload_dir),
    }
    write_json(out_root / "split_audit.json", audit)
    return audit


def _pack_english_only_kb(
    *,
    en_picked: list[dict[str, Any]],
    speaker_f0_med_hz: float,
    ref_log_amp: float,
    n_train_utts: int,
    out_path: Path,
    k_max: int = 6,
    c_dim: int = N_COARSE_CEP_M,
) -> dict[str, Any]:
    """Assemble and save a strict 0.0 MB allow_pickle=False MultilingualIPAKnowledge .npz for EN."""
    sil_cep64 = np.zeros(N_CEP, dtype=np.float32)
    sil_cep64[0] = float((-16.0 - ref_log_amp) * math.sqrt(N_BINS_M))
    sil_bap6 = np.full(N_BAP, 0.99, dtype=np.float32)

    cep_l, bap_l, vp_l = [], [], []
    prev_cls_l, next_cls_l, pos_l, dur_l, f0_l, purity_l = [], [], [], [], [], []
    pns_idx: dict[str, list[int]] = defaultdict(list)
    pn_idx: dict[str, list[int]] = defaultdict(list)
    ps_idx: dict[str, list[int]] = defaultdict(list)
    p_idx: dict[str, list[int]] = defaultdict(list)
    base_idx: dict[str, list[int]] = defaultdict(list)
    shared_idx: dict[str, list[int]] = defaultdict(list)
    p_start_acc: dict[str, list[np.ndarray]] = defaultdict(list)
    p_end_acc: dict[str, list[np.ndarray]] = defaultdict(list)
    flat_tokens: list[dict[str, Any]] = []

    for tok in en_picked:
        cep_a = np.asarray(tok["cep_5"], dtype=np.float16)
        bap_a = np.asarray(tok["bap_5"], dtype=np.float16)
        vp_a = np.asarray(tok["vp_5"], dtype=np.float16)
        if cep_a.shape != (N_BINS_M, N_CEP) or not np.all(np.isfinite(cep_a)):
            continue
        lang = "en"
        base_ipa = str(tok.get("ipa", "ə")).strip()
        raw_allo = str(tok.get("allophone") or base_ipa).strip()
        is_coda = bool(tok.get("is_coda", False) or raw_allo.endswith("_coda"))
        allo_clean = strip_allophone_suffix(raw_allo)
        phone_str = f"{allo_clean}_coda" if raw_allo.endswith("_coda") else allo_clean
        phone_key = f"{lang}:{phone_str}"
        lang_base_key = f"{lang}:{base_ipa}"
        ptag = normalize_prosody_tag(lang, tok.get("stress"), base_ipa)

        prev_pk = str(tok["_prebuilt_prev_pk"])
        next_pk = str(tok["_prebuilt_next_pk"])
        pause_prev = float(tok["_prebuilt_pause_prev_ms"])
        pause_after = float(tok["_prebuilt_pause_after_ms"])
        prev_c = int(tok["_prebuilt_prev_cls"])
        next_c = int(tok["_prebuilt_next_cls"])
        pos_id = int(tok.get("_prebuilt_pos_id", 0 if prev_c == 0 else (2 if next_c == 0 else 1)))

        n_w_ph = int(tok.get("word_n_phones", 1))
        word_pos = 0 if n_w_ph <= 1 else (1 if tok.get("is_word_initial", False) else (3 if tok.get("is_word_final", False) else 2))
        dur_ms = float(tok.get("dur_ms", 65.0))
        f0_st = float(tok.get("f0_med_st", 0.0))
        f0_5 = tok.get("f0_st_5")
        f3_st = (float(f0_5[0]), float(f0_5[2]), float(f0_5[4])) if (f0_5 is not None and len(f0_5) >= 5) else (f0_st, f0_st, f0_st)
        is_pure = bool(tok.get("purity_ok", True))

        ti = len(cep_l)
        cep_l.append(cep_a)
        bap_l.append(bap_a)
        vp_l.append(vp_a)
        prev_cls_l.append(prev_c)
        next_cls_l.append(next_c)
        pos_l.append(pos_id)
        dur_l.append(dur_ms)
        f0_l.append(f0_st)
        purity_l.append(is_pure)

        pns_idx[f"{prev_c}|{phone_key}|{next_c}|{ptag}"].append(ti)
        pn_idx[f"{phone_key}|{next_c}|{ptag}"].append(ti)
        ps_idx[f"{phone_key}|{ptag}"].append(ti)
        p_idx[phone_key].append(ti)
        base_idx[lang_base_key].append(ti)
        shared_idx[base_ipa].append(ti)

        if is_pure:
            p_start_acc[phone_key].append(cep_a[0, 1:9].astype(np.float64))
            p_end_acc[phone_key].append(cep_a[-1, 1:9].astype(np.float64))
            p_start_acc[base_ipa].append(cep_a[0, 1:9].astype(np.float64))
            p_end_acc[base_ipa].append(cep_a[-1, 1:9].astype(np.float64))

        flat_tokens.append({
            "base_ipa": base_ipa,
            "lang_base_key": lang_base_key,
            "phone_key": phone_key,
            "ptag": ptag,
            "prev_cls": prev_c,
            "next_cls": next_c,
            "pos_id": pos_id,
            "word_pos": word_pos,
            "is_func_word": bool(tok.get("is_func", False)),
            "is_coda": is_coda,
            "same_word_prev": bool(tok.get("same_word_prev", False)),
            "same_word_next": bool(tok.get("same_word_next", False)),
            "dur_ms": dur_ms,
            "f3_st": f3_st,
            "pause_prev_ms": pause_prev,
            "pause_after_ms": pause_after,
            "prev_pk": prev_pk,
            "next_pk": next_pk,
        })

    n_tok = len(cep_l)
    cep_arr = np.stack(cep_l, axis=0).astype(np.float16)
    bap_arr = np.stack(bap_l, axis=0).astype(np.float16)
    vp_arr = np.stack(vp_l, axis=0).astype(np.float16)
    prev_arr = np.array(prev_cls_l, dtype=np.int8)
    next_arr = np.array(next_cls_l, dtype=np.int8)
    pos_arr = np.array(pos_l, dtype=np.int8)
    dur_arr = np.array(dur_l, dtype=np.float32)
    f0_arr = np.array(f0_l, dtype=np.float32)
    purity_arr = np.array(purity_l, dtype=bool)

    min_ctx = 3 if n_tok >= 500 else 1
    pns_clean = _filter_strict_indices(pns_idx, purity_arr, min_strict=min_ctx)
    pn_clean = _filter_strict_indices(pn_idx, purity_arr, min_strict=min_ctx)
    ps_clean = _filter_strict_indices(ps_idx, purity_arr, min_strict=min(2, min_ctx))
    p_clean = _filter_strict_indices(p_idx, purity_arr, min_strict=1)
    base_clean = _filter_strict_indices(base_idx, purity_arr, min_strict=1)
    shared_clean = _filter_strict_indices(shared_idx, purity_arr, min_strict=1)

    for k, idxs in p_idx.items():
        if k not in p_start_acc:
            p_start_acc[k] = [cep_arr[i, 0, 1:9].astype(np.float64) for i in idxs]
            p_end_acc[k] = [cep_arr[i, -1, 1:9].astype(np.float64) for i in idxs]
    p_start_proto = {k: np.mean(v, axis=0) for k, v in p_start_acc.items()}
    p_end_proto = {k: np.mean(v, axis=0) for k, v in p_end_acc.items()}

    t_pns, n_pns = _build_medoid_table_en10("ctx_pns", pns_clean, cep_arr, bap_arr, vp_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max)
    t_pn, n_pn = _build_medoid_table_en10("ctx_pn", pn_clean, cep_arr, bap_arr, vp_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max)
    t_ps, n_ps = _build_medoid_table_en10("ctx_ps", ps_clean, cep_arr, bap_arr, vp_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max, compute_gv=True)
    t_p, n_p = _build_medoid_table_en10("ctx_p", p_clean, cep_arr, bap_arr, vp_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max)
    t_base, n_base = _build_medoid_table_en10("ctx_base", base_clean, cep_arr, bap_arr, vp_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max)
    t_shared, n_shared = _build_medoid_table_en10("ipa_shared", shared_clean, cep_arr, bap_arr, vp_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max)

    X = np.empty((n_tok, D_ACOUSTIC_FEAT_M), dtype=np.float32)
    for ti, ft in enumerate(flat_tokens):
        X[ti] = extract_multilingual_acoustic_features(
            prev_cls=ft["prev_cls"],
            next_cls=ft["next_cls"],
            prosody_tag=ft["ptag"],
            pos_id=ft["pos_id"],
            word_pos=ft["word_pos"],
            is_func_word=ft["is_func_word"],
            is_coda=ft["is_coda"],
            same_word_prev=ft["same_word_prev"],
            same_word_next=ft["same_word_next"],
            dur_ms=ft["dur_ms"],
            f3_st=ft["f3_st"],
            pause_prev_ms=ft["pause_prev_ms"],
            pause_after_ms=ft["pause_after_ms"],
            prev_phone_key=ft["prev_pk"],
            next_phone_key=ft["next_pk"],
            p_end_proto=p_end_proto,
            p_start_proto=p_start_proto,
        )
    Y_cep = cep_arr[:, :, :c_dim].reshape(n_tok, N_BINS_M * c_dim)
    Y_bap = bap_arr.reshape(n_tok, N_BINS_M * N_BAP)

    w_shared = {k: _fit_ridge(X, Y_cep, idxs, lam=28.0) for k, idxs in shared_clean.items() if len(idxs) >= 1}
    w_base = {k: _fit_ridge(X, Y_cep, idxs, lam=24.0, prior_W=w_shared.get(k.split(":", 1)[1])) for k, idxs in base_clean.items() if len(idxs) >= 1}
    w_phone = {
        k: _fit_ridge(X, Y_cep, idxs, lam=20.0, prior_W=w_base.get(f"en:{strip_allophone_suffix(k.split(':',1)[1])}", w_shared.get(strip_allophone_suffix(k.split(":", 1)[1]))))
        for k, idxs in p_clean.items()
        if len(idxs) >= 8
    }
    w_ps = {
        k: _fit_ridge(X, Y_cep, idxs, lam=16.0, prior_W=w_phone.get(k.split("|", 1)[0], w_base.get(f"en:{strip_allophone_suffix(k.split('|',1)[0].split(':',1)[1])}")))
        for k, idxs in ps_clean.items()
        if len(idxs) >= 12
    }
    w_pns: dict[str, np.ndarray] = {}
    d_pns: dict[str, np.ndarray] = {}
    for k, idxs in pns_clean.items():
        _, pk, _, pt_k = k.split("|", 3)
        ph_nm = pk.split(":", 1)[1]
        parent = w_ps.get(f"{pk}|{pt_k}", w_phone.get(pk, w_base.get(f"en:{strip_allophone_suffix(ph_nm)}", w_shared.get(strip_allophone_suffix(ph_nm)))))
        if len(idxs) >= 32:
            w_pns[k] = _fit_ridge(X, Y_cep, idxs, lam=14.0, prior_W=parent)
        elif parent is not None and len(idxs) >= 1:
            arr = np.asarray(idxs, dtype=np.int64)
            res = Y_cep[arr].astype(np.float64) - (X[arr].astype(np.float64) @ parent)
            d_pns[k] = ((float(len(idxs)) / (float(len(idxs)) + 6.0)) * np.mean(res, axis=0)).reshape(N_BINS_M, c_dim)
    w_bap_ps = {k: _fit_ridge(X, Y_bap, idxs, lam=24.0) for k, idxs in ps_clean.items() if len(idxs) >= 4}
    for k, idxs in shared_clean.items():
        if len(idxs) >= 4:
            w_bap_ps[f"{k}|0"] = _fit_ridge(X, Y_bap, idxs, lam=26.0)

    payload: dict[str, np.ndarray] = {}
    for tbl in (t_pns, t_pn, t_ps, t_p, t_base, t_shared):
        payload.update(tbl)
    gv_std = t_ps["gv_ps_std"].astype(np.float64)
    payload["gv_glob"] = (np.median(gv_std, axis=0) if len(gv_std) else np.ones(40)).astype(np.float16)
    payload.update(_pack_protos("p_start_proto", p_start_proto))
    payload.update(_pack_protos("p_end_proto", p_end_proto))
    payload.update(_pack_weights("w_shared", w_shared))
    payload.update(_pack_weights("w_base", w_base))
    payload.update(_pack_weights("w_phone", w_phone))
    payload.update(_pack_weights("w_ps", w_ps))
    payload.update(_pack_weights("w_pns", w_pns))
    payload.update(_pack_weights("d_pns", d_pns))
    payload.update(_pack_weights("w_bap_ps", w_bap_ps))

    g_c32 = cep_arr[:, :, 1:40].astype(np.float32)
    g_idx = int(np.argmin(np.sum((g_c32 - np.mean(g_c32, axis=0)[None, :, :]) ** 2, axis=(1, 2))))
    payload["glob_cep"] = cep_arr[g_idx].astype(np.float16)
    payload["glob_bap"] = bap_arr[g_idx].astype(np.float16)
    payload["glob_vp"] = vp_arr[g_idx].astype(np.float16)
    payload["sil_cep64"] = sil_cep64
    payload["sil_bap6"] = sil_bap6
    payload["speaker_f0_med_hz"] = np.array([speaker_f0_med_hz], dtype=np.float32)
    payload["ref_log_amp"] = np.array([ref_log_amp], dtype=np.float32)
    payload["n_train_utts"] = np.array([n_train_utts], dtype=np.int32)
    payload["c_dim"] = np.array([c_dim], dtype=np.int32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_path.with_name(f"{out_path.name}.tmp")
    with open(tmp_p, "wb") as f:
        np.savez_compressed(f, **payload)
    tmp_p.replace(out_path)
    MultilingualIPAKnowledge.load(out_path)

    return {
        "n_tokens_used": n_tok,
        "n_strict_tokens": int(np.sum(purity_arr)),
        "npz_size_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 3),
        "medoid_counts": {"ctx_pns": n_pns, "ctx_pn": n_pn, "ctx_ps": n_ps, "ctx_p": n_p, "ctx_base": n_base, "ipa_shared": n_shared},
        "ridge_counts": {"w_pns": len(w_pns), "w_ps": len(w_ps), "w_phone": len(w_phone), "w_base": len(w_base), "w_shared": len(w_shared)},
    }


def _build_bank_source_profile(
    *,
    bank_name: str,
    kb_path: Path,
    dry_prof: VoiceCloneProfile,
    texts: list[str],
    out_dir: Path,
) -> dict[str, Any]:
    """Build synthesis-domain `en_profile.json` + `en_pool.npz` strictly matching this P4 bank."""
    from exp_20_pybot_larynx.multilingual.renderer import build_multilingual_native_utterance

    kb = MultilingualIPAKnowledge.load(kb_path)
    coh = dry_prof.reconstruct_coherent_phasor()
    freqs = rfftfreq(N_FFT, 1.0 / SR)
    waves, ctrl_envs, ctrl_baps, ctrl_f0s, ctrl_vidxs = [], [], [], [], []

    for idx_u, raw_txt in enumerate(texts):
        seed = 9400 + idx_u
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
        name=f"P4_{bank_name.upper()}_SOURCE",
        profile_id=f"p4_{bank_name}_en",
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
    prof_p = out_dir / f"{bank_name}_en_profile.json"
    pool_p = out_dir / f"{bank_name}_en_pool.npz"
    prof_p.write_text(json.dumps(prof.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    assert prof.voiced_pool is not None
    save_voiced_pool(pool_p, prof.voiced_pool)
    return {
        "profile_path": str(prof_p),
        "pool_path": str(pool_p),
        "f0_median_hz": prof.f0_median_hz,
        "pool_frames": int(len(prof.voiced_pool["next_idx"])),
    }


def _load_bank_tasks(bank_name: str, *, upload_dir: Path, f5_dir: Path) -> list[tuple[str, str, str, bytes]]:
    prompts = read_json(upload_dir / "prompts_p4.json")
    if bank_name == "real_aew_500":
        target_ids = {r["id"]: r["text"] for r in prompts["subsets"]["f5_aew_500"]}
        aew_rows = _load_aew_parquet_rows()
        by_id: dict[str, tuple[str, str, str, bytes]] = {}
        for r in aew_rows:
            uid = f"aew_{Path(str(r['file'])).stem}"
            if uid in target_ids:
                by_id[uid] = (uid, bank_name, str(target_ids[uid]), r["audio"]["bytes"])
        tasks = [by_id[r["id"]] for r in prompts["subsets"]["f5_aew_500"] if r["id"] in by_id]
        if len(tasks) != len(prompts["subsets"]["f5_aew_500"]):
            raise RuntimeError(f"Missing real_aew_500 rows: {len(tasks)}")
        return tasks

    if bank_name in ("f5_aew_500", "f5_ljs_500"):
        mf_p = f5_dir / "manifest.json"
        if not mf_p.is_file():
            raise FileNotFoundError(f"Missing Kaggle F5 manifest: {mf_p}")
        mf = read_json(mf_p)
        tasks = []
        for rec in mf["records"]:
            if rec.get("subset") != bank_name or not rec.get("sanity_ok", True):
                continue
            wp = f5_dir / str(rec["wav"])
            if wp.is_file():
                tasks.append((str(rec["id"]), bank_name, str(rec["text"]), wp.read_bytes()))
        if len(tasks) < 50:
            raise RuntimeError(f"Insufficient valid WAVs for {bank_name}: {len(tasks)}")
        return tasks

    raise ValueError(f"Unsupported bank_name={bank_name!r}")


def build_p4_bank(
    bank_name: str,
    *,
    upload_dir: Path = DEFAULT_UPLOAD_DIR,
    f5_dir: Path = DEFAULT_F5_DIR,
    out_root: Path = OUT_ROOT,
    workers: int = 6,
    log=print,
) -> dict[str, Any]:
    """Extract & pack one single-speaker pure-English 0.0 MB bank without SSB1863 warping."""
    t0 = time.perf_counter()
    bank_dir = out_root / bank_name
    bank_dir.mkdir(parents=True, exist_ok=True)
    tasks = _load_bank_tasks(bank_name, upload_dir=upload_dir, f5_dir=f5_dir)
    log(f"[P4-Build] Analyzing {len(tasks)} utterances for {bank_name} (workers={workers})...", flush=True)

    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as ex:
        recs = list(ex.map(_worker_analyze_arctic_utt, tasks, chunksize=16))

    # Dry profile + intrinsic acoustic reference from the speaker's own utterances (NO SSB1863 warp!)
    ixs = np.linspace(0, len(recs) - 1, min(24, len(recs)), dtype=int)
    dry_waves = [_rms_norm(recs[int(ix)]["wav"].astype(np.float64), target_dbfs=-20.0) for ix in ixs]
    dry_prof = extract_clone_profile(dry_waves, name=f"P4_{bank_name}_DRY", profile_id=f"p4_{bank_name}_dry", orig_sr_hint=SR, include_codebook=False)

    dry_prof_p = bank_dir / f"{bank_name}_dry_profile.json"
    dry_prof_p.write_text(json.dumps(dry_prof.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    f0_vals, amp_vals = [], []
    for rec in recs:
        fe = rec["feats"]
        vm = fe.voiced & (fe.f0_hz > 45.0)
        if np.any(vm):
            f0_vals.append(float(np.median(fe.f0_hz[vm])))
            amp_vals.append(float(np.median(np.mean(fe.log_env[vm, 1:257], axis=1))))
    spk_f0 = float(np.median(f0_vals)) if f0_vals else float(dry_prof.f0_median_hz)
    ref_amp = float(np.median(amp_vals)) if amp_vals else -4.6

    utt_toks = _align_and_extract_en_speaker((bank_name, recs, None, None))
    annotated = [tok for ut in utt_toks for tok in ut]
    picked = _stratify_and_select_tokens(annotated, lang="en", max_total_tokens=20000, max_per_ctx=45)

    kb_path = bank_dir / f"knowledge_{bank_name}.npz"
    pack_info = _pack_english_only_kb(
        en_picked=picked,
        speaker_f0_med_hz=spk_f0,
        ref_log_amp=ref_amp,
        n_train_utts=len(recs),
        out_path=kb_path,
        k_max=6,
    )
    prof_texts = [recs[int(ix)]["text"] for ix in ixs]
    src_info = _build_bank_source_profile(bank_name=bank_name, kb_path=kb_path, dry_prof=dry_prof, texts=prof_texts, out_dir=bank_dir)

    summary = {
        "schema": "en-nat-p4-build-v1",
        "bank": bank_name,
        "ml_weights_mb": 0.0,
        "allow_pickle": False,
        "warped_to_zh": False,
        "n_utts_used": len(recs),
        "n_annotated_tokens": len(annotated),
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
        f"[P4-Build-Done] {bank_name}: utts={len(recs)} tokens={pack_info['n_tokens_used']} "
        f"f0={spk_f0:.1f}Hz size={pack_info['npz_size_mb']}MB time={summary['build_time_s']}s",
        flush=True,
    )
    return summary


def eval_p4_bank(
    bank_name: str,
    *,
    out_root: Path = OUT_ROOT,
    skip_judge: bool = False,
    log=print,
) -> dict[str, Any]:
    """Evaluate one P4 bank on BDL DEV(10), BDL RULER-R1(20), RMS DEV(10), and Stage A/B checks."""
    bank_dir = out_root / bank_name
    kb_path = bank_dir / f"knowledge_{bank_name}.npz"
    dry_prof = VoiceCloneProfile.from_json((bank_dir / f"{bank_name}_dry_profile.json").read_text(encoding="utf-8"))
    src_prof = VoiceCloneProfile.from_json((bank_dir / f"{bank_name}_en_profile.json").read_text(encoding="utf-8"))
    src_prof.voiced_pool = load_voiced_pool(bank_dir / f"{bank_name}_en_pool.npz")
    kb = MultilingualIPAKnowledge.load(kb_path)
    coh = dry_prof.reconstruct_coherent_phasor()

    mf = read_json(RULER_MANIFEST)
    by_key = {str(t["key"]): t for t in mf["trials"]}
    bdl_enroll = [REPO_ROOT / p for p in mf["enrollment"]["bdl"]]
    rms_enroll = [REPO_ROOT / p for p in mf["enrollment"]["rms"]]
    bdl_prof = extract_clone_profile_from_wavs(bdl_enroll, name="p4_bdl", profile_id="p4_eval_bdl")
    rms_prof = extract_clone_profile_from_wavs(rms_enroll, name="p4_rms", profile_id="p4_eval_rms")

    short_c, long_c = load_ruler_r1_cases(speaker="bdl")
    r1_cases = short_c + long_c
    rms_trials = [t for t in mf["trials"] if t["speaker"] == "rms"][:10]

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    f0_lo = make_isolated_contrast_profile(bdl_prof, profile_id="en_nat_s3_f0_lo", f0_ratio=2.0 ** (-2.0 / 12.0))
    f0_hi = make_isolated_contrast_profile(bdl_prof, profile_id="en_nat_s3_f0_hi", f0_ratio=2.0 ** (+2.0 / 12.0))
    rt_sl = make_isolated_contrast_profile(bdl_prof, profile_id="en_nat_s3_rate_slow", rate_ratio=0.82)
    rt_fs = make_isolated_contrast_profile(bdl_prof, profile_id="en_nat_s3_rate_fast", rate_ratio=1.18)
    with eng._clone_lock:
        for p in (bdl_prof, rms_prof, f0_lo, f0_hi, rt_sl, rt_fs):
            eng._clone_profiles[p.profile_id] = p

    def _p4_resolve_base(*args, **kwargs):
        return "male", bank_name, "p4_eval", {}, {}, kb

    def _p4_phasor(*args, **kwargs):
        return coh

    def _p4_src_profile(*args, **kwargs):
        return src_prof

    real_native = _kn.build_multilingual_native_control
    pre_taper_trace: dict[str, Any] = {}
    judge_jobs: list[tuple[str, str, str, np.ndarray]] = []
    agg_dyn: dict[str, list[dict[str, Any]]] = {"bdl_dev10": [], "bdl_r1_20": [], "rms_dev10": []}

    with (
        patch("exp_20_pybot_larynx.multilingual.renderer._resolve_base_choice", _p4_resolve_base),
        patch("exp_20_pybot_larynx.multilingual.renderer.get_coherent_phasor_for_base", _p4_phasor),
        patch("exp_20_pybot_larynx.clone.xling_profile.load_base_source_profile", _p4_src_profile),
    ):
        # 1. Raw pre-taper medoid trace on bdl_a0051 & bdl_a0286
        for tk in ("bdl_a0051", "bdl_a0286"):
            box: dict[str, Any] = {}
            def _cap_pre(*args, **kwargs):
                c0, _ = real_native(*args, **{**kwargs, "taper_vec": np.zeros(24, dtype=np.float64)})
                box["pre_taper"] = band_stats_ctrl(c0)
                return real_native(*args, **kwargs)
            with patch("exp_20_pybot_larynx.multilingual.renderer.build_multilingual_native_control", _cap_pre):
                rec = _synth_s13(eng, str(by_key[tk]["text"]), profile_id="p4_eval_bdl")
            pre_taper_trace[tk] = {"0_pre_taper_medoid": box["pre_taper"], "post_render": _band_stats_wav(rec.samples)}

        # 2. BDL DEV_KEYS (10)
        for k in DEV_KEYS:
            txt = str(by_key[k]["text"])
            rec = _synth_s13(eng, txt, profile_id="p4_eval_bdl")
            if not check_wav_sanity(rec.samples, SR)["ok"]:
                raise RuntimeError(f"WAV sanity failed: {bank_name}/bdl_dev10/{k}")
            agg_dyn["bdl_dev10"].append(_band_stats_wav(rec.samples))
            judge_jobs.append(("bdl_dev10", k, txt, _to_16k(rec.samples)))

        # 3. BDL RULER-R1 (20)
        for c in r1_cases:
            txt = str(c["text"])
            rec = _synth_s13(eng, txt, profile_id="p4_eval_bdl")
            if not check_wav_sanity(rec.samples, SR)["ok"]:
                raise RuntimeError(f"WAV sanity failed: {bank_name}/bdl_r1_20/{c['id']}")
            agg_dyn["bdl_r1_20"].append(_band_stats_wav(rec.samples))
            judge_jobs.append(("bdl_r1_20", str(c["id"]), txt, _to_16k(rec.samples)))

        # 4. RMS DEV (10)
        for t in rms_trials:
            txt = str(t["text"])
            rec = _synth_s13(eng, txt, profile_id="p4_eval_rms")
            if not check_wav_sanity(rec.samples, SR)["ok"]:
                raise RuntimeError(f"WAV sanity failed: {bank_name}/rms_dev10/{t['key']}")
            agg_dyn["rms_dev10"].append(_band_stats_wav(rec.samples))
            judge_jobs.append(("rms_dev10", str(t["key"]), txt, _to_16k(rec.samples)))

        # 5. Stage B controllability check on bdl_a0051
        p_txt = str(by_key["bdl_a0051"]["text"])
        real_synth_v2 = _mr.synthesize_larynx_v2
        ctrl_box: list[Any] = []
        def _cap_v2(ctrl, *a, **kw):
            ctrl_box.append(ctrl)
            return real_synth_v2(ctrl, *a, **kw)
        with patch("exp_20_pybot_larynx.multilingual.renderer.synthesize_larynx_v2", _cap_v2):
            sp_d = {s: _synth_s13(eng, p_txt, profile_id="p4_eval_bdl", speed=s).duration_s for s in (0.85, 1.0, 1.20)}
            ctrl_box.clear(); _synth_s13(eng, p_txt, profile_id="p4_eval_bdl", pitch_shift_st=-3.0); f_m3 = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
            ctrl_box.clear(); _synth_s13(eng, p_txt, profile_id="p4_eval_bdl", pitch_shift_st=3.0); f_p3 = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
            ctrl_box.clear(); _synth_s13(eng, p_txt, profile_id="p4_eval_bdl", pitch_range=0.7); pr_l = _voiced_f0_stats(ctrl_box[-1])["f0_p90_p10_st"]
            ctrl_box.clear(); _synth_s13(eng, p_txt, profile_id="p4_eval_bdl", pitch_range=1.3); pr_h = _voiced_f0_stats(ctrl_box[-1])["f0_p90_p10_st"]
            ctrl_box.clear(); rp06 = _synth_s13(eng, p_txt, profile_id="p4_eval_bdl", pause_scale=0.6); g06 = _longest_internal_unvoiced_gap_frames(ctrl_box[-1])
            ctrl_box.clear(); rp16 = _synth_s13(eng, p_txt, profile_id="p4_eval_bdl", pause_scale=1.6); g16 = _longest_internal_unvoiced_gap_frames(ctrl_box[-1])
            ctrl_box.clear(); _synth_s13(eng, p_txt, profile_id="en_nat_s3_f0_lo", clone_f0=False); cf0_l = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
            ctrl_box.clear(); _synth_s13(eng, p_txt, profile_id="en_nat_s3_f0_hi", clone_f0=False); cf0_h = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
            ctrl_box.clear(); _synth_s13(eng, p_txt, profile_id="en_nat_s3_f0_lo", clone_f0=True); cf1_l = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
            ctrl_box.clear(); _synth_s13(eng, p_txt, profile_id="en_nat_s3_f0_hi", clone_f0=True); cf1_h = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
            cr0_s = _synth_s13(eng, p_txt, profile_id="en_nat_s3_rate_slow", clone_rate=False).duration_s
            cr0_f = _synth_s13(eng, p_txt, profile_id="en_nat_s3_rate_fast", clone_rate=False).duration_s
            cr1_s = _synth_s13(eng, p_txt, profile_id="en_nat_s3_rate_slow", clone_rate=True).duration_s
            cr1_f = _synth_s13(eng, p_txt, profile_id="en_nat_s3_rate_fast", clone_rate=True).duration_s

        controls = {
            "speed_ok": sp_d[0.85] > sp_d[1.0] > sp_d[1.20],
            "pitch_ok": abs(12.0 * math.log2(f_p3 / f_m3) - 6.0) <= 1.0,
            "range_ok": (pr_h - pr_l) >= 0.5,
            "pause_ok": (g16 - g06 >= 1) and (rp16.duration_s > rp06.duration_s),
            "clone_f0_off_ok": abs(12.0 * math.log2(cf0_h / cf0_l)) <= 0.2,
            "clone_f0_on_ok": (12.0 * math.log2(cf1_h / cf1_l)) >= 1.0,
            "clone_rate_off_ok": abs(cr0_s - cr0_f) / max(1e-6, cr0_s) <= 0.02,
            "clone_rate_on_ok": ((cr1_s - cr1_f) / max(1e-6, cr1_s)) >= 0.25 * (1.0 - 0.82 / 1.18),
        }
        controls["all_ok"] = all(controls.values())

    dyn_mean = {k: _mean_band_summary(v) for k, v in agg_dyn.items()}
    judge_summary: dict[str, Any] = {}
    if not skip_judge:
        from tools.judge.judge_cli import (
            JudgeModels,
            _edit_distance,
            load_audio_16k_mono,
            normalize_for_wer,
        )

        log(f"[Judge] Scoring {len(judge_jobs)} WAVs for {bank_name}...", flush=True)
        jm = JudgeModels(load_asr=True)
        bdl_cent = _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in bdl_enroll], axis=0), axis=0))
        rms_cent = _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in rms_enroll], axis=0), axis=0))
        embs = {(split, key): jm.embed(w16) for split, key, _, w16 in judge_jobs}
        with ThreadPoolExecutor(max_workers=6) as pool:
            asrs = dict(pool.map(lambda j: ((j[0], j[1]), jm.transcribe(j[3], "en")), judge_jobs))

        for split in ("bdl_dev10", "bdl_r1_20", "rms_dev10"):
            tot_ed, tot_ref = 0, 0
            s_bdl, s_rms = [], []
            for s_name, key, ref_txt, _ in judge_jobs:
                if s_name != split:
                    continue
                rw = normalize_for_wer(ref_txt)
                hw = normalize_for_wer(asrs[(split, key)])
                tot_ed += _edit_distance(rw, hw)
                tot_ref += len(rw)
                emb = embs[(split, key)]
                s_bdl.append(float(np.dot(emb, bdl_cent)))
                s_rms.append(float(np.dot(emb, rms_cent)))
            mb, mr = float(np.mean(s_bdl)), float(np.mean(s_rms))
            margin = (mr - mb) if split == "rms_dev10" else (mb - mr)
            judge_summary[split] = {
                "corpus_wer": round(float(tot_ed / max(1, tot_ref)), 4),
                "total_edits": int(tot_ed),
                "total_ref_words": int(tot_ref),
                "sim_bdl": round(mb, 4),
                "sim_rms": round(mr, 4),
                "target_vs_foil_margin": round(margin, 4),
            }

    rep = {
        "schema": "en-nat-p4-eval-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "bank": bank_name,
        "runtime_neural_weights_mb": 0.0,
        "pre_taper_trace": pre_taper_trace,
        "cepstral_dynamics": dyn_mean,
        "controls": controls,
        "judge": judge_summary,
    }
    write_json(bank_dir / "eval_report.json", rep)
    return rep


def compare_banks(*, out_root: Path = OUT_ROOT) -> dict[str, Any]:
    """Build unified comparison table across Studio, Stage16_Male_HQ, and built P4 banks."""
    diag_p = EXP_DIR / "samples" / "en_nat_step3_diag" / "stage_c_ablation.json"
    g20_p = EXP_DIR / "samples" / "en_nat_step3_gate20" / "bdl" / "objective_report.json"
    rows: dict[str, Any] = {}

    if diag_p.is_file() and g20_p.is_file():
        d_c = read_json(diag_p)
        g20 = read_json(g20_p)
        for src_name, out_name in (("Old_PyBot_Studio", "Old_PyBot_Studio"), ("Fixed_Male_HQ", "Stage16_Male_HQ")):
            rows[out_name] = {
                "pre_taper_a0051": "-",
                "bdl_dev10": {
                    "wer": d_c["whisper_intelligibility"]["pooled"][src_name]["corpus_wer"],
                    "edits": d_c["whisper_intelligibility"]["pooled"][src_name]["total_edits"],
                    "ref_words": d_c["whisper_intelligibility"]["pooled"][src_name]["total_ref_words"],
                    "sim": d_c["ecapa_speaker"]["pooled"][src_name]["sim_bdl"],
                    "margin": d_c["ecapa_speaker"]["pooled"][src_name]["bdl_vs_rms_margin"],
                    "c1_7": d_c["cepstral_dynamics_mean"]["pooled"][src_name]["c1_7"],
                    "c8_23": d_c["cepstral_dynamics_mean"]["pooled"][src_name]["c8_23"],
                },
                "bdl_r1_20": {
                    "wer": g20["whisper_intelligibility"][src_name]["corpus_wer"],
                    "edits": g20["whisper_intelligibility"][src_name]["total_edits"],
                    "ref_words": g20["whisper_intelligibility"][src_name]["total_ref_words"],
                    "sim": g20["ecapa_speaker"][src_name]["sim_bdl"],
                    "margin": g20["ecapa_speaker"][src_name]["target_vs_foil_margin"],
                    "c1_7": g20["cepstral_dynamics_mean"][src_name]["c1_7"],
                    "c8_23": g20["cepstral_dynamics_mean"][src_name]["c8_23"],
                },
                "rms_dev10": None,
                "controls_ok": True,
            }

    for b in BANKS:
        ep = out_root / b / "eval_report.json"
        if not ep.is_file():
            continue
        er = read_json(ep)
        pt = er["pre_taper_trace"]["bdl_a0051"]["0_pre_taper_medoid"]["c1_7"]
        rows[f"P4_{b}"] = {
            "pre_taper_a0051": f"{pt['temporal_std_db']}/{pt['frame_flux_db']}",
            "bdl_dev10": {
                "wer": er["judge"]["bdl_dev10"]["corpus_wer"],
                "edits": er["judge"]["bdl_dev10"]["total_edits"],
                "ref_words": er["judge"]["bdl_dev10"]["total_ref_words"],
                "sim": er["judge"]["bdl_dev10"]["sim_bdl"],
                "margin": er["judge"]["bdl_dev10"]["target_vs_foil_margin"],
                "c1_7": er["cepstral_dynamics"]["bdl_dev10"]["c1_7"],
                "c8_23": er["cepstral_dynamics"]["bdl_dev10"]["c8_23"],
            },
            "bdl_r1_20": {
                "wer": er["judge"]["bdl_r1_20"]["corpus_wer"],
                "edits": er["judge"]["bdl_r1_20"]["total_edits"],
                "ref_words": er["judge"]["bdl_r1_20"]["total_ref_words"],
                "sim": er["judge"]["bdl_r1_20"]["sim_bdl"],
                "margin": er["judge"]["bdl_r1_20"]["target_vs_foil_margin"],
                "c1_7": er["cepstral_dynamics"]["bdl_r1_20"]["c1_7"],
                "c8_23": er["cepstral_dynamics"]["bdl_r1_20"]["c8_23"],
            },
            "rms_dev10": {
                "wer": er["judge"]["rms_dev10"]["corpus_wer"],
                "edits": er["judge"]["rms_dev10"]["total_edits"],
                "ref_words": er["judge"]["rms_dev10"]["total_ref_words"],
                "sim": er["judge"]["rms_dev10"]["sim_rms"],
                "margin": er["judge"]["rms_dev10"]["target_vs_foil_margin"],
                "c1_7": er["cepstral_dynamics"]["rms_dev10"]["c1_7"],
                "c8_23": er["cepstral_dynamics"]["rms_dev10"]["c8_23"],
            },
            "controls_ok": er["controls"]["all_ok"],
        }

    comp = {"schema": "en-nat-p4-comparison-v1", "generated_at": datetime.now(timezone.utc).isoformat(), "systems": rows}
    write_json(out_root / "comparison.json", comp)

    md = [
        "# P4 Equal-Size Single-Speaker Bank Comparison",
        "",
        "| System | PreTaper `c1..7` | DEV10 WER (ed) | DEV10 `sim/mar` | R1-20 WER (ed) | R1-20 `c1..7` | R1-20 `c8..23` | R1-20 `sim/mar` | Ctrl |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, r in rows.items():
        d, r1 = r["bdl_dev10"], r["bdl_r1_20"]
        md.append(
            f"| `{name}` | {r['pre_taper_a0051']} | {d['wer']} ({d['edits']}) | {d['sim']} / {d['margin']} | "
            f"{r1['wer']} ({r1['edits']}) | {r1['c1_7']['temporal_std_db']}/{r1['c1_7']['frame_flux_db']} | "
            f"{r1['c8_23']['temporal_std_db']} | {r1['sim']} / {r1['margin']} | {r['controls_ok']} |"
        )
    (out_root / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return comp


def main() -> None:
    ap = argparse.ArgumentParser(description="P4 equal-size real vs F5 teacher bank builder & evaluator.")
    ap.add_argument("action", choices=("prepare-inputs", "build", "eval", "compare"))
    ap.add_argument("--n-utts", type=int, default=500)
    ap.add_argument("--bank", choices=BANKS, default="real_aew_500")
    ap.add_argument("--upload-dir", type=Path, default=DEFAULT_UPLOAD_DIR)
    ap.add_argument("--f5-dir", type=Path, default=DEFAULT_F5_DIR)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()

    if args.action == "prepare-inputs":
        res = prepare_p4_inputs(n_utts=args.n_utts, upload_dir=args.upload_dir, out_root=args.out_root)
        print(f"[P4-Prepare] {res}", flush=True)
    elif args.action == "build":
        build_p4_bank(args.bank, upload_dir=args.upload_dir, f5_dir=args.f5_dir, out_root=args.out_root, workers=args.workers)
    elif args.action == "eval":
        res = eval_p4_bank(args.bank, out_root=args.out_root, skip_judge=args.skip_judge)
        print(f"[P4-Eval-Done] {args.bank} controls={res['controls']['all_ok']} judge={res['judge']}", flush=True)
    else:
        comp = compare_banks(out_root=args.out_root)
        print((args.out_root / "comparison.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
