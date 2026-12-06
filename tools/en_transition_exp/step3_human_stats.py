"""Step 3b: Real-human aligned corpus experiment for English stop-transition modeling.

Strictly speaker-disjoint AND word-disjoint multi-fold CV comparing 3 equal-predictor models
across ALL stops that currently share `*_coda` under `resolve_en_allophone`:
  1. `shared_coda`: pooled model per `stop_ipa` (`LEGAL_ONSET_CTXS` + `true_coda` together)
  2. `true_context`: context-split models (legal onset clusters vs `true_coda`)
  3. `random_split`: same-capacity random word-group split (20 deterministic seeds)

Enforces strict English phonotactics via `step3_inventory.classify_stop_context`:
  - `LEGAL_ONSET_L = {p, b, k, ɡ}` (splits `onset_cluster_l_init` vs `onset_cluster_l_med`; excludes *tl-/*dl-)
  - `LEGAL_ONSET_OTHER_APPROX` (`init` vs `med`)
  - Word-internal obstruent/nasal codas (`accept`, `acts`, `admit`) stay in `true_coda_normal`.

Evaluates BOTH feature sets (`X_base` without `word_pos`/`same_word_next` and `X_with_wpos`
with `word_pos`/`same_word_prev`/`same_word_next` matching `knowledge_ipa_native.py`) across
boundary shifts {-10 ms, 0 ms, +10 ms}, with explicit per-stop sample-sufficiency audits
and Pass / Stop-Loss verdict.

Caches extracted human transition windows to `exp_20_pybot_larynx/samples/en_transition_exp/human_stop_cache.npz`
(`allow_pickle=False`) and writes `step3_human_stats.json`.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import exp_20_pybot_larynx  # noqa: E402,F401
from exp_20_pybot_larynx import EXP_DIR, HOP, N_BAP, N_BINS, N_CEP, N_FFT, SR  # noqa: E402
from exp_20_pybot_larynx.arbiter import NEPER_TO_DB  # noqa: E402
from exp_20_pybot_larynx.crossling.en_articulation import (  # noqa: E402
    ART_CLASSES,
    VOWEL_IPAS,
    classify_articulatory_class,
)
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2  # noqa: E402
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep  # noqa: E402
from exp_v6_vocoder import vocoder as v6_voc  # noqa: E402
from exp_v8_clarity import en_utau_bank as v8_en  # noqa: E402
from exp_v8_data.fetch_corpus import decode_audio_bytes_to_24k  # noqa: E402
from exp_v11_align_gmm.gmm_hmm_aligner import _align_with_trained_gmm, _trim_utterance_active  # noqa: E402

from tools.en_transition_exp.step3_inventory import (  # noqa: E402
    APPROX_IPAS,
    LEGAL_ONSET_CTXS,
    LEGAL_ONSET_L,
    STOP_IPAS,
    _norm_text,
    classify_stop_context,
    load_frozen_exclusions,
)

OUT_DIR = EXP_DIR / "samples" / "en_transition_exp"
CACHE_NPZ = OUT_DIR / "human_stop_cache.npz"
OUT_JSON = OUT_DIR / "step3_human_stats.json"
ALIGNER_PKL = EXP_DIR / "samples" / "m14_naturalness" / "english_aligner.pkl"

DELTAS_FR = (-2, 0, 2)  # -10 ms, 0 ms, +10 ms at 5 ms/frame
WIN_PRE = 3             # 15 ms before boundary
WIN_POST = 7            # 35 ms from boundary (total 10 frames = 50 ms)
RIDGE_ALPHA = 25.0
N_RANDOM_SEEDS = 20
N_BOOT = 2000

MIN_SPK_SUFF = 2
MIN_WORDS_SUFF = 8
MIN_TOKS_SUFF = 15

US_ENGLISH_SPEAKERS = frozenset({
    "ljspeech", "sf_female",
    "arctic_aew", "arctic_bdl", "arctic_clb", "arctic_eey", "arctic_fem",
    "arctic_jmk", "arctic_ksp", "arctic_ljm", "arctic_lnh", "arctic_rxr", "arctic_slt",
})

_FREQS = np.linspace(0.0, 0.5 * SR, N_BINS, dtype=np.float64)
_HF_MASK = _FREQS >= 1400.0
_G_ALIGNER: Any = None


def _init_prealigned_worker() -> None:
    for _ev in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_ev] = "1"
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import exp_20_pybot_larynx as _e20  # noqa: F401


def _init_arctic_worker(aligner_path_str: str) -> None:
    global _G_ALIGNER
    _init_prealigned_worker()
    with open(aligner_path_str, "rb") as f:
        _G_ALIGNER = pickle.load(f)


def _thin_phones(phones: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip heavy numpy arrays from token dicts before ProcessPoolExecutor IPC."""
    thin: list[dict[str, Any]] = []
    for p in phones:
        thin.append({
            "lang": str(p.get("lang", "en")),
            "ipa": str(p.get("ipa", "")),
            "word": str(p.get("word", "")),
            "word_idx": int(p.get("word_idx", -1)),
            "word_n_phones": int(p.get("word_n_phones", 1)),
            "is_word_initial": bool(p.get("is_word_initial", False)),
            "is_word_final": bool(p.get("is_word_final", False)),
            "same_word_next": bool(p["same_word_next"]) if "same_word_next" in p else None,
            "same_word_prev": bool(p["same_word_prev"]) if "same_word_prev" in p else None,
            "pause_after_ms": float(p.get("pause_after_ms", 0.0)),
            "stress": None if p.get("stress") is None else int(p["stress"]),
        })
    return thin


def _bin_mean(arr: np.ndarray, a: int, b: int, n_bins: int) -> np.ndarray:
    a_c = max(0, min(len(arr) - 1, int(a)))
    b_c = max(a_c + 1, min(len(arr), int(b)))
    sl = arr[a_c:b_c]
    t_len = len(sl)
    out = np.empty((n_bins, *arr.shape[1:]), dtype=np.float64)
    for bi in range(n_bins):
        lo = (bi * t_len) // n_bins
        hi = ((bi + 1) * t_len) // n_bins
        if hi <= lo:
            lo = min(t_len - 1, lo)
            hi = lo + 1
        out[bi] = np.mean(sl[lo:hi], axis=0)
    return out


def _extract_tokens_from_utterance(
    *,
    speaker: str,
    utt_key: str,
    cep64: np.ndarray,
    log_env: np.ndarray,
    bap6: np.ndarray,
    voiced: np.ndarray,
    phones: list[dict[str, Any]],
    bounds: list[tuple[int, int]],
) -> tuple[list[dict[str, Any]], np.ndarray, int]:
    """Extract candidate stop-transition windows & physical acoustics at delta in {-2, 0, +2}."""
    n_fr = len(cep64)
    v_mask = np.asarray(voiced, dtype=bool)
    v_cep_sum = np.sum(cep64[v_mask, :N_CEP], axis=0, dtype=np.float64) if np.any(v_mask) else np.zeros(N_CEP, dtype=np.float64)
    v_cep_cnt = int(np.sum(v_mask))

    hf_db = np.mean(log_env[:, _HF_MASK], axis=1) * NEPER_TO_DB
    mean_db = np.mean(log_env, axis=1) * NEPER_TO_DB

    rows: list[dict[str, Any]] = []
    n_p = len(phones)
    for i, ph in enumerate(phones):
        if ph.get("lang", "en") != "en":
            continue
        ipa = str(ph.get("ipa", ""))
        if ipa not in STOP_IPAS:
            continue
        nxt = phones[i + 1] if i + 1 < n_p else None
        prv = phones[i - 1] if i > 0 else None
        pa = float(ph.get("pause_after_ms", 0.0))
        pp = float(prv.get("pause_after_ms", 0.0)) if prv is not None else 999.0

        same_lang_next = bool(nxt is not None and nxt.get("lang", "en") == "en" and pa < 20.0)
        if ph.get("same_word_next") is not None:
            same_w_next = bool(ph["same_word_next"]) and same_lang_next
        else:
            same_w_next = bool(same_lang_next and int(nxt.get("word_idx", -1)) == int(ph.get("word_idx", -2)))

        same_lang_prev = bool(prv is not None and prv.get("lang", "en") == "en" and pp < 25.0)
        if ph.get("same_word_prev") is not None:
            same_w_prev = bool(ph["same_word_prev"]) and same_lang_prev
        else:
            same_w_prev = bool(same_lang_prev and int(prv.get("word_idx", -1)) == int(ph.get("word_idx", -2)))

        nipa = str(nxt.get("ipa")) if same_lang_next else None
        ctx = classify_stop_context(
            ipa,
            nipa,
            same_w_next,
            999.0 if not same_lang_next else pa,
            is_word_initial=bool(ph.get("is_word_initial", False)),
        )
        if ctx is None:
            continue

        pipa = str(prv.get("ipa")) if same_lang_prev else "SIL"
        nipa_s = "SIL" if nipa is None else nipa

        st_a, st_b = int(bounds[i][0]), int(bounds[i][1])
        st_a = max(0, min(n_fr - 1, st_a))
        st_b = max(st_a + 1, min(n_fr, st_b))
        if same_lang_next and nxt is not None:
            nx_a, nx_b = int(bounds[i + 1][0]), int(bounds[i + 1][1])
            nx_a = max(st_b, min(n_fr - 1, nx_a))
            nx_b = max(nx_a + 1, min(n_fr, nx_b))
        else:
            nx_a, nx_b = st_b, min(n_fr, st_b + 6)

        t_cep = np.zeros((3, WIN_PRE + WIN_POST, N_CEP), dtype=np.float32)
        t_bap = np.zeros((3, WIN_PRE + WIN_POST, N_BAP), dtype=np.float32)
        t_vp = np.zeros((3, WIN_PRE + WIN_POST), dtype=np.float32)
        rel_cep = np.zeros((3, 2, N_CEP), dtype=np.float32)
        nx_cep = np.zeros((3, 2, N_CEP), dtype=np.float32)
        nx_vp = np.zeros((3, 2), dtype=np.float32)
        nx_bap = np.zeros((3, 2, N_BAP), dtype=np.float32)

        for di, dlt in enumerate(DELTAS_FR):
            bnd = max(st_a + 1, min(nx_b - 1, st_b + dlt))
            stop5_c = _bin_mean(cep64[:, :N_CEP], st_a, bnd, 5)
            rel_cep[di] = stop5_c[3:5].astype(np.float32)

            nx5_c = _bin_mean(cep64[:, :N_CEP], bnd, nx_b, 5)
            nx5_b = _bin_mean(bap6[:, :N_BAP], bnd, nx_b, 5)
            nx5_v = _bin_mean(v_mask.astype(np.float64)[:, None], bnd, nx_b, 5)[:, 0]
            nx_cep[di] = nx5_c[:2].astype(np.float32)
            nx_bap[di] = nx5_b[:2].astype(np.float32)
            nx_vp[di] = nx5_v[:2].astype(np.float32)

            idx = np.clip(np.arange(bnd - WIN_PRE, bnd + WIN_POST), 0, n_fr - 1)
            t_cep[di] = cep64[idx, :N_CEP].astype(np.float32)
            t_bap[di] = bap6[idx, :N_BAP].astype(np.float32)
            t_vp[di] = v_mask[idx].astype(np.float32)

        # Physical transition descriptors at nominal boundary (delta = 0)
        st_len = max(1, st_b - st_a)
        k40 = max(1, int(round(0.40 * st_len)))
        clos_hf = float(np.mean(hf_db[st_a : st_a + k40]))
        tail_hf = float(np.mean(hf_db[st_b - k40 : st_b]))
        burst_hf_jump_db = tail_hf - clos_hf
        st_voi = float(np.mean(v_mask[st_a:st_b]))
        nx_on_b = min(nx_b, st_b + 4)
        nx_on_voi = float(np.mean(v_mask[st_b:nx_on_b]))
        nx_on_bap02 = float(np.mean(bap6[st_b:nx_on_b, :3]))
        cep_jump = float(np.linalg.norm(cep64[min(n_fr - 1, st_b), 1:24] - cep64[max(0, st_b - 1), 1:24]))
        clos_db_step = float(np.mean(mean_db[st_b:nx_on_b]) - np.mean(mean_db[st_b - k40 : st_b]))

        n_w_ph = int(ph.get("word_n_phones", 1))
        if n_w_ph <= 1:
            wpos = 0
        elif ph.get("is_word_initial", False):
            wpos = 1
        elif ph.get("is_word_final", False):
            wpos = 3
        else:
            wpos = 2

        w_self = str(ph.get("word", "")).strip().lower()
        if nxt is not None and ctx.startswith("true_coda_pre_"):
            w_pair = f"{w_self}#{str(nxt.get('word', '')).strip().lower()}"
        else:
            w_pair = w_self

        st_val = ph.get("stress")
        nx_st_val = nxt.get("stress") if (same_lang_next and nxt is not None) else None
        rows.append({
            "speaker": speaker,
            "utt_key": utt_key,
            "stop_ipa": ipa,
            "prev_ipa": pipa,
            "next_ipa": nipa_s,
            "prev_cls": int(classify_articulatory_class(None if pipa == "SIL" else pipa)),
            "next_cls": int(classify_articulatory_class(None if nipa_s == "SIL" else nipa_s)),
            "ctx": ctx,
            "word_self": w_self,
            "word_pair": w_pair,
            "prev_is_vowel": bool(pipa in VOWEL_IPAS),
            "same_word_prev": bool(same_w_prev),
            "same_word_next": bool(same_w_next),
            "word_pos": int(wpos),
            "dur_ms": float((st_b - st_a) * 5.0),
            "next_dur_ms": float((nx_b - nx_a) * 5.0) if same_lang_next else 0.0,
            "stress": -1 if st_val is None else int(st_val),
            "next_stress": -1 if nx_st_val is None else int(nx_st_val),
            "pause_prev_ms": float(pp),
            "pause_after_ms": float(pa if same_lang_next else max(25.0, pa)),
            "burst_hf_jump_db": burst_hf_jump_db,
            "st_voi": st_voi,
            "nx_on_voi": nx_on_voi,
            "nx_on_bap02": nx_on_bap02,
            "cep_jump": cep_jump,
            "clos_db_step": clos_db_step,
            "trans_cep": t_cep,
            "trans_bap": t_bap,
            "trans_vp": t_vp,
            "rel_cep": rel_cep,
            "nx_cep": nx_cep,
            "nx_vp": nx_vp,
            "nx_bap": nx_bap,
        })
    return rows, v_cep_sum, v_cep_cnt


def _worker_prealigned_utt(task: tuple[str, str, str, int, int, float, list[dict[str, Any]], list[tuple[int, int]]]) -> tuple[str, list[dict[str, Any]], np.ndarray, int]:
    from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env

    speaker, utt_key, wav_rel, trim_s0, trim_s1, utt_log_ref, phones, bounds = task
    x, sr = v6_voc.read_wav_mono(REPO_ROOT / wav_rel)
    if sr != SR:
        return speaker, [], np.zeros(N_CEP, dtype=np.float64), 0
    xa = x[trim_s0:trim_s1] if (0 <= trim_s0 < trim_s1 <= len(x)) else x
    log_env, _f0, voiced, bap6 = analyze_true_harmonic_env(xa, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=0.50)
    cep64 = log_env_to_cep(log_env - float(utt_log_ref), n_cep=N_CEP)
    rows, v_sum, v_cnt = _extract_tokens_from_utterance(
        speaker=speaker,
        utt_key=utt_key,
        cep64=cep64,
        log_env=log_env,
        bap6=bap6,
        voiced=voiced,
        phones=phones,
        bounds=bounds,
    )
    return speaker, rows, v_sum, v_cnt


def _worker_arctic_utt(task: tuple[str, str, bytes, list[dict[str, Any]]]) -> tuple[str, list[dict[str, Any]], np.ndarray, int]:
    from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env

    speaker, utt_key, audio_bytes, phones_plan = task
    x, x_sr = decode_audio_bytes_to_24k(audio_bytes)
    if x_sr != SR or len(x) < HOP * 10:
        return speaker, [], np.zeros(N_CEP, dtype=np.float64), 0
    s0, s1 = v8_en._trim_active_span(x, sr=SR)
    xa = x[s0:s1]
    log_env_full, f0_full, voiced_full, bap6_full = analyze_true_harmonic_env(
        xa, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=0.50
    )
    feats_pre = v6_voc.VocoderFeatures(
        f0_hz=f0_full,
        voiced=voiced_full,
        log_env=log_env_full,
        bap=bap6_full[:, :5],
        sr=SR,
        hop_samples=HOP,
        n_samples=len(xa),
        n_fft=N_FFT,
    )
    cs, ce, cf0, cf1 = _trim_utterance_active(xa, feats_pre, sr=SR, hop=HOP)
    xa_t = xa[cs:ce]
    log_env = log_env_full[cf0:cf1]
    f0_hz = f0_full[cf0:cf1]
    voiced = voiced_full[cf0:cf1]
    bap6 = bap6_full[cf0:cf1]
    if len(log_env) < len(phones_plan) * 2:
        return speaker, [], np.zeros(N_CEP, dtype=np.float64), 0

    feats = v6_voc.VocoderFeatures(
        f0_hz=f0_hz,
        voiced=voiced,
        log_env=log_env,
        bap=bap6[:, :5],
        sr=SR,
        hop_samples=HOP,
        n_samples=len(xa_t),
        n_fft=N_FFT,
    )
    ipas = [str(p["ipa"]) for p in phones_plan]
    try:
        raw_bounds = _align_with_trained_gmm(_G_ALIGNER, xa_t, feats, ipas)
    except Exception:
        return speaker, [], np.zeros(N_CEP, dtype=np.float64), 0
    if len(raw_bounds) != len(phones_plan):
        return speaker, [], np.zeros(N_CEP, dtype=np.float64), 0

    bounds = [(int(a), int(b)) for a, _m, b in raw_bounds]
    v_mask = voiced & (f0_hz > 50.0)
    utt_log_ref = float(np.median(np.mean(log_env[v_mask, 1:257], axis=1))) if np.any(v_mask) else 0.0
    cep64 = log_env_to_cep(log_env - utt_log_ref, n_cep=N_CEP)
    rows, v_sum, v_cnt = _extract_tokens_from_utterance(
        speaker=speaker,
        utt_key=utt_key,
        cep64=cep64,
        log_env=log_env,
        bap6=bap6,
        voiced=voiced,
        phones=phones_plan,
        bounds=bounds,
    )
    return speaker, rows, v_sum, v_cnt


def _classify_utt_priority(phones: list[dict[str, Any]]) -> tuple[bool, bool]:
    """Return `(has_cluster_or_preapprox, has_any_target_stop)`."""
    n_p = len(phones)
    has_special = False
    has_any = False
    for i, ph in enumerate(phones):
        if ph.get("lang", "en") != "en":
            continue
        ipa = str(ph.get("ipa", ""))
        if ipa not in STOP_IPAS:
            continue
        nxt = phones[i + 1] if i + 1 < n_p else None
        pa = float(ph.get("pause_after_ms", 0.0))
        same_lang_next = bool(nxt is not None and nxt.get("lang", "en") == "en" and pa < 20.0)
        if ph.get("same_word_next") is not None:
            same_w = bool(ph["same_word_next"]) and same_lang_next
        else:
            same_w = bool(same_lang_next and int(nxt.get("word_idx", -1)) == int(ph.get("word_idx", -2)))
        nipa = str(nxt.get("ipa")) if same_lang_next else None
        ctx = classify_stop_context(
            ipa, nipa, same_w, 999.0 if not same_lang_next else pa,
            is_word_initial=bool(ph.get("is_word_initial", False)),
        )
        if ctx is None:
            continue
        has_any = True
        if ctx in LEGAL_ONSET_CTXS or ctx in ("true_coda_pre_l", "true_coda_pre_approx"):
            has_special = True
            break
    return has_special, has_any


def build_or_load_cache(*, rebuild: bool = False, workers: int = 8) -> dict[str, np.ndarray]:
    if CACHE_NPZ.is_file() and not rebuild:
        with np.load(CACHE_NPZ, allow_pickle=False) as d:
            return {k: d[k] for k in d.files}

    t0 = time.perf_counter()
    frozen_spks, frozen_texts = load_frozen_exclusions()

    pre_tasks = []
    lj_extra_normal = 0
    for pkl_name in ("en_stage10_train_tokens.pkl", "en_stage10_heldout.pkl"):
        path = EXP_DIR / "crossling_data" / pkl_name
        if not path.is_file():
            continue
        with open(path, "rb") as f:
            d = pickle.load(f)
        for u in d["utterances"]:
            if _norm_text(u.get("text", "")) in frozen_texts:
                continue
            phs = u.get("phones") or []
            has_sp, has_any = _classify_utt_priority(phs)
            if not has_any:
                continue
            if not has_sp:
                if lj_extra_normal >= 250:
                    continue
                lj_extra_normal += 1
            bnds = [(int(p["p_start"]), int(p["p_end"])) for p in phs]
            pre_tasks.append((
                "ljspeech",
                f"lj_{u['id']}",
                str(u["wav_path"]),
                int(u.get("trim_s0", 0)),
                int(u.get("trim_s1", 0)),
                float(u.get("utt_log_ref", 0.0)),
                _thin_phones(phs),
                bnds,
            ))

    sf_extra_normal = 0
    for pkl_name in ("sf_bilingual_train_tokens.pkl", "sf_bilingual_heldout.pkl"):
        path = EXP_DIR / "crossling_data" / pkl_name
        if not path.is_file():
            continue
        with open(path, "rb") as f:
            d = pickle.load(f)
        for u in d["utterances"]:
            if _norm_text(u.get("text", "")) in frozen_texts:
                continue
            phs = u.get("phones") or []
            has_sp, has_any = _classify_utt_priority(phs)
            if not has_any:
                continue
            if not has_sp:
                if sf_extra_normal >= 250:
                    continue
                sf_extra_normal += 1
            bnds = [(int(p["p_start"]), int(p["p_end"])) for p in phs]
            pre_tasks.append((
                "sf_female",
                f"sf_{u['id']}",
                str(u["wav_path"]),
                int(u.get("trim_s0", 0)),
                int(u.get("trim_s1", 0)),
                float(u.get("utt_log_ref", 0.0)),
                _thin_phones(phs),
                bnds,
            ))

    print(f"[cache] Extracting {len(pre_tasks)} pre-aligned LJSpeech/SF utterances (workers={workers})...", flush=True)
    all_rows: list[dict[str, Any]] = []
    spk_cep_sum: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(N_CEP, dtype=np.float64))
    spk_cep_cnt: dict[str, int] = defaultdict(int)

    done_pre = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_prealigned_worker) as ex:
        for spk, rows, v_sum, v_cnt in ex.map(_worker_prealigned_utt, pre_tasks, chunksize=32):
            all_rows.extend(rows)
            spk_cep_sum[spk] += v_sum
            spk_cep_cnt[spk] += v_cnt
            done_pre += 1
            if done_pre % 500 == 0 or done_pre == len(pre_tasks):
                print(f"  pre-aligned progress: {done_pre}/{len(pre_tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    snap_root = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--MikhailT--cmu-arctic" / "snapshots"
    if snap_root.is_dir():
        snaps = sorted(snap_root.iterdir())
        if snaps:
            plan_cache: dict[str, tuple[list[dict[str, Any]], bool, bool]] = {}
            parquets = sorted(snaps[0].rglob("*.parquet"))
            arctic_tasks = []
            for pf_path in parquets:
                spk_raw = pf_path.name.split("-")[0].lower()
                if spk_raw in frozen_spks:
                    continue
                spk_label = f"arctic_{spk_raw}"
                tbl = pq.read_table(pf_path, columns=["speaker", "file", "text", "audio"])
                files_col = tbl.column("file").to_pylist()
                texts_col = tbl.column("text").to_pylist()
                audio_col = tbl.column("audio").to_pylist()
                extra_normal_kept = 0
                for fname, raw_txt, aud in zip(files_col, texts_col, audio_col):
                    nt = _norm_text(raw_txt)
                    if nt in frozen_texts:
                        continue
                    cached_p = plan_cache.get(nt)
                    if cached_p is None:
                        raw_phs = plan_en_v2(str(raw_txt))["phones"]
                        has_sp, has_any = _classify_utt_priority(raw_phs)
                        cached_p = (_thin_phones(raw_phs), has_sp, has_any)
                        plan_cache[nt] = cached_p
                    phs_thin, has_sp, has_any = cached_p
                    if not has_any:
                        continue
                    if not has_sp:
                        if extra_normal_kept >= 30:
                            continue
                        extra_normal_kept += 1
                    arctic_tasks.append((spk_label, f"{spk_raw}_{fname}", aud["bytes"], phs_thin))

            print(f"[cache] Aligning & extracting {len(arctic_tasks)} non-frozen CMU-ARCTIC utterances (workers={workers})...", flush=True)
            done_arc = 0
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_arctic_worker,
                initargs=(str(ALIGNER_PKL),),
            ) as ex:
                for spk, rows, v_sum, v_cnt in ex.map(_worker_arctic_utt, arctic_tasks, chunksize=16):
                    all_rows.extend(rows)
                    spk_cep_sum[spk] += v_sum
                    spk_cep_cnt[spk] += v_cnt
                    done_arc += 1
                    if done_arc % 500 == 0 or done_arc == len(arctic_tasks):
                        print(f"  arctic progress: {done_arc}/{len(arctic_tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    if not all_rows:
        raise RuntimeError("No real-human stop transition records extracted.")

    spk_means: dict[str, np.ndarray] = {}
    for spk, csum in spk_cep_sum.items():
        cnt = max(1, spk_cep_cnt[spk])
        spk_means[spk] = (csum / float(cnt)).astype(np.float32)

    n = len(all_rows)
    trans_cep = np.stack([r["trans_cep"] for r in all_rows], axis=0)
    trans_bap = np.stack([r["trans_bap"] for r in all_rows], axis=0)
    trans_vp = np.stack([r["trans_vp"] for r in all_rows], axis=0)
    rel_cep = np.stack([r["rel_cep"] for r in all_rows], axis=0)
    nx_cep = np.stack([r["nx_cep"] for r in all_rows], axis=0)
    nx_vp = np.stack([r["nx_vp"] for r in all_rows], axis=0)
    nx_bap = np.stack([r["nx_bap"] for r in all_rows], axis=0)

    spk_mean_per_row = np.stack([spk_means[r["speaker"]] for r in all_rows], axis=0)
    trans_cep_sn = trans_cep - spk_mean_per_row[:, None, None, :]
    rel_cep_sn = rel_cep - spk_mean_per_row[:, None, None, :]
    nx_cep_sn = nx_cep - spk_mean_per_row[:, None, None, :]

    payload = {
        "speaker": np.asarray([r["speaker"] for r in all_rows]),
        "utt_key": np.asarray([r["utt_key"] for r in all_rows]),
        "stop_ipa": np.asarray([r["stop_ipa"] for r in all_rows]),
        "prev_ipa": np.asarray([r["prev_ipa"] for r in all_rows]),
        "next_ipa": np.asarray([r["next_ipa"] for r in all_rows]),
        "prev_cls": np.asarray([r["prev_cls"] for r in all_rows], dtype=np.int32),
        "next_cls": np.asarray([r["next_cls"] for r in all_rows], dtype=np.int32),
        "ctx": np.asarray([r["ctx"] for r in all_rows]),
        "word_self": np.asarray([r["word_self"] for r in all_rows]),
        "word_pair": np.asarray([r["word_pair"] for r in all_rows]),
        "prev_is_vowel": np.asarray([r["prev_is_vowel"] for r in all_rows], dtype=bool),
        "same_word_prev": np.asarray([r["same_word_prev"] for r in all_rows], dtype=bool),
        "same_word_next": np.asarray([r["same_word_next"] for r in all_rows], dtype=bool),
        "word_pos": np.asarray([r["word_pos"] for r in all_rows], dtype=np.int32),
        "dur_ms": np.asarray([r["dur_ms"] for r in all_rows], dtype=np.float32),
        "next_dur_ms": np.asarray([r["next_dur_ms"] for r in all_rows], dtype=np.float32),
        "stress": np.asarray([r["stress"] for r in all_rows], dtype=np.int32),
        "next_stress": np.asarray([r["next_stress"] for r in all_rows], dtype=np.int32),
        "pause_prev_ms": np.asarray([r["pause_prev_ms"] for r in all_rows], dtype=np.float32),
        "pause_after_ms": np.asarray([r["pause_after_ms"] for r in all_rows], dtype=np.float32),
        "burst_hf_jump_db": np.asarray([r["burst_hf_jump_db"] for r in all_rows], dtype=np.float32),
        "st_voi": np.asarray([r["st_voi"] for r in all_rows], dtype=np.float32),
        "nx_on_voi": np.asarray([r["nx_on_voi"] for r in all_rows], dtype=np.float32),
        "nx_on_bap02": np.asarray([r["nx_on_bap02"] for r in all_rows], dtype=np.float32),
        "cep_jump": np.asarray([r["cep_jump"] for r in all_rows], dtype=np.float32),
        "clos_db_step": np.asarray([r["clos_db_step"] for r in all_rows], dtype=np.float32),
        "trans_cep_sn": trans_cep_sn.astype(np.float32),
        "trans_bap": trans_bap.astype(np.float32),
        "trans_vp": trans_vp.astype(np.float32),
        "rel_cep_sn": rel_cep_sn.astype(np.float32),
        "nx_cep_sn": nx_cep_sn.astype(np.float32),
        "nx_vp": nx_vp.astype(np.float32),
        "nx_bap": nx_bap.astype(np.float32),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE_NPZ, **payload)
    print(f"[cache] Saved {n} extracted stop tokens across {len(spk_means)} speakers in {time.perf_counter()-t0:.1f}s -> {CACHE_NPZ}", flush=True)
    return payload


def _build_design_matrix(data: dict[str, np.ndarray], *, include_word_flags: bool) -> np.ndarray:
    """Build identical acoustic context predictor matrix X across all 3 competing models."""
    n = len(data["stop_ipa"])
    n_cls = len(ART_CLASSES)
    next_is_l = (data["next_ipa"] == "l").astype(np.float64)
    next_is_approx = np.isin(data["next_ipa"], list(APPROX_IPAS)).astype(np.float64)
    next_is_sil = (data["next_ipa"] == "SIL").astype(np.float64)
    prev_v = data["prev_is_vowel"].astype(np.float64)
    log_dur = np.log(np.maximum(15.0, data["dur_ms"].astype(np.float64)) / 60.0)
    p_prev = np.log1p(np.maximum(0.0, data["pause_prev_ms"].astype(np.float64)) / 40.0)
    p_after = np.log1p(np.maximum(0.0, data["pause_after_ms"].astype(np.float64)) / 40.0)

    d_base = 1 + n_cls + n_cls + 4 + 4 + 6
    d = d_base + (6 if include_word_flags else 0)
    X = np.zeros((n, d), dtype=np.float64)
    X[:, 0] = 1.0
    pcls = np.clip(data["prev_cls"], 0, n_cls - 1)
    ncls = np.clip(data["next_cls"], 0, n_cls - 1)
    X[np.arange(n), 1 + pcls] = 1.0
    X[np.arange(n), 1 + n_cls + ncls] = 1.0
    off = 1 + 2 * n_cls
    st_b = np.where(data["stress"] == 1, 1, np.where(data["stress"] == 2, 2, np.where(data["stress"] == 0, 0, 3)))
    nst_b = np.where(data["next_stress"] == 1, 1, np.where(data["next_stress"] == 2, 2, np.where(data["next_stress"] == 0, 0, 3)))
    X[np.arange(n), off + st_b] = 1.0
    X[np.arange(n), off + 4 + nst_b] = 1.0
    off += 8
    X[:, off + 0] = next_is_l
    X[:, off + 1] = next_is_approx
    X[:, off + 2] = next_is_sil
    X[:, off + 3] = prev_v
    X[:, off + 4] = log_dur
    X[:, off + 5] = p_after - 0.25 * p_prev
    off += 6
    if include_word_flags:
        wp = np.clip(data["word_pos"], 0, 3)
        X[np.arange(n), off + wp] = 1.0
        X[:, off + 4] = data["same_word_prev"].astype(np.float64)
        X[:, off + 5] = data["same_word_next"].astype(np.float64)
    return X


def _fit_ridge(X: np.ndarray, Y: np.ndarray, alpha: float = RIDGE_ALPHA) -> np.ndarray:
    if len(X) == 0:
        return np.zeros((X.shape[1], Y.shape[1]), dtype=np.float64)
    reg = np.eye(X.shape[1], dtype=np.float64) * float(alpha)
    reg[0, 0] = 1e-4
    return np.linalg.solve(X.T @ X + reg, X.T @ Y)


def _paired_bootstrap_ci(
    diff_per_tok: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = 2026,
) -> tuple[float, float, float]:
    if len(diff_per_tok) == 0:
        return float("nan"), float("nan"), float("nan")
    uniq_c, inv = np.unique(clusters, return_inverse=True)
    n_c = len(uniq_c)
    sums = np.bincount(inv, weights=diff_per_tok, minlength=n_c)
    cnts = np.bincount(inv, minlength=n_c).astype(np.float64)
    point = float(np.mean(diff_per_tok))
    if n_c < 2:
        return point, point, point
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_c, size=n_c)
        boots[b] = float(np.sum(sums[idx]) / max(1.0, float(np.sum(cnts[idx]))))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def _deterministic_speaker_folds(speakers: list[str], n_folds: int = 6) -> list[list[str]]:
    ordered = sorted(speakers, key=lambda s: (0 if s in ("ljspeech", "sf_female") else 1, s))
    folds: list[list[str]] = [[] for _ in range(n_folds)]
    for idx, spk in enumerate(ordered):
        folds[idx % n_folds].append(spk)
    return [f for f in folds if f]


def _word_hash_group(word: str, seed: int) -> int:
    return hashlib.sha256(f"{seed}|{word}".encode("utf-8")).digest()[0] & 1


def summarize_human_physical_onset_vs_coda(data: dict[str, np.ndarray]) -> dict[str, Any]:
    """Measure qualitative acoustic difference in real humans for legal stop+/l/ onset vs stop#/l/ coda."""
    out: dict[str, Any] = {}
    for st_ipa in ("p", "b", "k", "ɡ"):
        m_on_init = (data["stop_ipa"] == st_ipa) & (data["ctx"] == "onset_cluster_l_init")
        m_on_all = (data["stop_ipa"] == st_ipa) & np.isin(data["ctx"], ["onset_cluster_l_init", "onset_cluster_l_med"])
        m_cd = (data["stop_ipa"] == st_ipa) & (data["ctx"] == "true_coda_pre_l")

        def _stats(m: np.ndarray) -> dict[str, Any]:
            if not np.any(m):
                return {"n": 0}
            return {
                "n_tokens": int(np.sum(m)),
                "n_words": int(len(set(data["word_pair"][m].tolist()))),
                "n_speakers": int(len(set(data["speaker"][m].tolist()))),
                "dur_ms_mean": round(float(np.mean(data["dur_ms"][m])), 1),
                "burst_hf_jump_db_mean": round(float(np.mean(data["burst_hf_jump_db"][m])), 2),
                "st_voi_mean": round(float(np.mean(data["st_voi"][m])), 4),
                "l_on_voi_mean": round(float(np.mean(data["nx_on_voi"][m])), 4),
                "l_on_bap02_mean": round(float(np.mean(data["nx_on_bap02"][m])), 4),
                "cep_jump_mean": round(float(np.mean(data["cep_jump"][m])), 3),
                "clos_db_step_mean": round(float(np.mean(data["clos_db_step"][m])), 2),
            }

        out[st_ipa] = {
            "onset_l_init": _stats(m_on_init),
            "onset_l_all": _stats(m_on_all),
            "true_coda_pre_l": _stats(m_cd),
        }
    return out


def run_cv_experiment(
    data: dict[str, np.ndarray],
    *,
    include_word_flags: bool,
    speaker_subset_mask: np.ndarray | None = None,
    tag: str = "all_speakers",
) -> dict[str, Any]:
    keep_mask = np.ones(len(data["speaker"]), dtype=bool) if speaker_subset_mask is None else speaker_subset_mask
    sub = {k: v[keep_mask] for k, v in data.items()}
    X_all = _build_design_matrix(sub, include_word_flags=include_word_flags)
    speakers = sorted({str(s) for s in sub["speaker"]})
    folds = _deterministic_speaker_folds(speakers, n_folds=min(6, len(speakers)))

    n_tok = len(sub["speaker"])
    ctx_arr = sub["ctx"]
    is_legal_onset = np.isin(ctx_arr, list(LEGAL_ONSET_CTXS))

    delta_results: dict[str, Any] = {}
    for d_idx, dlt_fr in enumerate(DELTAS_FR):
        dlt_ms = int(dlt_fr * 5)
        y_cep = sub["trans_cep_sn"][:, d_idx, :, 1:24].astype(np.float64)
        y_vp = sub["trans_vp"][:, d_idx, :].astype(np.float64)
        y_bap = sub["trans_bap"][:, d_idx, :, :].astype(np.float64)
        n_frames_win = y_cep.shape[1]
        d_cep_flat = n_frames_win * 23
        d_vp_flat = n_frames_win
        d_bap_flat = n_frames_win * N_BAP
        Y_flat = np.concatenate([
            y_cep.reshape(n_tok, d_cep_flat),
            y_vp.reshape(n_tok, d_vp_flat),
            y_bap.reshape(n_tok, d_bap_flat),
        ], axis=1)

        pred_shared = np.zeros_like(Y_flat)
        pred_ctx = np.zeros_like(Y_flat)
        pred_rand = np.zeros((N_RANDOM_SEEDS, *Y_flat.shape), dtype=np.float64)
        mean_shared = np.zeros_like(Y_flat)
        mean_ctx = np.zeros_like(Y_flat)
        evaluated = np.zeros(n_tok, dtype=bool)

        for test_spks in folds:
            is_test = np.isin(sub["speaker"], test_spks)
            if not np.any(is_test):
                continue
            test_words_self = set(sub["word_self"][is_test].tolist())
            test_words_pair = set(sub["word_pair"][is_test].tolist())
            word_overlap = (
                np.isin(sub["word_self"], list(test_words_self))
                | np.isin(sub["word_pair"], list(test_words_pair))
            )
            is_train = (~is_test) & (~word_overlap)
            evaluated |= is_test

            for st_ipa in STOP_IPAS:
                tr_st = is_train & (sub["stop_ipa"] == st_ipa)
                te_st = is_test & (sub["stop_ipa"] == st_ipa)
                if not np.any(te_st) or np.sum(tr_st) < 5:
                    continue

                W_sh = _fit_ridge(X_all[tr_st], Y_flat[tr_st])
                pred_shared[te_st] = X_all[te_st] @ W_sh
                mean_shared[te_st] = np.mean(Y_flat[tr_st], axis=0, keepdims=True)

                tr_on = tr_st & is_legal_onset
                tr_cd = tr_st & (~is_legal_onset)
                te_on = te_st & is_legal_onset
                te_cd = te_st & (~is_legal_onset)
                W_on = _fit_ridge(X_all[tr_on], Y_flat[tr_on]) if np.sum(tr_on) >= 5 else W_sh
                W_cd = _fit_ridge(X_all[tr_cd], Y_flat[tr_cd]) if np.sum(tr_cd) >= 5 else W_sh
                if np.any(te_on):
                    pred_ctx[te_on] = X_all[te_on] @ W_on
                    mean_ctx[te_on] = np.mean(Y_flat[tr_on], axis=0, keepdims=True) if np.sum(tr_on) >= 1 else mean_shared[te_on]
                if np.any(te_cd):
                    pred_ctx[te_cd] = X_all[te_cd] @ W_cd
                    mean_ctx[te_cd] = np.mean(Y_flat[tr_cd], axis=0, keepdims=True) if np.sum(tr_cd) >= 1 else mean_shared[te_cd]

                p_on_ratio = float(np.sum(tr_on)) / float(max(1, np.sum(tr_st)))
                tr_words_u = sorted({str(w) for w in sub["word_pair"][tr_st]})
                te_words_st = [str(w) for w in sub["word_pair"][te_st]]
                tr_wp = sub["word_pair"][tr_st]
                for r_seed in range(N_RANDOM_SEEDS):
                    rng_r = np.random.default_rng(10000 + r_seed * 97 + ord(st_ipa[0]))
                    perm = list(tr_words_u)
                    rng_r.shuffle(perm)
                    g0_words: set[str] = set()
                    acc_tok = 0
                    target_tok = int(round(p_on_ratio * int(np.sum(tr_st))))
                    for w in perm:
                        g0_words.add(w)
                        acc_tok += int(np.sum(tr_wp == w))
                        if acc_tok >= target_tok:
                            break
                    in_g0_tr = np.isin(tr_wp, list(g0_words))
                    tr_r0 = tr_st.copy()
                    tr_r1 = tr_st.copy()
                    tr_r0[tr_st] = in_g0_tr
                    tr_r1[tr_st] = ~in_g0_tr
                    W_r0 = _fit_ridge(X_all[tr_r0], Y_flat[tr_r0]) if np.sum(tr_r0) >= 5 else W_sh
                    W_r1 = _fit_ridge(X_all[tr_r1], Y_flat[tr_r1]) if np.sum(tr_r1) >= 5 else W_sh

                    te_grp0 = np.array([_word_hash_group(w, r_seed) == 0 for w in te_words_st], dtype=bool)
                    te_idx = np.flatnonzero(te_st)
                    if np.any(te_grp0):
                        idx0 = te_idx[te_grp0]
                        pred_rand[r_seed, idx0] = X_all[idx0] @ W_r0
                    if np.any(~te_grp0):
                        idx1 = te_idx[~te_grp0]
                        pred_rand[r_seed, idx1] = X_all[idx1] @ W_r1

        def _unpack_err(P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            pc = P[:, :d_cep_flat].reshape(n_tok, n_frames_win, 23)
            pv = P[:, d_cep_flat : d_cep_flat + d_vp_flat]
            pb = P[:, d_cep_flat + d_vp_flat :].reshape(n_tok, n_frames_win, N_BAP)
            ec = np.sqrt(np.mean((y_cep - pc) ** 2, axis=(1, 2)))
            ev = np.mean(np.abs(y_vp - np.clip(pv, 0.0, 1.0)), axis=1)
            eb = np.sqrt(np.mean((y_bap - np.clip(pb, 0.0, 1.0)) ** 2, axis=(1, 2)))
            return ec, ev, eb

        ec_sh, ev_sh, eb_sh = _unpack_err(pred_shared)
        ec_ct, ev_ct, eb_ct = _unpack_err(pred_ctx)
        ec_msh, _, _ = _unpack_err(mean_shared)
        ec_mct, _, _ = _unpack_err(mean_ctx)
        rd_unpack = [_unpack_err(pred_rand[r]) for r in range(N_RANDOM_SEEDS)]
        ec_rd = np.mean(np.stack([x[0] for x in rd_unpack], axis=0), axis=0)
        ev_rd = np.mean(np.stack([x[1] for x in rd_unpack], axis=0), axis=0)
        eb_rd = np.mean(np.stack([x[2] for x in rd_unpack], axis=0), axis=0)

        def _summarize_subset(mask: np.ndarray, include_by_stop: bool = True) -> dict[str, Any]:
            m = evaluated & mask & np.isfinite(ec_sh) & (ec_sh > 0.0)
            cnt = int(np.sum(m))
            if cnt == 0:
                return {"n_tokens": 0}
            cl = sub["word_pair"][m]
            d_sh, lo_sh, hi_sh = _paired_bootstrap_ci(ec_ct[m] - ec_sh[m], cl)
            d_rd, lo_rd, hi_rd = _paired_bootstrap_ci(ec_ct[m] - ec_rd[m], cl)
            v_sh, vlo_sh, vhi_sh = _paired_bootstrap_ci(ev_ct[m] - ev_sh[m], cl)
            v_rd, vlo_rd, vhi_rd = _paired_bootstrap_ci(ev_ct[m] - ev_rd[m], cl)
            b_sh, blo_sh, bhi_sh = _paired_bootstrap_ci(eb_ct[m] - eb_sh[m], cl)
            b_rd, blo_rd, bhi_rd = _paired_bootstrap_ci(eb_ct[m] - eb_rd[m], cl)

            out: dict[str, Any] = {
                "n_tokens": cnt,
                "n_words": int(len(set(cl.tolist()))),
                "n_speakers": int(len(set(sub["speaker"][m].tolist()))),
                "cep_rmse": {
                    "shared_coda": round(float(np.mean(ec_sh[m])), 5),
                    "true_context": round(float(np.mean(ec_ct[m])), 5),
                    "random_split": round(float(np.mean(ec_rd[m])), 5),
                    "proto_only_shared": round(float(np.mean(ec_msh[m])), 5),
                    "proto_only_true_ctx": round(float(np.mean(ec_mct[m])), 5),
                    "delta_vs_shared": [round(d_sh, 5), round(lo_sh, 5), round(hi_sh, 5)],
                    "delta_vs_random": [round(d_rd, 5), round(lo_rd, 5), round(hi_rd, 5)],
                },
                "vp_mae": {
                    "shared_coda": round(float(np.mean(ev_sh[m])), 5),
                    "true_context": round(float(np.mean(ev_ct[m])), 5),
                    "random_split": round(float(np.mean(ev_rd[m])), 5),
                    "delta_vs_shared": [round(v_sh, 5), round(vlo_sh, 5), round(vhi_sh, 5)],
                    "delta_vs_random": [round(v_rd, 5), round(vlo_rd, 5), round(vhi_rd, 5)],
                },
                "bap_rmse": {
                    "shared_coda": round(float(np.mean(eb_sh[m])), 5),
                    "true_context": round(float(np.mean(eb_ct[m])), 5),
                    "random_split": round(float(np.mean(eb_rd[m])), 5),
                    "delta_vs_shared": [round(b_sh, 5), round(blo_sh, 5), round(bhi_sh, 5)],
                    "delta_vs_random": [round(b_rd, 5), round(blo_rd, 5), round(bhi_rd, 5)],
                },
            }
            if include_by_stop:
                per_st = {}
                for st_ipa in STOP_IPAS:
                    ms = m & (sub["stop_ipa"] == st_ipa)
                    if np.any(ms):
                        per_st[st_ipa] = _summarize_subset(ms, include_by_stop=False)
                out["by_stop"] = per_st
            return out

        # Legal stop+/l/ slices (ONLY p, b, k, g can form legal onset clusters!)
        m_l_on_init = ctx_arr == "onset_cluster_l_init"
        m_l_on_all = np.isin(ctx_arr, ["onset_cluster_l_init", "onset_cluster_l_med"])
        m_l_coda_legal_st = (ctx_arr == "true_coda_pre_l") & np.isin(sub["stop_ipa"], list(LEGAL_ONSET_L))
        m_l_legal_all = m_l_on_all | m_l_coda_legal_st
        m_l_prev_v = m_l_legal_all & sub["prev_is_vowel"]

        m1_suff_stops = []
        m1_gaps: dict[str, str] = {}
        for st_ipa in sorted(LEGAL_ONSET_L):
            mon = evaluated & (sub["stop_ipa"] == st_ipa) & m_l_on_all
            mcd = evaluated & (sub["stop_ipa"] == st_ipa) & m_l_coda_legal_st
            on_spk, on_w, on_n = len(set(sub["speaker"][mon].tolist())), len(set(sub["word_pair"][mon].tolist())), int(np.sum(mon))
            cd_spk, cd_w, cd_n = len(set(sub["speaker"][mcd].tolist())), len(set(sub["word_pair"][mcd].tolist())), int(np.sum(mcd))
            if (on_spk >= MIN_SPK_SUFF and on_w >= MIN_WORDS_SUFF and on_n >= MIN_TOKS_SUFF) and (
                cd_spk >= MIN_SPK_SUFF and cd_w >= MIN_WORDS_SUFF and cd_n >= MIN_TOKS_SUFF
            ):
                m1_suff_stops.append(st_ipa)
            else:
                m1_gaps[st_ipa] = f"样本不足: onset({on_n}t/{on_w}w/{on_spk}spk) vs coda_pre_l({cd_n}t/{cd_w}w/{cd_spk}spk)"

        # Approximant slices (matched legal onset clusters vs true_coda_pre_l/approx)
        m2_onset = is_legal_onset
        m2_coda = np.isin(ctx_arr, ["true_coda_pre_l", "true_coda_pre_approx"])
        m2_all = m2_onset | m2_coda
        m2_suff_stops = []
        m2_gaps: dict[str, str] = {}
        for st_ipa in STOP_IPAS:
            mon = evaluated & (sub["stop_ipa"] == st_ipa) & m2_onset
            mcd = evaluated & (sub["stop_ipa"] == st_ipa) & m2_coda
            on_spk, on_w, on_n = len(set(sub["speaker"][mon].tolist())), len(set(sub["word_pair"][mon].tolist())), int(np.sum(mon))
            cd_spk, cd_w, cd_n = len(set(sub["speaker"][mcd].tolist())), len(set(sub["word_pair"][mcd].tolist())), int(np.sum(mcd))
            if (on_spk >= MIN_SPK_SUFF and on_w >= MIN_WORDS_SUFF and on_n >= MIN_TOKS_SUFF) and (
                cd_spk >= MIN_SPK_SUFF and cd_w >= MIN_WORDS_SUFF and cd_n >= MIN_TOKS_SUFF
            ):
                m2_suff_stops.append(st_ipa)
            else:
                m2_gaps[st_ipa] = f"样本不足: onset({on_n}t/{on_w}w/{on_spk}spk) vs coda_pre_approx({cd_n}t/{cd_w}w/{cd_spk}spk)"

        m3_normal = ctx_arr == "true_coda_normal"

        delta_results[f"shift_{dlt_ms:+d}ms"] = {
            "shift_ms": dlt_ms,
            "m1_legal_l_sufficient_stops": m1_suff_stops,
            "m1_legal_l_sample_gaps": m1_gaps,
            "m2_approx_sufficient_stops": m2_suff_stops,
            "m2_approx_sample_gaps": m2_gaps,
            "M1_legal_l_onset_init": _summarize_subset(m_l_on_init),
            "M1_legal_l_onset_all": _summarize_subset(m_l_on_all),
            "M1_legal_l_coda_pre_l": _summarize_subset(m_l_coda_legal_st),
            "M1_legal_l_sufficient": _summarize_subset(m_l_legal_all & np.isin(sub["stop_ipa"], m1_suff_stops)) if m1_suff_stops else {"n_tokens": 0},
            "M1_legal_l_prev_vowel": _summarize_subset(m_l_prev_v),
            "M2_legal_approx_onset": _summarize_subset(m2_onset),
            "M2_legal_approx_coda": _summarize_subset(m2_coda),
            "M2_legal_approx_sufficient": _summarize_subset(m2_all & np.isin(sub["stop_ipa"], m2_suff_stops)) if m2_suff_stops else {"n_tokens": 0},
            "M2_legal_approx_all": _summarize_subset(m2_all),
            "M3_true_coda_normal": _summarize_subset(m3_normal),
        }

    s0 = delta_results["shift_+0ms"]
    sm = delta_results["shift_-10ms"]
    sp = delta_results["shift_+10ms"]

    def _gate_on_slice(slice_key: str) -> dict[str, Any]:
        c0 = s0[slice_key]
        cm = sm[slice_key]
        cp = sp[slice_key]
        if c0.get("n_tokens", 0) == 0:
            return {"pass": False, "reason": "empty_or_insufficient_slice"}
        d0_sh = c0["cep_rmse"]["delta_vs_shared"]
        d0_rd = c0["cep_rmse"]["delta_vs_random"]
        dm_sh = cm["cep_rmse"]["delta_vs_shared"]
        dm_rd = cm["cep_rmse"]["delta_vs_random"]
        dp_sh = cp["cep_rmse"]["delta_vs_shared"]
        dp_rd = cp["cep_rmse"]["delta_vs_random"]
        sig_0 = (d0_sh[2] < 0.0) and (d0_rd[2] < 0.0)
        dir_all_shifts = all(x[0] < 0.0 for x in (d0_sh, d0_rd, dm_sh, dm_rd, dp_sh, dp_rd))
        return {
            "pass": bool(sig_0 and dir_all_shifts),
            "sig_0ms_ci_below_zero": sig_0,
            "direction_consistent_pm10ms": dir_all_shifts,
            "delta_vs_shared_shifts": [dm_sh[0], d0_sh[0], dp_sh[0]],
            "delta_vs_random_shifts": [dm_rd[0], d0_rd[0], dp_rd[0]],
        }

    m3_c0 = s0["M3_true_coda_normal"]
    m3_no_reg = True
    if m3_c0.get("n_tokens", 0) > 0:
        m3_d_sh = m3_c0["cep_rmse"]["delta_vs_shared"]
        m3_no_reg = not (m3_d_sh[1] > 0.0)

    return {
        "cohort": tag,
        "include_word_flags": include_word_flags,
        "n_speakers": len(speakers),
        "speakers": speakers,
        "n_total_tokens": n_tok,
        "n_evaluated_tokens": int(np.sum(evaluated)),
        "shifts": delta_results,
        "gates": {
            "M1_legal_l_onset_init": _gate_on_slice("M1_legal_l_onset_init"),
            "M1_legal_l_sufficient": _gate_on_slice("M1_legal_l_sufficient"),
            "M2_legal_approx_sufficient": _gate_on_slice("M2_legal_approx_sufficient"),
            "M2_legal_approx_all": _gate_on_slice("M2_legal_approx_all"),
            "M3_true_coda_normal_non_regression": m3_no_reg,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3 real-human English stop-transition evaluation.")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    data = build_or_load_cache(rebuild=bool(args.rebuild_cache), workers=int(args.workers))
    phys = summarize_human_physical_onset_vs_coda(data)

    us_mask = np.isin(data["speaker"], list(US_ENGLISH_SPEAKERS))
    runs = {
        "all_18_X_base": run_cv_experiment(data, include_word_flags=False, speaker_subset_mask=None, tag="all_18_X_base"),
        "all_18_X_with_wpos": run_cv_experiment(data, include_word_flags=True, speaker_subset_mask=None, tag="all_18_X_with_wpos"),
        "us_13_X_base": run_cv_experiment(data, include_word_flags=False, speaker_subset_mask=us_mask, tag="us_13_X_base"),
        "us_13_X_with_wpos": run_cv_experiment(data, include_word_flags=True, speaker_subset_mask=us_mask, tag="us_13_X_with_wpos"),
    }

    payload = {
        "script": "tools/en_transition_exp/step3_human_stats.py",
        "cache_npz": str(CACHE_NPZ),
        "design": {
            "boundary_shifts_ms": [int(d * 5) for d in DELTAS_FR],
            "window_ms": [-WIN_PRE * 5, WIN_POST * 5],
            "ridge_alpha": RIDGE_ALPHA,
            "random_split_seeds": N_RANDOM_SEEDS,
            "bootstrap_resamples": N_BOOT,
            "legal_onset_l": sorted(LEGAL_ONSET_L),
            "sufficiency_minima": {
                "min_speakers": MIN_SPK_SUFF,
                "min_words": MIN_WORDS_SUFF,
                "min_tokens": MIN_TOKS_SUFF,
            },
        },
        "human_physical_stop_l_comparison": phys,
        "cv_runs": runs,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== STEP 3B: REAL-HUMAN PHYSICAL COMPARISON (LEGAL p/b/k/g + /l/) ===")
    for st_ipa, blk in phys.items():
        on_i = blk["onset_l_init"]
        cd = blk["true_coda_pre_l"]
        print(
            f"  /{st_ipa}/: onset_init(n={on_i.get('n_tokens',0)}, w={on_i.get('n_words',0)}, spk={on_i.get('n_speakers',0)})"
            f" dur={on_i.get('dur_ms_mean')}ms burst={on_i.get('burst_hf_jump_db_mean')}dB l_voi={on_i.get('l_on_voi_mean')} l_bap={on_i.get('l_on_bap02_mean')}"
            f" | coda_pre_l(n={cd.get('n_tokens',0)}, w={cd.get('n_words',0)}, spk={cd.get('n_speakers',0)})"
            f" dur={cd.get('dur_ms_mean')}ms burst={cd.get('burst_hf_jump_db_mean')}dB l_voi={cd.get('l_on_voi_mean')} l_bap={cd.get('l_on_bap02_mean')}"
        )

    for rname in ("all_18_X_base", "all_18_X_with_wpos", "us_13_X_with_wpos"):
        res = runs[rname]
        s0 = res["shifts"]["shift_+0ms"]
        print(f"\n--- {rname} (tokens={res['n_total_tokens']}, spk={res['n_speakers']}) ---")
        print(f"  M1 sufficient legal stop+/l/ stops: {s0['m1_legal_l_sufficient_stops']} | gaps: {s0['m1_legal_l_sample_gaps']}")
        print(f"  M2 sufficient approx stops:        {s0['m2_approx_sufficient_stops']} | gaps: {s0['m2_approx_sample_gaps']}")
        for sk in ("M1_legal_l_onset_init", "M1_legal_l_sufficient", "M1_legal_l_coda_pre_l", "M2_legal_approx_sufficient", "M3_true_coda_normal"):
            row = s0[sk]
            if row.get("n_tokens", 0) == 0:
                print(f"  {sk}: EMPTY / INSUFFICIENT")
                continue
            c = row["cep_rmse"]
            print(
                f"  {sk} (n={row['n_tokens']}, w={row['n_words']}, spk={row['n_speakers']}): "
                f"sh={c['shared_coda']:.4f} ctx={c['true_context']:.4f} rd={c['random_split']:.4f} "
                f"| d_sh={c['delta_vs_shared']} d_rd={c['delta_vs_random']} "
                f"| proto(sh={c['proto_only_shared']:.4f} ctx={c['proto_only_true_ctx']:.4f})"
            )
        print("  Gates:")
        for gk, gval in res["gates"].items():
            print(f"    {gk}: {gval}")
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
