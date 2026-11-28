"""Build a 0-ML, strictly speaker- & text-disjoint US English multi-donor eigenvoice basis.

Uses LJSpeech (`en_stage10_train_tokens.pkl` + `en_source_profile.json`) plus 6 disjoint
North-American CMU ARCTIC donors (`aew, jmk, rxr, lnh, ljm, eey`) strictly outside
test speakers (`bdl, rms, clb, slt`) and strictly excluding `a0001..a0400` and all
standard evaluation texts. Saves `en_donor_basis.npz` (`allow_pickle=False`) and summary JSON.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import pickle
import re
import sys
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from scipy.fft import rfftfreq

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import EXP_DIR, HOP, N_BAP, N_BINS, N_CEP, N_FFT, SR  # noqa: E402
from exp_20_pybot_larynx.arbiter import NEPER_TO_DB  # noqa: E402
from exp_20_pybot_larynx.clone.lsf_ops import (  # noqa: E402
    env_to_lpc,
    lpc_to_log_env,
    lpc_to_lsf_fast,
)
from exp_20_pybot_larynx.clone.profile import (  # noqa: E402
    decode_manifold_codebook_with_format_b64,
    extract_clone_profile,
    load_en_source_profile,
    log_env_to_mel_dct,
)
from exp_20_pybot_larynx.clone.verify_studio_pairs import evaluation_sets  # noqa: E402
from exp_20_pybot_larynx.crossling.align_en_stage10 import (  # noqa: E402
    TRAIN_TOKENS_PATH,
    _extract_utt_tokens,
    _worker_init,
)
from exp_20_pybot_larynx.crossling.en_articulation import resolve_en_allophone  # noqa: E402
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2  # noqa: E402
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import N_EN_BINS, normalize_stress  # noqa: E402
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env  # noqa: E402
from exp_v6_vocoder import vocoder as v6_voc  # noqa: E402
from exp_v8_clarity import en_utau_bank as v8_en  # noqa: E402
from exp_v8_data.fetch_corpus import decode_audio_bytes_to_24k  # noqa: E402
from exp_v9_timbre_v3.eq_decoupler import normalize_env_shared_band  # noqa: E402
from exp_v11_align_gmm.gmm_hmm_aligner import (  # noqa: E402
    _train_and_align_gmm,
    _trim_utterance_active,
)

FORBIDDEN_SPEAKERS = frozenset({"bdl", "rms", "clb", "slt"})
DONOR_ARCTIC_SPEAKERS: tuple[str, ...] = ("aew", "jmk", "rxr", "lnh", "ljm", "eey")
DEFAULT_ARCTIC_CACHE = (
    Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    / "datasets--MikhailT--cmu-arctic"
    / "snapshots"
)
OUT_BASIS_PATH = EXP_DIR / "crossling" / "en_donor_basis.npz"
OUT_SUMMARY_PATH = EXP_DIR / "crossling" / "en_donor_basis_summary.json"


def _norm_text(t: str) -> str:
    return re.sub(r"[^a-z]+", " ", str(t).lower()).strip()


def _rms_norm_20(x: np.ndarray, target_dbfs: float = -20.0) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).ravel()
    if arr.size == 0:
        return arr
    pk = float(np.max(np.abs(arr)))
    act = arr[np.abs(arr) > 0.02 * pk] if pk > 1e-6 else arr
    rms = float(np.sqrt(np.mean(act * act))) if act.size > 0 else float(np.sqrt(np.mean(arr * arr)))
    if rms <= 1e-9:
        return arr
    target_rms = 10.0 ** (target_dbfs / 20.0)
    y = arr * (target_rms / rms)
    m = float(np.max(np.abs(y)))
    if m > 0.96:
        y = y * (0.96 / m)
    return y


def _worker_analyze_bytes(task: tuple[str, str, bytes, str]) -> dict[str, Any]:
    """Decode audio bytes and extract Stage 10 TrueHarmEnv features & plan_en_v2 phones."""
    _worker_init()
    from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env

    uid, spk, raw_bytes, text = task
    x, file_sr = decode_audio_bytes_to_24k(raw_bytes)
    if file_sr != SR:
        raise ValueError(f"Expected {SR} Hz, got {file_sr} for {uid}")
    x = _rms_norm_20(x, target_dbfs=-20.0)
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

    plan = plan_en_v2(text)
    phones_plan = list(plan.get("phones") or [])
    ipas = [str(p["ipa"]) for p in phones_plan]

    v_mask = voiced & (f0_hz > 50.0)
    if np.any(v_mask):
        utt_log_ref = float(np.median(np.mean(log_env[v_mask, 1:257], axis=1)))
        utt_f0_med = float(np.median(f0_hz[v_mask]))
        utt_voiced_db = float(np.mean(np.mean(log_env[v_mask], axis=1) * NEPER_TO_DB))
    else:
        utt_log_ref = 0.0
        utt_f0_med = 150.0
        utt_voiced_db = -35.0

    return {
        "id": uid,
        "speaker": spk,
        "wav_path": uid,
        "text": text,
        "clean_text": str(plan.get("text", text)),
        "is_question": bool(plan.get("is_question", False)),
        "trim_s0": int(s0 + cs),
        "trim_s1": int(s0 + ce),
        "wav": xa_t.astype(np.float32),
        "feats": feats,
        "bap6": bap6.astype(np.float16),
        "utt_log_ref": utt_log_ref,
        "utt_f0_med": utt_f0_med,
        "utt_voiced_db": utt_voiced_db,
        "ipas": ipas,
        "plan_words": list(plan.get("words") or []),
        "plan_phones": phones_plan,
    }


def _collect_disjoint_arctic_tasks(
    cache_dir: Path,
    spk: str,
    eval_texts: set[str],
    *,
    max_utts: int = 350,
) -> list[tuple[str, str, bytes, str]]:
    if spk in FORBIDDEN_SPEAKERS:
        raise AssertionError(f"Forbidden held-out speaker {spk!r} requested as donor!")
    shards = sorted(cache_dir.rglob(f"{spk}-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"Missing ARCTIC parquet shard for donor {spk!r} under {cache_dir}")
    pf = pq.ParquetFile(shards[0])
    meta = pf.read(columns=["file", "text"]).to_pylist()
    keep_rows: list[tuple[str, int, str]] = []
    for idx, row in enumerate(meta):
        stem = Path(row["file"]).stem.rsplit("-", 1)[-1]
        if stem.startswith("a") and stem[1:].isdigit() and int(stem[1:]) <= 400:
            continue
        txt = str(row["text"])
        if _norm_text(txt) in eval_texts:
            continue
        keep_rows.append((stem, idx, txt))
    keep_rows.sort(key=lambda x: x[0])
    chosen = keep_rows[:max_utts]
    wanted = {idx: (stem, txt) for stem, idx, txt in chosen}

    tasks: list[tuple[str, str, bytes, str]] = []
    start = 0
    for batch in pf.iter_batches(batch_size=64, columns=["audio"]):
        col = batch.column(0)
        for j in range(len(batch)):
            gi = start + j
            if gi in wanted:
                stem, txt = wanted[gi]
                raw_b = col[j].as_py()["bytes"]
                tasks.append((f"{spk}_{stem}", spk, raw_b, txt))
        start += len(batch)
        if len(tasks) == len(wanted):
            break
    tasks.sort(key=lambda t: t[0])
    return tasks


def _token_keys(tok: dict[str, Any]) -> tuple[str, str, str]:
    ipa = str(tok.get("ipa", "ə"))
    allo = str(tok.get("allophone") or resolve_en_allophone(
        ipa,
        is_coda=bool(tok.get("next_ipa", "SIL") == "SIL" or tok.get("is_word_final", False)),
    ))
    stress = normalize_stress(tok.get("stress"), allo)
    return f"{allo}|s{stress}", allo, ipa


def _pad_codebook_24(arr: np.ndarray) -> np.ndarray:
    if len(arr) == 0:
        raise ValueError("Empty donor codebook")
    if len(arr) == 24:
        return arr
    idx = np.linspace(0, len(arr) - 1, 24, dtype=int)
    return arr[idx]


def run_build(
    *,
    cache_dir: Path = DEFAULT_ARCTIC_CACHE,
    out_basis_path: Path = OUT_BASIS_PATH,
    out_summary_path: Path = OUT_SUMMARY_PATH,
    max_utts_per_donor: int = 350,
    workers: int = 12,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    for spk in DONOR_ARCTIC_SPEAKERS:
        assert spk not in FORBIDDEN_SPEAKERS

    eval_texts = {
        _norm_text(r.text)
        for lang, _spk, pr, tg in evaluation_sets(False)
        if lang == "en"
        for r in (pr + tg)
    }

    # 1. Load Donor #0 (LJSpeech) from existing Stage 10 train tokens & profile
    print("[DonorBasis] Loading LJSpeech Stage 10 train tokens...", flush=True)
    with open(TRAIN_TOKENS_PATH, "rb") as f:
        ljs_data = pickle.load(f)
    ljs_tokens: list[dict[str, Any]] = list(ljs_data["tokens"])
    en_src_prof = load_en_source_profile()
    assert en_src_prof is not None, "en_source_profile.json must exist before building donor basis"

    # Collect phone keys that have >= 10 tokens in LJSpeech (covering full, allophone backoff & base IPA)
    key_tokens_by_donor: list[dict[str, list[dict[str, Any]]]] = [defaultdict(list) for _ in range(1 + len(DONOR_ARCTIC_SPEAKERS))]
    key_vp_ljs: dict[str, list[float]] = defaultdict(list)
    for tok in ljs_tokens:
        k_full, k_allo, k_base = _token_keys(tok)
        vp_med = float(np.median(tok["vp_5"]))
        for k in dict.fromkeys((k_full, k_allo, k_base)):
            key_tokens_by_donor[0][k].append(tok)
            key_vp_ljs[k].append(vp_med)

    phone_keys = sorted(k for k, toks in key_tokens_by_donor[0].items() if len(toks) >= 10)
    is_voiced_key = np.array([float(np.median(key_vp_ljs[k])) >= 0.45 for k in phone_keys], dtype=bool)
    key_to_idx = {k: i for i, k in enumerate(phone_keys)}
    n_keys = len(phone_keys)
    print(f"[DonorBasis] Unified Stage-10 phone keys={n_keys} (voiced={int(np.sum(is_voiced_key))}, unvoiced={int(n_keys - np.sum(is_voiced_key))})", flush=True)

    # 2. Prepare Donor #0 speaker metadata
    ljs_cb_v, ljs_cb_b, _, _, ljs_ismel = decode_manifold_codebook_with_format_b64(en_src_prof.source_codebook_b64)
    assert ljs_ismel and len(ljs_cb_v) >= 8
    ljs_ph = en_src_prof.reconstruct_coherent_phasor(n_fft=N_FFT, sr=SR)

    donor_names = ["ljspeech", *DONOR_ARCTIC_SPEAKERS]
    n_donors = len(donor_names)
    donor_is_wideband = np.array([True] + [False] * len(DONOR_ARCTIC_SPEAKERS), dtype=bool)
    donor_f0 = np.zeros(n_donors, dtype=np.float64)
    donor_f14 = np.zeros((n_donors, 4), dtype=np.float64)
    donor_env_mel32 = np.zeros((n_donors, 32), dtype=np.float64)
    donor_hnr = np.zeros(n_donors, dtype=np.float64)
    donor_tilt = np.zeros(n_donors, dtype=np.float64)
    donor_bap6 = np.zeros((n_donors, N_BAP), dtype=np.float64)
    donor_uv_rel = np.zeros(n_donors, dtype=np.float64)
    donor_ph32_re = np.zeros((n_donors, 32), dtype=np.float64)
    donor_ph32_im = np.zeros((n_donors, 32), dtype=np.float64)
    donor_cb_v_mel = np.zeros((n_donors, 24, 48), dtype=np.float16)
    donor_cb_v_bap = np.zeros((n_donors, 24, N_BAP), dtype=np.float16)

    donor_f0[0] = float(en_src_prof.f0_median_hz)
    donor_f14[0] = np.asarray(en_src_prof.true_f14_hz, dtype=np.float64)
    donor_env_mel32[0] = np.asarray(en_src_prof.true_env_mel_q32, dtype=np.float64)
    donor_hnr[0] = float(en_src_prof.hnr_median_db)
    donor_tilt[0] = float(en_src_prof.tilt_db_per_oct)
    donor_bap6[0] = np.asarray(en_src_prof.bap6_voiced_median, dtype=np.float64)
    donor_uv_rel[0] = float(en_src_prof.unvoiced_rel_level_np)
    donor_ph32_re[0] = np.asarray(en_src_prof.glottal_phase_re, dtype=np.float64)
    donor_ph32_im[0] = np.asarray(en_src_prof.glottal_phase_im, dtype=np.float64)
    donor_cb_v_mel[0] = _pad_codebook_24(ljs_cb_v).astype(np.float16)
    donor_cb_v_bap[0] = _pad_codebook_24(ljs_cb_b).astype(np.float16)

    donor_stats: dict[str, Any] = {
        "ljspeech": {
            "n_utts": int(ljs_data.get("n_utts", 0)),
            "n_tokens": len(ljs_tokens),
            "f0_hz": round(donor_f0[0], 1),
            "true_f14_hz": [round(float(x), 1) for x in donor_f14[0]],
        }
    }

    # 3. Extract & align the 6 disjoint ARCTIC donors cleanly
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as ex:
        for d_idx, spk in enumerate(DONOR_ARCTIC_SPEAKERS, start=1):
            t_d = time.perf_counter()
            tasks = _collect_disjoint_arctic_tasks(cache_dir, spk, eval_texts, max_utts=max_utts_per_donor)
            recs = list(ex.map(_worker_analyze_bytes, tasks, chunksize=12))
            _gmm, bounds = _train_and_align_gmm(recs, n_em=4, sr=SR, hop=HOP)

            n_tok = 0
            n_ok = 0
            utts_for_prof: list[tuple[float, np.ndarray]] = []
            for rec in recs:
                uid = rec["id"]
                udoc = _extract_utt_tokens(rec, bounds[uid], include_full_frames=False)
                for tok in udoc["phones"]:
                    n_tok += 1
                    if tok["purity_ok"]:
                        n_ok += 1
                    k_full, k_allo, k_base = _token_keys(tok)
                    for k in dict.fromkeys((k_full, k_allo, k_base)):
                        if k in key_to_idx:
                            key_tokens_by_donor[d_idx][k].append(tok)
                dur_s = len(rec["wav"]) / float(SR)
                if 1.8 <= dur_s <= 4.5 and udoc["n_strict_ok"] >= 10:
                    utts_for_prof.append((udoc["n_strict_ok"] / max(1, udoc["n_phones"]), rec["wav"].astype(np.float64)))

            accept = n_ok / max(1, n_tok)
            if accept < 0.70:
                raise AssertionError(f"Donor {spk} alignment acceptance {accept:.3f} < 0.70")
            utts_for_prof.sort(key=lambda x: x[0], reverse=True)
            waves_12 = [w for _, w in utts_for_prof[:12]]
            if len(waves_12) < 6:
                waves_12 = [rec["wav"].astype(np.float64) for rec in recs[:12]]
            d_prof = extract_clone_profile(
                waves_12,
                name=f"DONOR_{spk}",
                profile_id=f"donor_{spk}",
                orig_sr_hint=16000,
                include_codebook=True,
                max_kv=24,
            )
            cb_v, cb_b, _, _, is_mel = decode_manifold_codebook_with_format_b64(d_prof.manifold_codebook_b64)
            assert is_mel and len(cb_v) >= 8

            donor_f0[d_idx] = float(d_prof.f0_median_hz)
            donor_f14[d_idx] = np.asarray(d_prof.true_f14_hz, dtype=np.float64)
            donor_env_mel32[d_idx] = np.asarray(d_prof.true_env_mel_q32, dtype=np.float64)
            donor_hnr[d_idx] = float(d_prof.hnr_median_db)
            donor_tilt[d_idx] = float(d_prof.tilt_db_per_oct)
            donor_bap6[d_idx] = np.asarray(d_prof.bap6_voiced_median, dtype=np.float64)
            donor_uv_rel[d_idx] = float(d_prof.unvoiced_rel_level_np)
            donor_ph32_re[d_idx] = np.asarray(d_prof.glottal_phase_re, dtype=np.float64)
            donor_ph32_im[d_idx] = np.asarray(d_prof.glottal_phase_im, dtype=np.float64)
            donor_cb_v_mel[d_idx] = _pad_codebook_24(cb_v).astype(np.float16)
            donor_cb_v_bap[d_idx] = _pad_codebook_24(cb_b).astype(np.float16)

            cov_ge5 = sum(1 for k in phone_keys if len(key_tokens_by_donor[d_idx].get(k, ())) >= 5)
            donor_stats[spk] = {
                "n_utts": len(recs),
                "n_tokens": n_tok,
                "strict_accept": round(accept, 4),
                "key_cov_ge5": f"{cov_ge5}/{n_keys}",
                "f0_hz": round(donor_f0[d_idx], 1),
                "true_f14_hz": [round(float(x), 1) for x in donor_f14[d_idx]],
                "elapsed_s": round(time.perf_counter() - t_d, 1),
            }
            print(f"[DonorBasis]   {spk}: utts={len(recs)} accept={accept:.3f} f0={donor_f0[d_idx]:.1f}Hz f14={[round(x) for x in donor_f14[d_idx]]} cov={cov_ge5}/{n_keys} ({time.perf_counter()-t_d:.1f}s)", flush=True)

    # 4. Extract vectorized per-donor per-phone 5-bin LSF + Mel-600 residual + BAP prototypes
    freqs = rfftfreq(N_FFT, 1.0 / SR)
    m_uv_norm = (freqs >= 400.0) & (freqs <= 8500.0)
    phone_lsf = np.zeros((n_donors, n_keys, N_EN_BINS, 24), dtype=np.float16)
    phone_res_mel = np.zeros((n_donors, n_keys, N_EN_BINS, 48), dtype=np.float16)
    phone_bap = np.zeros((n_donors, n_keys, N_EN_BINS, N_BAP), dtype=np.float16)
    phone_count = np.zeros((n_donors, n_keys), dtype=np.int32)

    for d_idx in range(n_donors):
        for k_idx, key in enumerate(phone_keys):
            raw_toks = key_tokens_by_donor[d_idx].get(key)
            if not raw_toks:
                continue
            pure = [t for t in raw_toks if t.get("purity_ok")]
            toks = pure if len(pure) >= 5 else raw_toks
            if len(toks) > 400:
                step = len(toks) / 400.0
                toks = [toks[int(i * step)] for i in range(400)]

            phone_count[d_idx, k_idx] = len(raw_toks)
            cep_stack = np.stack([t["cep_5"].astype(np.float64) for t in toks], axis=0)  # (N, 5, 64)
            bap_stack = np.stack([t["bap_5"].astype(np.float64) for t in toks], axis=0)  # (N, 5, 6)
            phone_bap[d_idx, k_idx] = np.median(bap_stack, axis=0).astype(np.float16)

            n_t = len(toks)
            env_flat = cep_to_log_env(cep_stack.reshape(n_t * N_EN_BINS, N_CEP), n_bins=N_BINS)
            if is_voiced_key[k_idx]:
                env_norm = normalize_env_shared_band(env_flat, freqs)
                a_mat, g_vec = env_to_lpc(env_norm, order=24, n_fft=N_FFT)
                lsf_flat = lpc_to_lsf_fast(a_mat)
                res_flat = env_norm - normalize_env_shared_band(lpc_to_log_env(a_mat, g_vec, n_fft=N_FFT), freqs)
                res_mel = log_env_to_mel_dct(res_flat, n_dim=48, sr=SR)
                phone_lsf[d_idx, k_idx] = np.median(lsf_flat.reshape(n_t, N_EN_BINS, 24), axis=0).astype(np.float16)
                phone_res_mel[d_idx, k_idx] = np.median(res_mel.reshape(n_t, N_EN_BINS, 48), axis=0).astype(np.float16)
            else:
                u_norm = env_flat - np.mean(env_flat[:, m_uv_norm], axis=1, keepdims=True)
                u_mel = log_env_to_mel_dct(u_norm, n_dim=48, sr=SR)
                phone_res_mel[d_idx, k_idx] = np.median(u_mel.reshape(n_t, N_EN_BINS, 48), axis=0).astype(np.float16)

    max_klen = max(len(k) for k in phone_keys)
    max_dlen = max(len(n) for n in donor_names)
    out_basis_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_basis_path,
        donor_names=np.array(donor_names, dtype=f"<U{max_dlen}"),
        donor_is_wideband=donor_is_wideband,
        donor_f0_hz=donor_f0,
        donor_f14_hz=donor_f14,
        donor_env_mel32=donor_env_mel32,
        donor_hnr_db=donor_hnr,
        donor_tilt_db_oct=donor_tilt,
        donor_bap6=donor_bap6,
        donor_uv_rel_np=donor_uv_rel,
        donor_coh_phasor32_re=donor_ph32_re,
        donor_coh_phasor32_im=donor_ph32_im,
        donor_cb_v_mel=donor_cb_v_mel,
        donor_cb_v_bap=donor_cb_v_bap,
        phone_keys=np.array(phone_keys, dtype=f"<U{max_klen}"),
        phone_is_voiced=is_voiced_key,
        phone_lsf=phone_lsf,
        phone_res_mel=phone_res_mel,
        phone_bap=phone_bap,
        phone_count=phone_count,
    )
    size_mb = out_basis_path.stat().st_size / (1024.0 * 1024.0)
    summary = {
        "schema": "en_donor_basis_v1",
        "zero_ml_weights": True,
        "allow_pickle_false": True,
        "forbidden_speakers_excluded": sorted(FORBIDDEN_SPEAKERS),
        "basis_size_mb": round(size_mb, 3),
        "n_donors": n_donors,
        "n_phone_keys": n_keys,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "donors": donor_stats,
    }
    out_summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[DonorBasis] Saved {out_basis_path} ({size_mb:.2f} MB) in {summary['elapsed_s']}s", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_ARCTIC_CACHE)
    parser.add_argument("--max-utts", type=int, default=350)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    run_build(cache_dir=args.cache, max_utts_per_donor=args.max_utts, workers=args.workers)
