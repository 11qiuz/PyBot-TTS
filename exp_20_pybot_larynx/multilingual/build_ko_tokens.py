#!/usr/bin/env python3
"""Build KSS TRAIN Korean acoustic token bank via zero-ML 3-state GMM-HMM alignment."""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import io
import json
import math
from pathlib import Path
import pickle
import re
import sys
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from scipy.fft import dct, rfft, rfftfreq
from scipy.signal import resample_poly
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import EXP_DIR, HOP, N_BAP, N_CEP, N_FFT, SR  # noqa: E402
from exp_20_pybot_larynx.clone import extract_clone_profile  # noqa: E402
from exp_20_pybot_larynx.larynx.synth import log_env_to_cep  # noqa: E402
from exp_20_pybot_larynx.multilingual.ko_frontend import (  # noqa: E402
    PROSODY_KO_TABLES_PATH,
    korean_text_to_phones,
)
from exp_20_pybot_larynx.multilingual.schema import lookup_ipa_info  # noqa: E402

CACHE_ROOT = Path(r"D:\ZaWu\PyBotTTS\.cache\ko_corpora")
KO_EVAL_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "ko_v1.json"
DEFAULT_TOKENS_OUT = EXP_DIR / "crossling_data" / "ko_kss_train_tokens.pkl"
DEFAULT_KSS_PROFILE_OUT = EXP_DIR / "multilingual" / "kss_source_profile.json"
N_BINS_M = 5


def _worker_init() -> None:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _build_mel_filterbank(
    sr: int = SR, n_fft: int = N_FFT, n_mels: int = 26, f_lo: float = 80.0, f_hi: float = 7600.0
) -> np.ndarray:
    freqs = rfftfreq(n_fft, 1.0 / sr)
    mels = np.linspace(float(_hz_to_mel(f_lo)), float(_hz_to_mel(f_hi)), n_mels + 2)
    hz_pts = _mel_to_hz(mels)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float64)
    for m in range(n_mels):
        fl, fc, fr = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs >= fl) & (freqs <= fc)
        dn = (freqs > fc) & (freqs <= fr)
        if fc > fl:
            fb[m, up] = (freqs[up] - fl) / (fc - fl)
        if fr > fc:
            fb[m, dn] = (fr - freqs[dn]) / (fr - fc)
    return fb


_MEL_FB = _build_mel_filterbank()
_FREQS = rfftfreq(N_FFT, 1.0 / SR)
_M_LF = (_FREQS >= 80.0) & (_FREQS <= 1000.0)
_M_NAS = (_FREQS >= 120.0) & (_FREQS <= 450.0)
_M_MID = (_FREQS >= 500.0) & (_FREQS <= 2000.0)
_M_HF = (_FREQS >= 2000.0) & (_FREQS <= 7600.0)


def _extract_29d_features(wav: np.ndarray, log_env: np.ndarray, voiced: np.ndarray) -> np.ndarray:
    n_fr = len(log_env)
    win_len = 600
    half = win_len // 2
    win = np.hanning(win_len)
    padded = np.pad(wav.astype(np.float64), (half, half + win_len), mode="constant")
    starts = np.arange(n_fr) * HOP
    idx = starts[:, None] + np.arange(win_len)[None, :]
    frames = padded[idx] * win[None, :]
    spec_pwr = np.abs(rfft(frames, n=N_FFT, axis=1)) ** 2
    mel_e = np.maximum(spec_pwr @ _MEL_FB.T, 1e-12)
    mfcc = dct(np.log(mel_e), type=2, axis=1, norm="ortho")[:, :13]

    c0_rel = (mfcc[:, 0] - np.percentile(mfcc[:, 0], 95)) / 3.5
    c_rest = mfcc[:, 1:13]
    c_rest = (c_rest - np.mean(c_rest, axis=0, keepdims=True)) / np.maximum(np.std(c_rest, axis=0, keepdims=True), 1e-3)
    base13 = np.concatenate([c0_rel[:, None], c_rest], axis=1)
    delta13 = 0.5 * (np.roll(base13, -1, axis=0) - np.roll(base13, 1, axis=0))
    if n_fr > 1:
        delta13[0] = base13[1] - base13[0]
        delta13[-1] = base13[-1] - base13[-2]

    env_pwr = np.exp(2.0 * log_env)

    def _bdb(m: np.ndarray) -> np.ndarray:
        return 10.0 * np.log10(np.maximum(np.mean(env_pwr[:, m], axis=1), 1e-14))

    hf_lf = np.clip((_bdb(_M_HF) - _bdb(_M_LF)) / 8.0, -2.5, 2.5)
    mid_lf = np.clip((_bdb(_M_MID) - _bdb(_M_NAS)) / 8.0, -2.5, 2.5)
    voi = np.where(voiced, 1.5, -1.5)
    return np.concatenate([base13, delta13, voi[:, None], hf_lf[:, None], mid_lf[:, None]], axis=1).astype(np.float32)


def _decode_24k_mono(wav_bytes: bytes) -> np.ndarray:
    x, sr = sf.read(io.BytesIO(wav_bytes), dtype="float64")
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    if int(sr) != SR:
        frac = Fraction(SR, int(sr)).limit_denominator(100)
        x = resample_poly(x, frac.numerator, frac.denominator)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 0.99:
        x = x * (0.99 / peak)
    return np.asarray(x, dtype=np.float64)


def _bin_segment(arr: np.ndarray, n_bins: int = N_BINS_M) -> np.ndarray:
    n = len(arr)
    if n <= 0:
        raise ValueError("Empty segment")
    if n >= n_bins:
        edges = np.linspace(0, n, n_bins + 1, dtype=np.int32)
        return np.stack([np.mean(arr[edges[b] : edges[b + 1]], axis=0) for b in range(n_bins)], axis=0)
    xp = np.linspace(0.0, 1.0, n, dtype=np.float64)
    xq = (np.arange(n_bins, dtype=np.float64) + 0.5) / float(n_bins)
    if arr.ndim == 1:
        return np.interp(xq, xp, arr)
    return np.stack([np.interp(xq, xp, arr[:, d]) for d in range(arr.shape[1])], axis=1)


def _manner_group(key: str) -> str:
    if key == "sil":
        return "sil"
    info = lookup_ipa_info(key)
    if info.manner in ("vowel", "diphthong"):
        return "vowel"
    if info.manner in ("nasal", "liquid", "glide", "tap"):
        return "sonorant"
    if info.voiceless_obstruent and info.manner in ("fricative", "affricate"):
        return "uv_fricative"
    if info.voiceless_obstruent and info.manner == "stop":
        return "uv_stop"
    return "v_obstruent"


def _substate_count(key: str, is_pause: bool = False) -> int:
    if is_pause or key == "sil":
        return 2
    if key.endswith("_coda"):
        return 3  # 15 ms min (prevents pause swallowing on coda stops)
    if key in ("ɾ", "ɦ"):
        return 3
    if key == "h":
        return 4
    mg = _manner_group(key)
    if mg == "uv_stop":
        return 3  # 15 ms min
    if mg in ("sonorant", "v_obstruent"):
        return 5  # 25 ms
    return 6  # 30 ms vowels / fricatives / affricates


def _prior_ms_weight(item: dict[str, Any]) -> float:
    if item.get("is_pause", False):
        return float(item.get("pause_ms", 120.0))
    if item.get("is_coda", False):
        return 56.0
    if item.get("is_vowel", False):
        return 92.0
    mg = _manner_group(str(item["ipa"]))
    if mg == "uv_stop":
        return 75.0
    if mg == "uv_fricative":
        return 92.0
    if mg == "sonorant":
        return 52.0
    return 56.0


class _KoPhoneGMMModel:
    """2-component diagonal GMM per (allophone, state 0..2) with manner-prior shrinkage."""

    def __init__(self, dim: int = 29, var_floor: float = 0.14) -> None:
        self.dim = dim
        self.var_floor = var_floor
        self.params: dict[tuple[str, int], tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def _fit_2gmm_raw(
        self,
        x: np.ndarray,
        prior: tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
        shrink_n: float = 14.0,
    ) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(x)
        mu_all = np.mean(x, axis=0)
        var_all = np.maximum(np.var(x, axis=0), self.var_floor)
        if prior is not None and shrink_n > 0.0:
            lam = n / (n + shrink_n)
            p_mu = prior[0] * prior[2] + prior[1] * prior[4]
            p_var = np.maximum(0.5 * (prior[3] + prior[5]), self.var_floor)
            mu_all = lam * mu_all + (1.0 - lam) * p_mu
            var_all = np.maximum(lam * var_all + (1.0 - lam) * p_var, self.var_floor)
        if n < 24:
            return 0.5, 0.5, mu_all.copy(), var_all.copy(), mu_all.copy(), var_all.copy()

        axis = int(np.argmax(np.var(x, axis=0)))
        med = float(np.median(x[:, axis]))
        m0 = x[:, axis] <= med
        m1 = ~m0
        if int(np.sum(m0)) < 6 or int(np.sum(m1)) < 6:
            return 0.5, 0.5, mu_all.copy(), var_all.copy(), mu_all.copy(), var_all.copy()

        mu0 = np.mean(x[m0], axis=0)
        mu1 = np.mean(x[m1], axis=0)
        var0 = np.maximum(np.var(x[m0], axis=0), self.var_floor)
        var1 = np.maximum(np.var(x[m1], axis=0), self.var_floor)
        w0 = float(np.mean(m0))
        w1 = 1.0 - w0
        if prior is not None and shrink_n > 0.0:
            lam = n / (n + shrink_n)
            p_mu = prior[0] * prior[2] + prior[1] * prior[4]
            p_var = np.maximum(0.5 * (prior[3] + prior[5]), self.var_floor)
            mu0 = lam * mu0 + (1.0 - lam) * p_mu
            mu1 = lam * mu1 + (1.0 - lam) * p_mu
            var0 = np.maximum(lam * var0 + (1.0 - lam) * p_var, self.var_floor)
            var1 = np.maximum(lam * var1 + (1.0 - lam) * p_var, self.var_floor)
        return w0, w1, mu0, var0, mu1, var1

    def fit_from_pools(
        self,
        phone_pools: dict[tuple[str, int], list[np.ndarray]],
        manner_pools: dict[tuple[str, int], list[np.ndarray]],
    ) -> None:
        manner_stats: dict[tuple[str, int], tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for key, chunks in manner_pools.items():
            x = np.concatenate(chunks, axis=0) if chunks else np.zeros((2, self.dim), dtype=np.float64)
            manner_stats[key] = self._fit_2gmm_raw(x, prior=None, shrink_n=0.0)
            self.params[key] = manner_stats[key]

        for ph in {k[0] for k in phone_pools}:
            mg = _manner_group(ph)
            for s in (0, 1, 2):
                prior = manner_stats.get((mg, s))
                chunks = phone_pools.get((ph, s), [])
                if chunks:
                    x = np.concatenate(chunks, axis=0)
                    self.params[(ph, s)] = self._fit_2gmm_raw(x, prior=prior, shrink_n=14.0)
                elif prior is not None:
                    self.params[(ph, s)] = prior

    def score_sequence(self, X: np.ndarray, seq_keys: list[tuple[str, int]]) -> np.ndarray:
        uniq = list(dict.fromkeys(seq_keys))
        k_to_idx = {k: i for i, k in enumerate(uniq)}
        u_n = len(uniq)
        X64 = X.astype(np.float64)
        x2 = X64 * X64

        w0_a = np.empty(u_n)
        w1_a = np.empty(u_n)
        mu0 = np.empty((u_n, self.dim))
        iv0 = np.empty((u_n, self.dim))
        c0 = np.empty(u_n)
        mu1 = np.empty((u_n, self.dim))
        iv1 = np.empty((u_n, self.dim))
        c1 = np.empty(u_n)

        for idx, (ph, s) in enumerate(uniq):
            p = self.params.get((ph, s)) or self.params.get((_manner_group(ph), s))
            if p is None:
                w0, w1, m0, v0, m1, v1 = 0.5, 0.5, np.zeros(self.dim), np.ones(self.dim), np.zeros(self.dim), np.ones(self.dim)
            else:
                w0, w1, m0, v0, m1, v1 = p
            w0_a[idx] = math.log(max(1e-4, w0))
            w1_a[idx] = math.log(max(1e-4, w1))
            mu0[idx] = m0
            iv0[idx] = 1.0 / v0
            c0[idx] = -0.5 * (self.dim * math.log(2.0 * math.pi) + float(np.sum(np.log(v0))))
            mu1[idx] = m1
            iv1[idx] = 1.0 / v1
            c1[idx] = -0.5 * (self.dim * math.log(2.0 * math.pi) + float(np.sum(np.log(v1))))

        lp0 = c0[:, None] - 0.5 * (iv0 @ x2.T - 2.0 * (mu0 * iv0) @ X64.T + np.sum(mu0 * mu0 * iv0, axis=1)[:, None]) + w0_a[:, None]
        lp1 = c1[:, None] - 0.5 * (iv1 @ x2.T - 2.0 * (mu1 * iv1) @ X64.T + np.sum(mu1 * mu1 * iv1, axis=1)[:, None]) + w1_a[:, None]
        hi = np.maximum(lp0, lp1)
        uniq_scores = hi + np.log1p(np.exp(np.minimum(lp0, lp1) - hi))
        return uniq_scores[[k_to_idx[k] for k in seq_keys]]


def _viterbi_bakis(emit: np.ndarray, subcounts: list[int], self_bonus: np.ndarray) -> list[tuple[int, int]]:
    m_states, t_n = emit.shape
    if m_states == 0 or t_n < m_states:
        n_p = len(subcounts)
        edges = np.linspace(0, t_n, n_p + 1).astype(int)
        return [(int(edges[i]), int(max(edges[i] + 1, edges[i + 1]))) for i in range(n_p)]

    stay_pen = -0.35 + self_bonus
    adv_pen = -0.85
    dp_prev = np.full(m_states, -1e15, dtype=np.float64)
    dp_prev[0] = emit[0, 0]
    bp = np.zeros((t_n, m_states), dtype=np.int8)

    for t in range(1, t_n):
        stay_vals = dp_prev + stay_pen
        adv_vals = np.empty(m_states, dtype=np.float64)
        adv_vals[0] = -1e15
        adv_vals[1:] = dp_prev[:-1] + adv_pen
        take_adv = adv_vals > stay_vals
        dp_cur = np.where(take_adv, adv_vals, stay_vals) + emit[:, t]
        bp[t] = take_adv.astype(np.int8)
        dp_prev = dp_cur

    path = np.empty(t_n, dtype=np.int32)
    cur_s = m_states - 1
    for t in range(t_n - 1, -1, -1):
        path[t] = cur_s
        if t > 0 and bp[t, cur_s] == 1:
            cur_s = max(0, cur_s - 1)

    bounds: list[tuple[int, int]] = []
    offset = 0
    for ns in subcounts:
        slo = offset
        shi = offset + ns - 1
        fp = np.where((path >= slo) & (path <= shi))[0]
        if fp.size == 0:
            pe = bounds[-1][1] if bounds else 0
            bounds.append((pe, min(t_n, pe + 1)))
        else:
            bounds.append((int(fp[0]), int(fp[-1]) + 1))
        offset += ns
    return bounds


def _worker_prepare_utt(task: tuple[str, bytes, str]) -> dict[str, Any] | None:
    uid, wav_bytes, synth_text = task
    from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env

    x = _decode_24k_mono(wav_bytes)
    dur_raw = float(len(x)) / float(SR)
    if not (1.5 <= dur_raw <= 12.0):
        return None
    rms_raw = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
    if rms_raw < 0.010:
        return None

    phones = korean_text_to_phones(synth_text)
    if not phones:
        return None
    n_nonpause = sum(1 for p in phones if not p.get("is_pause", False))
    if n_nonpause < 3:
        return None

    log_env_full, f0_full, voiced_full, bap6_full = analyze_true_harmonic_env(
        x, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=0.50
    )
    pwr = np.exp(2.0 * log_env_full)
    tot_db = 10.0 * np.log10(np.maximum(np.mean(pwr, axis=1), 1e-14))
    pk_db = float(np.percentile(tot_db, 95)) if tot_db.size else 0.0
    act = np.where(voiced_full | (tot_db - pk_db > -32.0))[0]
    if act.size == 0:
        return None
    f0_idx = max(0, int(act[0]) - 2)
    f1_idx = min(len(log_env_full), int(act[-1]) + 3)
    if f1_idx - f0_idx < 20:
        return None

    xa_t = x[f0_idx * HOP : min(len(x), f1_idx * HOP)]
    log_env = log_env_full[f0_idx:f1_idx]
    f0_hz = f0_full[f0_idx:f1_idx]
    voiced = voiced_full[f0_idx:f1_idx]
    bap6 = bap6_full[f0_idx:f1_idx]

    subcounts = [_substate_count("sil" if p.get("is_pause", False) else str(p["allophone"]), bool(p.get("is_pause", False))) for p in phones]
    if sum(subcounts) > len(log_env):
        return None

    vm = voiced & (f0_hz >= 60.0) & (f0_hz <= 480.0)
    utt_log_ref = float(np.median(np.mean(log_env[vm], axis=1))) if np.any(vm) else float(np.median(np.mean(log_env, axis=1)))
    cep64 = log_env_to_cep(log_env - utt_log_ref, n_cep=N_CEP).astype(np.float16)
    X29 = _extract_29d_features(xa_t, log_env, voiced)

    return {
        "uid": uid,
        "phones": phones,
        "subcounts": subcounts,
        "X29": X29,
        "cep64": cep64,
        "bap6": bap6.astype(np.float16),
        "voiced": voiced.astype(bool),
        "f0_hz": f0_hz.astype(np.float32),
        "utt_log_ref": utt_log_ref,
        "f0_med_hz": float(np.median(f0_hz[vm])) if np.any(vm) else 0.0,
    }


def _flat_init_bounds(phones: list[dict[str, Any]], n_fr: int) -> list[tuple[int, int]]:
    weights = np.array([_prior_ms_weight(p) for p in phones], dtype=np.float64)
    cum = np.cumsum(weights)
    edges = np.round((cum / cum[-1]) * float(n_fr)).astype(int)
    out: list[tuple[int, int]] = []
    prev = 0
    for i, e in enumerate(edges):
        if i == len(edges) - 1:
            e = n_fr
        s = min(prev, max(0, n_fr - 1))
        e = max(s + 1, min(n_fr, int(e)))
        out.append((s, e))
        prev = e
    return out


def _shard_tag(path: Path) -> str:
    m = re.search(r"(\d+)$", path.stem)
    return m.group(1) if m else path.stem


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    ap.add_argument("--eval-json", type=Path, default=KO_EVAL_JSON)
    ap.add_argument("--tokens-out", type=Path, default=DEFAULT_TOKENS_OUT)
    ap.add_argument("--prosody-out", type=Path, default=PROSODY_KO_TABLES_PATH)
    ap.add_argument("--profile-out", type=Path, default=DEFAULT_KSS_PROFILE_OUT)
    ap.add_argument("--max-utts", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-em", type=int, default=4)
    args = ap.parse_args()

    t0 = time.perf_counter()
    eval_obj = json.loads(args.eval_json.read_text(encoding="utf-8"))
    excluded_ids = set(str(x) for x in eval_obj["excluded_train_ids"])
    if len(excluded_ids) != 100:
        raise AssertionError(f"Expected 100 excluded_train_ids, got {len(excluded_ids)}")

    kss_dir = args.cache_root / "kss_parquet"
    parquet_files = sorted(kss_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {kss_dir}")

    print(f"[build_ko_tokens] Scanning {len(parquet_files)} KSS shards (max_utts={args.max_utts}, excl={len(excluded_ids)})...", flush=True)
    records: list[dict[str, Any]] = []
    profile_wavs_24k: list[np.ndarray] = []
    seen_ids: set[str] = set()

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
        for pq_path in parquet_files:
            if len(records) >= args.max_utts:
                break
            tag = _shard_tag(pq_path)
            tbl = pq.read_table(pq_path, columns=["audio", "original_script", "expanded_script"])
            tasks: list[tuple[str, bytes, str]] = []
            for row_idx, (audio, orig_t, exp_t) in enumerate(
                zip(tbl["audio"].to_pylist(), tbl["original_script"].to_pylist(), tbl["expanded_script"].to_pylist())
            ):
                uid = f"KSS_{tag}_{row_idx:04d}"
                if uid in excluded_ids:
                    continue
                txt = str(exp_t or orig_t or "").strip()
                if not txt or not re.search(r"[\uac00-\ud7af]", txt):
                    continue
                wb = (audio or {}).get("bytes")
                if not wb:
                    continue
                seen_ids.add(uid)
                if len(profile_wavs_24k) < 60:
                    wav24 = _decode_24k_mono(wb)
                    if 1.8 <= len(wav24) / SR <= 10.0:
                        profile_wavs_24k.append(wav24)
                tasks.append((uid, wb, txt))
                if len(records) + len(tasks) >= args.max_utts + 400:
                    break

            for res in ex.map(_worker_prepare_utt, tasks, chunksize=24):
                if res is not None:
                    records.append(res)
                    if len(records) >= args.max_utts:
                        break
            print(f"[build_ko_tokens] prepared {len(records)}/{args.max_utts} clean utts ({time.perf_counter() - t0:.1f}s)", flush=True)

    if seen_ids & excluded_ids:
        raise AssertionError("CRITICAL LEAKAGE: held-out IDs appeared in KSS training scan")

    print(f"[build_ko_tokens] Running {args.n_em}-iter zero-ML 3-state GMM-HMM Viterbi alignment on {len(records)} utts...", flush=True)
    cur_bounds: dict[str, list[tuple[int, int]]] = {
        rec["uid"]: _flat_init_bounds(rec["phones"], len(rec["X29"])) for rec in records
    }

    gmm = _KoPhoneGMMModel(dim=29, var_floor=0.14)
    for it in range(args.n_em + 1):
        phone_pools: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
        manner_pools: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
        for rec in records:
            X29 = rec["X29"]
            for ph, (ps, pe) in zip(rec["phones"], cur_bounds[rec["uid"]]):
                if pe <= ps:
                    continue
                key = "sil" if ph.get("is_pause", False) else str(ph["allophone"])
                mg = _manner_group(key)
                seg = X29[ps:pe]
                t_seg = len(seg)
                if t_seg >= 3:
                    k1 = max(1, t_seg // 4)
                    k2 = max(k1 + 1, (3 * t_seg) // 4)
                    chunks = (seg[:k1], seg[k1:k2], seg[k2:])
                else:
                    chunks = (seg, seg, seg)
                for st_idx, ch in enumerate(chunks):
                    if len(ch) > 0:
                        phone_pools[(key, st_idx)].append(ch)
                        manner_pools[(mg, st_idx)].append(ch)

        gmm.fit_from_pools(phone_pools, manner_pools)
        if it == args.n_em:
            break

        for rec in records:
            seq_keys: list[tuple[str, int]] = []
            self_b: list[float] = []
            for ph, ns in zip(rec["phones"], rec["subcounts"]):
                key = "sil" if ph.get("is_pause", False) else str(ph["allophone"])
                lmap = [0, 1][:ns] if ns <= 2 else ([0] + [1] * (ns - 2) + [2])
                is_tight = key.endswith("_coda") or (_manner_group(key) == "uv_stop")
                for ls in lmap:
                    seq_keys.append((key, ls))
                    if is_tight:
                        self_b.append(-0.14 if ls == 1 else -0.18)
                    else:
                        self_b.append(0.15 if ls == 1 else -0.05)
            emit = gmm.score_sequence(rec["X29"], seq_keys)
            cur_bounds[rec["uid"]] = _viterbi_bakis(emit, rec["subcounts"], np.asarray(self_b, dtype=np.float64))
        print(f"[build_ko_tokens]   EM iteration {it + 1}/{args.n_em} done ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Extract 5-bin acoustic tokens, prosody duration stats, and alignment health audit
    all_tokens: list[dict[str, Any]] = []
    dur_acc: dict[str, list[float]] = defaultdict(list)
    dur_acc_fallback: dict[str, list[float]] = defaultdict(list)
    vowel_vf: list[float] = []
    vl_vf: list[float] = []
    n_dropped_anom = 0

    utt_f0_meds = [r["f0_med_hz"] for r in records if r["f0_med_hz"] > 0.0]
    utt_log_refs = [r["utt_log_ref"] for r in records]
    speaker_f0_med_hz = float(np.median(utt_f0_meds))
    ref_log_amp = float(np.median(utt_log_refs))

    for rec in records:
        uid = rec["uid"]
        cep64 = rec["cep64"].astype(np.float64)
        bap6 = rec["bap6"].astype(np.float64)
        voiced = rec["voiced"]
        f0_hz = rec["f0_hz"].astype(np.float64)
        n_fr = len(cep64)

        bounds = cur_bounds[uid]
        phones = rec["phones"]
        # Drop pathological utterances where a single phone swallowed > 45% of utterance frames
        max_len = max((pe - ps) for ps, pe in bounds) if bounds else 0
        if n_fr > 80 and max_len > int(0.45 * n_fr):
            n_dropped_anom += 1
            continue

        utt_prelim: list[dict[str, Any]] = []
        eo_counts: dict[int, int] = defaultdict(int)
        for ph, (ps, pe) in zip(phones, bounds):
            if ph.get("is_pause", False) or pe <= ps:
                continue
            s = max(0, min(n_fr - 1, int(ps)))
            e = max(s + 1, min(n_fr, int(pe)))
            seg_ms = float((e - s) * 5.0)
            ipa_s = str(ph["ipa"])
            allo_s = str(ph["allophone"])
            is_coda = bool(ph.get("is_coda", False))
            pk = f"ko:{allo_s}"

            cep_5 = _bin_segment(cep64[s:e], N_BINS_M).astype(np.float16)
            bap_5 = _bin_segment(bap6[s:e], N_BINS_M).astype(np.float16)
            vp_5 = _bin_segment(voiced[s:e].astype(np.float64), N_BINS_M).astype(np.float16)
            v_frac = float(np.mean(vp_5))

            ipa_info = lookup_ipa_info(ipa_s)
            if ipa_info.manner in ("vowel", "diphthong"):
                vowel_vf.append(v_frac)
                purity_ok = (e - s) >= 3 and v_frac >= 0.45
            elif ipa_info.voiceless_obstruent:
                vl_vf.append(v_frac)
                if allo_s == "h":
                    purity_ok = (e - s) >= 2 and v_frac <= 0.70 and seg_ms <= 120.0
                else:
                    # Quarantine vowel-bleed & pause-swallowing outliers on voiceless obstruents
                    purity_ok = (e - s) >= 2 and v_frac <= 0.35 and seg_ms <= 150.0
            elif ipa_info.voiced and ipa_info.manner != "stop":
                purity_ok = (e - s) >= 2 and v_frac >= 0.40
            else:
                purity_ok = (e - s) >= 2 and seg_ms <= 140.0

            if 15.0 <= seg_ms <= 420.0:
                dur_acc_fallback[pk].append(seg_ms)
                if purity_ok:
                    dur_acc[pk].append(seg_ms)

            f0_seg = f0_hz[s:e]
            v_seg = voiced[s:e] & (f0_seg >= 60.0) & (f0_seg <= 480.0)
            if np.any(v_seg):
                f0_m = float(np.median(f0_seg[v_seg]))
                f0_filled = np.where(v_seg, f0_seg, f0_m)
                f0_st_5 = (12.0 * np.log2(np.maximum(_bin_segment(f0_filled, N_BINS_M), 40.0) / speaker_f0_med_hz)).astype(np.float32)
                f0_med_st = float(12.0 * math.log2(f0_m / speaker_f0_med_hz))
            else:
                f0_med_st = 0.0
                f0_st_5 = np.zeros(N_BINS_M, dtype=np.float32)

            eo = int(ph["eojeol_idx"])
            eo_counts[eo] += 1
            syl_in = int(ph.get("syll_idx", 0))
            stress = 1 if syl_in == 1 else (2 if syl_in == 0 else 0)
            utt_prelim.append(
                {
                    "utt_id": uid,
                    "phone_idx": len(utt_prelim),
                    "word_idx": eo,
                    "lang": "ko",
                    "ipa": ipa_s,
                    "allophone": allo_s,
                    "is_coda": is_coda,
                    "stress": stress,
                    "cep_5": cep_5,
                    "bap_5": bap_5,
                    "vp_5": vp_5,
                    "dur_ms": seg_ms,
                    "f0_med_st": f0_med_st,
                    "f0_st_5": f0_st_5,
                    "pause_prev_ms": float(ph.get("pause_prev_ms", 0.0)),
                    "pause_after_ms": float(ph.get("pause_after_ms", 0.0)),
                    "purity_ok": purity_ok,
                    "is_func": False,
                }
            )

        for i, t in enumerate(utt_prelim):
            eo = int(t["word_idx"])
            t["word_n_phones"] = eo_counts[eo]
            t["is_word_initial"] = (i == 0) or (utt_prelim[i - 1]["word_idx"] != eo) or (t["pause_prev_ms"] >= 20.0)
            t["is_word_final"] = (i == len(utt_prelim) - 1) or (utt_prelim[i + 1]["word_idx"] != eo) or (t["pause_after_ms"] >= 20.0)
            all_tokens.append(t)

    vow_med_vf = float(np.median(vowel_vf)) if vowel_vf else 0.0
    vl_med_vf = float(np.median(vl_vf)) if vl_vf else 0.0
    print(
        f"[build_ko_tokens] Audit: kept_utts={len(records) - n_dropped_anom}/{len(records)} (dropped_anom={n_dropped_anom}), "
        f"tokens={len(all_tokens):,}, vowel_med_vf={vow_med_vf:.3f}, voiceless_obstruent_med_vf={vl_med_vf:.3f}",
        flush=True,
    )
    key_samples = ("ko:a", "ko:ʌ", "ko:i", "ko:u", "ko:k_coda", "ko:t_coda", "ko:p_coda", "ko:k͈", "ko:tɕʰ", "ko:ɾ", "ko:l", "ko:s")
    print("[build_ko_tokens] Sample median durations (ms): " + ", ".join(f"{k}={np.median(dur_acc[k]):.1f}" for k in key_samples if dur_acc[k]), flush=True)

    p_keys = sorted(dur_acc_fallback.keys())
    med_durs = np.array(
        [float(np.median(dur_acc[k] if len(dur_acc[k]) >= 10 else dur_acc_fallback[k])) for k in p_keys],
        dtype=np.float32,
    )
    tok_cnts = np.array([len(dur_acc[k] if len(dur_acc[k]) >= 10 else dur_acc_fallback[k]) for k in p_keys], dtype=np.int32)
    max_len = max((len(k) for k in p_keys), default=1)
    args.prosody_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.prosody_out,
        phone_keys=np.array(p_keys, dtype=f"<U{max_len}"),
        med_dur_ms=med_durs,
        tok_counts=tok_cnts,
    )
    print(f"[build_ko_tokens] Saved {args.prosody_out} ({len(p_keys)} KO phone duration entries)", flush=True)

    payload = {
        "speaker_f0_med_hz": speaker_f0_med_hz,
        "ref_log_amp": ref_log_amp,
        "n_utts": len(records) - n_dropped_anom,
        "n_tokens": len(all_tokens),
        "excluded_train_ids": sorted(excluded_ids),
        "tokens": all_tokens,
    }
    args.tokens_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.tokens_out, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[build_ko_tokens] Saved {args.tokens_out} ({len(all_tokens):,} tokens)", flush=True)

    kss_prof = extract_clone_profile(profile_wavs_24k, name="kss_train", profile_id="kss_train")
    args.profile_out.parent.mkdir(parents=True, exist_ok=True)
    args.profile_out.write_text(kss_prof.to_json(), encoding="utf-8")
    print(
        f"[build_ko_tokens] Saved {args.profile_out} (F0={kss_prof.f0_median_hz:.2f} Hz, "
        f"voiced={kss_prof.total_voiced_s:.1f}s across {len(profile_wavs_24k)} utts) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
