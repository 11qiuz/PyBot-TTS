"""Stage 3A (C2-Oracle): Pure-Offline Physical Representation Ceiling Test.

Tests whether sub-phone physical stop decomposition (closure + fixed-ms burst/VOT)
and piecewise continuous low-cepstral trajectory modeling (qTA / MLPG over cep[0:24],
broken strictly at pauses and stop closure/burst edges) can break Stage 10's 13.24 dB
Speech Env RMSE / 7.136 dB Mel-LSD ceiling without neural networks.

All synthesis for Mel-LSD runs strictly in memory (zero WAV dumps, zero UTMOS22,
zero runtime edits). Outputs compact JSON/MD to ``samples/c2_oracle_ceiling/``.

Run (offline evaluation env):
    PYTHONPATH = D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-eval-site;D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-ruler-site
    python -X utf8 -B -m tools.naturalness.c2_oracle_ceiling
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import pickle
import time
from typing import Any, Sequence

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, HOP, N_BINS, N_CEP, N_FFT, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.crossling.en_articulation import VOICELESS_OBSTRUENTS, VOWEL_IPAS
from exp_20_pybot_larynx.crossling.en_prosody_stage10 import _qta_smooth_2nd_order, predict_en_prosody_stage10
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import build_en_stage10_control, get_en_stage10_knowledge, normalize_stress
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
from exp_v6_vocoder import vocoder as v6_voc

from .b2b_env10 import build_phone_segments
from .c1a_error_attribution import (
    DB_PER_NEPER,
    STOPS_AFFR_IPAS,
    SUBEVENT_NAMES,
    build_physical_subevent_masks,
    compute_subevent_breakdown,
    decompose_env_mse,
    mel_lsd_in_memory,
)
from .m14_probe import put_on_clock, seed_for
from .m14_ruler import decode, level_match
from .m15_lj import align, analyze, load_aligner, speech_file
from .m15_lj_data import TOKENS, read_json, write_json
from .m15_lj_model import base_control, render
from .ruler_r1_data import SAMPLES
from .ruler_r2_diag import _factor_cases

OUT = SAMPLES / "c2_oracle_ceiling"
N_LOW = 24
SQRT_BINS = math.sqrt(float(N_BINS))
VOICED_STOPS = frozenset({"b", "d", "ɡ", "g", "dʒ"})

CEILING_GATE = {
    "min_delta_env_rmse_db": 1.0,
    "min_delta_lvl_rmse_db": 0.5,
    "min_delta_mel_lsd_db": 0.5,
}


def detect_stop_burst_frame(ref_log_env: np.ndarray, a: int, b: int, *, burst_jump_db: float = 3.0) -> int:
    """Return physical burst onset frame index inside ``[a, b)`` (``a`` if len <= 1)."""
    nf = b - a
    if nf <= 1:
        return a
    lvl_db = np.mean(np.asarray(ref_log_env[a:b], dtype=np.float64), axis=1) * DB_PER_NEPER
    diffs = np.diff(lvl_db)
    k_max = int(np.argmax(diffs))
    split_fr = (a + k_max + 1) if float(diffs[k_max]) > burst_jump_db else (a + nf // 2)
    return max(a, min(b - 1, split_fr))


def _contiguous_segments(n_fr: int, break_starts: Sequence[int]) -> list[tuple[int, int]]:
    pts = sorted({0, n_fr, *(max(0, min(n_fr, int(x))) for x in break_starts)})
    return [(s, e) for s, e in zip(pts, pts[1:]) if e > s]


def piecewise_qta_trajectory(
    target_fr: np.ndarray,
    break_starts: Sequence[int],
    *,
    tau_ms: float = 16.0,
    hop_ms: float = 5.0,
) -> np.ndarray:
    """Apply 2nd-order qTA smoothing independently within each break-delimited segment."""
    arr = np.asarray(target_fr, dtype=np.float64)
    n_fr = arr.shape[0]
    out = np.empty_like(arr)
    for s, e in _contiguous_segments(n_fr, break_starts):
        if arr.ndim == 1:
            out[s:e] = _qta_smooth_2nd_order(arr[s:e], tau_ms=tau_ms, hop_ms=hop_ms)
        else:
            for d in range(arr.shape[1]):
                out[s:e, d] = _qta_smooth_2nd_order(arr[s:e, d], tau_ms=tau_ms, hop_ms=hop_ms)
    return out


def _mlpg_diff_mats(t_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Build exact boundary-clamped central D1 and second-diff D2 operators for length T."""
    d1 = np.zeros((t_len, t_len), dtype=np.float64)
    d2 = np.zeros((t_len, t_len), dtype=np.float64)
    for t in range(t_len):
        tm1 = max(0, t - 1)
        tp1 = min(t_len - 1, t + 1)
        d1[t, tp1] += 0.5
        d1[t, tm1] -= 0.5
        d2[t, tp1] += 1.0
        d2[t, t] -= 2.0
        d2[t, tm1] += 1.0
    return d1, d2


def solve_mlpg_segment(
    mu: np.ndarray,
    d1_mu: np.ndarray,
    d2_mu: np.ndarray,
    *,
    w1: float = 1.0,
    w2: float = 0.5,
) -> np.ndarray:
    """Closed-form SPD linear MLPG solver over a single contiguous segment ``(T, D)``."""
    m = np.asarray(mu, dtype=np.float64)
    t_len = m.shape[0]
    if t_len <= 1:
        return m.copy()
    d1, d2 = _mlpg_diff_mats(t_len)
    A = np.eye(t_len, dtype=np.float64) + float(w1) * (d1.T @ d1) + float(w2) * (d2.T @ d2)
    rhs = m + float(w1) * (d1.T @ np.asarray(d1_mu, dtype=np.float64)) + float(w2) * (d2.T @ np.asarray(d2_mu, dtype=np.float64))
    return np.linalg.solve(A, rhs)


def piecewise_mlpg_trajectory(
    mu_fr: np.ndarray,
    d1_fr: np.ndarray,
    d2_fr: np.ndarray,
    break_starts: Sequence[int],
    *,
    w1: float = 1.0,
    w2: float = 0.5,
) -> np.ndarray:
    """Apply ``solve_mlpg_segment`` independently within each break-delimited segment."""
    n_fr = mu_fr.shape[0]
    out = np.empty_like(mu_fr, dtype=np.float64)
    for s, e in _contiguous_segments(n_fr, break_starts):
        out[s:e] = solve_mlpg_segment(mu_fr[s:e], d1_fr[s:e], d2_fr[s:e], w1=w1, w2=w2)
    return out


def paired_ci_95(deltas: Sequence[float]) -> dict[str, float]:
    """Return mean and 95% t-interval ``(lo95, hi95)`` for paired improvements (positive = better)."""
    arr = np.asarray(list(deltas), dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    if n < 2:
        return {"mean": mean, "sd": 0.0, "lo95": mean, "hi95": mean}
    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(float(n))
    # Exact two-sided 95% Student-t critical value for common small df, fallback to 2.365 (df=7) / 1.96
    t_table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 19: 2.093}
    t_crit = t_table.get(n - 1, 2.093 if n >= 15 else 2.262)
    half = t_crit * se
    return {"mean": mean, "sd": sd, "lo95": mean - half, "hi95": mean + half}


def _stop_proto_worker(task: tuple[str, int, int, float, list[tuple[str, int, int]]]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    for _ev in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_ev] = "1"
    from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env

    wav_rel, s0, s1, utt_log_ref, stop_spans = task
    x, sr_f = v6_voc.read_wav_mono(REPO_ROOT / wav_rel)
    if sr_f != SR:
        return []
    xa = x[s0:s1]
    log_env, _, _, _ = analyze_true_harmonic_env(xa, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=0.50)
    cep24 = log_env_to_cep(log_env - float(utt_log_ref), n_cep=N_LOW)
    n_fr = len(log_env)

    rows = []
    for base_ipa, a_raw, b_raw in stop_spans:
        a = max(0, min(n_fr, int(a_raw)))
        b = max(a, min(n_fr, int(b_raw)))
        if b - a < 2:
            continue
        sp_fr = detect_stop_burst_frame(log_env, a, b, burst_jump_db=3.0)
        if sp_fr <= a or b <= sp_fr:
            continue
        clos_mean = np.mean(cep24[a:sp_fr], axis=0)
        rel_len = b - sp_fr
        mid_r = sp_fr + max(1, rel_len // 2) if rel_len >= 2 else b
        k0 = np.mean(cep24[sp_fr:mid_r], axis=0)
        k1 = np.mean(cep24[mid_r:b], axis=0) if mid_r < b else k0.copy()
        rows.append((base_ipa, clos_mean, np.stack([k0, k1], axis=0)))
    return rows


def extract_train_subevent_prototypes(
    train_data: dict[str, Any],
    probe_ids: set[str],
    ref_log_amp: float,
    *,
    max_stop_utts: int = 320,
    workers: int = 10,
    log=print,
) -> dict[str, Any]:
    """Extract zero-leakage TRAIN-corpus cep[0:24] prototypes (physical stop closure/release + (phone,stress) means)."""
    train_ids = set(str(x) for x in (train_data.get("train_ids") or []))
    held_ids = set(str(x) for x in (train_data.get("heldout_ids") or []))
    if train_ids & (probe_ids | held_ids):
        raise AssertionError(f"Leakage in train_ids: {train_ids & (probe_ids | held_ids)}")

    # 1. Continuant (phone, stress) mean cep[0:24] directly from stored Stage 10 cep_5
    acc_ps: dict[str, list[np.ndarray]] = defaultdict(list)
    acc_p: dict[str, list[np.ndarray]] = defaultdict(list)
    acc_b: dict[str, list[np.ndarray]] = defaultdict(list)
    pure_ps: dict[str, list[np.ndarray]] = defaultdict(list)
    pure_p: dict[str, list[np.ndarray]] = defaultdict(list)
    pure_b: dict[str, list[np.ndarray]] = defaultdict(list)
    all_vecs = []

    by_utt_stops: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    for tok in train_data["tokens"]:
        uid = str(tok["utt_id"])
        if uid in probe_ids or uid in held_ids:
            raise AssertionError(f"Leaked token {uid}")
        c5 = tok.get("cep_5")
        if c5 is None or c5.shape != (5, N_CEP) or not np.all(np.isfinite(c5)):
            continue
        vec24 = np.mean(np.asarray(c5[:, :N_LOW], dtype=np.float64), axis=0)
        base_ipa = str(tok["ipa"]).replace("_coda", "").strip()
        phone = str(tok.get("allophone") or base_ipa)
        stress = normalize_stress(tok.get("stress"), base_ipa)
        acc_ps[f"{phone}|{stress}"].append(vec24)
        acc_p[phone].append(vec24)
        acc_b[base_ipa].append(vec24)
        all_vecs.append(vec24)
        if bool(tok.get("purity_ok", False)):
            pure_ps[f"{phone}|{stress}"].append(vec24)
            pure_p[phone].append(vec24)
            pure_b[base_ipa].append(vec24)
        if base_ipa in STOPS_AFFR_IPAS:
            by_utt_stops[uid].append((base_ipa, int(tok["p_start"]), int(tok["p_end"])))

    def _pick_mean(p_dict: dict[str, list[np.ndarray]], a_dict: dict[str, list[np.ndarray]]) -> dict[str, np.ndarray]:
        out = {}
        for k, v in a_dict.items():
            src = p_dict[k] if len(p_dict.get(k, ())) >= 3 else v
            m = np.mean(src, axis=0)
            m[0] += float(ref_log_amp) * SQRT_BINS
            out[k] = m
        return out

    cont_ps = _pick_mean(pure_ps, acc_ps)
    cont_p = _pick_mean(pure_p, acc_p)
    cont_b = _pick_mean(pure_b, acc_b)
    cont_glob = np.mean(all_vecs, axis=0)
    cont_glob[0] += float(ref_log_amp) * SQRT_BINS

    # 2. Extract unblurred physical stop closure + 2-knot release prototypes from TRAIN recordings
    utt_candidates = sorted(
        [
            u for u in train_data["utterances"]
            if str(u["id"]) in by_utt_stops
            and str(u.get("speaker", "")) == "ljspeech"
            and (REPO_ROOT / str(u["wav_path"])).is_file()
        ],
        key=lambda u: str(u["id"]),
    )
    picks = [utt_candidates[int(i)] for i in np.linspace(0, len(utt_candidates) - 1, min(max_stop_utts, len(utt_candidates)), dtype=int)]
    tasks = [
        (str(u["wav_path"]), int(u["trim_s0"]), int(u["trim_s1"]), float(u["utt_log_ref"]), by_utt_stops[str(u["id"])])
        for u in picks
    ]

    clos_acc: dict[str, list[np.ndarray]] = defaultdict(list)
    rel_acc: dict[str, list[np.ndarray]] = defaultdict(list)
    with ProcessPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for res_rows in ex.map(_stop_proto_worker, tasks, chunksize=8):
            for base_ipa, c_vec, r_2 in res_rows:
                clos_acc[base_ipa].append(c_vec)
                rel_acc[base_ipa].append(r_2)

    stop_clos: dict[str, np.ndarray] = {}
    stop_rel: dict[str, np.ndarray] = {}
    v_clos_pool, v_rel_pool, uv_clos_pool, uv_rel_pool = [], [], [], []
    for ipa in clos_acc:
        mc = np.mean(clos_acc[ipa], axis=0)
        mr = np.mean(rel_acc[ipa], axis=0)
        mc[0] += float(ref_log_amp) * SQRT_BINS
        mr[:, 0] += float(ref_log_amp) * SQRT_BINS
        stop_clos[ipa] = mc
        stop_rel[ipa] = mr
        if ipa in VOICED_STOPS:
            v_clos_pool.append(mc)
            v_rel_pool.append(mr)
        else:
            uv_clos_pool.append(mc)
            uv_rel_pool.append(mr)

    fallback_v_clos = np.mean(v_clos_pool, axis=0) if v_clos_pool else cont_glob
    fallback_v_rel = np.mean(v_rel_pool, axis=0) if v_rel_pool else np.stack([cont_glob, cont_glob], axis=0)
    fallback_uv_clos = np.mean(uv_clos_pool, axis=0) if uv_clos_pool else cont_glob
    fallback_uv_rel = np.mean(uv_rel_pool, axis=0) if uv_rel_pool else np.stack([cont_glob, cont_glob], axis=0)

    log(f"Extracted C2 prototypes from {len(picks)} train utts across {len(stop_clos)} stop IPAs", flush=True)
    return {
        "cont_ps": cont_ps,
        "cont_p": cont_p,
        "cont_b": cont_b,
        "cont_glob": cont_glob,
        "stop_clos": stop_clos,
        "stop_rel": stop_rel,
        "fallback_v": (fallback_v_clos, fallback_v_rel),
        "fallback_uv": (fallback_uv_clos, fallback_uv_rel),
    }


def _lookup_cont_proto(protos: dict[str, Any], phone: str, base_ipa: str, stress: int) -> np.ndarray:
    return protos["cont_ps"].get(
        f"{phone}|{stress}",
        protos["cont_p"].get(phone, protos["cont_b"].get(base_ipa, protos["cont_glob"])),
    )


def _lookup_stop_proto(protos: dict[str, Any], base_ipa: str) -> tuple[np.ndarray, np.ndarray]:
    if base_ipa in protos["stop_clos"]:
        return protos["stop_clos"][base_ipa], protos["stop_rel"][base_ipa]
    return protos["fallback_v"] if base_ipa in VOICED_STOPS else protos["fallback_uv"]


def _fill_release_2knot(out_arr: np.ndarray, sp_fr: int, b: int, k2: np.ndarray) -> None:
    rel_len = b - sp_fr
    if rel_len <= 0:
        return
    if rel_len == 1:
        out_arr[sp_fr] = 0.5 * (k2[0] + k2[1])
    else:
        mid = sp_fr + rel_len // 2
        out_arr[sp_fr:mid] = k2[0]
        out_arr[mid:b] = k2[1]


def _cep_to_speech_env(
    cep64: np.ndarray,
    speech_mask: np.ndarray,
) -> np.ndarray:
    n_fr = len(speech_mask)
    env = np.full((n_fr, N_BINS), -16.0, dtype=np.float64)
    if np.any(speech_mask):
        env[speech_mask] = np.clip(cep_to_log_env(cep64[speech_mask], n_bins=N_BINS), -16.0, 6.0)
    return env


def build_c2_arms_for_utterance(
    s10_segs: Sequence[dict[str, Any]],
    s10_cep64: np.ndarray,
    ref_log_env: np.ndarray,
    ref_cep64: np.ndarray,
    speech_mask: np.ndarray,
    protos: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Construct all C2-Oracle & structural arms cleanly in raw ``log_env`` space."""
    n_fr = len(speech_mask)

    # Identify contiguous trajectory breaks: all pauses, all stop starts, and all stop burst frames.
    break_pts: set[int] = {0, n_fr}
    stop_splits: dict[int, int] = {}
    for idx_s, seg in enumerate(s10_segs):
        a = max(0, min(n_fr, int(seg["start_fr"])))
        b = max(a, min(n_fr, int(seg["end_fr"])))
        if seg.get("is_pause", False):
            break_pts.add(a)
            break_pts.add(b)
            continue
        if b <= a:
            continue
        base_ipa = str(seg["base_ipa"]).replace("_coda", "").strip()
        if base_ipa in STOPS_AFFR_IPAS:
            sp_fr = detect_stop_burst_frame(ref_log_env, a, b, burst_jump_db=3.0)
            stop_splits[idx_s] = sp_fr
            break_pts.add(a)
            break_pts.add(sp_fr)
    break_starts = sorted(break_pts)

    # Precompute reference D1 & D2 per contiguous segment for Arm 8 (avoid cross-break derivatives)
    d1_ref = np.zeros((n_fr, N_LOW), dtype=np.float64)
    d2_ref = np.zeros((n_fr, N_LOW), dtype=np.float64)
    for s_b, e_b in _contiguous_segments(n_fr, break_starts):
        t_len = e_b - s_b
        if t_len <= 1:
            continue
        m_d1, m_d2 = _mlpg_diff_mats(t_len)
        seg_r = ref_cep64[s_b:e_b, :N_LOW]
        d1_ref[s_b:e_b] = m_d1 @ seg_r
        d2_ref[s_b:e_b] = m_d2 @ seg_r

    # Prepare frame-wise target buffers
    c_arm1 = s10_cep64[:, :N_LOW].copy()   # Stop timing + corpus stop proto only
    c_arm2 = s10_cep64[:, :N_LOW].copy()   # Stop sub-state oracle only
    c_arm3_tgt = np.zeros((n_fr, N_LOW), dtype=np.float64)  # Full corpus proto + stop timing -> qTA
    c_oracle_1tgt = np.zeros((n_fr, N_LOW), dtype=np.float64)
    c_oracle_2tgt = np.zeros((n_fr, N_LOW), dtype=np.float64)
    mu3 = np.zeros((n_fr, N_LOW), dtype=np.float64)
    d1_3 = np.zeros((n_fr, N_LOW), dtype=np.float64)
    d2_3 = np.zeros((n_fr, N_LOW), dtype=np.float64)

    for idx_s, seg in enumerate(s10_segs):
        a = max(0, min(n_fr, int(seg["start_fr"])))
        b = max(a, min(n_fr, int(seg["end_fr"])))
        if seg.get("is_pause", False) or b <= a:
            continue
        base_ipa = str(seg["base_ipa"]).replace("_coda", "").strip()
        phone = str(seg["phone"])
        stress = int(seg["stress"])

        if base_ipa in STOPS_AFFR_IPAS:
            sp_fr = stop_splits[idx_s]
            p_clos, p_rel2 = _lookup_stop_proto(protos, base_ipa)
            if sp_fr > a:
                c_arm1[a:sp_fr] = p_clos
                c_arm3_tgt[a:sp_fr] = p_clos
            _fill_release_2knot(c_arm1, sp_fr, b, p_rel2)
            _fill_release_2knot(c_arm3_tgt, sp_fr, b, p_rel2)

            # True substate oracle on stops (1 closure vec + 2 release knots)
            if sp_fr > a:
                true_c = np.mean(ref_cep64[a:sp_fr, :N_LOW], axis=0)
                c_arm2[a:sp_fr] = true_c
                c_oracle_1tgt[a:sp_fr] = true_c
                c_oracle_2tgt[a:sp_fr] = true_c
                mu3[a:sp_fr] = true_c
                d1_3[a:sp_fr] = np.mean(d1_ref[a:sp_fr], axis=0)
                d2_3[a:sp_fr] = np.mean(d2_ref[a:sp_fr], axis=0)

            rel_len = b - sp_fr
            mid_r = sp_fr + max(1, rel_len // 2) if rel_len >= 2 else b
            k0 = np.mean(ref_cep64[sp_fr:mid_r, :N_LOW], axis=0)
            k1 = np.mean(ref_cep64[mid_r:b, :N_LOW], axis=0) if mid_r < b else k0
            _fill_release_2knot(c_arm2, sp_fr, b, np.stack([k0, k1], axis=0))
            _fill_release_2knot(c_oracle_1tgt, sp_fr, b, np.stack([k0, k1], axis=0))
            _fill_release_2knot(c_oracle_2tgt, sp_fr, b, np.stack([k0, k1], axis=0))

            mu3[sp_fr:mid_r] = k0
            d1_3[sp_fr:mid_r] = np.mean(d1_ref[sp_fr:mid_r], axis=0)
            d2_3[sp_fr:mid_r] = np.mean(d2_ref[sp_fr:mid_r], axis=0)
            if mid_r < b:
                mu3[mid_r:b] = k1
                d1_3[mid_r:b] = np.mean(d1_ref[mid_r:b], axis=0)
                d2_3[mid_r:b] = np.mean(d2_ref[mid_r:b], axis=0)
        else:
            p_vec = _lookup_cont_proto(protos, phone, base_ipa, stress)
            c_arm3_tgt[a:b] = p_vec
            c_oracle_1tgt[a:b] = np.mean(ref_cep64[a:b, :N_LOW], axis=0)

            nf = b - a
            mid = a + max(1, nf // 2) if nf >= 2 else b
            c_oracle_2tgt[a:mid] = np.mean(ref_cep64[a:mid, :N_LOW], axis=0)
            if mid < b:
                c_oracle_2tgt[mid:b] = np.mean(ref_cep64[mid:b, :N_LOW], axis=0)

            edges = np.linspace(a, b, 4, dtype=int)
            for s3, e3 in zip(edges[:-1], edges[1:]):
                if e3 > s3:
                    mu3[s3:e3] = np.mean(ref_cep64[s3:e3, :N_LOW], axis=0)
                    d1_3[s3:e3] = np.mean(d1_ref[s3:e3], axis=0)
                    d2_3[s3:e3] = np.mean(d2_ref[s3:e3], axis=0)

    def _assemble(low24: np.ndarray, *, keep_c0: bool = False, keep_1_23: bool = False) -> np.ndarray:
        cep = s10_cep64.copy()
        if not keep_c0:
            cep[:, 0] = low24[:, 0]
        if not keep_1_23:
            cep[:, 1:N_LOW] = low24[:, 1:N_LOW]
        return _cep_to_speech_env(cep, speech_mask)

    q16_1tgt = piecewise_qta_trajectory(c_oracle_1tgt, break_starts, tau_ms=16.0)
    arms = {
        "c2_stop_timing_corpus_proto": _assemble(c_arm1),
        "c2_stop_substate_oracle": _assemble(c_arm2),
        "c2_proto_corpus_qta": _assemble(piecewise_qta_trajectory(c_arm3_tgt, break_starts, tau_ms=16.0)),
        "c2_oracle_level_only_qta": _assemble(q16_1tgt, keep_1_23=True),
        "c2_oracle_shape_only_qta": _assemble(q16_1tgt, keep_c0=True),
        "c2_oracle_1target_qta_tau10": _assemble(piecewise_qta_trajectory(c_oracle_1tgt, break_starts, tau_ms=10.0)),
        "c2_oracle_1target_qta_tau16": _assemble(q16_1tgt),
        "c2_oracle_1target_qta_tau24": _assemble(piecewise_qta_trajectory(c_oracle_1tgt, break_starts, tau_ms=24.0)),
        "c2_oracle_2target_qta_tau12": _assemble(piecewise_qta_trajectory(c_oracle_2tgt, break_starts, tau_ms=12.0)),
        "c2_oracle_mlpg_3state": _assemble(piecewise_mlpg_trajectory(mu3, d1_3, d2_3, break_starts, w1=1.0, w2=0.5)),
    }
    return arms


def run(out: Path = OUT, log=print) -> dict[str, Any]:
    t0 = time.perf_counter()
    short, long = _factor_cases()
    probe_cases = short + long
    probe_set = set(probe_cases)
    ref_rows = {
        r["id"]: r
        for r in read_json(SAMPLES / "m17_vowel_trajectory/reference_control/result.json")["rows"]
    }

    log("Loading Stage 10 training tokens & extracting C2 subevent prototypes...", flush=True)
    with TOKENS.open("rb") as fh:
        tr_data = pickle.load(fh)
    protos = extract_train_subevent_prototypes(
        tr_data, probe_set, float(tr_data.get("ref_log_amp", -5.318)), max_stop_utts=320, workers=10, log=log
    )

    kb10 = get_en_stage10_knowledge()
    assert kb10 is not None
    ref_f0 = max(50.0, float(kb10.speaker_f0_med_hz))
    aligner = load_aligner()

    arm_names = (
        "s10_refclock",
        "c2_stop_timing_corpus_proto",
        "c2_stop_substate_oracle",
        "c2_proto_corpus_qta",
        "c2_oracle_level_only_qta",
        "c2_oracle_shape_only_qta",
        "c2_oracle_1target_qta_tau10",
        "c2_oracle_1target_qta_tau16",
        "c2_oracle_1target_qta_tau24",
        "c2_oracle_2target_qta_tau12",
        "c2_oracle_mlpg_3state",
    )

    utt_metrics: dict[str, list[dict[str, float]]] = defaultdict(list)
    pooled_err_sq: dict[str, float] = defaultdict(float)
    pooled_lvl_sq: dict[str, float] = defaultdict(float)
    pooled_shp_sq: dict[str, float] = defaultdict(float)
    pooled_frames: dict[str, int] = defaultdict(int)
    sub_sq: dict[str, dict[str, float]] = {a: defaultdict(float) for a in arm_names}
    sub_frames: dict[str, dict[str, int]] = {a: defaultdict(int) for a in arm_names}

    for uid in probe_cases:
        text = ref_rows[uid]["text"]
        seed = seed_for(uid)
        original = decode(speech_file(uid))
        ref = analyze(original)
        mel_ref = mel_frames(visible_wave(level_match(original)[0]), SR)

        phones, spans, base, subharm = base_control(text, seed)
        ref_spans = align(aligner, original, ref, phones)
        clk = put_on_clock(base, spans, ref, ref_spans)
        n_fr = len(ref.voiced)
        speech_mask, subevent_masks = build_physical_subevent_masks(n_fr, phones, ref_spans, ref.log_env)

        pros_res = predict_en_prosody_stage10(text, base_f0_hz=ref_f0, seed=seed)
        pros_phones = list(pros_res.get("phones") or phones)
        s10_segs = build_phone_segments(pros_phones, ref_spans, clk.f0_hz, clk.voiced, ref_f0)
        s10_plans = [
            (
                {"ipa": "sil", "phone": "sil", "start_fr": s["start_fr"], "end_fr": s["end_fr"], "dur_ms": s["dur_ms"], "is_pause": True}
                if s.get("is_pause", False)
                else {
                    "ipa": s["base_ipa"], "phone": s["phone"], "stress": s["stress"],
                    "start_fr": s["start_fr"], "end_fr": s["end_fr"], "dur_ms": s["dur_ms"],
                    "prev_cls": s["prev_cls"], "next_cls": s["next_cls"],
                    "same_word_prev": s["same_word_prev"], "same_word_next": s["same_word_next"],
                    "word_pos": s["word_pos"], "is_func_word": s["is_func_word"],
                    "pause_after_ms": s["pause_after_ms"], "gain_db": s["gain_db"], "is_pause": False,
                }
            )
            for s in s10_segs
        ]
        s10_ctrl, _ = build_en_stage10_control(
            s10_plans, clk.f0_hz, clk.voiced, kb10,
            taper_vec=None, contrast_bell_peak=0.0, gv_strength=0.0, gain_scale=0.14, gain_db_frames=None,
        )

        s10_cep64 = log_env_to_cep(s10_ctrl.log_env, n_cep=N_CEP)
        ref_cep64 = log_env_to_cep(ref.log_env, n_cep=N_CEP)
        built_arms = build_c2_arms_for_utterance(s10_segs, s10_cep64, ref.log_env, ref_cep64, speech_mask, protos)
        all_envs = {"s10_refclock": s10_ctrl.log_env, **built_arms}

        for arm in arm_names:
            env_a = all_envs[arm]
            dec = decompose_env_mse(env_a, ref.log_env, speech_mask, ref_spans)
            sub_bd = compute_subevent_breakdown(env_a, ref.log_env, speech_mask, subevent_masks)
            c_play = clk.copy()
            c_play.log_env = env_a
            lsd_db = mel_lsd_in_memory(mel_ref, render(c_play, seed, subharm))

            nf_u = dec["n_frames"]
            pooled_frames[arm] += nf_u
            pooled_err_sq[arm] += nf_u * dec["total_mse"]
            pooled_lvl_sq[arm] += nf_u * dec["level_mse"]
            pooled_shp_sq[arm] += nf_u * dec["shape_mse"]
            for s_name in SUBEVENT_NAMES:
                sf_n = sub_bd[s_name]["n_frames"]
                sub_frames[arm][s_name] += sf_n
                sub_sq[arm][s_name] += sf_n * (sub_bd[s_name]["env_rmse_db"] ** 2)

            utt_metrics[arm].append({
                "id": uid,
                "env_rmse_db": dec["env_rmse_db"],
                "level_rmse_db": dec["level_rmse_db"],
                "shape_rmse_db": dec["shape_rmse_db"],
                "mel_lsd_db": lsd_db,
            })

    summary_arms: dict[str, Any] = {}
    base_rows = utt_metrics["s10_refclock"]
    for arm in arm_names:
        nf_t = max(1, pooled_frames[arm])
        env_rmse = math.sqrt(pooled_err_sq[arm] / nf_t)
        lvl_rmse = math.sqrt(pooled_lvl_sq[arm] / nf_t)
        shp_rmse = math.sqrt(pooled_shp_sq[arm] / nf_t)
        mel_mean = float(np.mean([r["mel_lsd_db"] for r in utt_metrics[arm]]))

        sub_rmses = {
            s_name: (math.sqrt(sub_sq[arm][s_name] / sub_frames[arm][s_name]) if sub_frames[arm][s_name] > 0 else 0.0)
            for s_name in SUBEVENT_NAMES
        }
        d_env = [b["env_rmse_db"] - a["env_rmse_db"] for b, a in zip(base_rows, utt_metrics[arm])]
        d_lvl = [b["level_rmse_db"] - a["level_rmse_db"] for b, a in zip(base_rows, utt_metrics[arm])]
        d_lsd = [b["mel_lsd_db"] - a["mel_lsd_db"] for b, a in zip(base_rows, utt_metrics[arm])]
        ci_env = paired_ci_95(d_env)
        ci_lvl = paired_ci_95(d_lvl)
        ci_lsd = paired_ci_95(d_lsd)

        gate_pass = bool(
            arm != "s10_refclock"
            and ci_env["mean"] >= CEILING_GATE["min_delta_env_rmse_db"]
            and ci_lvl["mean"] >= CEILING_GATE["min_delta_lvl_rmse_db"]
            and ci_lsd["mean"] >= CEILING_GATE["min_delta_mel_lsd_db"]
            and ci_env["lo95"] > 0.0
        )

        summary_arms[arm] = {
            "pooled_env_rmse_db": float(env_rmse),
            "pooled_level_rmse_db": float(lvl_rmse),
            "pooled_shape_rmse_db": float(shp_rmse),
            "mel_lsd_db": mel_mean,
            "subevent_rmse_db": sub_rmses,
            "paired_delta_vs_s10": {
                "env_rmse_drop": ci_env,
                "level_rmse_drop": ci_lvl,
                "mel_lsd_drop": ci_lsd,
            },
            "ceiling_gate_pass": gate_pass,
        }

    result = {
        "schema": "c2-oracle-ceiling-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "probe_cases": probe_cases,
        "arms": summary_arms,
    }
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "result.json", result)

    lines = [
        "# Stage 3A (C2-Oracle): Physical Representation Ceiling Results",
        "",
        f"- Elapsed: `{result['elapsed_s']}s`, probes: `{len(probe_cases)}` (`M17 reference_control`), zero runtime edits, zero NNs, zero UTMOS22, zero WAV dumps.",
        f"- Ceiling Gate vs `s10_refclock`: `ΔEnv RMSE >= 1.0 dB` (paired 95% CI lo > 0) AND `ΔLvl RMSE >= 0.5 dB` AND `ΔMel-LSD >= 0.5 dB`.",
        "",
        "| Arm | Env RMSE ↓ | Lvl RMSE ↓ | Shp RMSE ↓ | Mel-LSD ↓ | ΔEnv [lo95, hi95] | ΔLvl (mean) | ΔLSD [lo95, hi95] | Gate |",
        "|---|---:|---:|---:|---:|---|---:|---|---|",
    ]
    for arm in arm_names:
        r = summary_arms[arm]
        pd = r["paired_delta_vs_s10"]
        ce = pd["env_rmse_drop"]
        cl = pd["level_rmse_drop"]
        cs = pd["mel_lsd_drop"]
        g_str = "ANCHOR" if arm == "s10_refclock" else ("**PASS**" if r["ceiling_gate_pass"] else "FAIL")
        lines.append(
            f"| `{arm}` | {r['pooled_env_rmse_db']:.2f} | {r['pooled_level_rmse_db']:.2f} | {r['pooled_shape_rmse_db']:.2f} | "
            f"{r['mel_lsd_db']:.3f} | {ce['mean']:+.2f} [{ce['lo95']:+.2f}, {ce['hi95']:+.2f}] | {cl['mean']:+.2f} | "
            f"{cs['mean']:+.3f} [{cs['lo95']:+.3f}, {cs['hi95']:+.3f}] | {g_str} |"
        )

    lines.extend([
        "",
        "## 6-Way Sub-Event Env RMSE (dB)",
        "",
        "| Arm | `stops_closure` | `stops_release_vot` | `fricatives` | `sonorants` | `vowels_boundary` | `vowels_interior` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in arm_names:
        sr = summary_arms[arm]["subevent_rmse_db"]
        lines.append(
            f"| `{arm}` | {sr['stops_closure']:.2f} | {sr['stops_release_vot']:.2f} | "
            f"{sr['fricatives']:.2f} | {sr['sonorants']:.2f} | "
            f"{sr['vowels_boundary']:.2f} | {sr['vowels_interior']:.2f} |"
        )

    (out / "result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"Saved C2-Oracle ceiling results to {out} in {result['elapsed_s']}s", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.out)


if __name__ == "__main__":
    main()
