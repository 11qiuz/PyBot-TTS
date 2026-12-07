"""C1-A Offline Physical Error Attribution (zero UTMOS22, zero WAV dumps, zero runtime edits).

Decomposes two open engineering accounts strictly from offline physical metrics and
in-memory synthesis:
  1. Account A — M19 2.026 dB Corpus-Retrieval Gap (``oracle_corpus_5bin`` 6.736 dB vs
     ``true_cep64_5bin`` 4.710 dB):
       - 1A: Float64 unclipped normalization roundtrip, ``bap_scale`` invariance, float16
             storage quantization, and self-injection retrieval sanity on 8 train utts.
       - 1B: M14 ``english_aligner.pkl`` vs Stage 10 train token bounds discrepancy on the
             same 8 train utts (boundary shift stats + cross-utterance oracle impact).
       - 1C: Single-variable retrieval-objective ablation (320-D vs 0:24 vs 1:24, true vs
             retrieved ``cep[0]``) & nested corpus-coverage curve (10/25/50/100% train IDs)
             on the 8 M17 ``reference_control`` probes.
  2. Account B — Stage 10's 12.9-13.9 dB Envelope Error (``clock`` and ``s10_refclock``):
       - Exact orthogonal MSE split: ``total_mse = level_mse + shape_mse``,
         ``level_mse = utt_dc_mse + phone_mean_mse + intra_phone_mse``,
         and Parseval DCT-band share of ``shape_mse``.
       - 6-way disjoint physical sub-event partition summing to 100% speech frames & MSE:
         ``stops_closure``, ``stops_release_vot``, ``fricatives``, ``sonorants``,
         ``vowels_boundary`` (<=20 ms edges), ``vowels_interior``.
       - Alignment shift sensitivity ([-2..+2] frames) and ``gain_db`` vs ``cep[0]`` check.
  3. Part 3 — Stage-by-Stage F0 Diagnostic (for Stage 2 / C1-B prep):
       - Traces every intermediate F0 curve in ``predict_en_prosody_stage10`` (Ridge,
         Accent, Pre-Declination, Post-Decl+BT, Post-qTA actual, Post-qTA voiced-only)
         warped onto ``ref_spans`` and reports joint-voiced Std Ratio, Corr, RMSE, Bias.

Run (offline evaluation env):
    PYTHONPATH = D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-eval-site;D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-ruler-site
    python -X utf8 -B -m tools.naturalness.c1a_error_attribution
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import math
from pathlib import Path
import pickle
import time
from typing import Any, Sequence
import zlib

import numpy as np
from scipy.signal import lfilter

from exp_20_pybot_larynx import EXP_DIR, HOP, N_BINS, N_CEP, N_FFT, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_lj_natural_repeats import lsd
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.crossling.align_en_stage10 import _bin_segment
from exp_20_pybot_larynx.crossling.en_articulation import VOICELESS_OBSTRUENTS, VOWEL_IPAS
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.crossling.en_prosody_stage10 import (
    _fallback_phone_dur_ms,
    _qta_smooth_2nd_order,
    compute_phone_prosody_context,
    extract_duration_features,
    extract_prosody_features,
    get_en_prosody_stage10_model,
    predict_en_prosody_stage10,
)
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import (
    build_en_stage10_control,
    get_en_stage10_knowledge,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_v6_vocoder import vocoder as v6_voc
from pybot_webui.presets import VoiceParams

from .b2b_env10 import build_phone_segments
from .m14_probe import put_on_clock, seed_for
from .m14_ruler import decode, level_match
from .m15_lj import align, analyze, load_aligner, speech_file
from .m15_lj_data import read_json, write_json
from .m15_lj_model import base_control, render
from .m19_diag import _reconstruct_5bin_span, _utt_log_ref
from .ruler_r1_data import SAMPLES, file_sha
from .ruler_r2_diag import _factor_cases

OUT = SAMPLES / "c1a_error_attribution"
TRAIN_TOKENS_PATH = EXP_DIR / "crossling_data/en_stage10_train_tokens.pkl"
DB_PER_NEPER = 20.0 / math.log(10.0)

STOPS_AFFR_IPAS = frozenset({"p", "pʰ", "t", "tʰ", "k", "kʰ", "b", "d", "ɡ", "g", "tʃ", "dʒ"})
FRICATIVE_IPAS = frozenset({"f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "h"})
SUBEVENT_NAMES = (
    "stops_closure",
    "stops_release_vot",
    "fricatives",
    "sonorants",
    "vowels_boundary",
    "vowels_interior",
)
CORPUS_FRACTIONS = (0.10, 0.25, 0.50, 1.00)


def mel_lsd_in_memory(mel_ref: np.ndarray, wave: np.ndarray) -> float:
    """Compute DTW Mel-LSD (dB) strictly in memory matching ``save_wave`` + ``pcm_distance``."""
    matched, _ = level_match(wave)
    return float(lsd(mel_ref, mel_frames(visible_wave(matched), SR)))


def _disjoint_phone_group_ids(speech_mask: np.ndarray, phone_spans: np.ndarray) -> np.ndarray:
    """Map each True frame in ``speech_mask`` to a unique phone index (or -1 if unassigned)."""
    n_fr = len(speech_mask)
    group_full = np.full(n_fr, -1, dtype=np.int32)
    for pi, (a_raw, b_raw) in enumerate(np.asarray(phone_spans, dtype=int)):
        a = max(0, min(n_fr, int(a_raw)))
        b = max(a, min(n_fr, int(b_raw)))
        if b > a:
            unassigned = group_full[a:b] < 0
            group_full[a:b][unassigned] = pi
    return group_full[speech_mask]


def decompose_env_mse(
    pred_env: np.ndarray,
    ref_env: np.ndarray,
    speech_mask: np.ndarray,
    phone_spans: np.ndarray,
) -> dict[str, Any]:
    """Exact orthogonal MSE decomposition of dB envelope error over ``speech_mask``.

    Verifies:
      - ``total_mse == level_mse + shape_mse``
      - ``level_mse == utt_dc_mse + phone_mean_mse + intra_phone_mse``
      - ``shape_mse == cep1_9_mse + cep10_23_mse + cep24_63_mse + cep64_plus_mse``
    """
    mask = np.asarray(speech_mask, dtype=bool).ravel()
    if not np.any(mask):
        raise ValueError("Cannot decompose MSE on an empty speech_mask")

    err_db = (np.asarray(pred_env, dtype=np.float64)[mask] - np.asarray(ref_env, dtype=np.float64)[mask]) * DB_PER_NEPER
    n_bins = err_db.shape[1]
    lvl_err = np.mean(err_db, axis=1)
    shp_err = err_db - lvl_err[:, None]

    total_mse = float(np.mean(err_db * err_db))
    level_mse = float(np.mean(lvl_err * lvl_err))
    shape_mse = float(np.mean(shp_err * shp_err))

    # 3-way orthogonal projection of level error onto nested subspaces:
    # constant (utterance DC) < piecewise-constant per phone < full frame trajectory.
    gids = _disjoint_phone_group_ids(mask, phone_spans)
    utt_dc = float(np.mean(lvl_err))
    phone_mean_frame = np.empty_like(lvl_err)
    for gid in np.unique(gids):
        sel = gids == gid
        phone_mean_frame[sel] = float(np.mean(lvl_err[sel]))
    phone_dev = phone_mean_frame - utt_dc
    intra_dev = lvl_err - phone_mean_frame

    utt_dc_mse = utt_dc * utt_dc
    phone_mean_mse = float(np.mean(phone_dev * phone_dev))
    intra_phone_mse = float(np.mean(intra_dev * intra_dev))

    # Exact Parseval DCT-II decomposition of zero-mean spectral shape residual.
    # Because shp_err has zero mean per frame, ortho-DCT c[:, 0] == 0 identically.
    cep_full = log_env_to_cep(shp_err, n_cep=n_bins)
    band_e = np.mean(cep_full * cep_full, axis=0) / float(n_bins)
    cep0_mse = float(band_e[0])
    cep1_9_mse = float(np.sum(band_e[1:10]))
    cep10_23_mse = float(np.sum(band_e[10:24]))
    cep24_63_mse = float(np.sum(band_e[24:64]))
    cep64_plus_mse = float(np.sum(band_e[64:]))

    tol_total = max(total_mse, 1e-12)
    if abs((level_mse + shape_mse) - total_mse) / tol_total >= 1e-6:
        raise AssertionError(f"Level+Shape != Total MSE: {level_mse + shape_mse} vs {total_mse}")
    if abs((utt_dc_mse + phone_mean_mse + intra_phone_mse) - level_mse) / max(level_mse, 1e-12) >= 1e-6:
        raise AssertionError("3-way level decomposition failed orthogonality")
    shape_sum = cep0_mse + cep1_9_mse + cep10_23_mse + cep24_63_mse + cep64_plus_mse
    if abs(shape_sum - shape_mse) / max(shape_mse, 1e-12) >= 1e-6:
        raise AssertionError(f"Parseval DCT band sum != shape_mse: {shape_sum} vs {shape_mse}")

    return {
        "n_frames": int(err_db.shape[0]),
        "total_mse": total_mse,
        "env_rmse_db": float(math.sqrt(total_mse)),
        "level_mse": level_mse,
        "level_rmse_db": float(math.sqrt(level_mse)),
        "shape_mse": shape_mse,
        "shape_rmse_db": float(math.sqrt(shape_mse)),
        "level_share_pct": 100.0 * level_mse / tol_total,
        "shape_share_pct": 100.0 * shape_mse / tol_total,
        "level_split": {
            "utt_dc_mse": utt_dc_mse,
            "phone_mean_mse": phone_mean_mse,
            "intra_phone_mse": intra_phone_mse,
            "utt_dc_share_pct": 100.0 * utt_dc_mse / tol_total,
            "phone_mean_share_pct": 100.0 * phone_mean_mse / tol_total,
            "intra_phone_share_pct": 100.0 * intra_phone_mse / tol_total,
        },
        "shape_split": {
            "cep1_9_mse": cep1_9_mse,
            "cep10_23_mse": cep10_23_mse,
            "cep24_63_mse": cep24_63_mse,
            "cep64_plus_mse": cep64_plus_mse,
            "cep1_9_share_pct": 100.0 * cep1_9_mse / tol_total,
            "cep10_23_share_pct": 100.0 * cep10_23_mse / tol_total,
            "cep24_63_share_pct": 100.0 * cep24_63_mse / tol_total,
            "cep64_plus_share_pct": 100.0 * cep64_plus_mse / tol_total,
        },
    }


def build_physical_subevent_masks(
    n_fr: int,
    phones: Sequence[dict[str, Any]],
    spans: np.ndarray,
    ref_log_env: np.ndarray,
    *,
    burst_jump_db: float = 3.0,
    vowel_edge_frames: int = 4,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Partition speech frames into 6 strictly disjoint physical sub-event buckets."""
    spans_arr = np.asarray(spans, dtype=int)
    if len(spans_arr) != len(phones):
        raise ValueError(f"Expected {len(phones)} spans, got {len(spans_arr)}")
    if len(ref_log_env) != n_fr:
        raise ValueError(f"Expected {n_fr} ref_log_env frames, got {len(ref_log_env)}")

    masks = {name: np.zeros(n_fr, dtype=bool) for name in SUBEVENT_NAMES}
    assigned = np.zeros(n_fr, dtype=bool)
    lvl_db = np.mean(np.asarray(ref_log_env, dtype=np.float64), axis=1) * DB_PER_NEPER

    for ph, (a_raw, b_raw) in zip(phones, spans_arr):
        a = max(0, min(n_fr, int(a_raw)))
        b = max(a, min(n_fr, int(b_raw)))
        if b <= a:
            continue
        ipa = str(ph.get("ipa", "")).replace("_coda", "").strip()
        avail = ~assigned[a:b]
        if not np.any(avail):
            continue

        nf = b - a
        if ipa in STOPS_AFFR_IPAS:
            if nf == 1:
                masks["stops_release_vot"][a:b] |= avail
            else:
                diffs = np.diff(lvl_db[a:b])
                k_max = int(np.argmax(diffs))
                split_fr = (a + k_max + 1) if float(diffs[k_max]) > burst_jump_db else (a + nf // 2)
                split_fr = max(a, min(b - 1, split_fr))
                if split_fr > a:
                    masks["stops_closure"][a:split_fr] |= avail[: split_fr - a]
                masks["stops_release_vot"][split_fr:b] |= avail[split_fr - a :]
        elif ipa in FRICATIVE_IPAS:
            masks["fricatives"][a:b] |= avail
        elif ipa in VOWEL_IPAS:
            edge = min(vowel_edge_frames, nf)
            bnd = np.zeros(nf, dtype=bool)
            bnd[:edge] = True
            bnd[max(0, nf - edge) :] = True
            masks["vowels_boundary"][a:b] |= avail & bnd
            masks["vowels_interior"][a:b] |= avail & (~bnd)
        else:
            masks["sonorants"][a:b] |= avail

        assigned[a:b] = True

    union = np.zeros(n_fr, dtype=bool)
    for name in SUBEVENT_NAMES:
        overlap = union & masks[name]
        if np.any(overlap):
            raise AssertionError(f"Non-disjoint subevent mask {name}")
        union |= masks[name]
    if not np.array_equal(union, assigned):
        raise AssertionError("Subevent masks do not cover 100% of speech frames")
    return assigned, masks


def compute_subevent_breakdown(
    pred_env: np.ndarray,
    ref_env: np.ndarray,
    speech_mask: np.ndarray,
    subevent_masks: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Attribute speech MSE, level MSE, and shape MSE across the 6 disjoint sub-event masks."""
    n_speech = int(np.sum(speech_mask))
    err_all = (np.asarray(pred_env, dtype=np.float64) - np.asarray(ref_env, dtype=np.float64)) * DB_PER_NEPER
    lvl_all = np.mean(err_all, axis=1)
    shp_all = err_all - lvl_all[:, None]

    speech_sq_sum = float(np.sum(err_all[speech_mask] ** 2))
    out: dict[str, dict[str, float]] = {}
    for name in SUBEVENT_NAMES:
        m = subevent_masks[name]
        cnt = int(np.sum(m))
        if cnt == 0:
            out[name] = {
                "n_frames": 0,
                "frame_pct": 0.0,
                "mse_share_pct": 0.0,
                "level_mse_share_pct": 0.0,
                "shape_mse_share_pct": 0.0,
                "env_rmse_db": 0.0,
                "level_rmse_db": 0.0,
                "shape_rmse_db": 0.0,
            }
            continue
        e = err_all[m]
        lv = lvl_all[m]
        sh = shp_all[m]
        tot_sum = float(np.sum(e * e))
        lvl_sum = float(np.sum(lv * lv)) * float(err_all.shape[1])
        shp_sum = float(np.sum(sh * sh))
        out[name] = {
            "n_frames": cnt,
            "frame_pct": 100.0 * cnt / max(1, n_speech),
            "mse_share_pct": 100.0 * tot_sum / max(speech_sq_sum, 1e-12),
            "level_mse_share_pct": 100.0 * lvl_sum / max(speech_sq_sum, 1e-12),
            "shape_mse_share_pct": 100.0 * shp_sum / max(speech_sq_sum, 1e-12),
            "env_rmse_db": float(math.sqrt(float(np.mean(e * e)))),
            "level_rmse_db": float(math.sqrt(float(np.mean(lv * lv)))),
            "shape_rmse_db": float(math.sqrt(float(np.mean(sh * sh)))),
        }
    return out


def compute_shift_sensitivity(
    pred_env: np.ndarray,
    ref_env: np.ndarray,
    speech_mask: np.ndarray,
    phone_spans: np.ndarray,
    deltas: Sequence[int] = (-2, -1, 0, 1, 2),
) -> dict[str, float]:
    """Bound alignment jitter error by shifting ``pred_env`` by ``delta`` frames."""
    n_fr = len(speech_mask)
    idx_speech = np.flatnonzero(speech_mask)

    def _rmse_at_shift(env_in: np.ndarray, d: int, sl: np.ndarray) -> float:
        src = np.clip(sl - d, 0, n_fr - 1)
        diff = (env_in[src] - ref_env[sl]) * DB_PER_NEPER
        return float(math.sqrt(float(np.mean(diff * diff))))

    by_delta = {int(d): _rmse_at_shift(pred_env, int(d), idx_speech) for d in deltas}
    best_utt_delta = min(by_delta, key=lambda d: by_delta[d])

    # Per-phone optimal small shift (keeps span clamped to utterance bounds)
    per_phone_sq = 0.0
    per_phone_cnt = 0
    for a_raw, b_raw in np.asarray(phone_spans, dtype=int):
        a = max(0, min(n_fr, int(a_raw)))
        b = max(a, min(n_fr, int(b_raw)))
        if b <= a:
            continue
        sl = np.arange(a, b, dtype=np.intp)
        best_sq = min(
            float(np.sum(((pred_env[np.clip(sl - int(d), 0, n_fr - 1)] - ref_env[sl]) * DB_PER_NEPER) ** 2))
            for d in deltas
        )
        per_phone_sq += best_sq
        per_phone_cnt += (b - a) * ref_env.shape[1]

    return {
        "zero_shift_rmse_db": by_delta[0],
        "best_utt_shift_frames": int(best_utt_delta),
        "best_utt_shift_rmse_db": by_delta[best_utt_delta],
        "utt_shift_gain_db": by_delta[0] - by_delta[best_utt_delta],
        "per_phone_best_shift_rmse_db": float(math.sqrt(per_phone_sq / max(1, per_phone_cnt))),
        "per_phone_shift_gain_db": by_delta[0] - float(math.sqrt(per_phone_sq / max(1, per_phone_cnt))),
    }


def _load_stage10_train_data(path: Path = TRAIN_TOKENS_PATH) -> dict[str, Any]:
    with path.open("rb") as fh:
        return pickle.load(fh)


def _audit_account_a_1a_1b(
    train_data: dict[str, Any],
    aligner: Any,
    pools_by_ipa: dict[str, dict[str, Any]],
    *,
    n_utts: int = 8,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run 1A (roundtrip + bap_scale + self-injection) and 1B (aligner shift check)."""
    train_ids = set(train_data.get("train_ids") or [])
    cands = [
        u for u in train_data["utterances"]
        if str(u["id"]) in train_ids
        and str(u.get("speaker", "")) == "ljspeech"
        and (REPO_ROOT / str(u["wav_path"])).is_file()
    ]
    cands.sort(key=lambda u: str(u["id"]))
    if not cands:
        raise FileNotFoundError("No Stage 10 training WAV files found on disk for Account A 1A/1B")
    picks = [cands[int(i)] for i in np.linspace(0, len(cands) - 1, min(n_utts, len(cands)), dtype=int)]

    tok_by_utt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pick_ids = {str(u["id"]) for u in picks}
    for tok in train_data["tokens"]:
        uid = str(tok["utt_id"])
        if uid in pick_ids:
            tok_by_utt[uid].append(tok)

    roundtrip_max_diffs: list[float] = []
    bap_inv_diffs: list[float] = []
    fp16_quant_maes: list[float] = []
    self_pick_exact = 0
    self_pick_total = 0
    self_pick_dists: list[float] = []
    rows_1a = []

    abs_start_shifts: list[int] = []
    abs_end_shifts: list[int] = []
    rows_1b = []
    train_true_lsds: list[float] = []
    m14_true_lsds: list[float] = []
    train_oracle_lsds: list[float] = []
    m14_oracle_lsds: list[float] = []

    for u in picks:
        uid = str(u["id"])
        x, sr_file = v6_voc.read_wav_mono(REPO_ROOT / str(u["wav_path"]))
        if sr_file != SR:
            raise ValueError(f"Expected {SR} Hz, got {sr_file} for {uid}")
        xa = x[int(u["trim_s0"]) : int(u["trim_s1"])]

        env_b1, f0_1, v_1, bap_1 = analyze_true_harmonic_env(xa, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=1.0)
        env_b05, _, _, _ = analyze_true_harmonic_env(xa, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=0.50)
        bap_inv = float(np.max(np.abs(env_b1 - env_b05)))
        bap_inv_diffs.append(bap_inv)

        ref = LarynxControl(f0_1, v_1, env_b1, bap_1, n_samples=len(xa))
        log_ref = _utt_log_ref(ref)
        cep_raw = log_env_to_cep(env_b1, n_cep=N_CEP)
        cep_norm = log_env_to_cep(env_b1 - log_ref, n_cep=N_CEP)

        utoks = sorted(tok_by_utt[uid], key=lambda t: int(t["phone_idx"]))
        max_rt = 0.0
        for tok in utoks:
            a, b = int(tok["p_start"]), int(tok["p_end"])
            nf = max(1, b - a)
            rec_raw = _reconstruct_5bin_span(_bin_segment(cep_raw[a:b], 5), nf)
            c5_norm = _bin_segment(cep_norm[a:b], 5)
            rec_norm = _reconstruct_5bin_span(c5_norm, nf) + log_ref
            max_rt = max(max_rt, float(np.max(np.abs(rec_raw - rec_norm))))

            fp16_mae = float(np.mean(np.abs(c5_norm - np.asarray(tok["cep_5"], dtype=np.float64))))
            fp16_quant_maes.append(fp16_mae)

            pool = pools_by_ipa[str(tok["ipa"])]
            cand = pool["cep"]
            q = c5_norm.astype(np.float32)
            d_all = np.sum((cand - q[None, :, :]) ** 2, axis=(1, 2))
            best_i = int(np.argmin(d_all))
            self_pick_total += 1
            if str(pool["utt_id"][best_i]) == uid:
                self_pick_exact += 1
            self_pick_dists.append(float(d_all[best_i]))

        if max_rt >= 1e-4:
            raise AssertionError(f"1A normalization roundtrip exceeded 1e-4 nepers on {uid}: {max_rt}")
        roundtrip_max_diffs.append(max_rt)
        rows_1a.append({"id": uid, "max_roundtrip_neper": max_rt, "bap_scale_env_diff": bap_inv})

        # 1B: compare Stage 10 train bounds vs M14 aligner bounds on the exact same audio/plan
        plan = plan_en_v2(str(u["text"]))
        phones = list(plan.get("phones") or [])
        train_spans = np.asarray([(int(t["p_start"]), int(t["p_end"])) for t in utoks], dtype=int)
        if len(phones) != len(train_spans):
            continue
        m14_spans = align(aligner, xa, ref, phones)
        s_diff = np.abs(m14_spans[:, 0] - train_spans[:, 0]).astype(int)
        e_diff = np.abs(m14_spans[:, 1] - train_spans[:, 1]).astype(int)
        abs_start_shifts.extend(s_diff.tolist())
        abs_end_shifts.extend(e_diff.tolist())

        # Evaluate true_cep64_5bin and leave-utterance-out oracle_320_eq under both alignments
        mel_ref = mel_frames(visible_wave(level_match(xa)[0]), SR)
        seed = seed_for(uid)
        _, base_spans, base, subharm = base_control(str(u["text"]), seed)
        for label, sp_arr, tr_lst, or_lst in (
            ("train_bounds", train_spans, train_true_lsds, train_oracle_lsds),
            ("m14_bounds", m14_spans, m14_true_lsds, m14_oracle_lsds),
        ):
            clk = put_on_clock(base, base_spans, ref, sp_arr)
            n_fr = len(ref.voiced)
            env_t = np.full((n_fr, N_BINS), -16.0, dtype=np.float64)
            env_o = np.full((n_fr, N_BINS), -16.0, dtype=np.float64)
            for ph, (aa, bb) in zip(phones, sp_arr):
                if bb <= aa:
                    continue
                nf = int(bb - aa)
                t_raw = _bin_segment(cep_raw[aa:bb], 5)
                env_t[aa:bb] = np.clip(_reconstruct_5bin_span(t_raw, nf), -16.0, 6.0)
                q_norm = _bin_segment(cep_norm[aa:bb], 5).astype(np.float32)
                pool = pools_by_ipa[str(ph["ipa"])]
                valid_mask = pool["utt_id"] != uid
                d_mat = np.sum((pool["cep"] - q_norm[None, :, :]) ** 2, axis=(1, 2))
                d_mat = np.where(valid_mask, d_mat, np.inf)
                best_i = int(np.argmin(d_mat))
                env_o[aa:bb] = np.clip(_reconstruct_5bin_span(pool["cep"][best_i].astype(np.float64), nf) + log_ref, -16.0, 6.0)

            ct = clk.copy()
            ct.log_env = env_t
            co = clk.copy()
            co.log_env = env_o
            tr_lst.append(mel_lsd_in_memory(mel_ref, render(ct, seed, subharm)))
            or_lst.append(mel_lsd_in_memory(mel_ref, render(co, seed, subharm)))

        rows_1b.append({
            "id": uid,
            "n_phones": len(phones),
            "median_abs_shift_fr": float(np.median(np.concatenate([s_diff, e_diff]))),
            "frac_gt2fr": float(np.mean(np.concatenate([s_diff, e_diff]) > 2)),
            "train_true_lsd": train_true_lsds[-1],
            "m14_true_lsd": m14_true_lsds[-1],
            "train_oracle_lsd": train_oracle_lsds[-1],
            "m14_oracle_lsd": m14_oracle_lsds[-1],
        })

    all_edge_shifts = np.asarray(abs_start_shifts + abs_end_shifts, dtype=np.float64)
    summary_1a = {
        "n_utts": len(picks),
        "n_tokens": self_pick_total,
        "max_roundtrip_neper": float(max(roundtrip_max_diffs)),
        "max_bap_scale_env_diff": float(max(bap_inv_diffs)),
        "mean_fp16_quant_mae": float(np.mean(fp16_quant_maes)),
        "max_fp16_quant_mae": float(np.max(fp16_quant_maes)),
        "self_injection_exact_rate": float(self_pick_exact / max(1, self_pick_total)),
        "self_injection_max_sq_dist": float(max(self_pick_dists)),
        "rows": rows_1a,
    }
    summary_1b = {
        "n_utts": len(rows_1b),
        "n_edges": int(all_edge_shifts.size),
        "edge_shift_median_fr": float(np.median(all_edge_shifts)),
        "edge_shift_mean_fr": float(np.mean(all_edge_shifts)),
        "edge_shift_p90_fr": float(np.percentile(all_edge_shifts, 90)),
        "edge_shift_median_ms": float(np.median(all_edge_shifts) * 5.0),
        "edge_shift_p90_ms": float(np.percentile(all_edge_shifts, 90) * 5.0),
        "frac_shift_gt_2fr": float(np.mean(all_edge_shifts > 2.0)),
        "train_bounds_true_5bin_lsd": float(np.mean(train_true_lsds)),
        "m14_bounds_true_5bin_lsd": float(np.mean(m14_true_lsds)),
        "train_bounds_oracle_320_lsd": float(np.mean(train_oracle_lsds)),
        "m14_bounds_oracle_320_lsd": float(np.mean(m14_oracle_lsds)),
        "rows": rows_1b,
    }
    return summary_1a, summary_1b


def _score_cep5_variant(
    env_pred: np.ndarray,
    cep_pred_norm: np.ndarray,
    cep_ref_norm: np.ndarray,
    ref_log_env: np.ndarray,
    speech_mask: np.ndarray,
    mel_ref: np.ndarray,
    clk: LarynxControl,
    seed: int,
    subharm: float,
) -> dict[str, float]:
    c = clk.copy()
    c.log_env = env_pred
    lsd_db = mel_lsd_in_memory(mel_ref, render(c, seed, subharm))
    err_env = (env_pred[speech_mask] - ref_log_env[speech_mask]) * DB_PER_NEPER
    d_cep = cep_pred_norm[speech_mask] - cep_ref_norm[speech_mask]
    return {
        "mel_lsd_db": float(lsd_db),
        "speech_env_rmse_db": float(math.sqrt(float(np.mean(err_env * err_env)))),
        "cep0_rmse": float(math.sqrt(float(np.mean(d_cep[:, 0] ** 2)))),
        "cep1_23_rmse": float(math.sqrt(float(np.mean(d_cep[:, 1:24] ** 2)))),
        "cep24_63_rmse": float(math.sqrt(float(np.mean(d_cep[:, 24:64] ** 2)))),
    }


def _reconstruct_from_picked_tokens(
    phones: Sequence[dict[str, Any]],
    ref_spans: np.ndarray,
    picked_cep5: Sequence[np.ndarray],
    target_5_norm: Sequence[np.ndarray],
    log_ref: float,
    n_fr: int,
    *,
    replace_cep0: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    env = np.full((n_fr, N_BINS), -16.0, dtype=np.float64)
    cep_fr = np.zeros((n_fr, N_CEP), dtype=np.float64)
    for (a, b), tok_c5, tgt_c5 in zip(ref_spans, picked_cep5, target_5_norm):
        if b <= a:
            continue
        nf = int(b - a)
        use_c5 = np.asarray(tok_c5, dtype=np.float64).copy()
        if replace_cep0:
            use_c5[:, 0] = tgt_c5[:, 0]
        rec_env = _reconstruct_5bin_span(use_c5, nf)
        env[a:b] = np.clip(rec_env + log_ref, -16.0, 6.0)
        cep_fr[a:b] = log_env_to_cep(env[a:b] - log_ref, n_cep=N_CEP)
    return env, cep_fr


def trace_stage10_f0_stages(
    text: str,
    *,
    seed: int,
    base_f0_hz: float,
    ref_voiced_expected: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Read-only replica of ``predict_en_prosody_stage10`` exposing all F0 pipeline stages."""
    plan = plan_en_v2(text, is_clause_final=True, is_question=None)
    mdl = get_en_prosody_stage10_model()
    eff_base_f0 = float(np.clip(float(base_f0_hz), 60.0, 460.0))
    phones = [dict(p) for p in plan.get("phones", [])]
    n_p = len(phones)
    for ph in phones:
        ph["is_question"] = bool(plan.get("is_question", False))
    ctxs = compute_phone_prosody_context(phones, is_clause_final=True)

    if mdl.loaded:
        X_dur = extract_duration_features(
            ctxs,
            allo_map=mdl.allo_map, ipa_map=mdl.ipa_map, ctx_map=mdl.ctx_map,
            as_map=mdl.as_map, fw_map=mdl.fw_map, pbg_map=mdl.pbg_map,
            nbg_map=mdl.nbg_map, tbg_map=mdl.tbg_map,
        )
        X_pros = extract_prosody_features(
            ctxs,
            allo_map=mdl.allo_map, ipa_map=mdl.ipa_map, ctx_map=mdl.ctx_map, fw_map=mdl.fw_map,
        )
        raw_durs = np.clip(X_dur @ mdl.w_dur, 20.0, 310.0)
        f0_5_pred = np.clip(X_pros @ mdl.w_f0_5, -10.0, 10.0)
    else:
        raw_durs = np.array([_fallback_phone_dur_ms(c) for c in ctxs], dtype=np.float64)
        f0_5_pred = np.zeros((n_p, 5), dtype=np.float64)

    prm = mdl.params
    spans: list[dict[str, Any]] = []
    cur_fr = 0
    for i, c in enumerate(ctxs):
        d_eff = float(np.clip(raw_durs[i], 20.0, 320.0))
        nf = max(1, int(round(d_eff / 5.0)))
        spans.append({"phone_idx": i, "start_fr": cur_fr, "end_fr": cur_fr + nf, "is_pause": False})
        cur_fr += nf
        p_ms = float(c["pause_after_ms"])
        if i < n_p - 1 and p_ms >= 45.0:
            n_sil = max(1, int(round((p_ms * 0.65) / 5.0)))
            spans.append({"phone_idx": -1, "start_fr": cur_fr, "end_fr": cur_fr + n_sil, "is_pause": True})
            cur_fr += n_sil

    n_fr = cur_fr
    f0_ridge_fr = np.zeros(n_fr, dtype=np.float64)
    f0_acc_fr = np.zeros(n_fr, dtype=np.float64)
    speech_mask = np.zeros(n_fr, dtype=bool)
    non_voiceless_mask = np.zeros(n_fr, dtype=bool)
    xp5 = np.linspace(0.0, 1.0, 5, dtype=np.float64)

    w_ridge = float(prm.get("f0_ridge_w", 0.72))
    w_acc = float(prm.get("f0_accent_w", 0.88))
    nuc_boost = float(prm.get("f0_nuc_boost_st", 1.65))
    cnt_boost = float(prm.get("f0_content_boost_st", 1.05))
    sec_boost = float(prm.get("f0_sec_boost_st", 0.30))
    func_trough = float(prm.get("f0_func_trough_st", -0.95))

    for sp_row in spans:
        a, b = sp_row["start_fr"], sp_row["end_fr"]
        if sp_row["is_pause"] or b <= a:
            continue
        pi = sp_row["phone_idx"]
        c = ctxs[pi]
        nf = b - a
        speech_mask[a:b] = True
        if str(phones[pi].get("ipa", "ə")) not in VOICELESS_OBSTRUENTS:
            non_voiceless_mask[a:b] = True

        u = np.linspace(0.0, 1.0, nf, dtype=np.float64)
        f0_ridge_fr[a:b] = np.interp(u, xp5, f0_5_pred[pi])
        hat = 0.35 + 0.65 * (0.5 - 0.5 * np.cos(math.tau * u))
        if c["is_vowel"]:
            if c["is_nuclear"] and c["stress_b"] == 1:
                f0_acc_fr[a:b] = nuc_boost * hat
            elif not c["is_func"] and c["stress_b"] == 1:
                f0_acc_fr[a:b] = cnt_boost * hat
            elif c["stress_b"] == 2:
                f0_acc_fr[a:b] = sec_boost * hat
            elif c["is_func"] and c["stress_b"] == 0:
                f0_acc_fr[a:b] = func_trough
            elif c["stress_b"] == 0:
                f0_acc_fr[a:b] = -0.35
        else:
            prev_s = ctxs[pi - 1]["stress_b"] if pi > 0 else -1
            next_s = ctxs[pi + 1]["stress_b"] if pi + 1 < n_p else -1
            if c["is_func"]:
                f0_acc_fr[a:b] = 0.70 * func_trough
            elif next_s == 1 or prev_s == 1:
                f0_acc_fr[a:b] = 0.45 * cnt_boost
            elif next_s == 0 and prev_s == 0:
                f0_acc_fr[a:b] = -0.35

    ridge_comp = w_ridge * f0_ridge_fr
    acc_comp = w_acc * f0_acc_fr
    pre_decl = ridge_comp + acc_comp

    post_decl_bt = pre_decl.copy()
    decl_span = float(prm.get("f0_decl_span_st", 1.35))
    u_cl = np.linspace(0.0, 1.0, n_fr, dtype=np.float64)
    decl_st = 0.5 * decl_span - decl_span * u_cl
    decl_mid = 0.5 * decl_span - 0.5 * decl_span
    if np.any(speech_mask):
        med_base = float(np.median(post_decl_bt[speech_mask]))
        post_decl_bt[speech_mask] = (post_decl_bt[speech_mask] - med_base) + decl_st[speech_mask]
        post_decl_bt[speech_mask] += decl_mid - float(np.median(post_decl_bt[speech_mask]))

    q_flag = bool(plan.get("is_question", False))
    if np.any(speech_mask):
        sp_idx = np.where(speech_mask)[0]
        tail_n = min(sp_idx.size, 34 if q_flag else 30)
        if tail_n >= 4:
            tail_pos = sp_idx[-tail_n:]
            u_tail = np.linspace(0.0, 1.0, tail_n, dtype=np.float64)
            if q_flag:
                post_decl_bt[tail_pos] += float(prm.get("f0_q_rise_st", 2.80)) * (u_tail ** 1.35)
            else:
                post_decl_bt[tail_pos] -= float(prm.get("f0_s_fall_st", 1.50)) * (u_tail ** 1.30)

    tau_ms = float(prm.get("f0_qta_tau_ms", 22.0))

    def _smooth_runs(arr: np.ndarray, mask_run: np.ndarray) -> np.ndarray:
        out_st = np.zeros(n_fr, dtype=np.float64)
        idx = 0
        while idx < n_fr:
            if not mask_run[idx]:
                idx += 1
                continue
            end = idx + 1
            while end < n_fr and mask_run[end]:
                end += 1
            out_st[idx:end] = _qta_smooth_2nd_order(arr[idx:end], tau_ms=tau_ms, hop_ms=5.0)
            idx = end
        return out_st

    post_qta_actual = _smooth_runs(post_decl_bt, speech_mask)
    post_qta_voiced_only = _smooth_runs(post_decl_bt, non_voiceless_mask)

    cf0_vl = float(prm.get("f0_cf0_vl_st", 0.60))
    ar1_sig = float(prm.get("f0_ar1_sigma", 0.145))
    ar1_rho = float(prm.get("f0_ar1_rho", 0.72))
    ar1_delta = np.zeros(n_fr, dtype=np.float64)
    if ar1_sig > 0.0 and n_fr > 4 and np.any(speech_mask):
        rng = np.random.default_rng(zlib.crc32(f"en_s10|{int(seed)}|{n_p}".encode("utf-8")) & 0xFFFFFFFF)
        eps = rng.normal(0.0, ar1_sig * math.sqrt(max(1e-4, 1.0 - ar1_rho * ar1_rho)), size=n_fr)
        ar1_delta = np.clip(lfilter((1.0,), (1.0, -ar1_rho), eps), -0.50, 0.50)

    cf0_delta = np.zeros(n_fr, dtype=np.float64)
    for sp_row in spans:
        if sp_row["is_pause"]:
            continue
        pi = sp_row["phone_idx"]
        c = ctxs[pi]
        if c["is_vowel"] and c["prev_ipa"] in VOICELESS_OBSTRUENTS:
            a, b = sp_row["start_fr"], sp_row["end_fr"]
            k_len = min(4, b - a)
            if k_len > 0:
                cf0_delta[a : a + k_len] += cf0_vl * np.exp(-np.arange(k_len, dtype=np.float64) * 5.0 / 14.0)

    # For intermediate stages add the same utterance median anchor so Hz conversion is well-centered;
    # for post_qta_actual / post_qta_voiced_only include the exact CF0 + AR(1) terms to verify exact match.
    stages_st = {
        "f0_ridge_only": ridge_comp,
        "f0_accent_only": acc_comp,
        "f0_target_pre_decl": pre_decl,
        "f0_target_post_decl_bt": post_decl_bt,
        "f0_post_qta_actual": post_qta_actual + cf0_delta + ar1_delta,
        "f0_post_qta_voiced_only": post_qta_voiced_only + cf0_delta + ar1_delta,
    }
    if ref_voiced_expected is not None and len(ref_voiced_expected) != n_fr:
        raise AssertionError(f"Traced frame count {n_fr} != base {len(ref_voiced_expected)}")

    stages_hz: dict[str, np.ndarray] = {}
    for k, st_arr in stages_st.items():
        hz = np.zeros(n_fr, dtype=np.float64)
        hz[speech_mask] = np.clip(eff_base_f0 * (2.0 ** (st_arr[speech_mask] / 12.0)), 60.0, 480.0)
        stages_hz[k] = hz
    return stages_hz


def compute_f0_stage_metrics(pred_f0_hz: np.ndarray, pred_voiced: np.ndarray, ref_f0_hz: np.ndarray, ref_voiced: np.ndarray) -> dict[str, float | int | None]:
    jv = pred_voiced & ref_voiced & (pred_f0_hz > 40.0) & (ref_f0_hz > 40.0)
    n_jv = int(np.sum(jv))
    if n_jv < 2:
        return {"n_joint_voiced": n_jv, "std_ratio": None, "corr": None, "rmse_st": None, "bias_st": None}
    p_st = 12.0 * np.log2(pred_f0_hz[jv])
    r_st = 12.0 * np.log2(ref_f0_hz[jv])
    p_sd = float(np.std(p_st))
    r_sd = float(np.std(r_st))
    return {
        "n_joint_voiced": n_jv,
        "std_ratio": float(p_sd / r_sd) if r_sd > 1e-9 else None,
        "corr": float(np.corrcoef(p_st, r_st)[0, 1]) if (p_sd > 1e-9 and r_sd > 1e-9) else None,
        "rmse_st": float(math.sqrt(float(np.mean((p_st - r_st) ** 2)))),
        "bias_st": float(np.mean(p_st - r_st)),
    }


def _aggregate_f0_pooled(pairs: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> dict[str, float | int | None]:
    p_list, r_list = [], []
    for pf, pv, rf, rv in pairs:
        jv = pv & rv & (pf > 40.0) & (rf > 40.0)
        if np.any(jv):
            p_list.append(12.0 * np.log2(pf[jv]))
            r_list.append(12.0 * np.log2(rf[jv]))
    if not p_list:
        return {"n_joint_voiced": 0, "std_ratio": None, "corr": None, "rmse_st": None, "bias_st": None}
    p_all = np.concatenate(p_list)
    r_all = np.concatenate(r_list)
    p_sd = float(np.std(p_all))
    r_sd = float(np.std(r_all))
    return {
        "n_joint_voiced": int(p_all.size),
        "std_ratio": float(p_sd / r_sd) if r_sd > 1e-9 else None,
        "corr": float(np.corrcoef(p_all, r_all)[0, 1]) if (p_sd > 1e-9 and r_sd > 1e-9) else None,
        "rmse_st": float(math.sqrt(float(np.mean((p_all - r_all) ** 2)))),
        "bias_st": float(np.mean(p_all - r_all)),
    }


def run(out: Path = OUT, log=print) -> dict[str, Any]:
    t0 = time.perf_counter()
    short, long = _factor_cases()
    probe_cases = short + long
    probe_set = set(probe_cases)
    ref_rows = {
        r["id"]: r
        for r in read_json(SAMPLES / "m17_vowel_trajectory/reference_control/result.json")["rows"]
    }

    log("Loading Stage 10 training tokens...", flush=True)
    train_data = _load_stage10_train_data()
    train_ids = sorted(str(u) for u in (train_data.get("train_ids") or []))
    if set(train_ids) & probe_set:
        raise AssertionError(f"Leakage between train_ids and probe cases: {set(train_ids) & probe_set}")

    # Assign nested deterministic tiers (10%, 25%, 50%, 100%) across train_ids
    rng = np.random.default_rng(2026)
    perm_ids = list(train_ids)
    rng.shuffle(perm_ids)
    utt_tier: dict[str, int] = {}
    n_train = len(perm_ids)
    cut_10 = max(1, int(round(0.10 * n_train)))
    cut_25 = max(cut_10 + 1, int(round(0.25 * n_train)))
    cut_50 = max(cut_25 + 1, int(round(0.50 * n_train)))
    for idx_u, uid_tr in enumerate(perm_ids):
        if idx_u < cut_10:
            utt_tier[uid_tr] = 0
        elif idx_u < cut_25:
            utt_tier[uid_tr] = 1
        elif idx_u < cut_50:
            utt_tier[uid_tr] = 2
        else:
            utt_tier[uid_tr] = 3

    grouped_cep: dict[str, list[np.ndarray]] = defaultdict(list)
    grouped_uid: dict[str, list[str]] = defaultdict(list)
    grouped_tier: dict[str, list[int]] = defaultdict(list)
    for tok in train_data["tokens"]:
        uid_tok = str(tok["utt_id"])
        if uid_tok in probe_set:
            raise AssertionError(f"Probe token {uid_tok} leaked in tokens")
        c5 = tok.get("cep_5")
        if c5 is None or c5.shape != (5, N_CEP) or not np.all(np.isfinite(c5)):
            continue
        ipa = str(tok["ipa"])
        grouped_cep[ipa].append(np.asarray(c5, dtype=np.float32))
        grouped_uid[ipa].append(uid_tok)
        grouped_tier[ipa].append(utt_tier.get(uid_tok, 3))

    pools_by_ipa = {
        ipa: {
            "cep": np.stack(grouped_cep[ipa], axis=0),
            "utt_id": np.asarray(grouped_uid[ipa]),
            "tier": np.asarray(grouped_tier[ipa], dtype=np.int8),
        }
        for ipa in grouped_cep
    }

    aligner = load_aligner()
    kb10 = get_en_stage10_knowledge()
    assert kb10 is not None
    ref_f0 = max(50.0, float(kb10.speaker_f0_med_hz))

    log("Running Account A 1A/1B (8 training utterances)...", flush=True)
    summary_1a, summary_1b = _audit_account_a_1a_1b(train_data, aligner, pools_by_ipa, n_utts=8)

    log("Running Account A 1C, Account B, and Part 3 (8 probe utterances)...", flush=True)
    c1_modes = (
        "true_cep64_5bin",
        "oracle_320_eq",
        "oracle_320_true_cep0",
        "oracle_cep0_23",
        "oracle_cep1_23_only",
        "oracle_cep1_23_true_cep0",
    )
    c1_acc: dict[str, list[dict[str, float]]] = defaultdict(list)
    nested_acc: dict[str, dict[str, list[dict[str, float]]]] = {
        f"{int(round(frac * 100))}pct": defaultdict(list) for frac in CORPUS_FRACTIONS
    }
    nested_missing_ipa = 0

    b_err_frames: dict[str, list[np.ndarray]] = defaultdict(list)
    b_gids_acc: dict[str, list[np.ndarray]] = defaultdict(list)
    b_subevents_acc: dict[str, list[dict[str, dict[str, float]]]] = defaultdict(list)
    b_shift_acc: dict[str, list[dict[str, float]]] = defaultdict(list)
    b_utt_decomps: dict[str, list[dict[str, Any]]] = defaultdict(list)
    gain_vs_cep0_pairs: list[tuple[float, float, float]] = []
    gain_lsd_delta: list[tuple[float, float]] = []

    f0_stage_names = (
        "f0_ridge_only",
        "f0_accent_only",
        "f0_target_pre_decl",
        "f0_target_post_decl_bt",
        "f0_post_qta_actual",
        "f0_post_qta_voiced_only",
    )
    f0_pairs_by_stage: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = defaultdict(list)
    f0_utt_rows: list[dict[str, Any]] = []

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

        # Account A 1C
        log_ref = _utt_log_ref(ref)
        cep_ref_raw = log_env_to_cep(ref.log_env, n_cep=N_CEP)
        cep_ref_norm = log_env_to_cep(ref.log_env - log_ref, n_cep=N_CEP)
        targets_5_norm = []
        env_true_5bin = np.full((n_fr, N_BINS), -16.0, dtype=np.float64)
        for (a, b) in ref_spans:
            if b <= a:
                targets_5_norm.append(np.zeros((5, N_CEP), dtype=np.float32))
                continue
            nf = int(b - a)
            env_true_5bin[a:b] = np.clip(_reconstruct_5bin_span(_bin_segment(cep_ref_raw[a:b], 5), nf), -16.0, 6.0)
            targets_5_norm.append(_bin_segment(cep_ref_norm[a:b], 5).astype(np.float32))

        cep_true_5bin_norm = np.zeros((n_fr, N_CEP), dtype=np.float64)
        cep_true_5bin_norm[speech_mask] = log_env_to_cep(env_true_5bin[speech_mask] - log_ref, n_cep=N_CEP)
        c1_acc["true_cep64_5bin"].append(
            _score_cep5_variant(env_true_5bin, cep_true_5bin_norm, cep_ref_norm, ref.log_env, speech_mask, mel_ref, clk, seed, subharm)
        )

        picked_320: list[np.ndarray] = []
        picked_0_23: list[np.ndarray] = []
        picked_1_23: list[np.ndarray] = []
        nested_picks_320: list[list[np.ndarray]] = [[] for _ in CORPUS_FRACTIONS]
        nested_picks_023: list[list[np.ndarray]] = [[] for _ in CORPUS_FRACTIONS]

        for ph, tgt in zip(phones, targets_5_norm):
            pool = pools_by_ipa[str(ph["ipa"])]
            cand = pool["cep"]
            tiers = pool["tier"]
            diff = cand - tgt[None, :, :]
            sq = diff * diff
            d_320 = np.sum(sq, axis=(1, 2))
            d_024 = np.sum(sq[:, :, :24], axis=(1, 2))
            d_124 = np.sum(sq[:, :, 1:24], axis=(1, 2))

            picked_320.append(cand[int(np.argmin(d_320))])
            picked_0_23.append(cand[int(np.argmin(d_024))])
            picked_1_23.append(cand[int(np.argmin(d_124))])

            for ti_idx, _frac in enumerate(CORPUS_FRACTIONS):
                m_tier = tiers <= ti_idx
                if not np.any(m_tier):
                    nested_missing_ipa += 1
                    m_tier = np.ones_like(tiers, dtype=bool)
                idx_t320 = int(np.argmin(np.where(m_tier, d_320, np.inf)))
                idx_t023 = int(np.argmin(np.where(m_tier, d_024, np.inf)))
                nested_picks_320[ti_idx].append(cand[idx_t320])
                nested_picks_023[ti_idx].append(cand[idx_t023])

        for name, picks_tok, rep_c0 in (
            ("oracle_320_eq", picked_320, False),
            ("oracle_320_true_cep0", picked_320, True),
            ("oracle_cep0_23", picked_0_23, False),
            ("oracle_cep1_23_only", picked_1_23, False),
            ("oracle_cep1_23_true_cep0", picked_1_23, True),
        ):
            env_v, cep_v = _reconstruct_from_picked_tokens(
                phones, ref_spans, picks_tok, targets_5_norm, log_ref, n_fr, replace_cep0=rep_c0
            )
            c1_acc[name].append(
                _score_cep5_variant(env_v, cep_v, cep_ref_norm, ref.log_env, speech_mask, mel_ref, clk, seed, subharm)
            )

        for ti_idx, frac in enumerate(CORPUS_FRACTIONS):
            fkey = f"{int(round(frac * 100))}pct"
            for obj_name, picks_tok in (
                ("oracle_320_eq", nested_picks_320[ti_idx]),
                ("oracle_cep0_23", nested_picks_023[ti_idx]),
            ):
                env_v, cep_v = _reconstruct_from_picked_tokens(
                    phones, ref_spans, picks_tok, targets_5_norm, log_ref, n_fr, replace_cep0=False
                )
                nested_acc[fkey][obj_name].append(
                    _score_cep5_variant(env_v, cep_v, cep_ref_norm, ref.log_env, speech_mask, mel_ref, clk, seed, subharm)
                )

        # Account B: build native Stage 10 control directly on ref_spans (`s10_refclock`),
        # using `predict_en_prosody_stage10` phones so `gain_db` & `f0_st_5` match text TTS.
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
        s10_ref_ctrl, _ = build_en_stage10_control(
            s10_plans, clk.f0_hz, clk.voiced, kb10,
            taper_vec=None, contrast_bell_peak=0.0, gv_strength=0.0, gain_scale=0.14, gain_db_frames=None,
        )
        s10_nogain_ctrl, _ = build_en_stage10_control(
            s10_plans, clk.f0_hz, clk.voiced, kb10,
            taper_vec=None, contrast_bell_peak=0.0, gv_strength=0.0, gain_scale=0.0, gain_db_frames=None,
        )

        # Check gain_db vs phone-mean cep[0] correlation
        s10_cep_norm = log_env_to_cep(s10_ref_ctrl.log_env - log_ref, n_cep=1)
        for seg, (a, b) in zip([s for s in s10_segs if not s.get("is_pause")], ref_spans):
            if b > a:
                gain_vs_cep0_pairs.append((
                    float(seg["gain_db"]),
                    float(np.mean(cep_ref_norm[a:b, 0])),
                    float(np.mean(s10_cep_norm[a:b, 0])),
                ))
        s10_rc_env = clk.copy()
        s10_rc_env.log_env = s10_ref_ctrl.log_env
        s10_ng_env = clk.copy()
        s10_ng_env.log_env = s10_nogain_ctrl.log_env
        gain_lsd_delta.append((
            mel_lsd_in_memory(mel_ref, render(s10_rc_env, seed, subharm)),
            mel_lsd_in_memory(mel_ref, render(s10_ng_env, seed, subharm)),
        ))

        gids_utt = _disjoint_phone_group_ids(speech_mask, ref_spans)
        for b_name, b_env in (("clock", clk.log_env), ("s10_refclock", s10_ref_ctrl.log_env), ("s10_refclock_nogain", s10_nogain_ctrl.log_env)):
            dec = decompose_env_mse(b_env, ref.log_env, speech_mask, ref_spans)
            b_utt_decomps[b_name].append(dec)
            b_err_frames[b_name].append((b_env[speech_mask] - ref.log_env[speech_mask]) * DB_PER_NEPER)
            b_gids_acc[b_name].append(gids_utt)
            b_subevents_acc[b_name].append(compute_subevent_breakdown(b_env, ref.log_env, speech_mask, subevent_masks))
            b_shift_acc[b_name].append(compute_shift_sensitivity(b_env, ref.log_env, speech_mask, ref_spans))

        # Part 3: Stage-by-stage F0 trace vs ref.f0_hz
        traced_stages = trace_stage10_f0_stages(text, seed=seed, base_f0_hz=ref_f0, ref_voiced_expected=base.voiced)
        if np.any(base.voiced):
            max_f0_diff = float(np.max(np.abs(traced_stages["f0_post_qta_actual"][base.voiced] - base.f0_hz[base.voiced])))
            if max_f0_diff >= 1e-4:
                raise AssertionError(f"Traced f0_post_qta_actual diverged from base.f0_hz on {uid}: {max_f0_diff} Hz")

        row_f0 = {"id": uid}
        for st_name in f0_stage_names:
            src_c = base.copy()
            src_c.f0_hz = np.where(base.voiced, traced_stages[st_name], 0.0)
            warped_c = put_on_clock(src_c, spans, ref, ref_spans)
            f0_pairs_by_stage[st_name].append((warped_c.f0_hz, warped_c.voiced, ref.f0_hz, ref.voiced))
            row_f0[st_name] = compute_f0_stage_metrics(warped_c.f0_hz, warped_c.voiced, ref.f0_hz, ref.voiced)
        f0_utt_rows.append(row_f0)

    # Aggregate Account A 1C & nested curve
    def _mean_metrics(rows_list: Sequence[dict[str, float]]) -> dict[str, float]:
        keys = rows_list[0].keys()
        return {k: float(np.mean([r[k] for r in rows_list])) for k in keys}

    summary_1c = {m: _mean_metrics(c1_acc[m]) for m in c1_modes}
    nested_summary = {
        fkey: {obj: _mean_metrics(rows_l) for obj, rows_l in obj_dict.items()}
        for fkey, obj_dict in nested_acc.items()
    }

    # Aggregate Account B cleanly
    account_b: dict[str, Any] = {}
    for b_name in ("clock", "s10_refclock", "s10_refclock_nogain"):
        err_cat = np.concatenate(b_err_frames[b_name], axis=0)
        n_bins = err_cat.shape[1]
        lvl_cat = np.mean(err_cat, axis=1)
        shp_cat = err_cat - lvl_cat[:, None]
        tot_mse = float(np.mean(err_cat * err_cat))
        lvl_mse = float(np.mean(lvl_cat * lvl_cat))
        shp_mse = float(np.mean(shp_cat * shp_cat))

        # Pooled 3-way level decomposition (utt offset -> phone mean -> intra-phone)
        utt_dc_sq = 0.0
        phone_dev_sq = 0.0
        intra_sq = 0.0
        tot_frames_b = 0
        for dec in b_utt_decomps[b_name]:
            nf_u = dec["n_frames"]
            tot_frames_b += nf_u
            utt_dc_sq += nf_u * dec["level_split"]["utt_dc_mse"]
            phone_dev_sq += nf_u * dec["level_split"]["phone_mean_mse"]
            intra_sq += nf_u * dec["level_split"]["intra_phone_mse"]
        utt_dc_mse_p = utt_dc_sq / tot_frames_b
        phone_mean_mse_p = phone_dev_sq / tot_frames_b
        intra_phone_mse_p = intra_sq / tot_frames_b

        cep_full_p = log_env_to_cep(shp_cat, n_cep=n_bins)
        band_e_p = np.mean(cep_full_p * cep_full_p, axis=0) / float(n_bins)

        # Pool subevents cleanly by weighting MSE shares across utterances
        sub_agg: dict[str, dict[str, float]] = {}
        tot_sq_all = float(np.sum(err_cat * err_cat))
        for s_name in SUBEVENT_NAMES:
            s_frames = sum(row[s_name]["n_frames"] for row in b_subevents_acc[b_name])
            s_sq = sum(row[s_name]["n_frames"] * n_bins * (row[s_name]["env_rmse_db"] ** 2) for row in b_subevents_acc[b_name])
            s_lvl_sq = sum(row[s_name]["n_frames"] * n_bins * (row[s_name]["level_rmse_db"] ** 2) for row in b_subevents_acc[b_name])
            s_shp_sq = sum(row[s_name]["n_frames"] * n_bins * (row[s_name]["shape_rmse_db"] ** 2) for row in b_subevents_acc[b_name])
            sub_agg[s_name] = {
                "n_frames": int(s_frames),
                "frame_pct": 100.0 * s_frames / max(1, tot_frames_b),
                "mse_share_pct": 100.0 * s_sq / max(tot_sq_all, 1e-12),
                "level_mse_share_pct": 100.0 * s_lvl_sq / max(tot_sq_all, 1e-12),
                "shape_mse_share_pct": 100.0 * s_shp_sq / max(tot_sq_all, 1e-12),
                "env_rmse_db": float(math.sqrt(s_sq / max(1, s_frames * n_bins))) if s_frames > 0 else 0.0,
                "level_rmse_db": float(math.sqrt(s_lvl_sq / max(1, s_frames * n_bins))) if s_frames > 0 else 0.0,
                "shape_rmse_db": float(math.sqrt(s_shp_sq / max(1, s_frames * n_bins))) if s_frames > 0 else 0.0,
            }

        account_b[b_name] = {
            "n_frames": int(tot_frames_b),
            "total_mse": tot_mse,
            "env_rmse_db": float(math.sqrt(tot_mse)),
            "level_mse": lvl_mse,
            "level_rmse_db": float(math.sqrt(lvl_mse)),
            "shape_mse": shp_mse,
            "shape_rmse_db": float(math.sqrt(shp_mse)),
            "level_share_pct": 100.0 * lvl_mse / max(tot_mse, 1e-12),
            "shape_share_pct": 100.0 * shp_mse / max(tot_mse, 1e-12),
            "level_split": {
                "utt_dc_mse": utt_dc_mse_p,
                "phone_mean_mse": phone_mean_mse_p,
                "intra_phone_mse": intra_phone_mse_p,
                "utt_dc_share_pct": 100.0 * utt_dc_mse_p / max(tot_mse, 1e-12),
                "phone_mean_share_pct": 100.0 * phone_mean_mse_p / max(tot_mse, 1e-12),
                "intra_phone_share_pct": 100.0 * intra_phone_mse_p / max(tot_mse, 1e-12),
            },
            "shape_split": {
                "cep1_9_share_pct": 100.0 * float(np.sum(band_e_p[1:10])) / max(tot_mse, 1e-12),
                "cep10_23_share_pct": 100.0 * float(np.sum(band_e_p[10:24])) / max(tot_mse, 1e-12),
                "cep24_63_share_pct": 100.0 * float(np.sum(band_e_p[24:64])) / max(tot_mse, 1e-12),
                "cep64_plus_share_pct": 100.0 * float(np.sum(band_e_p[64:])) / max(tot_mse, 1e-12),
            },
            "subevents": sub_agg,
            "shift_sensitivity": {
                "zero_shift_rmse_db": float(np.mean([r["zero_shift_rmse_db"] for r in b_shift_acc[b_name]])),
                "best_utt_shift_rmse_db": float(np.mean([r["best_utt_shift_rmse_db"] for r in b_shift_acc[b_name]])),
                "utt_shift_gain_db": float(np.mean([r["utt_shift_gain_db"] for r in b_shift_acc[b_name]])),
                "per_phone_best_shift_rmse_db": float(np.mean([r["per_phone_best_shift_rmse_db"] for r in b_shift_acc[b_name]])),
                "per_phone_shift_gain_db": float(np.mean([r["per_phone_shift_gain_db"] for r in b_shift_acc[b_name]])),
            },
        }

    def _safe_corr(a: np.ndarray, b: np.ndarray) -> float | None:
        if len(a) < 2 or float(np.std(a)) <= 1e-12 or float(np.std(b)) <= 1e-12:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    g_arr = np.asarray(gain_vs_cep0_pairs, dtype=np.float64)
    gain_diag = {
        "n_phones": int(len(g_arr)),
        "corr_gain_db_vs_true_cep0": _safe_corr(g_arr[:, 0], g_arr[:, 1]),
        "corr_gain_db_vs_s10_cep0": _safe_corr(g_arr[:, 0], g_arr[:, 2]),
        "corr_s10_cep0_vs_true_cep0": _safe_corr(g_arr[:, 2], g_arr[:, 1]),
        "s10_refclock_mel_lsd_gain_on": float(np.mean([x[0] for x in gain_lsd_delta])),
        "s10_refclock_mel_lsd_gain_off": float(np.mean([x[1] for x in gain_lsd_delta])),
    }

    part3_f0 = {
        st_name: _aggregate_f0_pooled(f0_pairs_by_stage[st_name])
        for st_name in f0_stage_names
    }

    result = {
        "schema": "c1a-error-attribution-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "probe_cases": probe_cases,
        "account_a": {
            "step_1a": summary_1a,
            "step_1b": summary_1b,
            "step_1c": summary_1c,
            "nested_coverage": nested_summary,
            "nested_missing_ipa_fallbacks": nested_missing_ipa,
        },
        "account_b": account_b,
        "gain_db_diagnostic": gain_diag,
        "part3_f0_stages": part3_f0,
        "part3_f0_per_utt": f0_utt_rows,
    }

    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "result.json", result)

    # Render concise markdown summary alongside JSON
    lines = [
        "# C1-A Pure-Offline Physical Error Attribution",
        "",
        f"- Elapsed: `{result['elapsed_s']}s`, probes: `{len(probe_cases)}` (`M17 reference_control`), zero UTMOS22, zero WAV dumps.",
        "",
        "## Account A: M19 2.026 dB Corpus-Retrieval Gap",
        "",
        f"- **1A Self-check** ({summary_1a['n_utts']} train utts, {summary_1a['n_tokens']} tokens): max roundtrip diff `{summary_1a['max_roundtrip_neper']:.2e}` neper, `bap_scale` diff `{summary_1a['max_bap_scale_env_diff']:.2e}`, fp16 quant MAE `{summary_1a['mean_fp16_quant_mae']:.6f}`, self-injection exact rate `{summary_1a['self_injection_exact_rate']*100:.1f}%` (max sq dist `{summary_1a['self_injection_max_sq_dist']:.4f}`).",
        f"- **1B Aligner check** ({summary_1b['n_utts']} train utts, {summary_1b['n_edges']} edges): M14 vs Stage 10 edge shift median `{summary_1b['edge_shift_median_fr']:.1f}` fr (`{summary_1b['edge_shift_median_ms']:.1f} ms`), mean `{summary_1b['edge_shift_mean_fr']:.2f}` fr, p90 `{summary_1b['edge_shift_p90_fr']:.1f}` fr (`{summary_1b['edge_shift_p90_ms']:.1f} ms`), >2 fr `{summary_1b['frac_shift_gt_2fr']*100:.1f}%`. LSD train vs M14 bounds: `true_5bin {summary_1b['train_bounds_true_5bin_lsd']:.3f} -> {summary_1b['m14_bounds_true_5bin_lsd']:.3f} dB`, `oracle_320 {summary_1b['train_bounds_oracle_320_lsd']:.3f} -> {summary_1b['m14_bounds_oracle_320_lsd']:.3f} dB`.",
        "",
        "### 1C Objective & `cep[0]` Ablation (8 probes)",
        "",
        "| Variant | Mel-LSD ↓ | Speech Env RMSE (dB) | cep0 RMSE | cep1:23 RMSE | cep24:63 RMSE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in c1_modes:
        r = summary_1c[m]
        lines.append(
            f"| `{m}` | {r['mel_lsd_db']:.3f} | {r['speech_env_rmse_db']:.3f} | "
            f"{r['cep0_rmse']:.3f} | {r['cep1_23_rmse']:.3f} | {r['cep24_63_rmse']:.3f} |"
        )
    lines.extend([
        "",
        "### 1C Nested Corpus Coverage Curve (8 probes)",
        "",
        "| Fraction | `oracle_320_eq` LSD | Env RMSE | `oracle_cep0_23` LSD | Env RMSE |",
        "|---|---:|---:|---:|---:|",
    ])
    for frac in CORPUS_FRACTIONS:
        fkey = f"{int(round(frac * 100))}pct"
        a320 = nested_summary[fkey]["oracle_320_eq"]
        a023 = nested_summary[fkey]["oracle_cep0_23"]
        lines.append(
            f"| {fkey} | {a320['mel_lsd_db']:.3f} | {a320['speech_env_rmse_db']:.3f} | "
            f"{a023['mel_lsd_db']:.3f} | {a023['speech_env_rmse_db']:.3f} |"
        )

    lines.extend([
        "",
        "## Account B: Orthogonal MSE Decomposition of Stage 10 Envelope Error",
        "",
        "| System | Env RMSE (dB) | Level RMSE | Shape RMSE | Level% | UttDC% | PhoneMean% | IntraPhone% | Shape% | Cep1-9% | Cep10-23% | Cep24-63% | Cep64+% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for b_name in ("clock", "s10_refclock", "s10_refclock_nogain"):
        ab = account_b[b_name]
        ls = ab["level_split"]
        ss = ab["shape_split"]
        lines.append(
            f"| `{b_name}` | {ab['env_rmse_db']:.2f} | {ab['level_rmse_db']:.2f} | {ab['shape_rmse_db']:.2f} | "
            f"{ab['level_share_pct']:.1f}% | {ls['utt_dc_share_pct']:.1f}% | {ls['phone_mean_share_pct']:.1f}% | {ls['intra_phone_share_pct']:.1f}% | "
            f"{ab['shape_share_pct']:.1f}% | {ss['cep1_9_share_pct']:.1f}% | {ss['cep10_23_share_pct']:.1f}% | {ss['cep24_63_share_pct']:.1f}% | {ss['cep64_plus_share_pct']:.1f}% |"
        )

    lines.extend([
        "",
        "### Disjoint Physical Sub-Event Partition (`s10_refclock`)",
        "",
        "| Subevent | Frame% | Total MSE% | Level MSE% | Shape MSE% | Env RMSE | Level RMSE | Shape RMSE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for s_name in SUBEVENT_NAMES:
        sr = account_b["s10_refclock"]["subevents"][s_name]
        lines.append(
            f"| `{s_name}` | {sr['frame_pct']:.1f}% | {sr['mse_share_pct']:.1f}% | "
            f"{sr['level_mse_share_pct']:.1f}% | {sr['shape_mse_share_pct']:.1f}% | "
            f"{sr['env_rmse_db']:.2f} | {sr['level_rmse_db']:.2f} | {sr['shape_rmse_db']:.2f} |"
        )

    def _fc(val: float | None) -> str:
        return f"{val:.3f}" if val is not None else "—"

    sh_clk = account_b["clock"]["shift_sensitivity"]
    sh_s10 = account_b["s10_refclock"]["shift_sensitivity"]
    lines.extend([
        "",
        f"- **Alignment Shift Sensitivity (±10 ms)**: `clock` `0 -> utt {sh_clk['zero_shift_rmse_db']:.2f} -> {sh_clk['best_utt_shift_rmse_db']:.2f} dB` (`per-phone {sh_clk['per_phone_best_shift_rmse_db']:.2f} dB`); `s10_refclock` `0 -> utt {sh_s10['zero_shift_rmse_db']:.2f} -> {sh_s10['best_utt_shift_rmse_db']:.2f} dB` (`per-phone {sh_s10['per_phone_best_shift_rmse_db']:.2f} dB`).",
        f"- **`gain_db` vs `cep[0]`** ({gain_diag['n_phones']} phones): `corr(gain_db, true_cep0) = {_fc(gain_diag['corr_gain_db_vs_true_cep0'])}`, `corr(gain_db, s10_cep0) = {_fc(gain_diag['corr_gain_db_vs_s10_cep0'])}`, `corr(s10_cep0, true_cep0) = {_fc(gain_diag['corr_s10_cep0_vs_true_cep0'])}`; `s10_refclock` Mel-LSD gain_on `{gain_diag['s10_refclock_mel_lsd_gain_on']:.3f}` vs gain_off `{gain_diag['s10_refclock_mel_lsd_gain_off']:.3f}` dB.",
        "",
        "## Part 3: Stage-by-Stage F0 Diagnostic (8 probes, pooled joint-voiced)",
        "",
        "| Stage | Joint Voiced | Std Ratio | Corr | RMSE (st) | Bias (st) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for st_name in f0_stage_names:
        m = part3_f0[st_name]
        sr_s = f"{m['std_ratio']:.3f}" if m["std_ratio"] is not None else "—"
        cr_s = f"{m['corr']:.3f}" if m["corr"] is not None else "—"
        rm_s = f"{m['rmse_st']:.2f}" if m["rmse_st"] is not None else "—"
        bi_s = f"{m['bias_st']:+.2f}" if m["bias_st"] is not None else "—"
        lines.append(f"| `{st_name}` | {m['n_joint_voiced']} | {sr_s} | {cr_s} | {rm_s} | {bi_s} |")

    (out / "result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"Saved C1-A attribution results to {out} in {result['elapsed_s']}s", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.out)


if __name__ == "__main__":
    main()
