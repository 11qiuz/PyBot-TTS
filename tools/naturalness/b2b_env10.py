"""B2b Phase 1: Full-Speech (Vowels + Sonorants + Obstruents) 10-Bin Coupled log_env Predictor.

Extracts 10-bin coupled ``cep[0:64]`` targets strictly from Stage 10 training utterances
(zero held-out or probe leakage), fits 4 pure-DSP 10-bin predictors using Hierarchical Bayesian Ridge,
Global Variance (GV) restoration, and K<=8 10-bin medoids, and evaluates them on both
``refclock`` (objective RMSEs + UTMOS22 + Mel-LSD) and end-to-end text-only Stage 10 TTS.

Commands:
    extract    extract 10-bin train targets into samples/b2b_env10/train_cep10.npz
    eval       fit 4 B2b models and evaluate on 8 probe sentences (refclock + text-only TTS)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import pickle
import time
from typing import Any

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, HOP, N_BINS, N_CEP, N_FFT, REPO_ROOT, SR
from exp_20_pybot_larynx.acoustics.build_stage5_knowledge import _select_medoids_kmeans_s5
from exp_20_pybot_larynx.acoustics.build_stage7_knowledge import _fit_ridge
from exp_20_pybot_larynx.acoustics.knowledge import _interp_phase_bins
from exp_20_pybot_larynx.acoustics.knowledge_stage5 import _interp_phase_bins_cubic
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.crossling.align_en_stage10 import _bin_segment
from exp_20_pybot_larynx.crossling.en_articulation import (
    VOICELESS_OBSTRUENTS,
    VOWEL_IPAS,
    classify_articulatory_class,
    resolve_en_allophone,
)
from exp_20_pybot_larynx.crossling.en_prosody_stage10 import predict_en_prosody_stage10
from exp_20_pybot_larynx.crossling.en_stage10_renderer import _NATIVE_LJSPEECH_TAPER_24
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import (
    D_ACOUSTIC_FEAT_S10,
    _smooth_en_voiced_seams,
    build_en_stage10_control,
    extract_en_stage10_acoustic_features,
    get_en_stage10_knowledge,
    normalize_stress,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env, log_env_to_cep

from .b1_control_localize import OBSTRUENT_IPAS, build_region_masks, compute_control_errors
from .m14_probe import put_on_clock, seed_for
from .m14_ruler import decode
from .m15_lj import align, analyze, load_aligner, save_wave, speech_file
from .m15_lj_data import read_json, write_json
from .m15_lj_model import base_control, render
from .m16_study import pcm_distance
from .ruler_r1_data import SAMPLES, file_sha
from .ruler_r2_diag import _factor_cases, _factor_wav_path

OUT = SAMPLES / "b2b_env10"
TRAIN_CEP10_PATH = OUT / "train_cep10.npz"
TRAIN_TOKENS_PATH = EXP_DIR / "crossling_data/en_stage10_train_tokens.pkl"
CACHE = REPO_ROOT.parent / ".cache"

N_BINS_10 = 10
BIN_CENTERS_10 = (np.arange(N_BINS_10, dtype=np.float64) + 0.5) / float(N_BINS_10)
D_PROTO_16 = 16
D_B2B_FEAT = D_ACOUSTIC_FEAT_S10 + 2 * D_PROTO_16 + 10

MODEL_NAMES = (
    "b2b_ridge10_all64",
    "b2b_ridge10_gv",
    "b2b_ridge10_medoid10",
    "b2b_ridge10_high_resid",
)

_ZERO_16 = np.zeros(D_PROTO_16, dtype=np.float64)
_TAPER_MED10_24 = np.array([0.88] * 8 + [0.60] * 8 + [0.35] * 8, dtype=np.float64)
_TAPER_RESID_24 = np.array([0.95] * 8 + [0.80] * 8 + [0.55] * 8, dtype=np.float64)


def _extract_worker(task: tuple[str, int, int, float, list[tuple[int, int, int, np.ndarray]]]):
    for _ev in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_ev] = "1"
    from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
    from exp_v6_vocoder import vocoder as v6_voc

    wav_rel, s0, s1, utt_log_ref, tok_slices = task
    x, file_sr = v6_voc.read_wav_mono(REPO_ROOT / wav_rel)
    if file_sr != SR:
        raise ValueError(f"Expected {SR} Hz, got {file_sr} for {wav_rel}")
    xa = x[s0:s1]
    log_env, _, _, _ = analyze_true_harmonic_env(xa, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=0.50)
    cep = log_env_to_cep(log_env - float(utt_log_ref), n_cep=N_CEP)

    out_rows = []
    diffs = []
    for idx, ps, pe, c5_stored in tok_slices:
        ps_c = max(0, min(len(cep), int(ps)))
        pe_c = max(ps_c, min(len(cep), int(pe)))
        c10 = _bin_segment(cep[ps_c:pe_c], N_BINS_10).astype(np.float16)
        c5_chk = _bin_segment(cep[ps_c:pe_c], 5)
        diffs.append(float(np.mean(np.abs(c5_chk - np.asarray(c5_stored, dtype=np.float64)))))
        out_rows.append((idx, c10))
    return out_rows, diffs


def extract_train_cep10(
    out: Path = OUT,
    tokens_path: Path = TRAIN_TOKENS_PATH,
    workers: int = 12,
    log=print,
) -> Path:
    """Extract 10-bin coupled cep[0:64] targets for all training tokens strictly from TRAIN IDs."""
    t0 = time.perf_counter()
    with open(tokens_path, "rb") as f:
        data = pickle.load(f)

    train_ids = set(data.get("train_ids") or [])
    held_ids = set(data.get("heldout_ids") or [])
    short, long = _factor_cases()
    probe_ids = set(short + long)
    if train_ids & (held_ids | probe_ids):
        raise AssertionError(f"Leakage detected between train_ids and heldout/probe: {train_ids & (held_ids | probe_ids)}")

    utt_meta = {str(u["id"]): u for u in data["utterances"]}
    tok_by_utt: dict[str, list[tuple[int, int, int, np.ndarray]]] = defaultdict(list)
    purity = np.empty(len(data["tokens"]), dtype=bool)
    for i, tok in enumerate(data["tokens"]):
        uid = str(tok["utt_id"])
        if uid in held_ids or uid in probe_ids:
            raise AssertionError(f"Leakage in token list: {uid}")
        purity[i] = bool(tok.get("purity_ok", False))
        tok_by_utt[uid].append((i, int(tok["p_start"]), int(tok["p_end"]), tok["cep_5"]))

    tasks = []
    for uid, slices in tok_by_utt.items():
        u = utt_meta[uid]
        tasks.append((str(u["wav_path"]), int(u["trim_s0"]), int(u["trim_s1"]), float(u["utt_log_ref"]), slices))

    cep_10 = np.empty((len(data["tokens"]), N_BINS_10, N_CEP), dtype=np.float16)
    all_diffs: list[float] = []
    done = 0
    with ProcessPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for out_rows, diffs in ex.map(_extract_worker, tasks, chunksize=16):
            for idx, c10 in out_rows:
                cep_10[idx] = c10
            all_diffs.extend(diffs)
            done += 1
            if done % 400 == 0 or done == len(tasks):
                log(f"Extracted {done}/{len(tasks)} utts ({time.perf_counter() - t0:.1f}s)...", flush=True)

    diff_arr = np.asarray(all_diffs, dtype=np.float64)
    med_diff = float(np.median(diff_arr))
    p95_diff = float(np.percentile(diff_arr, 95))
    log(
        f"Sanity cep_5 diff vs stored pkl: median={med_diff:.6f}, p95={p95_diff:.6f} "
        f"({len(cep_10)} tokens in {time.perf_counter() - t0:.1f}s)"
    )

    out.mkdir(parents=True, exist_ok=True)
    dst = out / "train_cep10.npz"
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        cep_10=cep_10,
        purity_ok=purity,
        ref_log_amp=np.array([float(data.get("ref_log_amp", -5.318))], dtype=np.float64),
        cep5_median_diff=np.array([med_diff], dtype=np.float64),
        cep5_p95_diff=np.array([p95_diff], dtype=np.float64),
    )
    tmp.replace(dst)
    return dst


def extract_b2b_features(
    *,
    prev_cls: int,
    next_cls: int,
    stress: int,
    pos_id: int,
    word_pos: int,
    is_func_word: bool,
    is_coda: bool,
    same_word_prev: bool,
    same_word_next: bool,
    dur_ms: float,
    f3_st: tuple[float, float, float] | np.ndarray,
    pause_prev_ms: float,
    pause_after_ms: float,
    prev_phone: str,
    next_phone: str,
    prev_base_ipa: str,
    next_base_ipa: str,
    is_phrase_final: bool,
    is_utterance_final: bool,
    is_in_phrase_final_word: bool,
    pre_fortis: bool,
    cluster_len: int,
    phone_in_word_idx: int,
    word_n_phones: int,
    p_end_proto8: dict[str, np.ndarray],
    p_start_proto8: dict[str, np.ndarray],
    p_end_proto16: dict[str, np.ndarray],
    p_start_proto16: dict[str, np.ndarray],
) -> np.ndarray:
    """Build deterministic 103-dim context vector aligned identically across train and text inference."""
    x = np.empty(D_B2B_FEAT, dtype=np.float64)
    x[:D_ACOUSTIC_FEAT_S10] = extract_en_stage10_acoustic_features(
        prev_cls=prev_cls,
        next_cls=next_cls,
        stress=stress,
        pos_id=pos_id,
        word_pos=word_pos,
        is_func_word=is_func_word,
        is_coda=is_coda,
        same_word_prev=same_word_prev,
        same_word_next=same_word_next,
        dur_ms=dur_ms,
        f3_st=f3_st,
        pause_prev_ms=pause_prev_ms,
        pause_after_ms=pause_after_ms,
        prev_phone=prev_phone,
        next_phone=next_phone,
        p_end_proto=p_end_proto8,
        p_start_proto=p_start_proto8,
    )
    c = D_ACOUSTIC_FEAT_S10
    pe16 = _ZERO_16 if (not prev_phone or prev_phone == "sil") else p_end_proto16.get(prev_phone, _ZERO_16) / 15.0
    ns16 = _ZERO_16 if (not next_phone or next_phone == "sil") else p_start_proto16.get(next_phone, _ZERO_16) / 15.0
    x[c : c + D_PROTO_16] = pe16
    c += D_PROTO_16
    x[c : c + D_PROTO_16] = ns16
    c += D_PROTO_16

    p_b = "" if prev_phone == "sil" else prev_base_ipa.replace("_coda", "").strip()
    n_b = "" if next_phone == "sil" else next_base_ipa.replace("_coda", "").strip()
    rel_w = float(phone_in_word_idx) / float(max(1, int(word_n_phones) - 1)) if int(word_n_phones) > 1 else 0.5
    x[c : c + 10] = (
        1.0 if p_b in VOWEL_IPAS else 0.0,
        1.0 if (p_b and p_b not in VOWEL_IPAS and p_b in OBSTRUENT_IPAS) else 0.0,
        1.0 if n_b in VOWEL_IPAS else 0.0,
        1.0 if (n_b and n_b not in VOWEL_IPAS and n_b in OBSTRUENT_IPAS) else 0.0,
        1.0 if is_phrase_final else 0.0,
        1.0 if is_utterance_final else 0.0,
        1.0 if is_in_phrase_final_word else 0.0,
        1.0 if pre_fortis else 0.0,
        math.log1p(max(0, int(cluster_len))),
        rel_w,
    )
    return x


@dataclass
class Medoid10Group:
    cep: np.ndarray
    ctx_prev: np.ndarray
    ctx_next: np.ndarray
    ctx_pos: np.ndarray
    ctx_dur_ms: np.ndarray
    ctx_f0_st: np.ndarray
    cluster_sz: np.ndarray
    total_tokens: int


@dataclass
class B2bBundle:
    ref_log_amp: float
    sil_cep64: np.ndarray
    p_end_proto8: dict[str, np.ndarray]
    p_start_proto8: dict[str, np.ndarray]
    p_end_proto16: dict[str, np.ndarray]
    p_start_proto16: dict[str, np.ndarray]
    w_base: dict[str, np.ndarray]
    w_phone: dict[str, np.ndarray]
    w_ps: dict[str, np.ndarray]
    w_pns: dict[str, np.ndarray]
    d_pns: dict[str, np.ndarray]
    gv_mu_ps: dict[str, np.ndarray]
    gv_ratio_ps: dict[str, np.ndarray]
    gv_mu_glob: np.ndarray
    gv_ratio_glob: np.ndarray
    med_pns: dict[str, Medoid10Group]
    med_pn: dict[str, Medoid10Group]
    med_ps: dict[str, Medoid10Group]
    med_p: dict[str, Medoid10Group]
    med_base: dict[str, Medoid10Group]
    med_glob: Medoid10Group
    phone_mean_high: dict[str, np.ndarray]
    glob_mean_high: np.ndarray

    def predict_ridge_key(self, prev_cls: int, phone: str, next_cls: int, stress: int) -> tuple[np.ndarray | None, np.ndarray | None]:
        base = phone.replace("_coda", "")
        k_pns = f"{prev_cls}|{phone}|{next_cls}|{stress}"
        w_exact = self.w_pns.get(k_pns)
        if w_exact is not None:
            return w_exact, None
        w_parent = self.w_ps.get(
            f"{phone}|{stress}",
            self.w_phone.get(phone, self.w_base.get(base)),
        )
        if w_parent is None:
            return None, None
        return w_parent, self.d_pns.get(k_pns)

    def predict_ridge10(self, prev_cls: int, phone: str, next_cls: int, stress: int, x_feat: np.ndarray) -> np.ndarray | None:
        w, d = self.predict_ridge_key(prev_cls, phone, next_cls, stress)
        if w is None:
            return None
        pred = (x_feat @ w.astype(np.float64)).reshape(N_BINS_10, N_CEP)
        if d is not None:
            pred = pred + d
        return pred

    def apply_gv(self, pred: np.ndarray, phone: str, stress: int, strength: float = 0.70) -> np.ndarray:
        base = phone.replace("_coda", "")
        k_ps = f"{phone}|{stress}"
        k_bs = f"{base}|{stress}"
        if k_ps in self.gv_mu_ps:
            mu, ratio = self.gv_mu_ps[k_ps], self.gv_ratio_ps[k_ps]
        elif k_bs in self.gv_mu_ps:
            mu, ratio = self.gv_mu_ps[k_bs], self.gv_ratio_ps[k_bs]
        else:
            mu, ratio = self.gv_mu_glob, self.gv_ratio_glob
        out = pred.copy()
        scale = 1.0 + strength * (ratio - 1.0)
        out[:, 1:] = mu + (pred[:, 1:] - mu) * scale
        return out

    def lookup_medoids(self, prev_cls: int, phone: str, next_cls: int, stress: int) -> Medoid10Group:
        for table, key, min_tok in (
            (self.med_pns, f"{prev_cls}|{phone}|{next_cls}|{stress}", 3),
            (self.med_pn, f"{phone}|{next_cls}|{stress}", 3),
            (self.med_ps, f"{phone}|{stress}", 2),
            (self.med_p, phone, 1),
            (self.med_base, phone.replace("_coda", ""), 1),
        ):
            g = table.get(key)
            if g is not None and g.total_tokens >= min_tok:
                return g
        return self.med_glob

    def lookup_high_mean(self, phone: str) -> np.ndarray:
        return self.phone_mean_high.get(phone, self.phone_mean_high.get(phone.replace("_coda", ""), self.glob_mean_high))


def _token_word_pos(word_n_phones: int, is_word_initial: bool, is_word_final: bool) -> int:
    if word_n_phones <= 1:
        return 0
    if is_word_initial:
        return 1
    if is_word_final:
        return 3
    return 2


def _build_medoids_for_groups(
    groups: dict[str, list[int]],
    cep_arr: np.ndarray,
    ctx_prev: np.ndarray,
    ctx_next: np.ndarray,
    ctx_pos: np.ndarray,
    ctx_dur_ms: np.ndarray,
    ctx_f0_st: np.ndarray,
    *,
    k_max: int = 8,
    cap_tokens: int = 1200,
) -> dict[str, Medoid10Group]:
    rng = np.random.default_rng(2026)
    out: dict[str, Medoid10Group] = {}
    for k in sorted(groups):
        idxs = groups[k]
        total_n = len(idxs)
        if total_n > cap_tokens:
            sub_pos = rng.choice(total_n, size=cap_tokens, replace=False)
            idx_arr = np.asarray([idxs[j] for j in np.sort(sub_pos)], dtype=np.int32)
        else:
            idx_arr = np.asarray(idxs, dtype=np.int32)

        sub_cep = cep_arr[idx_arr].astype(np.float64)
        sub_dur = np.log(np.maximum(10.0, ctx_dur_ms[idx_arr].astype(np.float64)))
        sub_dur = (sub_dur - np.mean(sub_dur)) / max(0.15, float(np.std(sub_dur)))
        sub_f0 = ctx_f0_st[idx_arr].astype(np.float64)
        sub_f0 = (sub_f0 - np.mean(sub_f0)) / max(0.50, float(np.std(sub_f0)))
        spec_feat = np.concatenate([0.35 * sub_cep[:, :, :1], sub_cep[:, :, 1:40]], axis=2).reshape(len(idx_arr), -1)
        feat = np.concatenate([spec_feat, 1.8 * sub_dur[:, None], 1.4 * sub_f0[:, None]], axis=1)

        med_locs, cl_sizes = _select_medoids_kmeans_s5(feat, k_max=k_max, seed=2026)
        scale = float(total_n) / float(len(idx_arr))
        sel = [int(idx_arr[m]) for m in med_locs]
        out[k] = Medoid10Group(
            cep=cep_arr[sel].astype(np.float64),
            ctx_prev=ctx_prev[sel],
            ctx_next=ctx_next[sel],
            ctx_pos=ctx_pos[sel],
            ctx_dur_ms=ctx_dur_ms[sel],
            ctx_f0_st=ctx_f0_st[sel],
            cluster_sz=np.array([max(1, int(round(c * scale))) for c in cl_sizes], dtype=np.int32),
            total_tokens=total_n,
        )
    return out


def fit_b2b_models(
    tokens: list[dict[str, Any]],
    cep10_all: np.ndarray,
    purity_mask: np.ndarray,
    ref_log_amp: float,
    sil_cep64: np.ndarray,
    *,
    min_n_pns: int = 45,
    min_n_ps: int = 25,
    min_n_phone: int = 20,
    k_max: int = 8,
    cap_tokens: int = 1200,
) -> B2bBundle:
    """Fit 10-bin Hierarchical Bayesian Ridge, GV restoration ratios, and K<=8 10-bin medoids."""
    by_utt: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for i, tok in enumerate(tokens):
        by_utt[str(tok["utt_id"])].append((i, tok))
    utt_lists = [sorted(v, key=lambda pair: int(pair[1].get("phone_idx", 0))) for v in by_utt.values()]

    keep_indices: list[int] = []
    meta_rows: list[dict[str, Any]] = []
    p_start_acc16: dict[str, list[np.ndarray]] = defaultdict(list)
    p_end_acc16: dict[str, list[np.ndarray]] = defaultdict(list)

    for utt_pairs in utt_lists:
        n_t = len(utt_pairs)
        for j, (orig_idx, tok) in enumerate(utt_pairs):
            if not bool(purity_mask[orig_idx]):
                continue
            c10 = np.asarray(cep10_all[orig_idx], dtype=np.float64)
            if c10.shape != (N_BINS_10, N_CEP) or not np.all(np.isfinite(c10)):
                continue

            base_ipa = str(tok.get("ipa", "ə")).strip()
            prev_tok = utt_pairs[j - 1][1] if j > 0 else None
            next_tok = utt_pairs[j + 1][1] if j + 1 < n_t else None
            pause_prev = float(prev_tok.get("pause_after_ms", 0.0)) if prev_tok is not None else 999.0
            pause_after = float(tok.get("pause_after_ms", 999.0 if j == n_t - 1 else 0.0))
            if j == n_t - 1:
                pause_after = max(pause_after, 999.0)

            same_w_prev = bool(prev_tok is not None and pause_prev < 20.0 and prev_tok.get("word_idx") == tok.get("word_idx"))
            same_w_next = bool(next_tok is not None and pause_after < 20.0 and next_tok.get("word_idx") == tok.get("word_idx"))
            next_ipa_raw = next_tok.get("ipa") if next_tok is not None else None

            phone = str(tok.get("allophone") or resolve_en_allophone(base_ipa, next_ipa_raw, same_w_next))
            stress = normalize_stress(tok.get("stress"), base_ipa)

            prev_ph = "sil" if (prev_tok is None or pause_prev >= 25.0) else str(prev_tok.get("allophone") or prev_tok.get("ipa") or "sil")
            next_ph = "sil" if (next_tok is None or pause_after >= 25.0) else str(next_tok.get("allophone") or next_tok.get("ipa") or "sil")
            prev_base = "sil" if prev_ph == "sil" else str(prev_tok.get("ipa", "ə")).strip()
            next_base = "sil" if next_ph == "sil" else str(next_tok.get("ipa", "ə")).strip()

            prev_c = 0 if prev_ph == "sil" else int(tok.get("prev_cls", classify_articulatory_class(prev_ph)))
            next_c = 0 if next_ph == "sil" else int(tok.get("next_cls", classify_articulatory_class(next_ph)))
            pos_id = int(tok.get("pos_id", 0 if prev_c == 0 else (2 if next_c == 0 else 1)))
            n_w = int(tok.get("word_n_phones", 1))
            w_pos = _token_word_pos(n_w, bool(tok.get("is_word_initial", False)), bool(tok.get("is_word_final", False)))

            f0_st = float(tok.get("f0_med_st", 0.0))
            f0_5 = tok.get("f0_st_5")
            f3_st = (float(f0_5[0]), float(f0_5[2]), float(f0_5[4])) if (f0_5 is not None and len(f0_5) >= 5) else (f0_st, f0_st, f0_st)
            dur_ms = float(tok.get("dur_ms", 65.0))
            pre_fortis = bool(same_w_next and (next_base.replace("_coda", "").strip() in VOICELESS_OBSTRUENTS))

            p_start_acc16[phone].append(c10[0, :D_PROTO_16])
            p_end_acc16[phone].append(c10[-1, :D_PROTO_16])
            if base_ipa != phone:
                p_start_acc16[base_ipa].append(c10[0, :D_PROTO_16])
                p_end_acc16[base_ipa].append(c10[-1, :D_PROTO_16])

            keep_indices.append(orig_idx)
            meta_rows.append({
                "base_ipa": base_ipa,
                "phone": phone,
                "stress": stress,
                "prev_cls": prev_c,
                "next_cls": next_c,
                "pos_id": pos_id,
                "word_pos": w_pos,
                "is_func_word": bool(tok.get("is_func", False)),
                "is_coda": phone.endswith("_coda"),
                "same_word_prev": same_w_prev,
                "same_word_next": same_w_next,
                "dur_ms": dur_ms,
                "f0_st": f0_st,
                "f3_st": f3_st,
                "pause_prev_ms": pause_prev,
                "pause_after_ms": pause_after,
                "prev_phone": prev_ph,
                "next_phone": next_ph,
                "prev_base_ipa": prev_base,
                "next_base_ipa": next_base,
                "is_phrase_final": bool(tok.get("is_phrase_final", False)),
                "is_utterance_final": bool(tok.get("is_utterance_final", False)),
                "is_in_phrase_final_word": bool(tok.get("is_in_phrase_final_word", False)),
                "pre_fortis": pre_fortis,
                "cluster_len": int(tok.get("cluster_len", 1)),
                "phone_in_word_idx": int(tok.get("phone_in_word_idx", 0)),
                "word_n_phones": n_w,
            })

    n_tok = len(keep_indices)
    if n_tok == 0:
        raise ValueError("No valid purity_ok tokens to fit B2b models")

    cep_arr = cep10_all[np.asarray(keep_indices, dtype=np.int64)]
    p_start_proto16 = {k: np.mean(v, axis=0) for k, v in p_start_acc16.items()}
    p_end_proto16 = {k: np.mean(v, axis=0) for k, v in p_end_acc16.items()}
    p_start_proto8 = {k: v[1:9] for k, v in p_start_proto16.items()}
    p_end_proto8 = {k: v[1:9] for k, v in p_end_proto16.items()}

    X = np.empty((n_tok, D_B2B_FEAT), dtype=np.float32)
    pns_idx: dict[str, list[int]] = defaultdict(list)
    pn_idx: dict[str, list[int]] = defaultdict(list)
    ps_idx: dict[str, list[int]] = defaultdict(list)
    p_idx: dict[str, list[int]] = defaultdict(list)
    base_idx: dict[str, list[int]] = defaultdict(list)

    prev_arr = np.empty(n_tok, dtype=np.int8)
    next_arr = np.empty(n_tok, dtype=np.int8)
    pos_arr = np.empty(n_tok, dtype=np.int8)
    dur_arr = np.empty(n_tok, dtype=np.float32)
    f0_arr = np.empty(n_tok, dtype=np.float32)

    for ti, r in enumerate(meta_rows):
        X[ti] = extract_b2b_features(
            prev_cls=r["prev_cls"],
            next_cls=r["next_cls"],
            stress=r["stress"],
            pos_id=r["pos_id"],
            word_pos=r["word_pos"],
            is_func_word=r["is_func_word"],
            is_coda=r["is_coda"],
            same_word_prev=r["same_word_prev"],
            same_word_next=r["same_word_next"],
            dur_ms=r["dur_ms"],
            f3_st=r["f3_st"],
            pause_prev_ms=r["pause_prev_ms"],
            pause_after_ms=r["pause_after_ms"],
            prev_phone=r["prev_phone"],
            next_phone=r["next_phone"],
            prev_base_ipa=r["prev_base_ipa"],
            next_base_ipa=r["next_base_ipa"],
            is_phrase_final=r["is_phrase_final"],
            is_utterance_final=r["is_utterance_final"],
            is_in_phrase_final_word=r["is_in_phrase_final_word"],
            pre_fortis=r["pre_fortis"],
            cluster_len=r["cluster_len"],
            phone_in_word_idx=r["phone_in_word_idx"],
            word_n_phones=r["word_n_phones"],
            p_end_proto8=p_end_proto8,
            p_start_proto8=p_start_proto8,
            p_end_proto16=p_end_proto16,
            p_start_proto16=p_start_proto16,
        )
        prev_arr[ti] = r["prev_cls"]
        next_arr[ti] = r["next_cls"]
        pos_arr[ti] = r["pos_id"]
        dur_arr[ti] = r["dur_ms"]
        f0_arr[ti] = r["f0_st"]

        ph, st, b_ipa = r["phone"], r["stress"], r["base_ipa"]
        pns_idx[f"{r['prev_cls']}|{ph}|{r['next_cls']}|{st}"].append(ti)
        pn_idx[f"{ph}|{r['next_cls']}|{st}"].append(ti)
        ps_idx[f"{ph}|{st}"].append(ti)
        p_idx[ph].append(ti)
        base_idx[b_ipa].append(ti)

    Y = cep_arr.astype(np.float32).reshape(n_tok, N_BINS_10 * N_CEP)

    w_base = {k: _fit_ridge(X, Y, idxs, lam=8.0).astype(np.float32) for k, idxs in base_idx.items() if len(idxs) >= 1}

    w_phone: dict[str, np.ndarray] = {}
    for k, idxs in p_idx.items():
        if len(idxs) < min_n_phone:
            continue
        pw = w_base.get(k.replace("_coda", ""))
        w_phone[k] = _fit_ridge(X, Y, idxs, lam=12.0, prior_W=None if pw is None else pw.astype(np.float64)).astype(np.float32)

    w_ps: dict[str, np.ndarray] = {}
    for k, idxs in ps_idx.items():
        if len(idxs) < min_n_ps:
            continue
        ph_k = k.split("|", 1)[0]
        pw = w_phone.get(ph_k, w_base.get(ph_k.replace("_coda", "")))
        w_ps[k] = _fit_ridge(X, Y, idxs, lam=18.0, prior_W=None if pw is None else pw.astype(np.float64)).astype(np.float32)

    w_pns: dict[str, np.ndarray] = {}
    d_pns: dict[str, np.ndarray] = {}
    for k, idxs in pns_idx.items():
        _, ph_k, _, st_k = k.split("|", 3)
        parent = w_ps.get(f"{ph_k}|{st_k}", w_phone.get(ph_k, w_base.get(ph_k.replace("_coda", ""))))
        if len(idxs) >= min_n_pns:
            w_pns[k] = _fit_ridge(X, Y, idxs, lam=28.0, prior_W=None if parent is None else parent.astype(np.float64)).astype(np.float32)
        elif parent is not None and len(idxs) >= 1:
            arr = np.asarray(idxs, dtype=np.int64)
            res = Y[arr].astype(np.float64) - (X[arr].astype(np.float64) @ parent.astype(np.float64))
            w_sh = float(len(idxs)) / (float(len(idxs)) + 6.0)
            d_pns[k] = (w_sh * np.mean(res, axis=0)).reshape(N_BINS_10, N_CEP)

    # Compute GV restoration ratios per (phone, stress) from in-sample hierarchical predictions
    pred_high = np.empty((n_tok, N_BINS_10, N_CEP - 1), dtype=np.float32)
    by_weight_group: dict[tuple[str, str], list[int]] = defaultdict(list)
    for ti, r in enumerate(meta_rows):
        ph, st, b_ipa = r["phone"], r["stress"], r["base_ipa"]
        k_pns = f"{r['prev_cls']}|{ph}|{r['next_cls']}|{st}"
        if k_pns in w_pns:
            by_weight_group[("pns", k_pns)].append(ti)
        elif f"{ph}|{st}" in w_ps:
            by_weight_group[("ps", f"{ph}|{st}")].append(ti)
        elif ph in w_phone:
            by_weight_group[("phone", ph)].append(ti)
        else:
            by_weight_group[("base", b_ipa)].append(ti)

    for (tier, wk), idxs in by_weight_group.items():
        w_mat = {"pns": w_pns, "ps": w_ps, "phone": w_phone, "base": w_base}[tier][wk].astype(np.float64)
        arr = np.asarray(idxs, dtype=np.int64)
        pr = (X[arr].astype(np.float64) @ w_mat).reshape(len(arr), N_BINS_10, N_CEP)
        if tier != "pns":
            for loc_i, gi in enumerate(idxs):
                r = meta_rows[gi]
                d_loc = d_pns.get(f"{r['prev_cls']}|{r['phone']}|{r['next_cls']}|{r['stress']}")
                if d_loc is not None:
                    pr[loc_i] += d_loc
        pred_high[arr] = pr[:, :, 1:].astype(np.float32)

    gv_mu_ps: dict[str, np.ndarray] = {}
    gv_ratio_ps: dict[str, np.ndarray] = {}
    true_high = cep_arr[:, :, 1:].astype(np.float64)
    for k, idxs in ps_idx.items():
        if len(idxs) < 8:
            continue
        arr = np.asarray(idxs, dtype=np.int64)
        th = true_high[arr]
        ph = pred_high[arr].astype(np.float64)
        gv_mu_ps[k] = np.mean(th, axis=0)
        std_true = np.std(th, axis=0)
        std_pred = np.std(ph, axis=0)
        gv_ratio_ps[k] = np.clip(std_true / np.maximum(std_pred, 0.15), 0.90, 1.65)

    gv_mu_glob = np.mean(true_high, axis=0)
    gv_ratio_glob = np.clip(np.std(true_high, axis=0) / np.maximum(np.std(pred_high.astype(np.float64), axis=0), 0.15), 0.90, 1.65)

    med_pns = _build_medoids_for_groups(pns_idx, cep_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max, cap_tokens=cap_tokens)
    med_pn = _build_medoids_for_groups(pn_idx, cep_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max, cap_tokens=cap_tokens)
    med_ps = _build_medoids_for_groups(ps_idx, cep_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max, cap_tokens=cap_tokens)
    med_p = _build_medoids_for_groups(p_idx, cep_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max, cap_tokens=cap_tokens)
    med_base = _build_medoids_for_groups(base_idx, cep_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max, cap_tokens=cap_tokens)

    g_idx = int(np.argmin(np.sum((cep_arr[:, :, 1:40].astype(np.float64) - np.mean(cep_arr[:, :, 1:40].astype(np.float64), axis=0)[None, :, :]) ** 2, axis=(1, 2))))
    med_glob = Medoid10Group(
        cep=cep_arr[g_idx : g_idx + 1].astype(np.float64),
        ctx_prev=prev_arr[g_idx : g_idx + 1],
        ctx_next=next_arr[g_idx : g_idx + 1],
        ctx_pos=pos_arr[g_idx : g_idx + 1],
        ctx_dur_ms=dur_arr[g_idx : g_idx + 1],
        ctx_f0_st=f0_arr[g_idx : g_idx + 1],
        cluster_sz=np.array([1], dtype=np.int32),
        total_tokens=1,
    )

    phone_mean_high = {k: np.mean(cep_arr[np.asarray(idxs, dtype=np.int64), :, 24:].astype(np.float64), axis=0) for k, idxs in p_idx.items()}
    for k, idxs in base_idx.items():
        if k not in phone_mean_high:
            phone_mean_high[k] = np.mean(cep_arr[np.asarray(idxs, dtype=np.int64), :, 24:].astype(np.float64), axis=0)
    glob_mean_high = np.mean(cep_arr[:, :, 24:].astype(np.float64), axis=0)

    return B2bBundle(
        ref_log_amp=float(ref_log_amp),
        sil_cep64=np.asarray(sil_cep64, dtype=np.float64),
        p_end_proto8=p_end_proto8,
        p_start_proto8=p_start_proto8,
        p_end_proto16=p_end_proto16,
        p_start_proto16=p_start_proto16,
        w_base=w_base,
        w_phone=w_phone,
        w_ps=w_ps,
        w_pns=w_pns,
        d_pns=d_pns,
        gv_mu_ps=gv_mu_ps,
        gv_ratio_ps=gv_ratio_ps,
        gv_mu_glob=gv_mu_glob,
        gv_ratio_glob=gv_ratio_glob,
        med_pns=med_pns,
        med_pn=med_pn,
        med_ps=med_ps,
        med_p=med_p,
        med_base=med_base,
        med_glob=med_glob,
        phone_mean_high=phone_mean_high,
        glob_mean_high=glob_mean_high,
    )


def _score_med10(grp: Medoid10Group, pred: np.ndarray | None, prev_cls: int, next_cls: int, pos_id: int, dur_ms: float, f0_st: float) -> np.ndarray:
    costs = (
        np.where(grp.ctx_prev == prev_cls, 0.0, 0.16)
        + np.where(grp.ctx_next == next_cls, 0.0, 0.14)
        + np.where(grp.ctx_pos == pos_id, 0.0, 0.10)
        + 0.24 * np.abs(np.log(np.maximum(10.0, dur_ms) / np.maximum(10.0, grp.ctx_dur_ms)))
        + 0.025 * np.abs(f0_st - grp.ctx_f0_st)
        + 0.08 * (1.0 - grp.cluster_sz.astype(np.float64) / float(max(1, int(np.max(grp.cluster_sz)))))
    )
    if pred is not None:
        d_spec = np.sqrt(np.mean((grp.cep[:, :, 1:24] - pred[None, :, 1:24]) ** 2, axis=(1, 2)))
        d_c0 = np.mean(np.abs(grp.cep[:, :, 0] - pred[None, :, 0]), axis=1)
        costs += 0.85 * (d_spec + 0.15 * d_c0)
    return costs


def _render_spans_to_log_env(
    seg_cep10: dict[int, np.ndarray],
    segments: list[dict[str, Any]],
    n_fr: int,
    voiced: np.ndarray,
    bundle: B2bBundle,
) -> np.ndarray:
    cep = np.repeat(bundle.sil_cep64[None, :], n_fr, axis=0)
    speech_mask = np.zeros(n_fr, dtype=bool)
    seg_meta: list[tuple[int, int, str, str, bool, float]] = []

    for idx_s, seg in enumerate(segments):
        a = max(0, min(n_fr, int(seg["start_fr"])))
        b = max(a, min(n_fr, int(seg["end_fr"])))
        if seg.get("is_pause", False):
            seg_meta.append((a, b, "sil", "sil", True, float(seg.get("dur_ms", 50.0))))
            continue
        seg_meta.append((a, b, seg["base_ipa"], seg["phone"], False, float(seg["pause_prev_ms"])))
        if b <= a:
            continue
        speech_mask[a:b] = True
        nf = b - a
        m_cep = seg_cep10[idx_s]
        u_ph = np.linspace(0.0, 1.0, nf, dtype=np.float64) if nf > 1 else np.array([0.5], dtype=np.float64)
        cep[a:b, :24] = _interp_phase_bins_cubic(m_cep[:, :24], u_ph, BIN_CENTERS_10)
        cep[a:b, 24:] = _interp_phase_bins(m_cep[:, 24:], u_ph, BIN_CENTERS_10)

    _smooth_en_voiced_seams(cep, voiced, seg_meta)
    env = np.full((n_fr, N_BINS), -16.0, dtype=np.float64)
    if np.any(speech_mask):
        env[speech_mask] = np.clip(cep_to_log_env(cep[speech_mask], n_bins=N_BINS) + bundle.ref_log_amp, -16.0, 6.0)
    return env


def build_phone_segments(
    phones: list[dict[str, Any]],
    phone_spans: np.ndarray,
    f0_hz: np.ndarray,
    voiced: np.ndarray,
    ref_f0: float,
) -> list[dict[str, Any]]:
    """Build ordered speech + pause segment metadata matching training extraction 1:1."""
    n_fr = len(voiced)
    n_p = len(phones)
    segments: list[dict[str, Any]] = []
    prev_end = 0

    for pi, (ph, (a_raw, b_raw)) in enumerate(zip(phones, np.asarray(phone_spans, dtype=int))):
        a = max(0, min(n_fr, int(a_raw)))
        b = max(a, min(n_fr, int(b_raw)))
        if a > prev_end:
            segments.append({"is_pause": True, "start_fr": prev_end, "end_fr": a, "dur_ms": float((a - prev_end) * 5.0)})

        base_ipa = str(ph.get("ipa", "ə")).strip()
        prev_ph = phones[pi - 1] if pi > 0 else None
        nxt_ph = phones[pi + 1] if pi + 1 < n_p else None
        pause_prev = float(prev_ph.get("pause_after_ms", 0.0)) if prev_ph is not None else 999.0
        if prev_ph is not None and (a - int(phone_spans[pi - 1][1])) >= 2:
            pause_prev = max(pause_prev, float(a - int(phone_spans[pi - 1][1])) * 5.0)
        pause_after = float(ph.get("pause_after_ms", 0.0)) if pi < n_p - 1 else 999.0
        if nxt_ph is not None and (int(phone_spans[pi + 1][0]) - b) >= 2:
            pause_after = max(pause_after, float(int(phone_spans[pi + 1][0]) - b) * 5.0)
        if pi == n_p - 1:
            pause_after = max(pause_after, 999.0)

        same_w_prev = bool(prev_ph is not None and pause_prev < 20.0 and prev_ph.get("word_idx") == ph.get("word_idx"))
        same_w_next = bool(nxt_ph is not None and pause_after < 20.0 and nxt_ph.get("word_idx") == ph.get("word_idx"))
        next_ipa_raw = nxt_ph.get("ipa") if nxt_ph is not None else None
        phone = str(ph.get("allophone") or resolve_en_allophone(base_ipa, next_ipa_raw, same_w_next))

        prev_phone = "sil" if (prev_ph is None or pause_prev >= 25.0) else str(prev_ph.get("allophone") or prev_ph.get("ipa") or "sil")
        next_phone = "sil" if (nxt_ph is None or pause_after >= 25.0) else str(nxt_ph.get("allophone") or nxt_ph.get("ipa") or "sil")
        prev_base = "sil" if prev_phone == "sil" else str(prev_ph.get("ipa", "ə")).strip()
        next_base = "sil" if next_phone == "sil" else str(nxt_ph.get("ipa", "ə")).strip()
        prev_c = 0 if prev_phone == "sil" else classify_articulatory_class(prev_phone)
        next_c = 0 if next_phone == "sil" else classify_articulatory_class(next_phone)
        stress = normalize_stress(ph.get("stress"), base_ipa)
        pos_id = 0 if prev_c == 0 else (2 if next_c == 0 else 1)

        dur_ms = float(max(1, b - a)) * 5.0
        v_sub = voiced[a:b] & (f0_hz[a:b] > 40.0)
        f0_st = float(12.0 * np.log2(np.median(f0_hz[a:b][v_sub]) / ref_f0)) if np.any(v_sub) else 0.0
        vf = np.flatnonzero(v_sub) if b > a else np.zeros(0, dtype=np.intp)
        if len(vf) >= 2:
            uv = vf.astype(np.float64) / float(max(1, (b - a) - 1))
            st_v = 12.0 * np.log2(f0_hz[a:b][vf] / ref_f0)
            p3 = np.interp([0.20, 0.50, 0.80], uv, st_v)
            f3_st = (float(p3[0]), float(p3[1]), float(p3[2]))
        elif len(vf) == 1:
            val = float(12.0 * np.log2(f0_hz[a:b][vf[0]] / ref_f0))
            f3_st = (val, val, val)
        else:
            f3_st = (f0_st, f0_st, f0_st)

        n_w = int(ph.get("word_n_phones", 1))
        w_pos = _token_word_pos(n_w, bool(ph.get("is_word_initial", False)), bool(ph.get("is_word_final", False)))
        pre_fortis = bool(same_w_next and (next_base.replace("_coda", "").strip() in VOICELESS_OBSTRUENTS))

        segments.append({
            "is_pause": False,
            "start_fr": a,
            "end_fr": b,
            "base_ipa": base_ipa,
            "phone": phone,
            "stress": stress,
            "prev_cls": prev_c,
            "next_cls": next_c,
            "pos_id": pos_id,
            "word_pos": w_pos,
            "is_func_word": bool(ph.get("is_func", False)),
            "is_coda": phone.endswith("_coda"),
            "same_word_prev": same_w_prev,
            "same_word_next": same_w_next,
            "dur_ms": dur_ms,
            "f0_st": f0_st,
            "f3_st": f3_st,
            "pause_prev_ms": pause_prev,
            "pause_after_ms": pause_after,
            "prev_phone": prev_phone,
            "next_phone": next_phone,
            "prev_base_ipa": prev_base,
            "next_base_ipa": next_base,
            "is_phrase_final": bool(ph.get("is_phrase_final", False)),
            "is_utterance_final": bool(ph.get("is_utterance_final", False)),
            "is_in_phrase_final_word": bool(ph.get("is_in_phrase_final_word", False)),
            "pre_fortis": pre_fortis,
            "cluster_len": int(ph.get("cluster_len", 1)),
            "phone_in_word_idx": int(ph.get("phone_in_word_idx", 0)),
            "word_n_phones": n_w,
            "gain_db": float(ph.get("gain_db", 0.0)),
        })
        prev_end = b

    if prev_end < n_fr:
        segments.append({"is_pause": True, "start_fr": prev_end, "end_fr": n_fr, "dur_ms": float((n_fr - prev_end) * 5.0)})
    return segments


def predict_utterance_log_envs(
    phones: list[dict[str, Any]],
    phone_spans: np.ndarray,
    f0_hz: np.ndarray,
    voiced: np.ndarray,
    bundle: B2bBundle,
    *,
    ref_f0: float = 174.41,
) -> dict[str, np.ndarray]:
    """Predict frame-level ``log_env`` for all 4 B2b candidate models."""
    n_fr = len(voiced)
    segments = build_phone_segments(phones, phone_spans, f0_hz, voiced, ref_f0)
    nonpause = [i for i, s in enumerate(segments) if not s.get("is_pause", False)]
    if not nonpause:
        empty = np.full((n_fr, N_BINS), -16.0, dtype=np.float64)
        return {m: empty.copy() for m in MODEL_NAMES}

    preds: dict[int, np.ndarray | None] = {}
    med_groups: dict[int, Medoid10Group] = {}
    unary_list: list[np.ndarray] = []

    for idx_s in nonpause:
        s = segments[idx_s]
        x = extract_b2b_features(
            prev_cls=s["prev_cls"],
            next_cls=s["next_cls"],
            stress=s["stress"],
            pos_id=s["pos_id"],
            word_pos=s["word_pos"],
            is_func_word=s["is_func_word"],
            is_coda=s["is_coda"],
            same_word_prev=s["same_word_prev"],
            same_word_next=s["same_word_next"],
            dur_ms=s["dur_ms"],
            f3_st=s["f3_st"],
            pause_prev_ms=s["pause_prev_ms"],
            pause_after_ms=s["pause_after_ms"],
            prev_phone=s["prev_phone"],
            next_phone=s["next_phone"],
            prev_base_ipa=s["prev_base_ipa"],
            next_base_ipa=s["next_base_ipa"],
            is_phrase_final=s["is_phrase_final"],
            is_utterance_final=s["is_utterance_final"],
            is_in_phrase_final_word=s["is_in_phrase_final_word"],
            pre_fortis=s["pre_fortis"],
            cluster_len=s["cluster_len"],
            phone_in_word_idx=s["phone_in_word_idx"],
            word_n_phones=s["word_n_phones"],
            p_end_proto8=bundle.p_end_proto8,
            p_start_proto8=bundle.p_start_proto8,
            p_end_proto16=bundle.p_end_proto16,
            p_start_proto16=bundle.p_start_proto16,
        )
        pr = bundle.predict_ridge10(s["prev_cls"], s["phone"], s["next_cls"], s["stress"], x)
        preds[idx_s] = pr
        grp = bundle.lookup_medoids(s["prev_cls"], s["phone"], s["next_cls"], s["stress"])
        med_groups[idx_s] = grp
        unary_list.append(_score_med10(grp, pr, s["prev_cls"], s["next_cls"], s["pos_id"], s["dur_ms"], s["f0_st"]))

    n_np = len(nonpause)
    dp: list[np.ndarray] = [unary_list[0].copy()]
    back: list[np.ndarray] = []
    stops = frozenset({"p", "pʰ", "t", "tʰ", "k", "kʰ", "b", "d", "ɡ", "tʃ", "dʒ"})
    for m in range(1, n_np):
        idx_cur = nonpause[m]
        idx_prv = nonpause[m - 1]
        cur_s = segments[idx_cur]
        prv_s = segments[idx_prv]
        g_prv = med_groups[idx_prv]
        g_cur = med_groups[idx_cur]
        contiguous = (cur_s["prev_cls"] != 0) and (cur_s["pause_prev_ms"] < 20.0) and (abs(cur_s["start_fr"] - prv_s["end_fr"]) <= 1)
        if (not contiguous) or (cur_s["base_ipa"] in stops) or (prv_s["base_ipa"] in VOICELESS_OBSTRUENTS):
            trans = np.zeros((len(g_prv.cep), len(g_cur.cep)), dtype=np.float64)
        else:
            d_low = np.sqrt(np.mean((g_prv.cep[:, -1, 1:24][:, None, :] - g_cur.cep[:, 0, 1:24][None, :, :]) ** 2, axis=2))
            d_hi = np.sqrt(np.mean((g_prv.cep[:, -1, 24:][:, None, :] - g_cur.cep[:, 0, 24:][None, :, :]) ** 2, axis=2))
            d_e = 0.20 * np.abs(g_prv.cep[:, -1, :1] - g_cur.cep[:, 0, :1].T)
            trans = 0.42 * (d_low + 0.35 * d_hi + d_e)
        total = dp[m - 1][:, None] + trans + unary_list[m][None, :]
        bp = np.argmin(total, axis=0)
        dp.append(total[bp, np.arange(len(g_cur.cep))])
        back.append(bp)

    best_k = [0] * n_np
    best_k[-1] = int(np.argmin(dp[-1]))
    for m in range(n_np - 2, -1, -1):
        best_k[m] = int(back[m][best_k[m + 1]])

    cep_by_model: dict[str, dict[int, np.ndarray]] = {m: {} for m in MODEL_NAMES}
    for m_pos, idx_s in enumerate(nonpause):
        s = segments[idx_s]
        med_c = med_groups[idx_s].cep[best_k[m_pos]].copy()
        pr = preds[idx_s]
        if pr is None:
            pr = med_c.copy()
        else:
            pr = pr.copy()

        cep_by_model["b2b_ridge10_all64"][idx_s] = pr
        cep_by_model["b2b_ridge10_gv"][idx_s] = bundle.apply_gv(pr, s["phone"], s["stress"], strength=0.70)

        m10 = med_c.copy()
        m10[:, :24] = _TAPER_MED10_24[None, :] * pr[:, :24] + (1.0 - _TAPER_MED10_24[None, :]) * med_c[:, :24]
        cep_by_model["b2b_ridge10_medoid10"][idx_s] = m10

        hr = pr.copy()
        hr[:, :24] = _TAPER_RESID_24[None, :] * pr[:, :24] + (1.0 - _TAPER_RESID_24[None, :]) * med_c[:, :24]
        mu_hi = bundle.lookup_high_mean(s["phone"])
        hr[:, 24:] = pr[:, 24:] + 0.55 * (med_c[:, 24:] - mu_hi)
        cep_by_model["b2b_ridge10_high_resid"][idx_s] = hr

    return {
        model: _render_spans_to_log_env(cep_by_model[model], segments, n_fr, voiced, bundle)
        for model in MODEL_NAMES
    }


def evaluate(
    out: Path = OUT,
    train_cep10_path: Path = TRAIN_CEP10_PATH,
    tokens_path: Path = TRAIN_TOKENS_PATH,
    log=print,
):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TORCH_HOME", str(CACHE / "ruler_r1/torch"))

    from .ruler_r1_judges import UTMOS22

    if not train_cep10_path.is_file():
        raise FileNotFoundError(f"Missing {train_cep10_path}; run `python -X utf8 -B -m tools.naturalness.b2b_env10 extract` first")

    log("Loading training tokens and 10-bin targets...", flush=True)
    with open(tokens_path, "rb") as f:
        tok_data = pickle.load(f)
    with np.load(train_cep10_path, allow_pickle=False) as z:
        cep10_all = z["cep_10"]
        purity = z["purity_ok"]
        ref_log_amp = float(z["ref_log_amp"][0])

    t0 = time.perf_counter()
    bundle = fit_b2b_models(
        tok_data["tokens"],
        cep10_all,
        purity,
        ref_log_amp,
        np.asarray(tok_data.get("sil_cep64", np.zeros(N_CEP)), dtype=np.float64),
    )
    log(f"Fit 4 B2b models in {time.perf_counter() - t0:.1f}s (w_pns={len(bundle.w_pns)}, med_pns={len(bundle.med_pns)})", flush=True)

    kb10 = get_en_stage10_knowledge()
    assert kb10 is not None
    ref_f0 = max(50.0, float(kb10.speaker_f0_med_hz))

    r2 = {r["id"]: r["utmos22"] for r in read_json(SAMPLES / "ruler_r2_diag/factor_utmos22.json")["rows"]}
    m19_1b = {r["id"]: r["utmos22"] for r in read_json(SAMPLES / "m19_coupled_envelope/diag_1b/result.json")["rows"]}
    ref_rows = {r["id"]: r for r in read_json(SAMPLES / "m17_vowel_trajectory/reference_control/result.json")["rows"]}

    short, long = _factor_cases()
    cases = short + long
    aligner = load_aligner()
    judge = UTMOS22()

    refclock_rows = []
    text_rows = []
    err_regions = ("speech", "vowels", "sonorants", "obstruents")

    for uid in cases:
        text = ref_rows[uid]["text"]
        seed = seed_for(uid)
        original = decode(speech_file(uid))
        ref = analyze(original)
        phones, spans, base, subharm = base_control(text, seed)
        ref_spans = align(aligner, original, ref, phones)
        clock = put_on_clock(base, spans, ref, ref_spans)
        masks = build_region_masks(len(ref.voiced), phones, ref_spans, ref.voiced)
        mel_ref = mel_frames(visible_wave(decode(_factor_wav_path(uid, "human"))), SR)

        # Stage 10 natively built on ref_spans without put_on_clock DTW warping
        s10_segs = build_phone_segments(phones, ref_spans, clock.f0_hz, clock.voiced, ref_f0)
        s10_plans = [
            (
                {
                    "ipa": "sil",
                    "phone": "sil",
                    "start_fr": s["start_fr"],
                    "end_fr": s["end_fr"],
                    "dur_ms": s["dur_ms"],
                    "is_pause": True,
                }
                if s.get("is_pause", False)
                else {
                    "ipa": s["base_ipa"],
                    "phone": s["phone"],
                    "stress": s["stress"],
                    "start_fr": s["start_fr"],
                    "end_fr": s["end_fr"],
                    "dur_ms": s["dur_ms"],
                    "prev_cls": s["prev_cls"],
                    "next_cls": s["next_cls"],
                    "same_word_prev": s["same_word_prev"],
                    "same_word_next": s["same_word_next"],
                    "word_pos": s["word_pos"],
                    "is_func_word": s["is_func_word"],
                    "pause_after_ms": s["pause_after_ms"],
                    "gain_db": s["gain_db"],
                    "is_pause": False,
                }
            )
            for s in s10_segs
        ]
        s10_ref_ctrl, _ = build_en_stage10_control(
            s10_plans,
            clock.f0_hz,
            clock.voiced,
            kb10,
            taper_vec=_NATIVE_LJSPEECH_TAPER_24,
            contrast_bell_peak=0.0,
            gv_strength=0.0,
            gain_scale=0.14,
            gain_db_frames=None,
        )
        s10_ref_ctrl.f0_hz = clock.f0_hz.copy()
        s10_ref_ctrl.voiced = clock.voiced.copy()
        s10_ref_ctrl.bap = clock.bap.copy()

        b2b_ref_envs = predict_utterance_log_envs(phones, ref_spans, clock.f0_hz, clock.voiced, bundle, ref_f0=ref_f0)

        rc_utmos = {
            "full_envelope": float(r2[uid]["full_envelope"]),
            "cep64_10bin": float(m19_1b[uid]["cep64_10bin"]),
            "clock": float(r2[uid]["clock"]),
        }
        rc_mel = {
            "full_envelope": float(pcm_distance(mel_ref, _factor_wav_path(uid, "full_envelope"))),
            "cep64_10bin": float(pcm_distance(mel_ref, SAMPLES / "m19_coupled_envelope/diag_1b/wavs" / uid / "cep64_10bin.wav")),
            "clock": float(pcm_distance(mel_ref, _factor_wav_path(uid, "clock"))),
        }
        rc_errs: dict[str, dict[str, dict[str, float]]] = {}

        clock_reg, _ = compute_control_errors(clock, ref, masks)
        rc_errs["clock"] = {r: clock_reg[r] for r in err_regions}

        rc_ctrls: dict[str, LarynxControl] = {"s10_refclock": s10_ref_ctrl}
        for m in MODEL_NAMES:
            c = clock.copy()
            c.log_env = b2b_ref_envs[m]
            rc_ctrls[f"{m}_refclock"] = c

        folder = out / "wavs" / uid
        for mode, ctrl in rc_ctrls.items():
            wav = render(ctrl, seed, subharm)
            dst = folder / f"{mode}.wav"
            save_wave(dst, wav)
            val = float(judge(dst, {"ref": None, "group": "b2b_refclock"}))
            lsd = float(pcm_distance(mel_ref, dst))
            if not (np.isfinite(val) and np.isfinite(lsd)):
                raise ValueError(f"Non-finite score for {uid}/{mode}")
            rc_utmos[mode] = val
            rc_mel[mode] = lsd
            reg, _ = compute_control_errors(ctrl, ref, masks)
            rc_errs[mode] = {r: reg[r] for r in err_regions}

        refclock_rows.append({"id": uid, "utmos22": rc_utmos, "mel_lsd_db": rc_mel, "region_errors": rc_errs})

        # Text-only end-to-end TTS evaluation (zero oracle alignment or reference timing)
        b2b_txt_envs = predict_utterance_log_envs(phones, spans, base.f0_hz, base.voiced, bundle, ref_f0=ref_f0)
        tx_utmos = {"baseline": float(r2[uid]["baseline"])}
        tx_mel = {"baseline": float(pcm_distance(mel_ref, _factor_wav_path(uid, "baseline")))}
        for m in MODEL_NAMES:
            c = base.copy()
            c.log_env = b2b_txt_envs[m]
            wav = render(c, seed, subharm)
            dst = folder / f"{m}_text.wav"
            save_wave(dst, wav)
            val = float(judge(dst, {"ref": None, "group": "b2b_text"}))
            lsd = float(pcm_distance(mel_ref, dst))
            if not (np.isfinite(val) and np.isfinite(lsd)):
                raise ValueError(f"Non-finite score for {uid}/{m}_text")
            tx_utmos[f"{m}_text"] = val
            tx_mel[f"{m}_text"] = lsd
        text_rows.append({"id": uid, "utmos22": tx_utmos, "mel_lsd_db": tx_mel})

        log(
            f"{uid}: [refclk] full={rc_utmos['full_envelope']:.3f} clk={rc_utmos['clock']:.3f} s10rc={rc_utmos['s10_refclock']:.3f} "
            f"r64={rc_utmos['b2b_ridge10_all64_refclock']:.3f} gv={rc_utmos['b2b_ridge10_gv_refclock']:.3f} "
            f"m10={rc_utmos['b2b_ridge10_medoid10_refclock']:.3f} hr={rc_utmos['b2b_ridge10_high_resid_refclock']:.3f} | "
            f"[text] base={tx_utmos['baseline']:.3f} r64={tx_utmos['b2b_ridge10_all64_text']:.3f} hr={tx_utmos['b2b_ridge10_high_resid_text']:.3f}"
        )

    rc_modes = ["full_envelope", "cep64_10bin", "clock", "s10_refclock", *(f"{m}_refclock" for m in MODEL_NAMES)]
    clock_mean = float(np.mean([r["utmos22"]["clock"] for r in refclock_rows]))
    full_mean = float(np.mean([r["utmos22"]["full_envelope"] for r in refclock_rows]))
    gain = full_mean - clock_mean

    rc_summary = []
    for mode in rc_modes:
        u_vals = [r["utmos22"][mode] for r in refclock_rows]
        m_vals = [r["mel_lsd_db"][mode] for r in refclock_rows]
        entry = {
            "mode": mode,
            "utmos22_mean": float(np.mean(u_vals)),
            "utmos22_sd": float(np.std(u_vals, ddof=1)),
            "delta_vs_clock": float(np.mean(u_vals)) - clock_mean,
            "pct_of_full_envelope_gain": 100.0 * (float(np.mean(u_vals)) - clock_mean) / gain if gain > 0 else None,
            "mel_lsd_mean": float(np.mean(m_vals)),
        }
        if mode in refclock_rows[0]["region_errors"]:
            entry["speech_env_rmse_db"] = float(np.mean([r["region_errors"][mode]["speech"]["env_rmse_db"] for r in refclock_rows]))
            entry["speech_lvl_rmse_db"] = float(np.mean([r["region_errors"][mode]["speech"]["level_rmse_db"] for r in refclock_rows]))
            entry["vowel_env_rmse_db"] = float(np.mean([r["region_errors"][mode]["vowels"]["env_rmse_db"] for r in refclock_rows]))
            entry["sonorant_env_rmse_db"] = float(np.mean([r["region_errors"][mode]["sonorants"]["env_rmse_db"] for r in refclock_rows]))
            entry["obstruent_env_rmse_db"] = float(np.mean([r["region_errors"][mode]["obstruents"]["env_rmse_db"] for r in refclock_rows]))
            entry["cep_low_rmse"] = float(np.mean([r["region_errors"][mode]["speech"]["cep_low_rmse"] for r in refclock_rows]))
            entry["cep_mid_rmse"] = float(np.mean([r["region_errors"][mode]["speech"]["cep_mid_rmse"] for r in refclock_rows]))
            entry["cep_high_rmse"] = float(np.mean([r["region_errors"][mode]["speech"]["cep_high_rmse"] for r in refclock_rows]))
        rc_summary.append(entry)
    rc_summary.sort(key=lambda s: s["utmos22_mean"], reverse=True)

    tx_modes = ["baseline", *(f"{m}_text" for m in MODEL_NAMES)]
    base_mean = float(np.mean([r["utmos22"]["baseline"] for r in text_rows]))
    tx_summary = []
    for mode in tx_modes:
        u_vals = [r["utmos22"][mode] for r in text_rows]
        m_vals = [r["mel_lsd_db"][mode] for r in text_rows]
        tx_summary.append({
            "mode": mode,
            "utmos22_mean": float(np.mean(u_vals)),
            "utmos22_sd": float(np.std(u_vals, ddof=1)),
            "delta_vs_baseline": float(np.mean(u_vals)) - base_mean,
            "mel_lsd_mean": float(np.mean(m_vals)),
        })
    tx_summary.sort(key=lambda s: s["utmos22_mean"], reverse=True)

    lines = [
        "### 1. Ref-Clock Evaluation (UTMOS22 + Mel-LSD + Objective Control Error)",
        "",
        "| Mode | UTMOS22 (SD) | Δ vs Clock | % `full_env` | Mel-LSD ↓ | Speech Env | Speech Lvl | Vow Env | Son Env | Obs Env | Cep1-9 | Cep10-23 | Cep24-63 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in rc_summary:
        fmt = lambda k: "—" if k not in s else f"{s[k]:.2f}"
        fmt3 = lambda k: "—" if k not in s else f"{s[k]:.3f}"
        lines.append(
            f"| {s['mode']} | {s['utmos22_mean']:.3f} ({s['utmos22_sd']:.3f}) | {s['delta_vs_clock']:+.3f} | "
            f"{s['pct_of_full_envelope_gain']:+.1f}% | {s['mel_lsd_mean']:.3f} | "
            f"{fmt('speech_env_rmse_db')} | {fmt('speech_lvl_rmse_db')} | {fmt('vowel_env_rmse_db')} | "
            f"{fmt('sonorant_env_rmse_db')} | {fmt('obstruent_env_rmse_db')} | "
            f"{fmt3('cep_low_rmse')} | {fmt3('cep_mid_rmse')} | {fmt3('cep_high_rmse')} |"
        )
    lines += [
        "",
        "### 2. Text-Only End-to-End TTS (Zero Oracle Timing)",
        "",
        "| Mode | UTMOS22 Mean (SD) | Δ vs Baseline | Mel-LSD ↓ |",
        "|---|---:|---:|---:|",
    ]
    for s in tx_summary:
        lines.append(
            f"| {s['mode']} | {s['utmos22_mean']:.3f} ({s['utmos22_sd']:.3f}) | "
            f"{s['delta_vs_baseline']:+.3f} | {s['mel_lsd_mean']:.3f} |"
        )

    payload = {
        "schema": "b2b-env10-v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "refclock_summary": rc_summary,
        "text_summary": tx_summary,
        "refclock_rows": refclock_rows,
        "text_rows": text_rows,
    }
    write_json(out / "result.json", payload)
    text_md = "\n".join(lines)
    (out / "result.md").write_text(text_md + "\n", encoding="utf-8")
    log("\n" + text_md)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("extract", "eval"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.action == "extract":
        extract_train_cep10(args.out, workers=args.workers)
    else:
        evaluate(args.out, train_cep10_path=args.out / "train_cep10.npz")


if __name__ == "__main__":
    main()
