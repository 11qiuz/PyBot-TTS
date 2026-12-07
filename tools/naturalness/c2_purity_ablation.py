"""Controlled Univariate Ablation on C2-Text: ``purity_ok``, Unpenalized Intercept & Fricative Breaks.

Strictly offline, zero neural networks, zero UTMOS22, zero WAV dumps, zero acoustic DTW
for clock alignment, and zero edits to runtime code or ``c2_text_mlpg.py``.

Pre-committed Arms (evaluated on ``split_unseen20.json`` AND P1 ``unseen_neither_in_train``):
  - ``s10_refclock``            : Anchor Stage 10 reference-clock production control
  - ``c2_base``                 : Anchor frozen C2-Text (all 126,788 tokens, penalized intercept, stop+pause breaks)
  - ``c2_purity_ok``            : Univariate ablation — train strictly on ``purity_ok=True`` tokens
  - ``c2_unpenalized_intercept``: Univariate ablation — keep all tokens, zero-shrinkage penalty (1e-4) on w_base[0]
  - ``c2_fricative_breaks``     : Univariate ablation — keep c2_base weights, add MLPG boundary breaks at fricatives
  - ``c2_unpen_fbreak``         : Combined — all tokens + unpenalized intercept + fricative breaks
  - ``c2_purity_unpen_fbreak``  : Combined — ``purity_ok`` + unpenalized intercept + fricative breaks

Run (offline evaluation env):
    PYTHONPATH = D:\\ZaWu\\PyBotTTS\\PyBot-TTS;D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-eval-site;D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-ruler-site
    D:\\Anaconda\\python.exe -X utf8 -B -m tools.naturalness.c2_purity_ablation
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

import numpy as np

from exp_20_pybot_larynx import N_BINS, N_CEP, SR
from exp_20_pybot_larynx.acoustics.build_stage7_knowledge import _fit_ridge
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.crossling.en_articulation import VOWEL_IPAS
from exp_20_pybot_larynx.crossling.en_prosody_stage10 import (
    get_en_prosody_stage10_model,
    predict_en_prosody_stage10,
)
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import (
    build_en_stage10_control,
    get_en_stage10_knowledge,
    normalize_stress,
)
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep

from .b2b_env10 import build_phone_segments
from .c1a_error_attribution import (
    DB_PER_NEPER,
    FRICATIVE_IPAS,
    STOPS_AFFR_IPAS,
    SUBEVENT_NAMES,
    build_physical_subevent_masks,
    compute_subevent_breakdown,
    decompose_env_mse,
    mel_lsd_in_memory,
)
from .c2_oracle_ceiling import N_LOW, SQRT_BINS, paired_ci_95, piecewise_mlpg_trajectory
from .c2_text_mlpg import (
    N_PROTO_C2,
    TARGETS_PATH,
    UNSEEN20_PATH,
    C2Bundle,
    _precompute_group_grams,
    extract_c2_features,
    predict_stop_split_frame,
)
from .m14_probe import put_on_clock, seed_for
from .m14_ruler import decode, level_match
from .m15_lj import align, analyze, load_aligner, speech_file
from .m15_lj_data import TOKENS, read_json, write_json
from .m15_lj_model import base_control, render
from .p1_human_bayes_floor import (
    BOOT_SEED,
    N_BOOT,
    RecordingEvalCache,
    _s10_plans_from_segments,
    discover_repeat_pairs,
    evaluate_pair,
    summarize_prompt_subset,
)
from .ruler_r1_data import SAMPLES

OUT = SAMPLES / "c2_purity_ablation"

ABLAT_VERDICT_FREEZE = "ALL_ARMS_FAIL_FREEZE_MONOLINGUAL_PIVOT_C5"
LAM_GRID = (12.0, 28.0, 60.0)
MIN_PURITY_PER_BASE = 10

ARM_SPECS: tuple[dict[str, Any], ...] = (
    {"name": "c2_base", "purity_only": False, "unpenalized_intercept": False, "fricative_breaks": False},
    {"name": "c2_purity_ok", "purity_only": True, "unpenalized_intercept": False, "fricative_breaks": False},
    {"name": "c2_unpenalized_intercept", "purity_only": False, "unpenalized_intercept": True, "fricative_breaks": False},
    {"name": "c2_fricative_breaks", "purity_only": False, "unpenalized_intercept": False, "fricative_breaks": True},
    {"name": "c2_unpen_fbreak", "purity_only": False, "unpenalized_intercept": True, "fricative_breaks": True},
    {"name": "c2_purity_unpen_fbreak", "purity_only": True, "unpenalized_intercept": True, "fricative_breaks": True},
)


def select_active_token_mask(bases: Sequence[str], purity_ok: np.ndarray, *, purity_only: bool) -> np.ndarray:
    """Return active training token mask; falls back per base IPA if <10 pure tokens exist."""
    pok = np.asarray(purity_ok, dtype=bool).ravel()
    if not purity_only:
        return np.ones(len(pok), dtype=bool)
    mask = pok.copy()
    by_base: dict[str, list[int]] = defaultdict(list)
    for i, b in enumerate(bases):
        by_base[str(b)].append(i)
    for b, idxs in by_base.items():
        arr = np.asarray(idxs, dtype=np.int64)
        if int(np.sum(mask[arr])) < MIN_PURITY_PER_BASE:
            mask[arr] = True
    return mask


def solve_hier_ridge_grams(
    grams_base: dict[str, list[tuple[np.ndarray, np.ndarray, int]]],
    grams_phone: dict[str, list[tuple[np.ndarray, np.ndarray, int]]],
    grams_ps: dict[str, list[tuple[np.ndarray, np.ndarray, int]]],
    val_fold: int | None,
    lam: float,
    d_x: int,
    *,
    unpenalized_intercept: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Solve hierarchical Ridge base->phone->phone|stress with optional unpenalized intercept."""
    eye = np.eye(d_x, dtype=np.float64)
    if unpenalized_intercept:
        diag = np.full(d_x, 0.6 * lam, dtype=np.float64)
        diag[0] = 1e-4
        pen_base = np.diag(diag)
    else:
        pen_base = (0.6 * lam) * eye

    def _sum_grams(tbl, key):
        g_sum = np.zeros_like(eye)
        r_sum = None
        cnt = 0
        for f, (g, r, c) in enumerate(tbl[key]):
            if val_fold is not None and f == val_fold:
                continue
            g_sum += g
            r_sum = r.copy() if r_sum is None else (r_sum + r)
            cnt += c
        return g_sum, r_sum, cnt

    w_base: dict[str, np.ndarray] = {}
    for b_k in grams_base:
        gs, rs, cnt = _sum_grams(grams_base, b_k)
        if cnt > 0 and rs is not None:
            w_base[b_k] = np.linalg.solve(gs + pen_base, rs)

    w_phone: dict[str, np.ndarray] = {}
    for p_k in grams_phone:
        gs, rs, cnt = _sum_grams(grams_phone, p_k)
        if cnt < 15 or rs is None:
            continue
        pw = w_base.get(p_k.replace("_coda", ""))
        if pw is not None:
            w_phone[p_k] = np.linalg.solve(gs + lam * eye, rs + lam * pw)
        else:
            w_phone[p_k] = np.linalg.solve(gs + lam * eye, rs)

    w_ps: dict[str, np.ndarray] = {}
    for ps_k in grams_ps:
        gs, rs, cnt = _sum_grams(grams_ps, ps_k)
        if cnt < 20 or rs is None:
            continue
        ph_k = ps_k.split("|", 1)[0]
        pw = w_phone.get(ph_k, w_base.get(ph_k.replace("_coda", "")))
        if pw is not None:
            w_ps[ps_k] = np.linalg.solve(gs + (1.4 * lam) * eye, rs + (1.4 * lam) * pw)
        else:
            w_ps[ps_k] = np.linalg.solve(gs + (1.4 * lam) * eye, rs)

    return w_base, w_phone, w_ps


def fit_c2_variant(
    tr_data: dict[str, Any],
    *,
    targets_path: Path = TARGETS_PATH,
    purity_only: bool = False,
    unpenalized_intercept: bool = False,
    log=print,
) -> tuple[C2Bundle, dict[str, Any]]:
    """Fit C2-Text 3-state MLPG + stop timing on TRAIN with exact purity / intercept flags."""
    t0 = time.perf_counter()
    with np.load(targets_path, allow_pickle=False) as z:
        mu_3 = z["mu_3"].astype(np.float32)
        d1_3 = z["d1_3"].astype(np.float32)
        d2_3 = z["d2_3"].astype(np.float32)
        stop_rel_ms = z["stop_rel_ms"].astype(np.float64)
        is_stop = z["is_stop"].astype(bool)
        purity_ok = z["purity_ok"].astype(bool)
        ref_log_amp = float(z["ref_log_amp"][0])

    n_tok = len(tr_data["tokens"])
    by_utt: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    ipa_set: set[str] = set()
    v_set: set[str] = set()
    bases_tmp = [""] * n_tok
    for i, tok in enumerate(tr_data["tokens"]):
        by_utt[str(tok["utt_id"])].append((i, tok))
        b_ipa = str(tok.get("ipa", "ə")).replace("_coda", "").strip()
        bases_tmp[i] = b_ipa
        ipa_set.add(b_ipa)
        if bool(tok.get("is_vowel", b_ipa in VOWEL_IPAS)):
            v_set.add(b_ipa)

    active_mask = select_active_token_mask(bases_tmp, purity_ok, purity_only=purity_only)

    p_start_acc: dict[str, list[np.ndarray]] = defaultdict(list)
    p_end_acc: dict[str, list[np.ndarray]] = defaultdict(list)
    for i, tok in enumerate(tr_data["tokens"]):
        if not active_mask[i]:
            continue
        b_ipa = bases_tmp[i]
        ph = str(tok.get("allophone") or b_ipa)
        p_start_acc[ph].append(mu_3[i, 0, :N_PROTO_C2].astype(np.float64))
        p_end_acc[ph].append(mu_3[i, 2, :N_PROTO_C2].astype(np.float64))
        if ph != b_ipa:
            p_start_acc[b_ipa].append(mu_3[i, 0, :N_PROTO_C2].astype(np.float64))
            p_end_acc[b_ipa].append(mu_3[i, 2, :N_PROTO_C2].astype(np.float64))

    ipa_vocab = tuple(sorted(ipa_set))
    vowel_vocab = tuple(sorted(v_set))
    p_start_proto16 = {k: np.mean(v, axis=0) for k, v in p_start_acc.items()}
    p_end_proto16 = {k: np.mean(v, axis=0) for k, v in p_end_acc.items()}

    pros_mdl = get_en_prosody_stage10_model()
    sorted_utts = sorted(by_utt)
    X_all: np.ndarray | None = None
    folds = np.zeros(n_tok, dtype=np.int32)
    phones_all = [""] * n_tok
    bases_all = [""] * n_tok
    stresses_all = [0] * n_tok
    prev_cls_all = [0] * n_tok
    next_cls_all = [0] * n_tok

    for ui, uid in enumerate(sorted_utts):
        fold = ui % 5
        pairs = sorted(by_utt[uid], key=lambda x: int(x[1]["phone_idx"]))
        toks = [p[1] for p in pairs]
        X_u, ctxs_u, _ = extract_c2_features(
            toks,
            ipa_vocab=ipa_vocab,
            vowel_vocab=vowel_vocab,
            p_start_proto16=p_start_proto16,
            p_end_proto16=p_end_proto16,
            pros_mdl=pros_mdl,
        )
        if X_all is None:
            X_all = np.empty((n_tok, X_u.shape[1]), dtype=np.float32)
        for j, (orig_idx, tok) in enumerate(pairs):
            c = ctxs_u[j]
            X_all[orig_idx] = X_u[j].astype(np.float32)
            folds[orig_idx] = fold
            b_ipa = str(c["ipa"]).replace("_coda", "").strip()
            phones_all[orig_idx] = str(c["allophone"])
            bases_all[orig_idx] = b_ipa
            stresses_all[orig_idx] = normalize_stress(tok.get("stress"), b_ipa)
            prev_cls_all[orig_idx] = int(c["prev_cls"])
            next_cls_all[orig_idx] = int(c["next_cls"])

    assert X_all is not None
    d_x = X_all.shape[1]

    # 1. Stop burst timing predictor (trained on active_mask & is_stop)
    stop_indices = np.flatnonzero(is_stop & active_mask)
    stop_cv_abs_fr: list[float] = []
    for k in range(5):
        tr_s = stop_indices[folds[stop_indices] != k]
        va_s = stop_indices[folds[stop_indices] == k]
        w_g = _fit_ridge(X_all, stop_rel_ms, tr_s.tolist(), lam=40.0)
        by_b: dict[str, list[int]] = defaultdict(list)
        by_p: dict[str, list[int]] = defaultdict(list)
        for idx in tr_s.tolist():
            by_b[bases_all[idx]].append(idx)
            by_p[phones_all[idx]].append(idx)
        w_b = {b: _fit_ridge(X_all, stop_rel_ms, idxs, lam=24.0, prior_W=w_g) for b, idxs in by_b.items() if len(idxs) >= 5}
        w_p = {p: _fit_ridge(X_all, stop_rel_ms, idxs, lam=16.0, prior_W=w_b.get(p.replace("_coda", ""), w_g)) for p, idxs in by_p.items() if len(idxs) >= 15}
        for idx in va_s.tolist():
            w = w_p.get(phones_all[idx], w_b.get(bases_all[idx], w_g))
            pred_ms = float(np.clip(float(X_all[idx].astype(np.float64) @ w), 5.0, 140.0))
            tok = tr_data["tokens"][idx]
            a, b = int(tok["p_start"]), int(tok["p_end"])
            sp_pred = predict_stop_split_frame(a, b, pred_ms)
            sp_true = max(a, min(b - 1, b - max(1, int(round(stop_rel_ms[idx] / 5.0)))))
            stop_cv_abs_fr.append(float(abs(sp_pred - sp_true)))

    w_stop_glob = _fit_ridge(X_all, stop_rel_ms, stop_indices.tolist(), lam=40.0)
    by_sb: dict[str, list[int]] = defaultdict(list)
    by_sp: dict[str, list[int]] = defaultdict(list)
    for idx in stop_indices.tolist():
        by_sb[bases_all[idx]].append(idx)
        by_sp[phones_all[idx]].append(idx)
    w_stop_base = {b: _fit_ridge(X_all, stop_rel_ms, idxs, lam=24.0, prior_W=w_stop_glob) for b, idxs in by_sb.items() if len(idxs) >= 5}
    w_stop_phone = {p: _fit_ridge(X_all, stop_rel_ms, idxs, lam=16.0, prior_W=w_stop_base.get(p.replace("_coda", ""), w_stop_glob)) for p, idxs in by_sp.items() if len(idxs) >= 15}
    stop_cv_fr = float(np.mean(stop_cv_abs_fr)) if stop_cv_abs_fr else 0.0

    # 2. Hierarchical MLPG Ridge grams restricted to active_mask
    base_idx: dict[str, list[int]] = defaultdict(list)
    phone_idx: dict[str, list[int]] = defaultdict(list)
    ps_idx: dict[str, list[int]] = defaultdict(list)
    pns_idx: dict[str, list[int]] = defaultdict(list)
    for i in np.flatnonzero(active_mask).tolist():
        b, p, s = bases_all[i], phones_all[i], stresses_all[i]
        base_idx[b].append(i)
        phone_idx[p].append(i)
        ps_idx[f"{p}|{s}"].append(i)
        pns_idx[f"{prev_cls_all[i]}|{p}|{next_cls_all[i]}|{s}"].append(i)

    Y_mlpg = np.stack([mu_3, d1_3, d2_3], axis=1).reshape(n_tok, 3 * 3 * N_LOW)
    grams_b = _precompute_group_grams(X_all, Y_mlpg, base_idx, folds)
    grams_p = _precompute_group_grams(X_all, Y_mlpg, phone_idx, folds)
    grams_ps = _precompute_group_grams(X_all, Y_mlpg, ps_idx, folds)

    best_lam = 28.0
    best_rmse_active = 1e9
    best_rmse_all = 1e9
    for lam in LAM_GRID:
        sq_act, cnt_act = 0.0, 0
        sq_all, cnt_all = 0.0, 0
        for fold in range(5):
            wb, wp, wps = solve_hier_ridge_grams(
                grams_b, grams_p, grams_ps, fold, lam, d_x, unpenalized_intercept=unpenalized_intercept
            )
            va_idx = np.flatnonzero(folds == fold)
            by_k: dict[tuple[str, str], list[int]] = defaultdict(list)
            for idx in va_idx.tolist():
                psk = f"{phones_all[idx]}|{stresses_all[idx]}"
                if psk in wps:
                    by_k[("ps", psk)].append(idx)
                elif phones_all[idx] in wp:
                    by_k[("p", phones_all[idx])].append(idx)
                else:
                    by_k[("b", bases_all[idx])].append(idx)
            for (tier, wk), idxs in by_k.items():
                w_m = {"ps": wps, "p": wp, "b": wb}[tier][wk]
                arr = np.asarray(idxs, dtype=np.int64)
                pr = (X_all[arr].astype(np.float64) @ w_m).reshape(len(arr), 3, 3, N_LOW)
                diff = pr[:, 0, :, :] - mu_3[arr].astype(np.float64)
                sq_all += float(np.sum(diff * diff))
                cnt_all += int(diff.size)
                act_sub = active_mask[arr]
                if np.any(act_sub):
                    d_a = diff[act_sub]
                    sq_act += float(np.sum(d_a * d_a))
                    cnt_act += int(d_a.size)
        rmse_act = math.sqrt(sq_act / max(1, cnt_act))
        rmse_all = math.sqrt(sq_all / max(1, cnt_all))
        log(f"  [CV purity={purity_only} unpen={unpenalized_intercept} lam={lam:.0f}] active_RMSE={rmse_act:.4f}, all_RMSE={rmse_all:.4f}", flush=True)
        if rmse_act < best_rmse_active:
            best_rmse_active = rmse_act
            best_rmse_all = rmse_all
            best_lam = lam

    mlpg_wb, mlpg_wp, mlpg_wps = solve_hier_ridge_grams(
        grams_b, grams_p, grams_ps, None, best_lam, d_x, unpenalized_intercept=unpenalized_intercept
    )

    mlpg_d_pns: dict[str, np.ndarray] = {}
    for pnsk, idxs in pns_idx.items():
        if len(idxs) > 40:
            continue
        _, pk, _, sk = pnsk.split("|", 3)
        w_m = mlpg_wps.get(f"{pk}|{sk}", mlpg_wp.get(pk, mlpg_wb.get(pk.replace("_coda", ""))))
        if w_m is None:
            continue
        arr = np.asarray(idxs, dtype=np.int64)
        res = Y_mlpg[arr].astype(np.float64) - (X_all[arr].astype(np.float64) @ w_m)
        sh = float(len(arr)) / (float(len(arr)) + 8.0)
        mlpg_d_pns[pnsk] = sh * np.mean(res, axis=0)

    bundle = C2Bundle(
        ref_log_amp=ref_log_amp,
        ipa_vocab=ipa_vocab,
        vowel_vocab=vowel_vocab,
        p_start_proto16=p_start_proto16,
        p_end_proto16=p_end_proto16,
        w_stop_glob=w_stop_glob,
        w_stop_base=w_stop_base,
        w_stop_phone=w_stop_phone,
        mlpg_w_base=mlpg_wb,
        mlpg_w_phone=mlpg_wp,
        mlpg_w_ps=mlpg_wps,
        mlpg_d_pns=mlpg_d_pns,
        mlpg_w1=1.0,
        mlpg_w2=0.5,
        qta_w_base={},
        qta_w_phone={},
        qta_w_ps={},
        qta_tau_ms=16.0,
    )
    info = {
        "purity_only": purity_only,
        "unpenalized_intercept": unpenalized_intercept,
        "n_active_tokens": int(np.sum(active_mask)),
        "n_total_tokens": n_tok,
        "fit_seconds": round(time.perf_counter() - t0, 2),
        "stop_burst_cv_mae_fr": stop_cv_fr,
        "stop_burst_cv_mae_ms": stop_cv_fr * 5.0,
        "best_lam": best_lam,
        "cv_rmse_active": best_rmse_active,
        "cv_rmse_all": best_rmse_all,
    }
    return bundle, info


def synthesize_c2_mlpg_env(
    phones: Sequence[dict[str, Any]],
    spans: np.ndarray,
    base_cep64: np.ndarray,
    n_fr: int,
    bundle: C2Bundle,
    *,
    fricative_breaks: bool = False,
) -> tuple[np.ndarray, list[int]]:
    """Synthesize ``c2_text_mlpg_3state`` log-envelope with optional fricative break isolation."""
    pros_mdl = get_en_prosody_stage10_model()
    X_feat, ctxs, _ = extract_c2_features(
        phones,
        ipa_vocab=bundle.ipa_vocab,
        vowel_vocab=bundle.vowel_vocab,
        p_start_proto16=bundle.p_start_proto16,
        p_end_proto16=bundle.p_end_proto16,
        pros_mdl=pros_mdl,
    )

    speech_mask = np.zeros(n_fr, dtype=bool)
    break_pts: set[int] = {0, n_fr}
    pred_splits: list[int] = []

    mu3_fr = np.zeros((n_fr, N_LOW), dtype=np.float64)
    d1_fr = np.zeros((n_fr, N_LOW), dtype=np.float64)
    d2_fr = np.zeros((n_fr, N_LOW), dtype=np.float64)
    dc_offset = float(bundle.ref_log_amp) * SQRT_BINS

    for i, ((a_raw, b_raw), c) in enumerate(zip(np.asarray(spans, dtype=int), ctxs)):
        a = max(0, min(n_fr, int(a_raw)))
        b = max(a, min(n_fr, int(b_raw)))
        base_ipa = str(c["ipa"]).replace("_coda", "").strip()
        phone = str(c["allophone"])
        stress = normalize_stress(phones[i].get("stress"), base_ipa)
        p_after = float(c["pause_after_ms"])

        if p_after >= 20.0:
            break_pts.add(a)
            break_pts.add(b)
        if i + 1 < len(spans) and int(spans[i + 1][0]) - b >= 2:
            break_pts.add(b)
            break_pts.add(int(spans[i + 1][0]))

        x_i = X_feat[i]
        rel_ms = bundle.predict_stop_rel_ms(phone, base_ipa, x_i)
        sp_pred = predict_stop_split_frame(a, b, rel_ms)
        pred_splits.append(sp_pred)

        if b <= a:
            continue
        speech_mask[a:b] = True

        mu_s, d1_s, d2_s = bundle.predict_mlpg_row(int(c["prev_cls"]), phone, base_ipa, int(c["next_cls"]), stress, x_i)
        mu_s = mu_s.copy()
        mu_s[:, 0] += dc_offset

        if base_ipa in STOPS_AFFR_IPAS:
            sp_fr = max(a, min(b - 1, int(sp_pred)))
            break_pts.add(a)
            break_pts.add(sp_fr)
            rel_len = b - sp_fr
            mid_r = sp_fr + max(1, rel_len // 2) if rel_len >= 2 else b
            sub_spans = [
                (a, sp_fr) if sp_fr > a else (a, a + 1),
                (sp_fr, mid_r),
                (mid_r, b) if mid_r < b else (sp_fr, b),
            ]
            for k_s, (ss, ee) in enumerate(sub_spans):
                if ee > ss:
                    mu3_fr[ss:ee] = mu_s[k_s]
                    d1_fr[ss:ee] = d1_s[k_s]
                    d2_fr[ss:ee] = d2_s[k_s]
        else:
            if fricative_breaks and base_ipa in FRICATIVE_IPAS:
                break_pts.add(a)
                break_pts.add(b)
            edges = np.linspace(a, b, 4, dtype=int)
            for k_s, (s3, e3) in enumerate(zip(edges[:-1], edges[1:])):
                if e3 > s3:
                    mu3_fr[s3:e3] = mu_s[k_s]
                    d1_fr[s3:e3] = d1_s[k_s]
                    d2_fr[s3:e3] = d2_s[k_s]

    mlpg_low = piecewise_mlpg_trajectory(mu3_fr, d1_fr, d2_fr, sorted(break_pts), w1=bundle.mlpg_w1, w2=bundle.mlpg_w2)
    cep = base_cep64.copy()
    cep[:, :N_LOW] = mlpg_low
    env = np.full((n_fr, N_BINS), -16.0, dtype=np.float64)
    if np.any(speech_mask):
        env[speech_mask] = np.clip(cep_to_log_env(cep[speech_mask], n_bins=N_BINS), -16.0, 6.0)
    return env, pred_splits


def _build_unseen20_cache(cases: Sequence[dict[str, str]], kb10: Any, ref_f0: float, aligner: Any) -> list[dict[str, Any]]:
    cached = []
    for row in cases:
        uid = row["id"]
        text = row["text"]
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
        s10_ctrl, _ = build_en_stage10_control(
            _s10_plans_from_segments(s10_segs),
            clk.f0_hz,
            clk.voiced,
            kb10,
            taper_vec=None,
            contrast_bell_peak=0.0,
            gv_strength=0.0,
            gain_scale=0.14,
            gain_db_frames=None,
        )
        base_tx_lsd = mel_lsd_in_memory(mel_ref, render(base, seed, subharm))
        cached.append({
            "id": uid,
            "seed": seed,
            "ref": ref,
            "mel_ref": mel_ref,
            "phones": phones,
            "spans": spans,
            "base": base,
            "base_cep64": log_env_to_cep(base.log_env, n_cep=N_CEP),
            "subharm": subharm,
            "ref_spans": ref_spans,
            "clk": clk,
            "n_fr": n_fr,
            "speech_mask": speech_mask,
            "subevent_masks": subevent_masks,
            "pros_phones": pros_phones,
            "s10_env": s10_ctrl.log_env,
            "s10_cep64": log_env_to_cep(s10_ctrl.log_env, n_cep=N_CEP),
            "base_tx_lsd": base_tx_lsd,
        })
    return cached


def _eval_unseen20_arm(
    arm_name: str,
    unseen_cache: Sequence[dict[str, Any]],
    *,
    bundle: C2Bundle | None,
    fricative_breaks: bool,
) -> dict[str, Any]:
    """Evaluate s10_refclock or one C2 arm on cached unseen20 utterances."""
    utt_rows: list[dict[str, float | str]] = []
    tot_fr = 0
    tot_sq = 0.0
    no_dc_sq = 0.0
    lvl_sq = 0.0
    shp_sq = 0.0
    sub_sq = {s: 0.0 for s in SUBEVENT_NAMES}
    sub_fr = {s: 0 for s in SUBEVENT_NAMES}
    bias_sum = {k: 0.0 for k in ("all", "fricatives", "stops_closure", "vowels_interior")}
    bias_cnt = {k: 0 for k in ("all", "fricatives", "stops_closure", "vowels_interior")}
    tx_lsd: list[float] = []
    tx_base_lsd: list[float] = []

    for item in unseen_cache:
        if arm_name == "s10_refclock":
            env = item["s10_env"]
            tx_lsd_val = item["base_tx_lsd"]
        else:
            assert bundle is not None
            env, _ = synthesize_c2_mlpg_env(
                item["pros_phones"],
                item["ref_spans"],
                item["s10_cep64"],
                item["n_fr"],
                bundle,
                fricative_breaks=fricative_breaks,
            )
            tx_env, _ = synthesize_c2_mlpg_env(
                item["pros_phones"],
                item["spans"],
                item["base_cep64"],
                len(item["base"].voiced),
                bundle,
                fricative_breaks=fricative_breaks,
            )
            c_tx = item["base"].copy()
            c_tx.log_env = tx_env
            tx_lsd_val = mel_lsd_in_memory(item["mel_ref"], render(c_tx, item["seed"], item["subharm"]))

        dec = decompose_env_mse(env, item["ref"].log_env, item["speech_mask"], item["ref_spans"])
        sub_bd = compute_subevent_breakdown(env, item["ref"].log_env, item["speech_mask"], item["subevent_masks"])
        c_rc = item["clk"].copy()
        c_rc.log_env = env
        rc_lsd = mel_lsd_in_memory(item["mel_ref"], render(c_rc, item["seed"], item["subharm"]))

        nf = int(dec["n_frames"])
        tot_fr += nf
        tot_sq += nf * dec["total_mse"]
        no_dc_sq += nf * (dec["total_mse"] - dec["level_split"]["utt_dc_mse"])
        lvl_sq += nf * dec["level_mse"]
        shp_sq += nf * dec["shape_mse"]
        for s_name in SUBEVENT_NAMES:
            sf_n = int(sub_bd[s_name]["n_frames"])
            sub_fr[s_name] += sf_n
            sub_sq[s_name] += sf_n * (sub_bd[s_name]["env_rmse_db"] ** 2)

        # Signed level bias (pred - ref in dB)
        diff_lvl_db = np.mean(env - item["ref"].log_env, axis=1) * DB_PER_NEPER
        for bk, m_arr in (
            ("all", item["speech_mask"]),
            ("fricatives", item["subevent_masks"]["fricatives"]),
            ("stops_closure", item["subevent_masks"]["stops_closure"]),
            ("vowels_interior", item["subevent_masks"]["vowels_interior"]),
        ):
            cnt_b = int(np.sum(m_arr))
            if cnt_b > 0:
                bias_sum[bk] += float(np.sum(diff_lvl_db[m_arr]))
                bias_cnt[bk] += cnt_b

        utt_rows.append({
            "id": item["id"],
            "env_rmse_db": dec["env_rmse_db"],
            "level_rmse_db": dec["level_rmse_db"],
            "shape_rmse_db": dec["shape_rmse_db"],
            "mel_lsd_db": rc_lsd,
        })
        tx_lsd.append(tx_lsd_val)
        tx_base_lsd.append(item["base_tx_lsd"])

    return {
        "utt_rows": utt_rows,
        "pooled_env_rmse_db": math.sqrt(tot_sq / max(1, tot_fr)),
        "pooled_env_no_utt_dc_rmse_db": math.sqrt(no_dc_sq / max(1, tot_fr)),
        "pooled_level_rmse_db": math.sqrt(lvl_sq / max(1, tot_fr)),
        "pooled_shape_rmse_db": math.sqrt(shp_sq / max(1, tot_fr)),
        "mel_lsd_db": float(np.mean([r["mel_lsd_db"] for r in utt_rows])),
        "subevent_rmse_db": {
            s_name: (math.sqrt(sub_sq[s_name] / sub_fr[s_name]) if sub_fr[s_name] > 0 else 0.0)
            for s_name in SUBEVENT_NAMES
        },
        "mean_level_bias_db": {k: (bias_sum[k] / max(1, bias_cnt[k])) for k in bias_sum},
        "text_only_mel_lsd_db": float(np.mean(tx_lsd)),
        "text_only_delta_vs_base": paired_ci_95([b - a for b, a in zip(tx_base_lsd, tx_lsd)]),
    }


def _build_p1_unseen_cache(
    pairs: Sequence[dict[str, Any]],
    kb10: Any,
    ref_f0: float,
    aligner: Any,
) -> dict[str, RecordingEvalCache]:
    """Analyze each unique WAV in P1 unseen prompts once (skips redundant WAV renders)."""
    uid_info: dict[str, tuple[str, str, bool]] = {}
    for p in pairs:
        uid_info[p["a"]] = (p["text_a"], p["words"], p["a_in_train"])
        uid_info[p["b"]] = (p["text_b"], p["words"], p["b_in_train"])

    cache: dict[str, RecordingEvalCache] = {}
    for uid in sorted(uid_info):
        text, words, in_train = uid_info[uid]
        seed = seed_for(uid)
        original = decode(speech_file(uid))
        ref = analyze(original)
        phones, spans, base, _ = base_control(text, seed)
        ref_spans = align(aligner, original, ref, phones)
        clk = put_on_clock(base, spans, ref, ref_spans)
        n_fr = len(ref.voiced)
        speech_mask, subevent_masks = build_physical_subevent_masks(n_fr, phones, ref_spans, ref.log_env)

        pros_res = predict_en_prosody_stage10(text, base_f0_hz=ref_f0, seed=seed)
        pros_phones = list(pros_res.get("phones") or phones)
        s10_segs = build_phone_segments(pros_phones, ref_spans, clk.f0_hz, clk.voiced, ref_f0)
        s10_ctrl, _ = build_en_stage10_control(
            _s10_plans_from_segments(s10_segs),
            clk.f0_hz,
            clk.voiced,
            kb10,
            taper_vec=None,
            contrast_bell_peak=0.0,
            gv_strength=0.0,
            gain_scale=0.14,
            gain_db_frames=None,
        )
        cache[uid] = RecordingEvalCache(
            uid=uid,
            text=text,
            words=words,
            in_train=in_train,
            ref=ref,
            ref_spans=ref_spans,
            mel_ref=np.zeros((1, 40), dtype=np.float64),
            phones=phones,
            speech_mask=speech_mask,
            subevent_masks=subevent_masks,
            clk=clk,
            s10_env=s10_ctrl.log_env,
            c2_env=s10_ctrl.log_env,
            s10_refclock_lsd=0.0,
            c2_refclock_lsd=0.0,
            base_text_lsd=0.0,
            c2_text_lsd=0.0,
        )
    return cache


def _eval_p1_arm(
    unseen_pairs: Sequence[dict[str, Any]],
    p1_base_cache: dict[str, RecordingEvalCache],
    *,
    bundle: C2Bundle,
    fricative_breaks: bool,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    arm_cache: dict[str, RecordingEvalCache] = {}
    for uid, base_rec in p1_base_cache.items():
        text = base_rec.text
        seed = seed_for(uid)
        pros_res = predict_en_prosody_stage10(text, base_f0_hz=float(base_rec.clk.f0_hz[base_rec.clk.voiced].mean()) if np.any(base_rec.clk.voiced) else 190.0, seed=seed)
        pros_phones = list(pros_res.get("phones") or base_rec.phones)
        s10_cep64 = log_env_to_cep(base_rec.s10_env, n_cep=N_CEP)
        c2_env, _ = synthesize_c2_mlpg_env(
            pros_phones,
            base_rec.ref_spans,
            s10_cep64,
            len(base_rec.ref.voiced),
            bundle,
            fricative_breaks=fricative_breaks,
        )
        arm_cache[uid] = RecordingEvalCache(
            uid=base_rec.uid,
            text=base_rec.text,
            words=base_rec.words,
            in_train=base_rec.in_train,
            ref=base_rec.ref,
            ref_spans=base_rec.ref_spans,
            mel_ref=base_rec.mel_ref,
            phones=base_rec.phones,
            speech_mask=base_rec.speech_mask,
            subevent_masks=base_rec.subevent_masks,
            clk=base_rec.clk,
            s10_env=base_rec.s10_env,
            c2_env=c2_env,
            s10_refclock_lsd=0.0,
            c2_refclock_lsd=0.0,
            base_text_lsd=0.0,
            c2_text_lsd=0.0,
        )

    pair_records = [evaluate_pair(pm, arm_cache[pm["a"]], arm_cache[pm["b"]]) for pm in unseen_pairs]
    return summarize_prompt_subset(pair_records, n_boot=n_boot, boot_seed=BOOT_SEED)


def evaluate_ablation_gate(
    *,
    s10_u20: dict[str, Any],
    arm_results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Apply pre-committed hard gate across all candidate ablation arms."""
    base_p1_gap = float(arm_results["c2_base"]["p1_unseen"]["metrics"]["env"]["gap_c2_vs_bayes"]["mean"])
    s10_lvl = float(s10_u20["pooled_level_rmse_db"])
    s10_fric = float(s10_u20["subevent_rmse_db"]["fricatives"])

    passed_arms: list[str] = []
    checks_by_arm: dict[str, dict[str, bool]] = {}

    for spec in ARM_SPECS:
        name = spec["name"]
        if name == "c2_base":
            continue
        r_u20 = arm_results[name]["unseen20"]
        d_env = r_u20["paired_delta_vs_s10"]["env_rmse_drop"]
        d_lsd = r_u20["paired_delta_vs_s10"]["mel_lsd_drop"]
        p1_gap = float(arm_results[name]["p1_unseen"]["metrics"]["env"]["gap_c2_vs_bayes"]["mean"])

        chk = {
            "u20_env_gain_ge_050": float(d_env["mean"]) >= 0.50,
            "u20_env_lo95_gt_0": float(d_env["lo95"]) > 0.0,
            "u20_no_level_regression": float(r_u20["pooled_level_rmse_db"]) <= s10_lvl,
            "u20_no_fricative_regression": float(r_u20["subevent_rmse_db"]["fricatives"]) <= s10_fric,
            "u20_mel_lsd_lo95_gt_0": float(d_lsd["lo95"]) > 0.0,
            "p1_gap_drop_ge_030": p1_gap <= (base_p1_gap - 0.30),
        }
        checks_by_arm[name] = chk
        if all(chk.values()):
            passed_arms.append(name)

    verdict = f"ARM_PASSED_GATE_{passed_arms[0]}" if passed_arms else ABLAT_VERDICT_FREEZE
    return {
        "verdict": verdict,
        "passed_arms": passed_arms,
        "base_p1_gap_db": base_p1_gap,
        "s10_level_ceiling_db": s10_lvl,
        "s10_fricatives_ceiling_db": s10_fric,
        "checks_by_arm": checks_by_arm,
    }


def _render_markdown(result: dict[str, Any]) -> str:
    gate = result["gate"]
    s10 = result["s10_refclock"]["unseen20"]
    lines = [
        "# C2-Text Controlled Ablation: `purity_ok`, Unpenalized Intercept & Fricative Breaks",
        "",
        f"- Elapsed: `{result['elapsed_s']}s`, zero runtime edits, zero NNs, zero UTMOS22, zero WAV dumps.",
        f"- **Hard Gate Verdict**: **`{gate['verdict']}`**",
        "",
        "## 1. Benchmark A: `split_unseen20.json` (`refclock` + Text-Only TTS)",
        "",
        "| Arm | Env ↓ | NoDC ↓ | Lvl ↓ | Shp ↓ | Bias(All/Fric) | Fric ↓ | Clos ↓ | Rel ↓ | LSD ↓ | ΔEnv vs S10 [lo95,hi95] | ΔLSD vs S10 [lo95,hi95] | Text-Only LSD |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---|---:|",
        f"| `s10_refclock` | {s10['pooled_env_rmse_db']:.2f} | {s10['pooled_env_no_utt_dc_rmse_db']:.2f} | {s10['pooled_level_rmse_db']:.2f} | {s10['pooled_shape_rmse_db']:.2f} | "
        f"{s10['mean_level_bias_db']['all']:+.2f}/{s10['mean_level_bias_db']['fricatives']:+.2f} | "
        f"{s10['subevent_rmse_db']['fricatives']:.2f} | {s10['subevent_rmse_db']['stops_closure']:.2f} | {s10['subevent_rmse_db']['stops_release_vot']:.2f} | "
        f"{s10['mel_lsd_db']:.3f} | +0.00 [+0.00, +0.00] | +0.000 [+0.000, +0.000] | {s10['text_only_mel_lsd_db']:.3f} |",
    ]
    for spec in ARM_SPECS:
        name = spec["name"]
        u = result["arms"][name]["unseen20"]
        de = u["paired_delta_vs_s10"]["env_rmse_drop"]
        dl = u["paired_delta_vs_s10"]["mel_lsd_drop"]
        lines.append(
            f"| `{name}` | {u['pooled_env_rmse_db']:.2f} | {u['pooled_env_no_utt_dc_rmse_db']:.2f} | {u['pooled_level_rmse_db']:.2f} | {u['pooled_shape_rmse_db']:.2f} | "
            f"{u['mean_level_bias_db']['all']:+.2f}/{u['mean_level_bias_db']['fricatives']:+.2f} | "
            f"{u['subevent_rmse_db']['fricatives']:.2f} | {u['subevent_rmse_db']['stops_closure']:.2f} | {u['subevent_rmse_db']['stops_release_vot']:.2f} | "
            f"{u['mel_lsd_db']:.3f} | {de['mean']:+.2f} [{de['lo95']:+.2f}, {de['hi95']:+.2f}] | {dl['mean']:+.3f} [{dl['lo95']:+.3f}, {dl['hi95']:+.3f}] | {u['text_only_mel_lsd_db']:.3f} |"
        )

    lines.extend([
        "",
        "## 2. Benchmark B: P1 `unseen_neither_in_train` (7 prompts / 72 pairs, Bayes Floor `9.13 dB`)",
        "",
        "| Arm | Env ↓ | `gap(arm - Bayes)` [95% CI] | NoDC ↓ | Lvl ↓ | Shp ↓ | Fric ↓ | Clos ↓ | Δ vs `c2_base` Gap |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    p1_s10 = result["s10_refclock"]["p1_unseen"]
    lines.append(
        f"| `s10_refclock` | {p1_s10['env']['s10_rmse']:.2f} | {p1_s10['env']['gap_s10_vs_bayes']['mean']:+.2f} [{p1_s10['env']['gap_s10_vs_bayes']['ci95_lo']:+.2f}, {p1_s10['env']['gap_s10_vs_bayes']['ci95_hi']:+.2f}] | "
        f"{p1_s10['env_no_utt_dc']['s10_rmse']:.2f} | {p1_s10['level']['s10_rmse']:.2f} | {p1_s10['shape']['s10_rmse']:.2f} | "
        f"{p1_s10['fricatives']['s10_rmse']:.2f} | {p1_s10['stops_closure']['s10_rmse']:.2f} | — |"
    )
    base_gap = gate["base_p1_gap_db"]
    for spec in ARM_SPECS:
        name = spec["name"]
        p1 = result["arms"][name]["p1_unseen"]
        m = p1["metrics"]
        sb = p1["subevents"]
        ge = m["env"]["gap_c2_vs_bayes"]
        lines.append(
            f"| `{name}` | {m['env']['c2_rmse']:.2f} | {ge['mean']:+.2f} [{ge['ci95_lo']:+.2f}, {ge['ci95_hi']:+.2f}] | "
            f"{m['env_no_utt_dc']['c2_rmse']:.2f} | {m['level']['c2_rmse']:.2f} | {m['shape']['c2_rmse']:.2f} | "
            f"{sb['fricatives']['c2_rmse']:.2f} | {sb['stops_closure']['c2_rmse']:.2f} | {ge['mean'] - base_gap:+.2f} |"
        )
    return "\n".join(lines) + "\n"


def run(
    *,
    out: Path = OUT,
    targets_path: Path = TARGETS_PATH,
    tokens_path: Path = TOKENS,
    unseen_path: Path = UNSEEN20_PATH,
    n_boot: int = N_BOOT,
    log=print,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if not targets_path.is_file():
        raise FileNotFoundError(f"Missing {targets_path}; run `c2_text_mlpg extract` first")

    with tokens_path.open("rb") as fh:
        tr_data = pickle.load(fh)

    kb10 = get_en_stage10_knowledge()
    assert kb10 is not None
    ref_f0 = max(50.0, float(kb10.speaker_f0_med_hz))
    aligner = load_aligner()

    log("[C2-Ablation] Building unseen20 cache...", flush=True)
    un = read_json(unseen_path)
    unseen_cases = list(un["short"]) + list(un["long"])
    u20_cache = _build_unseen20_cache(unseen_cases, kb10, ref_f0, aligner)
    s10_u20 = _eval_unseen20_arm("s10_refclock", u20_cache, bundle=None, fricative_breaks=False)

    log("[C2-Ablation] Building P1 unseen repeat-pair cache...", flush=True)
    pairs, _ = discover_repeat_pairs(tokens_path=tokens_path)
    p1_unseen_pairs = [p for p in pairs if p["neither_in_train"]]
    p1_base_cache = _build_p1_unseen_cache(p1_unseen_pairs, kb10, ref_f0, aligner)

    # Fit the 4 distinct weight bundles (purity_only x unpenalized_intercept) once
    bundles: dict[tuple[bool, bool], tuple[C2Bundle, dict[str, Any]]] = {}
    for po in (False, True):
        for ui in (False, True):
            log(f"[C2-Ablation] Fitting model bundle (purity_only={po}, unpenalized_intercept={ui})...", flush=True)
            bundles[(po, ui)] = fit_c2_variant(
                tr_data,
                targets_path=targets_path,
                purity_only=po,
                unpenalized_intercept=ui,
                log=log,
            )

    arm_results: dict[str, dict[str, Any]] = {}
    base_u20_rows: list[dict[str, Any]] = []

    for spec in ARM_SPECS:
        name = spec["name"]
        po = bool(spec["purity_only"])
        ui = bool(spec["unpenalized_intercept"])
        fb = bool(spec["fricative_breaks"])
        bundle, fit_info = bundles[(po, ui)]
        log(f"[C2-Ablation] Evaluating arm `{name}`...", flush=True)

        u20_res = _eval_unseen20_arm(name, u20_cache, bundle=bundle, fricative_breaks=fb)
        u20_res["paired_delta_vs_s10"] = {
            "env_rmse_drop": paired_ci_95([b["env_rmse_db"] - a["env_rmse_db"] for b, a in zip(s10_u20["utt_rows"], u20_res["utt_rows"])]),
            "level_rmse_drop": paired_ci_95([b["level_rmse_db"] - a["level_rmse_db"] for b, a in zip(s10_u20["utt_rows"], u20_res["utt_rows"])]),
            "shape_rmse_drop": paired_ci_95([b["shape_rmse_db"] - a["shape_rmse_db"] for b, a in zip(s10_u20["utt_rows"], u20_res["utt_rows"])]),
            "mel_lsd_drop": paired_ci_95([b["mel_lsd_db"] - a["mel_lsd_db"] for b, a in zip(s10_u20["utt_rows"], u20_res["utt_rows"])]),
        }
        if name == "c2_base":
            base_u20_rows = u20_res["utt_rows"]
        u20_res["paired_delta_vs_c2_base"] = {
            "env_rmse_drop": paired_ci_95([b["env_rmse_db"] - a["env_rmse_db"] for b, a in zip(base_u20_rows, u20_res["utt_rows"])]),
            "mel_lsd_drop": paired_ci_95([b["mel_lsd_db"] - a["mel_lsd_db"] for b, a in zip(base_u20_rows, u20_res["utt_rows"])]),
        }

        p1_res = _eval_p1_arm(p1_unseen_pairs, p1_base_cache, bundle=bundle, fricative_breaks=fb, n_boot=n_boot)
        arm_results[name] = {
            "spec": spec,
            "fit_info": fit_info,
            "unseen20": u20_res,
            "p1_unseen": {
                "n_prompts": p1_res["n_prompts"],
                "n_pairs": p1_res["n_pairs"],
                "covered_frac_min": p1_res["covered_frac_min"],
                "metrics": p1_res["metrics"],
                "subevents": p1_res["subevents"],
            },
        }

    p1_base_sub = arm_results["c2_base"]["p1_unseen"]
    gate = evaluate_ablation_gate(s10_u20=s10_u20, arm_results=arm_results)

    # Strip verbose utt_rows before saving compact JSON
    s10_compact = {k: v for k, v in s10_u20.items() if k != "utt_rows"}
    arms_compact = {}
    for name, val in arm_results.items():
        arms_compact[name] = {
            "spec": val["spec"],
            "fit_info": val["fit_info"],
            "unseen20": {k: v for k, v in val["unseen20"].items() if k != "utt_rows"},
            "p1_unseen": val["p1_unseen"],
        }

    result = {
        "schema": "c2-purity-ablation-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "gate": gate,
        "s10_refclock": {
            "unseen20": s10_compact,
            "p1_unseen": {
                **{k: p1_base_sub["metrics"][k] for k in ("env", "env_no_utt_dc", "level", "shape")},
                **{s: p1_base_sub["subevents"][s] for s in ("fricatives", "stops_closure")},
            },
        },
        "arms": arms_compact,
    }
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "result.json", result)
    (out / "result.md").write_text(_render_markdown(result), encoding="utf-8")
    log(f"[C2-Ablation] Finished in {result['elapsed_s']}s -> {gate['verdict']}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    args = parser.parse_args()
    run(out=args.out, n_boot=args.n_boot)


if __name__ == "__main__":
    main()
