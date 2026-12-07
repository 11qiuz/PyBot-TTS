"""Stage 3B (C2-Text): Pure-DSP Text-Only 3-State MLPG + Physical Stop Sub-Event System.

Zero neural networks, zero UTMOS22, zero WAV dumps, zero runtime code edits.
Extracts physical 3-state (mu, d1, d2) cep[0:24] targets & physical stop
closure/burst split timings strictly from Stage 10 TRAIN recordings, trains
context-conditioned hierarchical Bayesian Ridge predictors using purely text-derived
features (exact left/right IPA, 2-phone class window, V-to-V coarticulation,
boundary prototypes, phrase/punctuation prominence, text-predicted duration/F0),
solves continuous trajectories piecewise across pause & predicted stop-burst
boundaries, and verifies strictly on both 8 dev probes and 20 unseen held-out
sentences (both ``refclock`` and zero-oracle text-only TTS).

Commands:
    extract   extract TRAIN 3-state/1-target cep[0:24] & stop burst timings
    eval      fit models with 5-fold TRAIN CV and evaluate on 8 probes + 20 unseen

Run (offline evaluation env):
    PYTHONPATH = D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-eval-site;D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-ruler-site
    python -X utf8 -B -m tools.naturalness.c2_text_mlpg extract
    python -X utf8 -B -m tools.naturalness.c2_text_mlpg eval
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
from typing import Any, Sequence

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, HOP, N_BINS, N_CEP, N_FFT, REPO_ROOT, SR
from exp_20_pybot_larynx.acoustics.build_stage7_knowledge import _fit_ridge
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.crossling.en_articulation import (
    ART_CLASSES,
    VOICELESS_OBSTRUENTS,
    VOWEL_IPAS,
    classify_articulatory_class,
    resolve_en_allophone,
)
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.crossling.en_prosody_stage10 import (
    _fallback_phone_dur_ms,
    compute_phone_prosody_context,
    extract_duration_features,
    extract_prosody_features,
    get_en_prosody_stage10_model,
    predict_en_prosody_stage10,
)
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import (
    build_en_stage10_control,
    get_en_stage10_knowledge,
    normalize_stress,
)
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
from .c1b_source_fix import _compute_syllable_metadata
from .c2_oracle_ceiling import (
    CEILING_GATE,
    N_LOW,
    SQRT_BINS,
    _contiguous_segments,
    _mlpg_diff_mats,
    detect_stop_burst_frame,
    paired_ci_95,
    piecewise_mlpg_trajectory,
    piecewise_qta_trajectory,
)
from .m14_probe import put_on_clock, seed_for
from .m14_ruler import decode, level_match
from .m15_lj import align, analyze, load_aligner, speech_file
from .m15_lj_data import TOKENS, read_json, write_json
from .m15_lj_model import base_control, render
from .ruler_r1_data import SAMPLES
from .ruler_r2_diag import _factor_cases

OUT = SAMPLES / "c2_text_mlpg"
TARGETS_PATH = OUT / "train_c2_targets.npz"
UNSEEN20_PATH = SAMPLES / "c1b_source_fix/split_unseen20.json"

N_PROTO_C2 = 16


def _extract_c2_worker(
    task: tuple[str, int, int, float, list[tuple[int, str, int, int, float]]],
) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, int]]:
    for _ev in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_ev] = "1"
    from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env

    wav_rel, s0, s1, utt_log_ref, tok_meta = task
    x, sr_f = v6_voc.read_wav_mono(REPO_ROOT / wav_rel)
    if sr_f != SR:
        raise ValueError(f"Expected {SR} Hz, got {sr_f} for {wav_rel}")
    xa = x[s0:s1]
    log_env, _, _, _ = analyze_true_harmonic_env(xa, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=0.50)
    cep24 = log_env_to_cep(log_env - float(utt_log_ref), n_cep=N_LOW)
    n_fr = len(log_env)

    # Identify exact physical break boundaries across the utterance: pauses, stop starts, stop bursts
    break_pts: set[int] = {0, n_fr}
    stop_splits: dict[int, int] = {}
    n_t = len(tok_meta)
    for loc_i, (orig_idx, base_ipa, a_raw, b_raw, p_after) in enumerate(tok_meta):
        a = max(0, min(n_fr, int(a_raw)))
        b = max(a, min(n_fr, int(b_raw)))
        if p_after >= 20.0:
            break_pts.add(a)
            break_pts.add(b)
        if loc_i + 1 < n_t:
            next_a = max(0, min(n_fr, int(tok_meta[loc_i + 1][2])))
            if next_a - b >= 2:
                break_pts.add(b)
                break_pts.add(next_a)
        if base_ipa in STOPS_AFFR_IPAS and b > a:
            sp_fr = detect_stop_burst_frame(log_env, a, b, burst_jump_db=3.0)
            stop_splits[orig_idx] = sp_fr
            break_pts.add(a)
            break_pts.add(sp_fr)

    d1_fr = np.zeros_like(cep24)
    d2_fr = np.zeros_like(cep24)
    for sb, eb in _contiguous_segments(n_fr, sorted(break_pts)):
        tl = eb - sb
        if tl <= 1:
            continue
        m1, m2 = _mlpg_diff_mats(tl)
        d1_fr[sb:eb] = m1 @ cep24[sb:eb]
        d2_fr[sb:eb] = m2 @ cep24[sb:eb]

    rows = []
    for orig_idx, base_ipa, a_raw, b_raw, _p_after in tok_meta:
        a = max(0, min(n_fr - 1, int(a_raw)))
        b = max(a + 1, min(n_fr, int(b_raw)))
        mu1 = np.mean(cep24[a:b], axis=0).astype(np.float16)

        mu3 = np.empty((3, N_LOW), dtype=np.float16)
        d1_3 = np.empty((3, N_LOW), dtype=np.float16)
        d2_3 = np.empty((3, N_LOW), dtype=np.float16)

        if base_ipa in STOPS_AFFR_IPAS:
            sp_fr = stop_splits.get(orig_idx, a)
            sp_fr = max(a, min(b - 1, sp_fr))
            rel_len = b - sp_fr
            mid_r = sp_fr + max(1, rel_len // 2) if rel_len >= 2 else b
            sub_spans = [
                (a, sp_fr) if sp_fr > a else (a, a + 1),
                (sp_fr, mid_r),
                (mid_r, b) if mid_r < b else (sp_fr, b),
            ]
            stop_rel_ms = float(max(1, b - sp_fr) * 5.0)
            stop_clos_frac = float(sp_fr - a) / float(max(1, b - a))
            is_stop = 1
        else:
            edges = np.linspace(a, b, 4, dtype=int)
            sub_spans = []
            for s3, e3 in zip(edges[:-1], edges[1:]):
                if e3 <= s3:
                    s3 = min(s3, b - 1)
                    e3 = s3 + 1
                sub_spans.append((s3, e3))
            stop_rel_ms = 0.0
            stop_clos_frac = 0.0
            is_stop = 0

        for k_s, (ss, ee) in enumerate(sub_spans):
            mu3[k_s] = np.mean(cep24[ss:ee], axis=0).astype(np.float16)
            d1_3[k_s] = np.mean(d1_fr[ss:ee], axis=0).astype(np.float16)
            d2_3[k_s] = np.mean(d2_fr[ss:ee], axis=0).astype(np.float16)

        rows.append((orig_idx, mu3, d1_3, d2_3, mu1, stop_rel_ms, stop_clos_frac, is_stop))
    return rows


def extract_train_c2_targets(
    out: Path = OUT,
    tokens_path: Path = TOKENS,
    unseen_path: Path = UNSEEN20_PATH,
    workers: int = 10,
    log=print,
) -> Path:
    """Extract Stage 3B TRAIN physical 3-state + stop burst targets cleanly (zero leakage)."""
    t0 = time.perf_counter()
    with tokens_path.open("rb") as fh:
        data = pickle.load(fh)

    train_ids = set(str(x) for x in (data.get("train_ids") or []))
    held_ids = set(str(x) for x in (data.get("heldout_ids") or []))
    short_p, long_p = _factor_cases()
    probe_ids = set(short_p + long_p)
    unseen_ids: set[str] = set()
    if unseen_path.is_file():
        un = read_json(unseen_path)
        unseen_ids = {str(r["id"]) for r in (un.get("short", []) + un.get("long", []))}

    leak = train_ids & (held_ids | probe_ids | unseen_ids)
    if leak:
        raise AssertionError(f"Leakage detected between train_ids and eval splits: {leak}")

    utt_meta = {str(u["id"]): u for u in data["utterances"]}
    by_utt: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    n_tok = len(data["tokens"])
    purity = np.zeros(n_tok, dtype=bool)
    for i, tok in enumerate(data["tokens"]):
        uid = str(tok["utt_id"])
        if uid in held_ids or uid in probe_ids or uid in unseen_ids:
            raise AssertionError(f"Leaked eval token {uid}")
        purity[i] = bool(tok.get("purity_ok", False))
        by_utt[uid].append((i, tok))

    tasks = []
    for uid, pairs in by_utt.items():
        pairs.sort(key=lambda x: int(x[1]["phone_idx"]))
        u = utt_meta[uid]
        tok_meta = [
            (
                orig_idx,
                str(tok.get("ipa", "ə")).replace("_coda", "").strip(),
                int(tok["p_start"]),
                int(tok["p_end"]),
                float(tok.get("pause_after_ms", 0.0)),
            )
            for orig_idx, tok in pairs
        ]
        tasks.append((str(u["wav_path"]), int(u["trim_s0"]), int(u["trim_s1"]), float(u["utt_log_ref"]), tok_meta))

    mu_3 = np.empty((n_tok, 3, N_LOW), dtype=np.float16)
    d1_3 = np.empty((n_tok, 3, N_LOW), dtype=np.float16)
    d2_3 = np.empty((n_tok, 3, N_LOW), dtype=np.float16)
    mu_1 = np.empty((n_tok, N_LOW), dtype=np.float16)
    stop_rel_ms = np.zeros(n_tok, dtype=np.float32)
    stop_clos_frac = np.zeros(n_tok, dtype=np.float32)
    is_stop = np.zeros(n_tok, dtype=np.int8)

    done = 0
    with ProcessPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for rows in ex.map(_extract_c2_worker, tasks, chunksize=16):
            for idx, m3, d1, d2, m1, r_ms, c_fr, st_fl in rows:
                mu_3[idx] = m3
                d1_3[idx] = d1
                d2_3[idx] = d2
                mu_1[idx] = m1
                stop_rel_ms[idx] = r_ms
                stop_clos_frac[idx] = c_fr
                is_stop[idx] = st_fl
            done += 1
            if done % 500 == 0 or done == len(tasks):
                log(f"Extracted C2 targets {done}/{len(tasks)} utts ({time.perf_counter() - t0:.1f}s)...", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    dst = out / "train_c2_targets.npz"
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        mu_3=mu_3,
        d1_3=d1_3,
        d2_3=d2_3,
        mu_1=mu_1,
        stop_rel_ms=stop_rel_ms,
        stop_clos_frac=stop_clos_frac,
        is_stop=is_stop,
        purity_ok=purity,
        ref_log_amp=np.array([float(data.get("ref_log_amp", -5.318))], dtype=np.float64),
    )
    tmp.replace(dst)
    log(f"Saved C2 targets ({n_tok} tokens) to {dst} in {time.perf_counter() - t0:.1f}s", flush=True)
    return dst


def extract_c2_features(
    phones_or_toks: Sequence[dict[str, Any]],
    *,
    ipa_vocab: Sequence[str],
    vowel_vocab: Sequence[str],
    p_start_proto16: dict[str, np.ndarray],
    p_end_proto16: dict[str, np.ndarray],
    pros_mdl: Any,
) -> tuple[np.ndarray, list[dict[str, Any]], np.ndarray]:
    """Build strictly text-aligned deterministic feature matrix for Stage 3B C2 predictors."""
    n = len(phones_or_toks)
    ctxs = compute_phone_prosody_context(phones_or_toks, is_clause_final=True)
    if n == 0:
        return np.zeros((0, 1), dtype=np.float64), [], np.zeros(0, dtype=np.float64)

    if pros_mdl.loaded:
        X_dur = extract_duration_features(
            ctxs, allo_map=pros_mdl.allo_map, ipa_map=pros_mdl.ipa_map, ctx_map=pros_mdl.ctx_map,
            as_map=pros_mdl.as_map, fw_map=pros_mdl.fw_map, pbg_map=pros_mdl.pbg_map,
            nbg_map=pros_mdl.nbg_map, tbg_map=pros_mdl.tbg_map,
        )
        X_pros = extract_prosody_features(
            ctxs, allo_map=pros_mdl.allo_map, ipa_map=pros_mdl.ipa_map, ctx_map=pros_mdl.ctx_map,
            fw_map=pros_mdl.fw_map,
        )
        durs_pred = np.clip(X_dur @ pros_mdl.w_dur, 20.0, 310.0)
        f0_5_pred = np.clip(X_pros @ pros_mdl.w_f0_5, -10.0, 10.0)
    else:
        durs_pred = np.array([_fallback_phone_dur_ms(c) for c in ctxs], dtype=np.float64)
        f0_5_pred = np.zeros((n, 5), dtype=np.float64)

    meta = _compute_syllable_metadata(ctxs)
    ipa_map = {k: idx for idx, k in enumerate(ipa_vocab)}
    v_map = {k: idx for idx, k in enumerate(vowel_vocab)}
    n_ipa = len(ipa_vocab)
    n_vow = len(vowel_vocab)
    n_cls = len(ART_CLASSES)

    # Identify nearest previous and next vowel within the same intonational phrase (V-to-V coarticulation)
    prev_v_info: list[tuple[str, int]] = [("", 99) for _ in range(n)]
    next_v_info: list[tuple[str, int]] = [("", 99) for _ in range(n)]
    last_v: tuple[str, int, int] | None = None
    for i, (c, m) in enumerate(zip(ctxs, meta)):
        pid = int(m["phrase_id"])
        if last_v is not None and last_v[2] == pid:
            prev_v_info[i] = (last_v[0], i - last_v[1])
        if c["is_vowel"]:
            last_v = (str(c["ipa"]), i, pid)

    nxt_v: tuple[str, int, int] | None = None
    for i in range(n - 1, -1, -1):
        c, m = ctxs[i], meta[i]
        pid = int(m["phrase_id"])
        if nxt_v is not None and nxt_v[2] == pid:
            next_v_info[i] = (nxt_v[0], nxt_v[1] - i)
        if c["is_vowel"]:
            nxt_v = (str(c["ipa"]), i, pid)

    zero16 = np.zeros(N_PROTO_C2, dtype=np.float64)
    rows = []
    for i, (c, m) in enumerate(zip(ctxs, meta)):
        # Fixed dims:
        # 1 + 2*(n_ipa+1) + 4*n_cls + 2*(n_vow+1) + 2*N_PROTO_C2 + scalars
        v_prev_oh = np.zeros(n_ipa + 1, dtype=np.float64)
        p_ipa = str(c["prev_ipa"]).replace("_coda", "").strip()
        v_prev_oh[ipa_map[p_ipa] if p_ipa in ipa_map else n_ipa] = 1.0

        v_next_oh = np.zeros(n_ipa + 1, dtype=np.float64)
        n_ipa_s = str(c["next_ipa"]).replace("_coda", "").strip()
        v_next_oh[ipa_map[n_ipa_s] if n_ipa_s in ipa_map else n_ipa] = 1.0

        cls4 = np.zeros(4 * n_cls, dtype=np.float64)
        cls4[int(c["prev_cls"])] = 1.0
        cls4[n_cls + int(c["next_cls"])] = 1.0
        p2_cls = 0 if (i < 2 or ctxs[i - 1]["prev_ipa"] == "SIL" or meta[i - 2]["phrase_id"] != m["phrase_id"]) else int(classify_articulatory_class(ctxs[i - 2]["allophone"]))
        n2_cls = 0 if (i + 2 >= n or ctxs[i + 1]["next_ipa"] == "SIL" or meta[i + 2]["phrase_id"] != m["phrase_id"]) else int(classify_articulatory_class(ctxs[i + 2]["allophone"]))
        cls4[2 * n_cls + max(0, min(n_cls - 1, p2_cls))] = 1.0
        cls4[3 * n_cls + max(0, min(n_cls - 1, n2_cls))] = 1.0

        pv_oh = np.zeros(n_vow + 1, dtype=np.float64)
        pv_ipa, d_pv = prev_v_info[i]
        pv_oh[v_map[pv_ipa] if pv_ipa in v_map else n_vow] = 1.0

        nv_oh = np.zeros(n_vow + 1, dtype=np.float64)
        nv_ipa, d_nv = next_v_info[i]
        nv_oh[v_map[nv_ipa] if nv_ipa in v_map else n_vow] = 1.0

        pe_p = "sil" if c["prev_ipa"] == "SIL" else str(ctxs[i - 1]["allophone"])
        nx_p = "sil" if c["next_ipa"] == "SIL" else str(ctxs[i + 1]["allophone"])
        pe16 = zero16 if pe_p == "sil" else p_end_proto16.get(pe_p, p_end_proto16.get(p_ipa, zero16)) / 15.0
        ns16 = zero16 if nx_p == "sil" else p_start_proto16.get(nx_p, p_start_proto16.get(n_ipa_s, zero16)) / 15.0

        stress_oh = np.zeros(4, dtype=np.float64)
        stress_oh[max(0, min(3, int(c["stress_b"])))] = 1.0
        ws_oh = np.zeros(3, dtype=np.float64)
        ws_oh[max(0, min(2, int(c["word_stress"])))] = 1.0
        p_cls_oh = np.zeros(5, dtype=np.float64)
        p_cls_oh[int(m["punct_cls"])] = 1.0

        ld = math.log(max(15.0, float(durs_pred[i])) / 75.0)
        ph_p = float(c["ph_pos"])
        w_pos = float(m["word_in_phrase_pos"])
        w_rem_inv = 1.0 / (1.0 + float(m["words_rem_in_phrase"]))
        is_v = 1.0 if c["is_vowel"] else 0.0
        is_f = 1.0 if c["is_func"] else 0.0
        is_st_cv = 1.0 if (not c["is_func"] and int(c["stress_b"]) == 1 and is_v > 0.5) else 0.0
        is_pfin_w = 1.0 if c["is_in_phrase_final_word"] else 0.0
        is_period = p_cls_oh[3]
        is_comma = p_cls_oh[1]

        scalars = np.array([
            1.0,
            1.0 / (1.0 + float(d_pv)),
            1.0 / (1.0 + float(d_nv)),
            float(m["phrase_ord_pos"]),
            1.0 if m["is_first_phrase"] else 0.0,
            1.0 if m["is_last_phrase"] else 0.0,
            w_pos, w_pos * w_pos, w_rem_inv,
            1.0 if m["is_first_content_word"] else 0.0,
            1.0 if m["is_last_content_word"] else 0.0,
            float(m["content_ord_pos"]),
            float(m["syl_in_word_pos"]),
            is_f,
            1.0 if str(c["allophone"]).endswith("_coda") else 0.0,
            1.0 if c["same_w_prev"] else 0.0,
            1.0 if c["same_w_next"] else 0.0,
            1.0 if c["pre_fortis"] else 0.0,
            1.0 if c["is_phrase_final"] else 0.0,
            1.0 if c["is_utterance_final"] else 0.0,
            is_pfin_w,
            ld, ld * ld,
            1.0 if float(c["pause_prev_ms"]) >= 25.0 else 0.0,
            1.0 if float(c["pause_after_ms"]) >= 25.0 else 0.0,
            1.0 if float(c["pause_after_ms"]) >= 180.0 else 0.0,
            float(c["utt_pos"]), ph_p, 1.0 / (1.0 + float(c["ph_rem"])),
            is_st_cv * ph_p, is_st_cv * w_rem_inv, is_f * w_rem_inv,
            is_period * is_pfin_w, is_comma * is_pfin_w,
            float(f0_5_pred[i, 0]) / 5.0,
            float(f0_5_pred[i, 2]) / 5.0,
            float(f0_5_pred[i, 4]) / 5.0,
            1.0 if c["is_word_initial"] else 0.0,
            1.0 if c["is_word_final"] else 0.0,
            math.log1p(float(c["cluster_len"])),
            math.log1p(float(c["word_n_phones"])),
        ], dtype=np.float64)

        rows.append(np.concatenate([
            scalars, stress_oh, ws_oh, p_cls_oh,
            v_prev_oh, v_next_oh, cls4, pv_oh, nv_oh, pe16, ns16,
        ]))

    return np.vstack(rows), ctxs, durs_pred


@dataclass
class C2Bundle:
    ref_log_amp: float
    ipa_vocab: tuple[str, ...]
    vowel_vocab: tuple[str, ...]
    p_start_proto16: dict[str, np.ndarray]
    p_end_proto16: dict[str, np.ndarray]
    # Stop timing hierarchical Ridge -> release duration in ms
    w_stop_glob: np.ndarray
    w_stop_base: dict[str, np.ndarray]
    w_stop_phone: dict[str, np.ndarray]
    # 3-state MLPG weights -> (3 * 3 * 24 = 216 outputs)
    mlpg_w_base: dict[str, np.ndarray]
    mlpg_w_phone: dict[str, np.ndarray]
    mlpg_w_ps: dict[str, np.ndarray]
    mlpg_d_pns: dict[str, np.ndarray]
    mlpg_w1: float
    mlpg_w2: float
    # 1-target (continuants: (24,), stops: (3, 24)) -> piecewise qTA
    qta_w_base: dict[str, np.ndarray]
    qta_w_phone: dict[str, np.ndarray]
    qta_w_ps: dict[str, np.ndarray]
    qta_tau_ms: float

    def predict_stop_rel_ms(self, phone: str, base_ipa: str, x_feat: np.ndarray) -> float:
        w = self.w_stop_phone.get(phone, self.w_stop_base.get(base_ipa, self.w_stop_glob))
        return float(np.clip(float(x_feat @ w), 5.0, 140.0))

    def predict_mlpg_row(self, prev_cls: int, phone: str, base_ipa: str, next_cls: int, stress: int, x_feat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w = self.mlpg_w_ps.get(f"{phone}|{stress}", self.mlpg_w_phone.get(phone, self.mlpg_w_base.get(base_ipa)))
        assert w is not None, f"Missing MLPG weight for {phone}|{stress} / {base_ipa}"
        y = x_feat @ w
        d = self.mlpg_d_pns.get(f"{prev_cls}|{phone}|{next_cls}|{stress}")
        if d is not None:
            y = y + d
        arr = y.reshape(3, 3, N_LOW)
        return arr[0], arr[1], arr[2]

    def predict_qta_row(self, phone: str, base_ipa: str, stress: int, x_feat: np.ndarray) -> np.ndarray:
        w = self.qta_w_ps.get(f"{phone}|{stress}", self.qta_w_phone.get(phone, self.qta_w_base.get(base_ipa)))
        assert w is not None, f"Missing qTA weight for {phone}|{stress} / {base_ipa}"
        return (x_feat @ w).reshape(3, N_LOW)


def predict_stop_split_frame(a: int, b: int, pred_rel_ms: float) -> int:
    """Convert predicted release+VOT ms into burst onset frame inside ``[a, b)``."""
    nf = b - a
    if nf <= 1:
        return a
    rel_fr = max(1, min(nf, int(round(max(5.0, float(pred_rel_ms)) / 5.0))))
    return max(a, min(b - 1, b - rel_fr))


def _precompute_group_grams(
    X: np.ndarray,
    Y: np.ndarray,
    groups: dict[str, list[int]],
    folds: np.ndarray,
) -> dict[str, list[tuple[np.ndarray, np.ndarray, int]]]:
    """Precompute ``(X^T X, X^T Y, count)`` per group per fold for O(1) ridge lambda sweeps."""
    out: dict[str, list[tuple[np.ndarray, np.ndarray, int]]] = {}
    d_x = X.shape[1]
    d_y = Y.shape[1]
    for k_grp, idxs in groups.items():
        per_fold = []
        arr = np.asarray(idxs, dtype=np.int64)
        fk = folds[arr]
        for fold in range(5):
            sub = arr[fk == fold]
            if len(sub) == 0:
                per_fold.append((np.zeros((d_x, d_x), dtype=np.float64), np.zeros((d_x, d_y), dtype=np.float64), 0))
            else:
                Xf = X[sub].astype(np.float64)
                Yf = Y[sub].astype(np.float64)
                per_fold.append((Xf.T @ Xf, Xf.T @ Yf, int(len(sub))))
        out[k_grp] = per_fold
    return out


def _solve_hier_from_grams(
    grams_base: dict[str, list[tuple[np.ndarray, np.ndarray, int]]],
    grams_phone: dict[str, list[tuple[np.ndarray, np.ndarray, int]]],
    grams_ps: dict[str, list[tuple[np.ndarray, np.ndarray, int]]],
    val_fold: int | None,
    lam: float,
    d_x: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    eye = np.eye(d_x, dtype=np.float64)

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
            w_base[b_k] = np.linalg.solve(gs + (0.6 * lam) * eye, rs)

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


def fit_c2_models(
    tr_data: dict[str, Any],
    targets_path: Path = TARGETS_PATH,
    log=print,
) -> tuple[C2Bundle, dict[str, Any]]:
    """Fit stop-timing, 3-state MLPG, and 1-target qTA models strictly on TRAIN data."""
    t0 = time.perf_counter()
    with np.load(targets_path, allow_pickle=False) as z:
        mu_3 = z["mu_3"].astype(np.float32)
        d1_3 = z["d1_3"].astype(np.float32)
        d2_3 = z["d2_3"].astype(np.float32)
        mu_1 = z["mu_1"].astype(np.float32)
        stop_rel_ms = z["stop_rel_ms"].astype(np.float64)
        is_stop = z["is_stop"].astype(bool)
        ref_log_amp = float(z["ref_log_amp"][0])

    # Build vocabs & p_start/p_end 16-dim prototypes from TRAIN only
    by_utt: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    ipa_set: set[str] = set()
    v_set: set[str] = set()
    p_start_acc: dict[str, list[np.ndarray]] = defaultdict(list)
    p_end_acc: dict[str, list[np.ndarray]] = defaultdict(list)

    for i, tok in enumerate(tr_data["tokens"]):
        by_utt[str(tok["utt_id"])].append((i, tok))
        b_ipa = str(tok.get("ipa", "ə")).replace("_coda", "").strip()
        ipa_set.add(b_ipa)
        if bool(tok.get("is_vowel", b_ipa in VOWEL_IPAS)):
            v_set.add(b_ipa)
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
    n_tok = len(tr_data["tokens"])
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

    # 1. Fit Stop Physical Burst-Timing Predictor & measure 5-fold CV frame/ms MAE
    stop_indices = np.flatnonzero(is_stop)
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
    stop_cv_fr = float(np.mean(stop_cv_abs_fr))
    log(f"[Stop Burst Timing 5-fold CV] n={len(stop_indices)}, MAE={stop_cv_fr:.2f} fr ({stop_cv_fr*5.0:.1f} ms)", flush=True)

    # 2. Group indices for hierarchical Bayesian Ridge
    # Use ALL finite tokens (stops + continuants) so closure & reduced-vowel energy isn't biased high!
    base_idx: dict[str, list[int]] = defaultdict(list)
    phone_idx: dict[str, list[int]] = defaultdict(list)
    ps_idx: dict[str, list[int]] = defaultdict(list)
    pns_idx: dict[str, list[int]] = defaultdict(list)
    for i in range(n_tok):
        b, p, s = bases_all[i], phones_all[i], stresses_all[i]
        base_idx[b].append(i)
        phone_idx[p].append(i)
        ps_idx[f"{p}|{s}"].append(i)
        pns_idx[f"{prev_cls_all[i]}|{p}|{next_cls_all[i]}|{s}"].append(i)

    # MLPG target tensor: (N, 3 [mu,d1,d2], 3 [state], 24) -> flattened (N, 216)
    Y_mlpg = np.stack([mu_3, d1_3, d2_3], axis=1).reshape(n_tok, 3 * 3 * N_LOW)
    # qTA target tensor: stops get (mu_3[0], mu_3[1], mu_3[2]), continuants get (mu_1, mu_1, mu_1)
    mu_1_tile = np.repeat(mu_1[:, None, :], 3, axis=1)
    Y_qta = np.where(is_stop[:, None, None], mu_3, mu_1_tile).reshape(n_tok, 3 * N_LOW)

    grams_mlpg_b = _precompute_group_grams(X_all, Y_mlpg, base_idx, folds)
    grams_mlpg_p = _precompute_group_grams(X_all, Y_mlpg, phone_idx, folds)
    grams_mlpg_ps = _precompute_group_grams(X_all, Y_mlpg, ps_idx, folds)

    grams_qta_b = _precompute_group_grams(X_all, Y_qta, base_idx, folds)
    grams_qta_p = _precompute_group_grams(X_all, Y_qta, phone_idx, folds)
    grams_qta_ps = _precompute_group_grams(X_all, Y_qta, ps_idx, folds)

    # 3. 5-fold CV sweep of lam in (12, 28, 60) evaluated on fold-0 & fold-1 (1,059 held-out CV utts)
    # Wait: evaluate full 5-fold token mu RMSE across all 126,788 tokens in vectorized chunks (takes <2s!)
    best_lam_mlpg = 28.0
    best_rmse_mlpg = 1e9
    for lam in (12.0, 28.0, 60.0):
        sq_sum = 0.0
        cnt = 0
        for fold in range(5):
            wb, wp, wps = _solve_hier_from_grams(grams_mlpg_b, grams_mlpg_p, grams_mlpg_ps, fold, lam, d_x)
            va_idx = np.flatnonzero(folds == fold)
            # Batch predict by ps/phone/base key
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
                # Static mu_3 prediction error weighted cleanly
                diff = pr[:, 0, :, :] - mu_3[arr].astype(np.float64)
                sq_sum += float(np.sum(diff * diff))
                cnt += int(diff.size)
        rmse = math.sqrt(sq_sum / max(1, cnt))
        log(f"[MLPG 5-fold CV lam={lam:.1f}] 3-state mu cep[0:24] RMSE={rmse:.4f}", flush=True)
        if rmse < best_rmse_mlpg:
            best_rmse_mlpg = rmse
            best_lam_mlpg = lam

    best_lam_qta = 28.0
    best_rmse_qta = 1e9
    for lam in (12.0, 28.0, 60.0):
        sq_sum = 0.0
        cnt = 0
        for fold in range(5):
            wb, wp, wps = _solve_hier_from_grams(grams_qta_b, grams_qta_p, grams_qta_ps, fold, lam, d_x)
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
                pr = X_all[arr].astype(np.float64) @ w_m
                diff = pr - Y_qta[arr].astype(np.float64)
                sq_sum += float(np.sum(diff * diff))
                cnt += int(diff.size)
        rmse = math.sqrt(sq_sum / max(1, cnt))
        log(f"[qTA 5-fold CV lam={lam:.1f}] target cep[0:24] RMSE={rmse:.4f}", flush=True)
        if rmse < best_rmse_qta:
            best_rmse_qta = rmse
            best_lam_qta = lam

    # 4. Refit final MLPG & qTA models on 100% of TRAIN tokens
    mlpg_wb, mlpg_wp, mlpg_wps = _solve_hier_from_grams(grams_mlpg_b, grams_mlpg_p, grams_mlpg_ps, None, best_lam_mlpg, d_x)
    qta_wb, qta_wp, qta_wps = _solve_hier_from_grams(grams_qta_b, grams_qta_p, grams_qta_ps, None, best_lam_qta, d_x)

    # Rare (prev_cls|phone|next_cls|stress) shrunk residual for MLPG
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
        qta_w_base=qta_wb,
        qta_w_phone=qta_wp,
        qta_w_ps=qta_wps,
        qta_tau_ms=16.0,
    )
    cv_summary = {
        "fit_seconds": round(time.perf_counter() - t0, 2),
        "n_tokens": n_tok,
        "d_features": int(d_x),
        "stop_burst_cv_mae_fr": stop_cv_fr,
        "stop_burst_cv_mae_ms": stop_cv_fr * 5.0,
        "best_lam_mlpg": best_lam_mlpg,
        "best_rmse_mlpg": best_rmse_mlpg,
        "best_lam_qta": best_lam_qta,
        "best_rmse_qta": best_rmse_qta,
    }
    return bundle, cv_summary


def synthesize_c2_log_envs_for_spans(
    phones: Sequence[dict[str, Any]],
    spans: np.ndarray,
    base_cep64: np.ndarray,
    n_fr: int,
    bundle: C2Bundle,
    *,
    oracle_stop_splits: Sequence[int | None] | None = None,
) -> tuple[dict[str, np.ndarray], list[int]]:
    """Predict ``c2_text_qta_1target`` and ``c2_text_mlpg_3state`` frame ``log_env`` on given spans."""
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

    mu_qta_fr = np.zeros((n_fr, N_LOW), dtype=np.float64)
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
        sp_use = (
            oracle_stop_splits[i]
            if (oracle_stop_splits is not None and oracle_stop_splits[i] is not None)
            else sp_pred
        )

        if b <= a:
            continue
        speech_mask[a:b] = True

        mu_s, d1_s, d2_s = bundle.predict_mlpg_row(int(c["prev_cls"]), phone, base_ipa, int(c["next_cls"]), stress, x_i)
        mu_s = mu_s.copy()
        mu_s[:, 0] += dc_offset

        qta_3 = bundle.predict_qta_row(phone, base_ipa, stress, x_i).copy()
        qta_3[:, 0] += dc_offset

        if base_ipa in STOPS_AFFR_IPAS:
            sp_fr = max(a, min(b - 1, int(sp_use)))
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
                    mu_qta_fr[ss:ee] = qta_3[k_s]
                    mu3_fr[ss:ee] = mu_s[k_s]
                    d1_fr[ss:ee] = d1_s[k_s]
                    d2_fr[ss:ee] = d2_s[k_s]
        else:
            mu_qta_fr[a:b] = qta_3[0]
            edges = np.linspace(a, b, 4, dtype=int)
            for k_s, (s3, e3) in enumerate(zip(edges[:-1], edges[1:])):
                if e3 > s3:
                    mu3_fr[s3:e3] = mu_s[k_s]
                    d1_fr[s3:e3] = d1_s[k_s]
                    d2_fr[s3:e3] = d2_s[k_s]

    break_starts = sorted(break_pts)
    qta_low = piecewise_qta_trajectory(mu_qta_fr, break_starts, tau_ms=bundle.qta_tau_ms)
    mlpg_low = piecewise_mlpg_trajectory(mu3_fr, d1_fr, d2_fr, break_starts, w1=bundle.mlpg_w1, w2=bundle.mlpg_w2)

    out_envs: dict[str, np.ndarray] = {}
    for name, low24 in (("c2_text_qta_1target", qta_low), ("c2_text_mlpg_3state", mlpg_low)):
        cep = base_cep64.copy()
        cep[:, :N_LOW] = low24
        env = np.full((n_fr, N_BINS), -16.0, dtype=np.float64)
        if np.any(speech_mask):
            env[speech_mask] = np.clip(cep_to_log_env(cep[speech_mask], n_bins=N_BINS), -16.0, 6.0)
        out_envs[name] = env
    return out_envs, pred_splits


def _eval_split_refclock_and_text(
    cases: Sequence[dict[str, str]],
    *,
    bundle: C2Bundle,
    kb10: Any,
    ref_f0: float,
    aligner: Any,
) -> dict[str, Any]:
    rc_arms = ("s10_refclock", "c2_text_qta_1target", "c2_text_mlpg_3state", "c2_text_mlpg_3state_oracle_burst")
    tx_arms = ("baseline", "c2_text_qta_1target", "c2_text_mlpg_3state")

    rc_utt: dict[str, list[dict[str, float]]] = defaultdict(list)
    rc_sq: dict[str, float] = defaultdict(float)
    rc_lvl_sq: dict[str, float] = defaultdict(float)
    rc_shp_sq: dict[str, float] = defaultdict(float)
    rc_frames: dict[str, int] = defaultdict(int)
    rc_sub_sq: dict[str, dict[str, float]] = {a: defaultdict(float) for a in rc_arms}
    rc_sub_fr: dict[str, dict[str, int]] = {a: defaultdict(int) for a in rc_arms}
    stop_burst_abs_fr: list[float] = []

    tx_lsd_vs_human: dict[str, list[float]] = defaultdict(list)
    tx_lsd_vs_base: dict[str, list[float]] = defaultdict(list)
    tx_rms: dict[str, list[float]] = defaultdict(list)
    tx_peak: dict[str, list[float]] = defaultdict(list)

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

        rc_envs_pred, pred_splits = synthesize_c2_log_envs_for_spans(
            pros_phones, ref_spans, s10_cep64, n_fr, bundle
        )
        oracle_splits = []
        for i, (ph, (aa, bb), sp_p) in enumerate(zip(pros_phones, ref_spans, pred_splits)):
            b_ipa = str(ph.get("ipa", "")).replace("_coda", "").strip()
            if b_ipa in STOPS_AFFR_IPAS and bb > aa:
                sp_o = detect_stop_burst_frame(ref.log_env, int(aa), int(bb), burst_jump_db=3.0)
                oracle_splits.append(sp_o)
                stop_burst_abs_fr.append(float(abs(sp_p - sp_o)))
            else:
                oracle_splits.append(None)

        rc_envs_ob, _ = synthesize_c2_log_envs_for_spans(
            pros_phones, ref_spans, s10_cep64, n_fr, bundle, oracle_stop_splits=oracle_splits
        )
        all_rc_envs = {
            "s10_refclock": s10_ctrl.log_env,
            "c2_text_qta_1target": rc_envs_pred["c2_text_qta_1target"],
            "c2_text_mlpg_3state": rc_envs_pred["c2_text_mlpg_3state"],
            "c2_text_mlpg_3state_oracle_burst": rc_envs_ob["c2_text_mlpg_3state"],
        }
        for arm in rc_arms:
            env_a = all_rc_envs[arm]
            dec = decompose_env_mse(env_a, ref.log_env, speech_mask, ref_spans)
            sub_bd = compute_subevent_breakdown(env_a, ref.log_env, speech_mask, subevent_masks)
            c_play = clk.copy()
            c_play.log_env = env_a
            lsd_db = mel_lsd_in_memory(mel_ref, render(c_play, seed, subharm))
            nf_u = dec["n_frames"]
            rc_frames[arm] += nf_u
            rc_sq[arm] += nf_u * dec["total_mse"]
            rc_lvl_sq[arm] += nf_u * dec["level_mse"]
            rc_shp_sq[arm] += nf_u * dec["shape_mse"]
            for s_name in SUBEVENT_NAMES:
                sf_n = sub_bd[s_name]["n_frames"]
                rc_sub_fr[arm][s_name] += sf_n
                rc_sub_sq[arm][s_name] += sf_n * (sub_bd[s_name]["env_rmse_db"] ** 2)
            rc_utt[arm].append({
                "id": uid,
                "env_rmse_db": dec["env_rmse_db"],
                "level_rmse_db": dec["level_rmse_db"],
                "shape_rmse_db": dec["shape_rmse_db"],
                "mel_lsd_db": lsd_db,
            })

        # Pure Text-Only End-to-End TTS (zero oracle timing)
        base_cep64 = log_env_to_cep(base.log_env, n_cep=N_CEP)
        tx_envs_pred, _ = synthesize_c2_log_envs_for_spans(
            pros_phones, spans, base_cep64, len(base.voiced), bundle
        )
        base_wav = render(base, seed, subharm)
        mel_base = mel_frames(visible_wave(level_match(base_wav)[0]), SR)
        all_tx = {"baseline": base.log_env, **tx_envs_pred}
        for arm in tx_arms:
            c_tx = base.copy()
            c_tx.log_env = all_tx[arm]
            w_tx = base_wav if arm == "baseline" else render(c_tx, seed, subharm)
            tx_lsd_vs_human[arm].append(mel_lsd_in_memory(mel_ref, w_tx))
            tx_lsd_vs_base[arm].append(0.0 if arm == "baseline" else mel_lsd_in_memory(mel_base, w_tx))
            tx_rms[arm].append(float(np.sqrt(np.mean(w_tx * w_tx))))
            tx_peak[arm].append(float(np.max(np.abs(w_tx))))

    # Summarize refclock
    rc_summary: dict[str, Any] = {}
    base_rc = rc_utt["s10_refclock"]
    for arm in rc_arms:
        nf_t = max(1, rc_frames[arm])
        ci_env = paired_ci_95([b["env_rmse_db"] - a["env_rmse_db"] for b, a in zip(base_rc, rc_utt[arm])])
        ci_lvl = paired_ci_95([b["level_rmse_db"] - a["level_rmse_db"] for b, a in zip(base_rc, rc_utt[arm])])
        ci_lsd = paired_ci_95([b["mel_lsd_db"] - a["mel_lsd_db"] for b, a in zip(base_rc, rc_utt[arm])])
        gate_pass = bool(
            arm != "s10_refclock"
            and ci_env["mean"] >= CEILING_GATE["min_delta_env_rmse_db"]
            and ci_lvl["mean"] >= CEILING_GATE["min_delta_lvl_rmse_db"]
            and ci_lsd["mean"] >= CEILING_GATE["min_delta_mel_lsd_db"]
            and ci_env["lo95"] > 0.0
        )
        rc_summary[arm] = {
            "pooled_env_rmse_db": math.sqrt(rc_sq[arm] / nf_t),
            "pooled_level_rmse_db": math.sqrt(rc_lvl_sq[arm] / nf_t),
            "pooled_shape_rmse_db": math.sqrt(rc_shp_sq[arm] / nf_t),
            "mel_lsd_db": float(np.mean([r["mel_lsd_db"] for r in rc_utt[arm]])),
            "subevent_rmse_db": {
                s_name: (math.sqrt(rc_sub_sq[arm][s_name] / rc_sub_fr[arm][s_name]) if rc_sub_fr[arm][s_name] > 0 else 0.0)
                for s_name in SUBEVENT_NAMES
            },
            "paired_delta_vs_s10": {"env_rmse_drop": ci_env, "level_rmse_drop": ci_lvl, "mel_lsd_drop": ci_lsd},
            "gate_pass": gate_pass,
        }

    # Summarize text-only TTS
    tx_summary: dict[str, Any] = {}
    base_tx_lsd = tx_lsd_vs_human["baseline"]
    for arm in tx_arms:
        ci_lsd_tx = paired_ci_95([b - a for b, a in zip(base_tx_lsd, tx_lsd_vs_human[arm])])
        tx_summary[arm] = {
            "mel_lsd_vs_human_db": float(np.mean(tx_lsd_vs_human[arm])),
            "mel_lsd_drop_vs_baseline": ci_lsd_tx,
            "mel_lsd_vs_baseline_db": float(np.mean(tx_lsd_vs_base[arm])),
            "rms_mean": float(np.mean(tx_rms[arm])),
            "peak_mean": float(np.mean(tx_peak[arm])),
        }

    stop_mae_fr = float(np.mean(stop_burst_abs_fr)) if stop_burst_abs_fr else 0.0
    return {
        "stop_burst_mae_fr": stop_mae_fr,
        "stop_burst_mae_ms": stop_mae_fr * 5.0,
        "refclock": rc_summary,
        "text_only": tx_summary,
    }


def run_eval(out: Path = OUT, targets_path: Path = TARGETS_PATH, unseen_path: Path = UNSEEN20_PATH, log=print) -> dict[str, Any]:
    t0 = time.perf_counter()
    if not targets_path.is_file():
        raise FileNotFoundError(f"Missing {targets_path}; run `extract` first")
    if not unseen_path.is_file():
        raise FileNotFoundError(f"Missing {unseen_path}; run `c1b_source_fix` first")

    log("Loading Stage 10 tokens & fitting C2-Text MLPG/qTA models...", flush=True)
    with TOKENS.open("rb") as fh:
        tr_data = pickle.load(fh)
    bundle, cv_summary = fit_c2_models(tr_data, targets_path=targets_path, log=log)

    short_p, long_p = _factor_cases()
    ref_rows = {r["id"]: r for r in read_json(SAMPLES / "m17_vowel_trajectory/reference_control/result.json")["rows"]}
    probe_cases = [{"id": uid, "text": ref_rows[uid]["text"]} for uid in (short_p + long_p)]

    un = read_json(unseen_path)
    unseen_cases = list(un["short"]) + list(un["long"])

    kb10 = get_en_stage10_knowledge()
    assert kb10 is not None
    ref_f0 = max(50.0, float(kb10.speaker_f0_med_hz))
    aligner = load_aligner()

    log("Evaluating C2-Text on 8 probe sentences (refclock + text-only)...", flush=True)
    eval_probes = _eval_split_refclock_and_text(probe_cases, bundle=bundle, kb10=kb10, ref_f0=ref_f0, aligner=aligner)
    log("Evaluating C2-Text on 20 unseen sentences (refclock + text-only)...", flush=True)
    eval_unseen = _eval_split_refclock_and_text(unseen_cases, bundle=bundle, kb10=kb10, ref_f0=ref_f0, aligner=aligner)

    result = {
        "schema": "c2-text-mlpg-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "train_cv": cv_summary,
        "eval_probes_8": eval_probes,
        "eval_unseen_20": eval_unseen,
    }
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "result.json", result)

    lines = [
        "# Stage 3B (C2-Text): Pure-DSP Text-Only 3-State MLPG Results",
        "",
        f"- Elapsed: `{result['elapsed_s']}s`, features: `{cv_summary['d_features']}` dims, tokens: `{cv_summary['n_tokens']}`, zero runtime edits, zero NNs, zero UTMOS22, zero WAV dumps.",
        f"- 5-fold TRAIN CV: Stop burst MAE `{cv_summary['stop_burst_cv_mae_fr']:.2f}` fr (`{cv_summary['stop_burst_cv_mae_ms']:.1f} ms`), MLPG best lam `{cv_summary['best_lam_mlpg']}` (RMSE `{cv_summary['best_rmse_mlpg']:.4f}`), qTA best lam `{cv_summary['best_lam_qta']}` (RMSE `{cv_summary['best_rmse_qta']:.4f}`).",
    ]
    for title, ev in (("8 Probe Sentences", eval_probes), ("20 Unseen Acceptance Sentences", eval_unseen)):
        lines.extend([
            "",
            f"## {title} — `refclock` (Stop burst MAE: `{ev['stop_burst_mae_fr']:.2f}` fr / `{ev['stop_burst_mae_ms']:.1f} ms`)",
            "",
            "| Arm | Env RMSE ↓ | Lvl RMSE ↓ | Shp RMSE ↓ | Mel-LSD ↓ | ΔEnv [lo95, hi95] | ΔLvl | ΔLSD [lo95, hi95] | Gate |",
            "|---|---:|---:|---:|---:|---|---:|---|---|",
        ])
        for arm in ("s10_refclock", "c2_text_qta_1target", "c2_text_mlpg_3state", "c2_text_mlpg_3state_oracle_burst"):
            r = ev["refclock"][arm]
            ce = r["paired_delta_vs_s10"]["env_rmse_drop"]
            cl = r["paired_delta_vs_s10"]["level_rmse_drop"]
            cs = r["paired_delta_vs_s10"]["mel_lsd_drop"]
            g = "ANCHOR" if arm == "s10_refclock" else ("**PASS**" if r["gate_pass"] else "FAIL")
            lines.append(
                f"| `{arm}` | {r['pooled_env_rmse_db']:.2f} | {r['pooled_level_rmse_db']:.2f} | {r['pooled_shape_rmse_db']:.2f} | "
                f"{r['mel_lsd_db']:.3f} | {ce['mean']:+.2f} [{ce['lo95']:+.2f}, {ce['hi95']:+.2f}] | {cl['mean']:+.2f} | "
                f"{cs['mean']:+.3f} [{cs['lo95']:+.3f}, {cs['hi95']:+.3f}] | {g} |"
            )
        lines.extend([
            "",
            f"### 6 Sub-Event RMSEs (`{title}`)",
            "",
            "| Arm | `stops_closure` | `stops_release_vot` | `fricatives` | `sonorants` | `vowels_boundary` | `vowels_interior` |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for arm in ("s10_refclock", "c2_text_qta_1target", "c2_text_mlpg_3state", "c2_text_mlpg_3state_oracle_burst"):
            sr = ev["refclock"][arm]["subevent_rmse_db"]
            lines.append(
                f"| `{arm}` | {sr['stops_closure']:.2f} | {sr['stops_release_vot']:.2f} | "
                f"{sr['fricatives']:.2f} | {sr['sonorants']:.2f} | "
                f"{sr['vowels_boundary']:.2f} | {sr['vowels_interior']:.2f} |"
            )
        lines.extend([
            "",
            f"### Pure Text-Only TTS (`{title}`, Zero Oracle Timing)",
            "",
            "| Arm | Mel-LSD vs Human ↓ | ΔLSD vs Base [lo95, hi95] | Mel-LSD vs Base | RMS | Peak |",
            "|---|---:|---|---:|---:|---:|",
        ])
        for arm in ("baseline", "c2_text_qta_1target", "c2_text_mlpg_3state"):
            tr = ev["text_only"][arm]
            cd = tr["mel_lsd_drop_vs_baseline"]
            lines.append(
                f"| `{arm}` | {tr['mel_lsd_vs_human_db']:.3f} | {cd['mean']:+.3f} [{cd['lo95']:+.3f}, {cd['hi95']:+.3f}] | "
                f"{tr['mel_lsd_vs_baseline_db']:.3f} | {tr['rms_mean']:.4f} | {tr['peak_mean']:.4f} |"
            )

    (out / "result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"Saved C2-Text MLPG results to {out} in {result['elapsed_s']}s", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("extract", "eval"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.action == "extract":
        extract_train_c2_targets(out=args.out, workers=args.workers)
    else:
        run_eval(out=args.out)


if __name__ == "__main__":
    main()
