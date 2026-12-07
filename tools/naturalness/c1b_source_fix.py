"""C1-B Atomic 3-Bug Source Fix Offline Verification (zero runtime edits, zero NNs, zero UTMOS22).

Fits and evaluates three coupled deterministic DSP source models strictly on
``en_stage10_train_tokens.pkl`` TRAIN IDs (zero heldout/probe/unseen leakage):
  1. Fix 1 — Full-Speech Contextual Voicing Gate (hierarchical Bayesian Ridge over
     all training tokens + 5-fold CV category threshold calibration).
  2. Fix 2 — Unified ``bap_scale=1.0`` Contextual BAP6 Model (verified against fresh
     ``bap_scale=1.0`` ground truth on 8 train utts, then hierarchical Ridge).
  3. Fix 3 — Linguistic-Prosodic Target F0 Model (drops the 0.077-corr accent
     heuristic; compares 1-stage Enriched Ridge vs 2-stage Phrase-Macro + Micro Ridge
     on 5-fold TRAIN CV; reports unscaled and CV-calibrated gain separately).

Evaluates on 8 probes + a freshly frozen unseen 20-sentence split across both
``ref.log_env`` and ``s10_refclock.log_env``, writing only JSON/MD to
``exp_20_pybot_larynx/samples/c1b_source_fix/``.

Run (offline evaluation env):
    PYTHONPATH = D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-eval-site;D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-ruler-site
    python -X utf8 -B -m tools.naturalness.c1b_source_fix
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import math
from pathlib import Path
import pickle
import re
import time
from typing import Any, Sequence

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, HOP, N_BAP, N_FFT, REPO_ROOT, SR
from exp_20_pybot_larynx.acoustics.build_stage7_knowledge import _fit_ridge
from exp_20_pybot_larynx.acoustics.knowledge import _interp_phase_bins
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.crossling.align_en_stage10 import _bin_segment
from exp_20_pybot_larynx.crossling.en_articulation import (
    ART_CLASSES,
    VOICELESS_OBSTRUENTS,
    VOWEL_IPAS,
)
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.crossling.en_prosody_stage10 import (
    MANNERS_VOCAB,
    _fallback_phone_dur_ms,
    _qta_smooth_2nd_order,
    compute_phone_prosody_context,
    extract_duration_features,
    extract_prosody_features,
    get_en_prosody_stage10_model,
    predict_en_prosody_stage10,
)
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import (
    N_EN_BINS,
    _EN_BIN_CENTERS,
    _VOT_EDGE_FLOOR,
    build_en_stage10_control,
    get_en_stage10_knowledge,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_v6_crossling_dsp.ipa_acoustics import IPA_SPECS
from exp_v6_vocoder import vocoder as v6_voc

from .b1_control_localize import OBSTRUENT_IPAS, build_region_masks, compute_control_errors
from .b2b_env10 import build_phone_segments
from .c1a_error_attribution import mel_lsd_in_memory
from .m14_probe import put_on_clock, seed_for
from .m14_ruler import decode, level_match
from .m15_lj import align, analyze, load_aligner, speech_file
from .m15_lj_data import LJ, STAGE11, TOKENS, read_json, words, write_json
from .m15_lj_model import base_control, render
from .ruler_r1_data import SAMPLES
from .ruler_r2_diag import _factor_cases

OUT = SAMPLES / "c1b_source_fix"
TRAIN_TOKENS_PATH = TOKENS

D_VOI_FEAT = 1 + 2 + len(ART_CLASSES) * 2 + 4 + 13  # 38
D_BAP_FEAT = D_VOI_FEAT + 1                         # 39
N_VOI_BINS = N_EN_BINS

GATE_THRESHOLDS = {
    "max_false_v_pct": 7.0,
    "max_delta_false_uv_pp": 1.0,
    "min_bap_drop_pct": 25.0,
    "f0_std_ratio_lo": 0.80,
    "f0_std_ratio_hi": 1.20,
    "min_f0_corr": 0.45,
    "max_f0_rmse_st": 4.50,
}


def descaled_voiced_bap5(bap_stored: np.ndarray, vp_5: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Invert ``bap_scale=0.50`` on voiced mixture bins ``bap = v*(0.5*bap_v1) + (1-v)*1.0``."""
    bs = np.asarray(bap_stored, dtype=np.float64)
    vp = np.clip(np.asarray(vp_5, dtype=np.float64), 0.0, 1.0)
    valid = vp >= 0.20
    denom = np.maximum(vp[..., None], 0.20)
    bap_v1 = np.clip(2.0 * (bs - (1.0 - vp[..., None])) / denom, 0.008, 0.985)
    bap_v1 = np.where(valid[..., None], bap_v1, 0.985)
    return bap_v1, valid


def _phone_category(base_ipa: str) -> str:
    b = str(base_ipa).replace("_coda", "").strip()
    if b in VOICELESS_OBSTRUENTS:
        return "voiceless_obs"
    if b in VOWEL_IPAS:
        return "vowel"
    if b in OBSTRUENT_IPAS:
        return "voiced_obs"
    return "sonorant"


def _compute_syllable_metadata(ctxs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute purely text-derived phrase, punctuation, word-stress, and syllable context."""
    n = len(ctxs)
    if n == 0:
        return []

    # Group tokens into phrases and words strictly from ctxs fields shared 1:1 across train & text
    phrases: list[list[int]] = []
    cur_ph: list[int] = []
    for i, c in enumerate(ctxs):
        cur_ph.append(i)
        if c["is_phrase_final"] or float(c["pause_after_ms"]) >= 45.0 or i == n - 1:
            phrases.append(cur_ph)
            cur_ph = []
    if cur_ph:
        phrases.append(cur_ph)

    n_phrases = max(1, len(phrases))
    out: list[dict[str, Any]] = [{} for _ in range(n)]

    # Precompute word spans in token list
    words_seq: list[tuple[int, int, int, list[int]]] = []  # (phrase_id, word_idx, word_stress, tok_indices)
    phrase_punct_cls: dict[int, int] = {}
    for pid, ph_idxs in enumerate(phrases):
        last_tok = ctxs[ph_idxs[-1]]
        p_after = float(last_tok["pause_after_ms"])
        is_q = bool(last_tok["is_question"])
        # Punctuation class derived deterministically from pause_after_ms & is_question:
        # 0: continuation/no major punct, 1: comma (100..179), 2: semi/dash (180..214), 3: period (>=215 & !q), 4: question
        if is_q:
            p_cls = 4
        elif p_after >= 215.0:
            p_cls = 3
        elif p_after >= 180.0:
            p_cls = 2
        elif p_after >= 100.0:
            p_cls = 1
        else:
            p_cls = 0
        phrase_punct_cls[pid] = p_cls

        cur_wi = None
        cur_list: list[int] = []
        for ti in ph_idxs:
            wi = int(ctxs[ti]["word_idx"])
            if cur_wi is None or wi != cur_wi:
                if cur_list:
                    w0 = ctxs[cur_list[0]]
                    words_seq.append((pid, cur_wi, int(w0["word_stress"]), cur_list))
                cur_wi = wi
                cur_list = [ti]
            else:
                cur_list.append(ti)
        if cur_list and cur_wi is not None:
            w0 = ctxs[cur_list[0]]
            words_seq.append((pid, cur_wi, int(w0["word_stress"]), cur_list))

    # Assign word-level phrase structure and content-word distances
    n_words_total = len(words_seq)
    words_by_phrase: dict[int, list[int]] = defaultdict(list)
    for w_ord_gl, (pid, _wi, _ws, _tlist) in enumerate(words_seq):
        words_by_phrase[pid].append(w_ord_gl)

    is_stressed_w = [not ctxs[tlist[0]]["is_func"] and ws == 1 for _, _, ws, tlist in words_seq]

    for w_ord_gl, (pid, _wi, ws, tlist) in enumerate(words_seq):
        w_list = words_by_phrase[pid]
        w_in_ph = w_list.index(w_ord_gl)
        n_w_ph = len(w_list)
        w_rem_ph = (n_w_ph - 1) - w_in_ph
        w_ph_pos = float(w_in_ph) / float(max(1, n_w_ph - 1)) if n_w_ph > 1 else 0.5

        content_indices = [k for k, gl_w in enumerate(w_list) if not ctxs[words_seq[gl_w][3][0]]["is_func"]]
        is_func = bool(ctxs[tlist[0]]["is_func"])
        if not is_func and w_in_ph in content_indices:
            c_ord = content_indices.index(w_in_ph)
            n_cnt = len(content_indices)
            is_first_cnt = c_ord == 0
            is_second_cnt = c_ord == 1
            is_last_cnt = c_ord == (n_cnt - 1)
            cnt_pos = float(c_ord) / float(max(1, n_cnt - 1)) if n_cnt > 1 else 0.5
        else:
            is_first_cnt = False
            is_second_cnt = False
            is_last_cnt = False
            cnt_pos = w_ph_pos

        prev_func = bool(w_ord_gl > 0 and ctxs[words_seq[w_ord_gl - 1][3][0]]["is_func"])
        next_func = bool(w_ord_gl + 1 < n_words_total and ctxs[words_seq[w_ord_gl + 1][3][0]]["is_func"])

        d_prev_st = 6
        for back in range(w_ord_gl - 1, -1, -1):
            if is_stressed_w[back]:
                d_prev_st = w_ord_gl - back
                break
        d_next_st = 6
        for fwd in range(w_ord_gl + 1, n_words_total):
            if is_stressed_w[fwd]:
                d_next_st = fwd - w_ord_gl
                break

        # Syllable index within word (count vowels)
        syl_idxs: list[int] = []
        s_cnt = 0
        for ti in tlist:
            syl_idxs.append(s_cnt)
            if ctxs[ti]["is_vowel"]:
                s_cnt += 1
        n_syl = max(1, s_cnt)

        p_cls = phrase_punct_cls[pid]
        for k_in_w, ti in enumerate(tlist):
            syl_pos = float(min(syl_idxs[k_in_w], n_syl - 1)) / float(max(1, n_syl - 1)) if n_syl > 1 else 0.5
            out[ti] = {
                "phrase_id": pid,
                "n_phrases": n_phrases,
                "phrase_ord_pos": float(pid) / float(max(1, n_phrases - 1)) if n_phrases > 1 else 0.0,
                "is_first_phrase": pid == 0,
                "is_last_phrase": pid == (n_phrases - 1),
                "punct_cls": p_cls,
                "word_in_phrase_idx": w_in_ph,
                "n_words_in_phrase": n_w_ph,
                "word_in_phrase_pos": w_ph_pos,
                "words_rem_in_phrase": w_rem_ph,
                "is_first_word_in_phrase": w_in_ph == 0,
                "is_last_word_in_phrase": w_in_ph == (n_w_ph - 1),
                "is_first_content_word": is_first_cnt,
                "is_second_content_word": is_second_cnt,
                "is_last_content_word": is_last_cnt,
                "content_ord_pos": cnt_pos,
                "prev_word_is_func": prev_func,
                "next_word_is_func": next_func,
                "dist_prev_stressed": min(6, d_prev_st),
                "dist_next_stressed": min(6, d_next_st),
                "syl_in_word_pos": syl_pos,
                "global_word_ord": w_ord_gl,
                "word_tok_indices": tlist,
            }
    return out


D_VOI_FEAT = 1 + 2 + len(ART_CLASSES) * 2 + 4 + 15  # 40
D_BAP_FEAT = D_VOI_FEAT + 1                         # 41


def extract_voicing_features(
    ctxs: Sequence[dict[str, Any]],
    durs_ms: Sequence[float],
) -> np.ndarray:
    """Build deterministic 40-dim contextual voicing features aligned across train & text."""
    n = len(ctxs)
    X = np.zeros((n, D_VOI_FEAT), dtype=np.float64)
    n_cls = len(ART_CLASSES)
    for i, c in enumerate(ctxs):
        col = 0
        X[i, col] = 1.0
        col += 1
        X[i, col] = 1.0 if c["prev_ipa"] in VOICELESS_OBSTRUENTS else 0.0
        X[i, col + 1] = 1.0 if c["next_ipa"] in VOICELESS_OBSTRUENTS else 0.0
        col += 2
        X[i, col + max(0, min(n_cls - 1, int(c["prev_cls"])))] = 1.0
        col += n_cls
        X[i, col + max(0, min(n_cls - 1, int(c["next_cls"])))] = 1.0
        col += n_cls
        X[i, col + max(0, min(3, int(c["stress_b"])))] = 1.0
        col += 4

        allo = str(c["allophone"])
        p_prev = float(c["pause_prev_ms"])
        p_after = float(c["pause_after_ms"])
        X[i, col : col + 15] = (
            1.0 if allo.endswith("_coda") else 0.0,
            1.0 if c["is_word_initial"] else 0.0,
            1.0 if c["is_word_final"] else 0.0,
            1.0 if c["is_phrase_final"] else 0.0,
            1.0 if c["is_utterance_final"] else 0.0,
            1.0 if c["is_in_phrase_final_word"] else 0.0,
            1.0 if c["pre_fortis"] else 0.0,
            1.0 if c["is_func"] else 0.0,
            math.log(max(15.0, float(durs_ms[i])) / 75.0),
            1.0 if p_prev >= 25.0 else 0.0,
            1.0 if p_after >= 25.0 else 0.0,
            1.0 if p_after >= 180.0 else 0.0,
            float(c["utt_pos"]),
            float(c["ph_pos"]),
            1.0 / (1.0 + float(c["ph_rem"])),
        )
    return X


def extract_c1b_f0_features(
    ctxs: Sequence[dict[str, Any]],
    durs_pred_ms: Sequence[float],
    mdl: Any,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Build deterministic linguistic-prosodic F0 feature matrix (Stage 10 X_pros + rich phrase/word syntax/interactions)."""
    n = len(ctxs)
    if n == 0:
        return np.zeros((0, 1), dtype=np.float64), []

    X_base = extract_prosody_features(
        ctxs,
        allo_map=mdl.allo_map,
        ipa_map=mdl.ipa_map,
        ctx_map=mdl.ctx_map,
        fw_map=mdl.fw_map,
    )
    meta = _compute_syllable_metadata(ctxs)

    extra_rows: list[tuple[float, ...]] = []
    for i, (c, m) in enumerate(zip(ctxs, meta)):
        p_cls = m["punct_cls"]
        p_oh = [1.0 if p_cls == k else 0.0 for k in range(5)]  # cont, comma, semi, period, question
        w_pos = float(m["word_in_phrase_pos"])
        w_rem_inv = 1.0 / (1.0 + float(m["words_rem_in_phrase"]))
        ph_p = float(c["ph_pos"])
        up = float(c["utt_pos"])
        is_f = 1.0 if c["is_func"] else 0.0
        ws = int(c["word_stress"])
        s_b = int(c["stress_b"])
        is_v = 1.0 if c["is_vowel"] else 0.0
        is_st_cnt_v = 1.0 if (not c["is_func"] and s_b == 1 and is_v > 0.5) else 0.0
        is_st_cnt_w = 1.0 if (not c["is_func"] and ws == 1) else 0.0
        is_unst_v = 1.0 if (s_b == 0 and is_v > 0.5) else 0.0
        is_fc = 1.0 if m["is_first_content_word"] else 0.0
        is_sc = 1.0 if m["is_second_content_word"] else 0.0
        is_lc = 1.0 if m["is_last_content_word"] else 0.0
        is_fw_ph = 1.0 if m["is_first_word_in_phrase"] else 0.0
        is_lw_ph = 1.0 if m["is_last_word_in_phrase"] else 0.0
        cnt_p = float(m["content_ord_pos"])
        n_w_ph = float(m["n_words_in_phrase"])
        log_dur = math.log(max(15.0, float(durs_pred_ms[i])) / 75.0)

        # Phrase length bucket one-hot (short<=3, med 4..7, long>=8)
        plen_s = 1.0 if n_w_ph <= 3.0 else 0.0
        plen_m = 1.0 if 4.0 <= n_w_ph <= 7.0 else 0.0
        plen_l = 1.0 if n_w_ph >= 8.0 else 0.0

        # Punctuation x tail/position interactions
        is_comma = p_oh[1]
        is_period = p_oh[3]
        is_q = p_oh[4]
        is_pfin_w = 1.0 if c["is_in_phrase_final_word"] else 0.0

        # Context word stress interactions
        is_prev_vl = 1.0 if c["prev_ipa"] in VOICELESS_OBSTRUENTS else 0.0
        is_next_vl = 1.0 if c["next_ipa"] in VOICELESS_OBSTRUENTS else 0.0
        is_prev_sil = 1.0 if c["prev_ipa"] == "SIL" else 0.0
        is_next_sil = 1.0 if c["next_ipa"] == "SIL" else 0.0

        row = (
            *p_oh,                                          # 5
            float(m["phrase_ord_pos"]),                     # 1
            1.0 if m["is_first_phrase"] else 0.0,           # 1
            1.0 if m["is_last_phrase"] else 0.0,            # 1
            math.log1p(float(m["word_in_phrase_idx"])),     # 1
            w_pos,                                          # 1
            w_pos * w_pos,                                  # 1
            math.log1p(float(m["words_rem_in_phrase"])),    # 1
            w_rem_inv,                                      # 1
            is_fw_ph, is_lw_ph,                             # 2
            is_fc, is_sc, is_lc, cnt_p,                     # 4
            math.log1p(n_w_ph),                             # 1
            plen_s, plen_m, plen_l,                         # 3
            plen_s * w_pos, plen_m * w_pos, plen_l * w_pos, # 3
            # Punctuation crossed with tail & ph_pos
            is_comma * w_rem_inv, is_comma * is_pfin_w, is_comma * ph_p, is_comma * (ph_p ** 2),
            is_period * w_rem_inv, is_period * is_pfin_w, is_period * ph_p, is_period * (ph_p ** 2),
            is_q * w_rem_inv, is_q * is_pfin_w, is_q * ph_p, is_q * (ph_p ** 2),
            # 5 focal types x {ph_p, ph_p^2, up, up^2, w_rem_inv} (25)
            is_st_cnt_v, is_st_cnt_v * ph_p, is_st_cnt_v * (ph_p ** 2), is_st_cnt_v * up, is_st_cnt_v * (up ** 2), is_st_cnt_v * w_rem_inv,
            is_unst_v * ph_p, is_unst_v * (ph_p ** 2), is_unst_v * up, is_unst_v * (up ** 2), is_unst_v * w_rem_inv,
            is_f * ph_p, is_f * (ph_p ** 2), is_f * up, is_f * (up ** 2), is_f * w_rem_inv,
            is_fc * is_st_cnt_w, is_fc * ph_p, is_fc * up, is_fc * w_rem_inv,
            is_lc * is_st_cnt_w, is_lc * ph_p, is_lc * up, is_lc * w_rem_inv,
            # Word prominence, rhythm & segmental context (13)
            math.log1p(float(c["word_n_phones"])),
            math.log1p(float(c["word_n_syls"])),
            float(m["syl_in_word_pos"]),
            1.0 if m["prev_word_is_func"] else 0.0,
            1.0 if m["next_word_is_func"] else 0.0,
            float(m["dist_prev_stressed"]) / 6.0,
            float(m["dist_next_stressed"]) / 6.0,
            1.0 / (1.0 + float(m["dist_prev_stressed"])),
            1.0 / (1.0 + float(m["dist_next_stressed"])),
            log_dur,
            log_dur * is_v,
            is_prev_vl * is_v,
            is_next_vl * is_v,
            is_prev_sil * is_v,
            is_next_sil * is_v,
            is_st_cnt_w * (1.0 if m["prev_word_is_func"] else 0.0),
            is_st_cnt_w * (1.0 if m["next_word_is_func"] else 0.0),
            is_st_cnt_v * is_lc * is_period,
            is_st_cnt_v * is_lc * is_comma,
        )
        extra_rows.append(row)

    X_ext = np.asarray(extra_rows, dtype=np.float64)
    return np.hstack([X_base, X_ext]), meta


def _word_macro_features(
    utt_tokens: Sequence[dict[str, Any]],
    ctxs: Sequence[dict[str, Any]],
    meta: Sequence[dict[str, Any]],
    durs_pred_ms: Sequence[float],
) -> tuple[np.ndarray, list[list[int]], list[int]]:
    """Build per-word feature vectors, word->token index lists, and word phrase IDs."""
    seen_words: list[int] = []
    seen_set: set[int] = set()
    for m in meta:
        gw = int(m["global_word_ord"])
        if gw not in seen_set:
            seen_set.add(gw)
            seen_words.append(gw)

    word_toks: list[list[int]] = []
    word_pids: list[int] = []
    rows: list[tuple[float, ...]] = []
    for gw in seen_words:
        first_ti = next(ti for ti, m in enumerate(meta) if int(m["global_word_ord"]) == gw)
        tlist = list(meta[first_ti]["word_tok_indices"])
        word_toks.append(tlist)
        m = meta[first_ti]
        c = ctxs[first_ti]
        word_pids.append(int(m["phrase_id"]))

        p_cls = int(m["punct_cls"])
        p_oh = [1.0 if p_cls == k else 0.0 for k in range(5)]
        w_pos = float(m["word_in_phrase_pos"])
        w_rem_inv = 1.0 / (1.0 + float(m["words_rem_in_phrase"]))
        n_w_ph = float(m["n_words_in_phrase"])
        up = float(np.mean([ctxs[ti]["utt_pos"] for ti in tlist]))
        is_f = 1.0 if c["is_func"] else 0.0
        ws = int(c["word_stress"])
        is_cnt_s1 = 1.0 if (not c["is_func"] and ws == 1) else 0.0
        is_fc = 1.0 if m["is_first_content_word"] else 0.0
        is_sc = 1.0 if m["is_second_content_word"] else 0.0
        is_lc = 1.0 if m["is_last_content_word"] else 0.0
        w_dur_log = math.log(max(30.0, float(sum(durs_pred_ms[ti] for ti in tlist))) / 180.0)

        rows.append((
            1.0,
            *p_oh,
            float(m["phrase_ord_pos"]),
            1.0 if m["is_first_phrase"] else 0.0,
            1.0 if m["is_last_phrase"] else 0.0,
            w_pos, w_pos * w_pos,
            w_rem_inv,
            1.0 if m["is_first_word_in_phrase"] else 0.0,
            1.0 if m["is_last_word_in_phrase"] else 0.0,
            is_f,
            1.0 if ws == 1 else 0.0,
            1.0 if ws == 2 else 0.0,
            is_cnt_s1,
            is_fc, is_sc, is_lc,
            float(m["content_ord_pos"]),
            math.log1p(n_w_ph),
            math.log1p(float(c["word_n_syls"])),
            math.log1p(float(c["word_n_phones"])),
            1.0 if m["prev_word_is_func"] else 0.0,
            1.0 if m["next_word_is_func"] else 0.0,
            float(m["dist_prev_stressed"]) / 6.0,
            float(m["dist_next_stressed"]) / 6.0,
            w_dur_log,
            up, up * up,
            is_cnt_s1 * w_pos, is_cnt_s1 * w_rem_inv, is_cnt_s1 * up,
            is_fc * is_cnt_s1, is_lc * is_cnt_s1,
            is_lc * p_oh[1], is_lc * p_oh[3], is_lc * p_oh[4],
            p_oh[1] * w_rem_inv, p_oh[3] * w_rem_inv, p_oh[4] * w_rem_inv,
            is_f * w_pos, is_f * w_rem_inv,
        ))
    return np.asarray(rows, dtype=np.float64), word_toks, word_pids


def _render_word_macro_to_phones(
    word_preds: np.ndarray,
    word_toks: Sequence[Sequence[int]],
    word_pids: Sequence[int],
    durs_ms: Sequence[float],
    n_toks: int,
    *,
    tau_ms: float = 55.0,
) -> np.ndarray:
    """Expand predicted word targets into a continuous C^1 phrase contour and sample 5 bins/phone."""
    # Map each phone to a frame span proportional to predicted duration (5 ms hop)
    tok_spans: list[tuple[int, int]] = []
    cur = 0
    for d in durs_ms:
        nf = max(1, int(round(max(20.0, float(d)) / 5.0)))
        tok_spans.append((cur, cur + nf))
        cur += nf
    n_fr = cur
    if n_fr == 0:
        return np.zeros((n_toks, 5), dtype=np.float64)

    # Place each word's prediction at word midpoint and piecewise-linearly interpolate within each phrase
    ph_to_words: dict[int, list[tuple[float, float]]] = defaultdict(list)
    word_to_fr_range: dict[int, tuple[int, int]] = {}
    for w_i, (tlist, pid, wval) in enumerate(zip(word_toks, word_pids, word_preds)):
        a = tok_spans[tlist[0]][0]
        b = tok_spans[tlist[-1]][1]
        mid = 0.5 * (a + b - 1)
        ph_to_words[pid].append((mid, float(wval)))
        word_to_fr_range[pid] = (
            min(a, word_to_fr_range[pid][0]) if pid in word_to_fr_range else a,
            max(b, word_to_fr_range[pid][1]) if pid in word_to_fr_range else b,
        )

    macro_fr = np.zeros(n_fr, dtype=np.float64)
    for pid, pts in ph_to_words.items():
        pa, pb = word_to_fr_range[pid]
        xs = np.array([p[0] for p in pts], dtype=np.float64)
        ys = np.array([p[1] for p in pts], dtype=np.float64)
        grid = np.arange(pa, pb, dtype=np.float64)
        raw = np.interp(grid, xs, ys)
        macro_fr[pa:pb] = _qta_smooth_2nd_order(raw, tau_ms=tau_ms, hop_ms=5.0)

    out = np.empty((n_toks, 5), dtype=np.float64)
    for i, (a, b) in enumerate(tok_spans):
        out[i] = _bin_segment(macro_fr[a:b], 5)
    return out


@dataclass
class VoicingModel:
    w_global: np.ndarray
    w_base: dict[str, np.ndarray]
    w_phone: dict[str, np.ndarray]
    thr_vowel: float
    thr_sonorant: float
    thr_voiced_obs: float

    def predict_vp5(self, phone: str, base_ipa: str, x_feat: np.ndarray) -> np.ndarray:
        w = self.w_phone.get(phone, self.w_base.get(base_ipa, self.w_global))
        return np.clip(x_feat @ w, 0.0, 1.0)


@dataclass
class BapModel:
    w_global: np.ndarray
    w_base: dict[str, np.ndarray]
    w_phone: dict[str, np.ndarray]
    w_ps: dict[str, np.ndarray]

    def predict_bap5(self, phone: str, base_ipa: str, stress: int, x_feat: np.ndarray) -> np.ndarray:
        w = self.w_ps.get(
            f"{phone}|{stress}",
            self.w_phone.get(phone, self.w_base.get(base_ipa, self.w_global)),
        )
        return np.clip((x_feat @ w).reshape(N_VOI_BINS, N_BAP), 0.008, 0.985)


@dataclass
class F0Model:
    mode: str  # "1stage" or "2stage"
    lam: float
    w_f0_5: np.ndarray
    w_word_f0: np.ndarray | None
    tau_macro_ms: float
    cal_gain: float


def _fit_voicing_ridge_subset(
    X: np.ndarray,
    Y: np.ndarray,
    indices: np.ndarray,
    phones: Sequence[str],
    base_ipas: Sequence[str],
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    by_base: dict[str, list[int]] = defaultdict(list)
    by_phone: dict[str, list[int]] = defaultdict(list)
    for i in indices.tolist():
        by_base[base_ipas[i]].append(i)
        by_phone[phones[i]].append(i)
    w_glob = _fit_ridge(X, Y, indices.tolist(), lam=40.0)
    w_base = {
        b: _fit_ridge(X, Y, idxs, lam=24.0, prior_W=w_glob)
        for b, idxs in by_base.items()
        if len(idxs) >= 5
    }
    w_phone = {
        p: _fit_ridge(X, Y, idxs, lam=16.0, prior_W=w_base.get(p.replace("_coda", ""), w_glob))
        for p, idxs in by_phone.items()
        if len(idxs) >= 12
    }
    return w_glob, w_base, w_phone


def _apply_voicing_gate_span(
    vp_5: np.ndarray,
    nf: int,
    cat: str,
    thr_vowel: float,
    thr_sonorant: float,
    thr_voiced_obs: float,
) -> np.ndarray:
    """Convert 5-bin voicing probability to frame-level boolean voiced mask."""
    if nf <= 0 or cat == "voiceless_obs":
        return np.zeros(max(0, nf), dtype=bool)
    u = np.linspace(0.0, 1.0, nf, dtype=np.float64) if nf > 1 else np.array([0.5], dtype=np.float64)
    vp_fr = np.interp(u, _EN_BIN_CENTERS, vp_5)
    thr = {"vowel": thr_vowel, "sonorant": thr_sonorant, "voiced_obs": thr_voiced_obs}[cat]
    mask = vp_fr >= thr
    # Suppress isolated 1-frame dips inside interior cores unless strongly unvoiced
    if cat in ("vowel", "sonorant") and nf >= 3:
        for k in range(1, nf - 1):
            if mask[k - 1] and mask[k + 1] and not mask[k] and vp_fr[k] >= (thr - 0.15):
                mask[k] = True
    return mask


def fit_voicing_model(
    X_voi: np.ndarray,
    Y_vp: np.ndarray,
    phones: Sequence[str],
    base_ipas: Sequence[str],
    cats: Sequence[str],
    folds: np.ndarray,
    utt_spans_per_fold: Sequence[tuple[int, int, str, int, int, np.ndarray]],
    baseline_false_uv_by_utt: dict[str, tuple[int, int]],
    log=print,
) -> tuple[VoicingModel, dict[str, Any]]:
    """Fit Fix 1 voicing model and calibrate thresholds strictly on 5-fold TRAIN CV."""
    n_tok = len(X_voi)
    cv_vp = np.empty_like(Y_vp)
    for k in range(5):
        tr = np.flatnonzero(folds != k)
        va = np.flatnonzero(folds == k)
        wg, wb, wp = _fit_voicing_ridge_subset(X_voi, Y_vp, tr, phones, base_ipas)
        for ti in va:
            w = wp.get(phones[ti], wb.get(base_ipas[ti], wg))
            cv_vp[ti] = np.clip(X_voi[ti] @ w, 0.0, 1.0)

    # Pre-interpolate CV vp_5 for all speech tokens in train utts so threshold sweep is pure vectorized numpy
    # Group frame targets & interpolated probabilities by category (excluding voiceless_obs which are always False)
    cat_vp_fr: dict[str, list[np.ndarray]] = defaultdict(list)
    cat_ref_v: dict[str, list[np.ndarray]] = defaultdict(list)
    for ti, a, b, _uid in ((r[0], r[3], r[4], r[2]) for r in utt_spans_per_fold):
        if b <= a or cats[ti] == "voiceless_obs":
            continue
        nf = b - a
        u = np.linspace(0.0, 1.0, nf, dtype=np.float64) if nf > 1 else np.array([0.5], dtype=np.float64)
        cat_vp_fr[cats[ti]].append(np.interp(u, _EN_BIN_CENTERS, cv_vp[ti]))

    for ti, uid, a, b, ref_v in ((r[0], r[2], r[3], r[4], r[5]) for r in utt_spans_per_fold):
        if b <= a or cats[ti] == "voiceless_obs":
            continue
        cat_ref_v[cats[ti]].append(ref_v)

    base_fuv_num = sum(v[0] for v in baseline_false_uv_by_utt.values())
    base_fuv_den = max(1, sum(v[1] for v in baseline_false_uv_by_utt.values()))
    base_fuv_rate = base_fuv_num / base_fuv_den

    # Total voiced & unvoiced counts per category
    tot_frames = sum(len(x) for cat_list in cat_ref_v.values() for x in cat_list)
    # Include voiceless obstruent frames in total denominator
    vl_frames = sum(r[4] - r[3] for r in utt_spans_per_fold if r[4] > r[3] and cats[r[0]] == "voiceless_obs")
    vl_fv = sum(int(np.sum(~r[5])) for r in utt_spans_per_fold if r[4] > r[3] and cats[r[0]] == "voiceless_obs")
    vl_fuv = sum(int(np.sum(r[5])) for r in utt_spans_per_fold if r[4] > r[3] and cats[r[0]] == "voiceless_obs")
    all_speech_frames = tot_frames + vl_frames

    # Sweep thresholds per category independently (exact additive decomposition of False-V & False-UV!)
    cat_tables: dict[str, dict[float, tuple[int, int]]] = {}
    for cat in ("vowel", "sonorant", "voiced_obs"):
        cat_tables[cat] = {}
        vp_list = cat_vp_fr[cat]
        rv_list = cat_ref_v[cat]
        for thr in np.round(np.linspace(0.15, 0.75, 25), 4):
            fv = 0
            fuv = 0
            for vp_arr, rv in zip(vp_list, rv_list):
                nf = len(vp_arr)
                pred_v = vp_arr >= thr
                if cat in ("vowel", "sonorant") and nf >= 3:
                    for j in range(1, nf - 1):
                        if pred_v[j - 1] and pred_v[j + 1] and not pred_v[j] and vp_arr[j] >= (thr - 0.15):
                            pred_v[j] = True
                fv += int(np.sum(pred_v & (~rv)))
                fuv += int(np.sum((~pred_v) & rv))
            cat_tables[cat][float(thr)] = (fv, fuv)

    # Joint search over (thr_vowel, thr_sonorant, thr_voiced_obs) minimizing False-V subject to ΔFalse-UV <= +0.8 pp
    best_thrs = (0.40, 0.45, 0.45)
    best_fv = 10**12
    best_fuv = 10**12
    for tv, (fv_v, fuv_v) in cat_tables["vowel"].items():
        for ts, (fv_s, fuv_s) in cat_tables["sonorant"].items():
            for to, (fv_o, fuv_o) in cat_tables["voiced_obs"].items():
                tot_fuv_rate = (vl_fuv + fuv_v + fuv_s + fuv_o) / max(1, all_speech_frames)
                if (tot_fuv_rate - base_fuv_rate) <= 0.008:
                    tot_fv = fv_v + fv_s + fv_o
                    if tot_fv < best_fv or (tot_fv == best_fv and tot_fuv_rate < best_fuv):
                        best_fv = tot_fv
                        best_fuv = tot_fuv_rate
                        best_thrs = (tv, ts, to)

    # Fallback if <= +0.8 pp constraint was infeasible
    if best_fv == 10**12:
        best_thrs = (0.30, 0.35, 0.35)
        fv_v, fuv_v = cat_tables["vowel"][best_thrs[0]]
        fv_s, fuv_s = cat_tables["sonorant"][best_thrs[1]]
        fv_o, fuv_o = cat_tables["voiced_obs"][best_thrs[2]]
        best_fv = fv_v + fv_s + fv_o
        best_fuv = (vl_fuv + fuv_v + fuv_s + fuv_o) / max(1, all_speech_frames)

    cv_fv_pct = 100.0 * best_fv / max(1, all_speech_frames)
    cv_fuv_pct = 100.0 * best_fuv
    log(
        f"[Fix 1 Voicing 5-fold CV] thrs(v/s/vo)={best_thrs}, CV False-V={cv_fv_pct:.2f}%, "
        f"False-UV={cv_fuv_pct:.2f}% (base={100*base_fuv_rate:.2f}%, Δ={cv_fuv_pct - 100*base_fuv_rate:+.2f} pp)",
        flush=True,
    )

    all_idx = np.arange(n_tok, dtype=np.int64)
    wg, wb, wp = _fit_voicing_ridge_subset(X_voi, Y_vp, all_idx, phones, base_ipas)
    mdl = VoicingModel(wg, wb, wp, best_thrs[0], best_thrs[1], best_thrs[2])
    return mdl, {
        "n_tokens": n_tok,
        "thresholds": {"vowel": best_thrs[0], "sonorant": best_thrs[1], "voiced_obs": best_thrs[2]},
        "cv_false_v_pct": cv_fv_pct,
        "cv_false_uv_pct": cv_fuv_pct,
        "base_false_uv_pct": 100.0 * base_fuv_rate,
    }


def _weighted_ridge(X: np.ndarray, Y: np.ndarray, W_obs: np.ndarray, indices: Sequence[int], lam: float, prior_W: np.ndarray | None = None) -> np.ndarray:
    arr = np.asarray(indices, dtype=np.int64)
    Xa = X[arr]
    Ya = Y[arr]
    wa = np.sqrt(np.maximum(0.0, W_obs[arr]))[:, None]
    Xw = Xa * wa
    Yw = Ya * wa
    d = Xa.shape[1]
    gram = Xw.T @ Xw + lam * np.eye(d, dtype=np.float64)
    rhs = Xw.T @ Yw
    if prior_W is not None:
        rhs = rhs + lam * prior_W
    return np.linalg.solve(gram, rhs)


def fit_bap_model(
    X_bap: np.ndarray,
    Y_bap_v1: np.ndarray,
    bin_weights: np.ndarray,
    phones: Sequence[str],
    base_ipas: Sequence[str],
    stresses: Sequence[int],
    cats: Sequence[str],
    folds: np.ndarray,
    log=print,
) -> tuple[BapModel, dict[str, Any]]:
    """Fit Fix 2 unified ``bap_scale=1.0`` hierarchical contextual BAP model."""
    # Token-level weight = mean valid bin weight (non-voiceless phones with at least one valid bin)
    tok_w = np.mean(bin_weights, axis=1)
    keep = np.array([cats[i] != "voiceless_obs" and tok_w[i] >= 0.20 for i in range(len(phones))], dtype=bool)
    Y_flat = Y_bap_v1.reshape(len(phones), N_VOI_BINS * N_BAP)

    def _fit_sub(idx_arr: np.ndarray):
        by_base: dict[str, list[int]] = defaultdict(list)
        by_p: dict[str, list[int]] = defaultdict(list)
        by_ps: dict[str, list[int]] = defaultdict(list)
        for i in idx_arr.tolist():
            by_base[base_ipas[i]].append(i)
            by_p[phones[i]].append(i)
            by_ps[f"{phones[i]}|{stresses[i]}"].append(i)
        wg = _weighted_ridge(X_bap, Y_flat, tok_w, idx_arr, lam=36.0)
        wb = {b: _weighted_ridge(X_bap, Y_flat, tok_w, idxs, lam=24.0, prior_W=wg) for b, idxs in by_base.items() if len(idxs) >= 5}
        wp = {p: _weighted_ridge(X_bap, Y_flat, tok_w, idxs, lam=18.0, prior_W=wb.get(p.replace("_coda", ""), wg)) for p, idxs in by_p.items() if len(idxs) >= 12}
        wps = {}
        for k, idxs in by_ps.items():
            if len(idxs) >= 16:
                pk = k.split("|", 1)[0]
                wps[k] = _weighted_ridge(X_bap, Y_flat, tok_w, idxs, lam=14.0, prior_W=wp.get(pk, wb.get(pk.replace("_coda", ""), wg)))
        return wg, wb, wp, wps

    maes = []
    for k in range(5):
        tr = np.flatnonzero(keep & (folds != k))
        va = np.flatnonzero(keep & (folds == k))
        wg, wb, wp, wps = _fit_sub(tr)
        for ti in va:
            w = wps.get(f"{phones[ti]}|{stresses[ti]}", wp.get(phones[ti], wb.get(base_ipas[ti], wg)))
            pred = np.clip((X_bap[ti] @ w).reshape(N_VOI_BINS, N_BAP), 0.008, 0.985)
            m = bin_weights[ti] >= 0.20
            if np.any(m):
                maes.append(float(np.mean(np.abs(pred[m] - Y_bap_v1[ti, m]))))

    all_idx = np.flatnonzero(keep)
    wg, wb, wp, wps = _fit_sub(all_idx)
    cv_mae = float(np.mean(maes))
    log(f"[Fix 2 BAP 5-fold CV] n_tok={len(all_idx)}, voiced bap_scale=1.0 5-bin MAE={cv_mae:.4f}", flush=True)
    return BapModel(wg, wb, wp, wps), {"n_tokens": int(len(all_idx)), "cv_bap_mae": cv_mae}


def _eval_pooled_f0(pairs: Sequence[tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    p_all = np.concatenate([p for p, _ in pairs])
    r_all = np.concatenate([r for _, r in pairs])
    p_sd = float(np.std(p_all))
    r_sd = float(np.std(r_all))
    return {
        "std_ratio": float(p_sd / r_sd) if r_sd > 1e-9 else 0.0,
        "corr": float(np.corrcoef(p_all, r_all)[0, 1]) if (p_sd > 1e-9 and r_sd > 1e-9) else 0.0,
        "rmse_st": float(math.sqrt(float(np.mean((p_all - r_all) ** 2)))),
        "bias_st": float(np.mean(p_all - r_all)),
    }


def fit_f0_model(
    X_f0: np.ndarray,
    Y_f0_5: np.ndarray,
    f0_has_voiced: np.ndarray,
    f0_weights: np.ndarray,
    folds: np.ndarray,
    utt_records: Sequence[dict[str, Any]],
    log=print,
) -> tuple[F0Model, dict[str, Any]]:
    """Compare 1-stage Enriched Ridge vs 2-stage Phrase-Macro+Micro Ridge on 5-fold TRAIN CV."""
    # Use utt_records to compute pooled token/5-bin CV correlation & RMSE against real token F0
    # Wait: even better, compute against real frame F0 inside each utt (stored in utt_records)!
    best_cand: dict[str, Any] | None = None
    sweep_rows: list[dict[str, Any]] = []

    def _score_cv_predictions(pred_tok_f0_5: np.ndarray) -> dict[str, float]:
        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        utt_corrs: list[float] = []
        for u in utt_records:
            f0_ref_st = u["f0_ref_st"]
            vm_ref = u["ref_v_mask"]
            spans = u["bounds"]
            xp5 = _EN_BIN_CENTERS
            pred_fr = np.zeros(len(f0_ref_st), dtype=np.float64)
            has_pred = np.zeros(len(f0_ref_st), dtype=bool)
            for ti, (a, _pm, b) in zip(u["tok_indices"], spans):
                if b <= a:
                    continue
                nf = b - a
                uu = np.linspace(0.0, 1.0, nf, dtype=np.float64) if nf > 1 else np.array([0.5], dtype=np.float64)
                pred_fr[a:b] = np.interp(uu, xp5, pred_tok_f0_5[ti])
                has_pred[a:b] = u["tok_is_voiced"][ti]
            jv = vm_ref & has_pred
            if np.sum(jv) >= 4:
                p_u, r_u = pred_fr[jv], f0_ref_st[jv]
                pairs.append((p_u, r_u))
                if float(np.std(p_u)) > 1e-6 and float(np.std(r_u)) > 1e-6:
                    utt_corrs.append(float(np.corrcoef(p_u, r_u)[0, 1]))
        m = _eval_pooled_f0(pairs)
        m["per_utt_corr"] = float(np.mean(utt_corrs)) if utt_corrs else 0.0
        return m

    # (a) 1-stage Enriched Ridge sweep
    for lam in (1.0, 3.0, 10.0, 25.0, 50.0):
        pred_cv = np.zeros_like(Y_f0_5)
        for k in range(5):
            tr = (folds != k) & f0_has_voiced
            va = folds == k
            Xw = X_f0[tr] * f0_weights[tr, None]
            gram = Xw.T @ X_f0[tr] + lam * np.eye(X_f0.shape[1], dtype=np.float64)
            w_k = np.linalg.solve(gram, Xw.T @ Y_f0_5[tr])
            pred_cv[va] = np.clip(X_f0[va] @ w_k, -12.0, 12.0)
        sc = _score_cv_predictions(pred_cv)
        row = {"mode": "1stage", "lam": float(lam), **sc}
        sweep_rows.append(row)
        log(f"[Fix 3 F0 CV 1-stage lam={lam:.1f}] StdRatio={sc['std_ratio']:.3f}, Corr={sc['corr']:.3f} (per-utt {sc['per_utt_corr']:.3f}), RMSE={sc['rmse_st']:.3f} st", flush=True)
        if best_cand is None or (sc["corr"] > best_cand["corr"] + 0.005) or (abs(sc["corr"] - best_cand["corr"]) <= 0.005 and sc["rmse_st"] < best_cand["rmse_st"]):
            best_cand = row

    # (b) 2-stage Phrase-Macro + Phone-Micro Ridge
    # Build word-level dataset once from utt_records
    X_word_all = np.vstack([u["X_word"] for u in utt_records])
    y_word_all = np.concatenate([u["y_word_f0"] for u in utt_records])
    w_word_has = np.concatenate([u["word_has_v"] for u in utt_records])
    w_word_fold = np.concatenate([np.full(len(u["X_word"]), u["fold"], dtype=np.int32) for u in utt_records])

    for lam in (3.0, 10.0, 25.0):
        macro_cv = np.zeros_like(Y_f0_5)
        for k in range(5):
            w_tr = (w_word_fold != k) & w_word_has
            gram_w = X_word_all[w_tr].T @ X_word_all[w_tr] + lam * np.eye(X_word_all.shape[1], dtype=np.float64)
            w_w = np.linalg.solve(gram_w, X_word_all[w_tr].T @ y_word_all[w_tr])
            for u in utt_records:
                if u["fold"] != k:
                    continue
                wp = u["X_word"] @ w_w
                m5 = _render_word_macro_to_phones(wp, u["word_toks"], u["word_pids"], u["durs_pred"], len(u["tok_indices"]), tau_ms=55.0)
                macro_cv[np.asarray(u["tok_indices"], dtype=np.int64)] = m5

        # Fit micro residual over macro_cv strictly inside each CV fold
        pred_cv_2 = np.zeros_like(Y_f0_5)
        res_target = Y_f0_5 - macro_cv
        for k in range(5):
            tr = (folds != k) & f0_has_voiced
            va = folds == k
            Xw = X_f0[tr] * f0_weights[tr, None]
            gram_m = Xw.T @ X_f0[tr] + (lam * 1.5) * np.eye(X_f0.shape[1], dtype=np.float64)
            w_m = np.linalg.solve(gram_m, Xw.T @ res_target[tr])
            pred_cv_2[va] = np.clip(macro_cv[va] + (X_f0[va] @ w_m), -12.0, 12.0)

        sc2 = _score_cv_predictions(pred_cv_2)
        row2 = {"mode": "2stage", "lam": float(lam), **sc2}
        sweep_rows.append(row2)
        log(f"[Fix 3 F0 CV 2-stage lam={lam:.1f}] StdRatio={sc2['std_ratio']:.3f}, Corr={sc2['corr']:.3f} (per-utt {sc2['per_utt_corr']:.3f}), RMSE={sc2['rmse_st']:.3f} st", flush=True)
        if (sc2["corr"] > best_cand["corr"] + 0.005) or (abs(sc2["corr"] - best_cand["corr"]) <= 0.005 and sc2["rmse_st"] < best_cand["rmse_st"]):
            best_cand = row2

    assert best_cand is not None
    win_mode = str(best_cand["mode"])
    win_lam = float(best_cand["lam"])

    # Refit winning F0 model on 100% of TRAIN data
    if win_mode == "1stage":
        tr_all = f0_has_voiced
        Xw = X_f0[tr_all] * f0_weights[tr_all, None]
        w_f0 = np.linalg.solve(Xw.T @ X_f0[tr_all] + win_lam * np.eye(X_f0.shape[1], dtype=np.float64), Xw.T @ Y_f0_5[tr_all])
        w_word = None
    else:
        w_tr = w_word_has
        w_word = np.linalg.solve(
            X_word_all[w_tr].T @ X_word_all[w_tr] + win_lam * np.eye(X_word_all.shape[1], dtype=np.float64),
            X_word_all[w_tr].T @ y_word_all[w_tr],
        )
        macro_all = np.zeros_like(Y_f0_5)
        for u in utt_records:
            wp = u["X_word"] @ w_word
            m5 = _render_word_macro_to_phones(wp, u["word_toks"], u["word_pids"], u["durs_pred"], len(u["tok_indices"]), tau_ms=55.0)
            macro_all[np.asarray(u["tok_indices"], dtype=np.int64)] = m5
        tr_all = f0_has_voiced
        Xw = X_f0[tr_all] * f0_weights[tr_all, None]
        w_f0 = np.linalg.solve(
            Xw.T @ X_f0[tr_all] + (win_lam * 1.5) * np.eye(X_f0.shape[1], dtype=np.float64),
            Xw.T @ (Y_f0_5[tr_all] - macro_all[tr_all]),
        )

    # Optimal L2 gain on CV without artificially blowing up RMSE
    # Notice: linear scale g*pred that preserves Corr (or keeps RMSE<=min) is corr * (std_ref / std_pred);
    # clamp to reasonable [1.0, 1.8] and ONLY expose separately!
    cv_sr = max(0.20, float(best_cand["std_ratio"]))
    cv_corr = float(best_cand["corr"])
    opt_gain = float(np.clip(cv_corr / cv_sr, 1.0, 1.85))
    mdl = F0Model(mode=win_mode, lam=win_lam, w_f0_5=w_f0, w_word_f0=w_word, tau_macro_ms=55.0, cal_gain=opt_gain)
    return mdl, {"winner": best_cand, "sweep": sweep_rows, "cv_opt_gain": opt_gain}


def predict_c1b_source(
    text: str,
    *,
    seed: int,
    base_f0_hz: float,
    voi_mdl: VoicingModel,
    bap_mdl: BapModel,
    f0_mdl: F0Model,
    f0_gain: float = 1.0,
) -> tuple[LarynxControl, np.ndarray, list[dict[str, Any]]]:
    """Synthesize C1-B text-only source trajectories aligned identically to Stage 10's text clock."""
    plan = plan_en_v2(text, is_clause_final=True, is_question=None)
    phones = [dict(p) for p in plan.get("phones", [])]
    n_p = len(phones)
    for ph in phones:
        ph["is_question"] = bool(plan.get("is_question", False))
    ctxs = compute_phone_prosody_context(phones, is_clause_final=True)
    pros_mdl = get_en_prosody_stage10_model()

    if pros_mdl.loaded:
        X_dur = extract_duration_features(
            ctxs, allo_map=pros_mdl.allo_map, ipa_map=pros_mdl.ipa_map, ctx_map=pros_mdl.ctx_map,
            as_map=pros_mdl.as_map, fw_map=pros_mdl.fw_map, pbg_map=pros_mdl.pbg_map,
            nbg_map=pros_mdl.nbg_map, tbg_map=pros_mdl.tbg_map,
        )
        durs_pred = np.clip(X_dur @ pros_mdl.w_dur, 20.0, 310.0)
    else:
        durs_pred = np.array([_fallback_phone_dur_ms(c) for c in ctxs], dtype=np.float64)

    spans_list: list[tuple[int, int]] = []
    all_spans: list[tuple[bool, int, int, int]] = []
    cur = 0
    for i, c in enumerate(ctxs):
        nf = max(1, int(round(float(np.clip(durs_pred[i], 20.0, 320.0)) / 5.0)))
        spans_list.append((cur, cur + nf))
        all_spans.append((False, i, cur, cur + nf))
        cur += nf
        p_ms = float(c["pause_after_ms"])
        if i < n_p - 1 and p_ms >= 45.0:
            n_sil = max(1, int(round((p_ms * 0.65) / 5.0)))
            all_spans.append((True, -1, cur, cur + n_sil))
            cur += n_sil
    n_fr = cur
    spans_arr = np.asarray(spans_list, dtype=int)

    # Predict voicing + F0 + BAP
    X_voi = extract_voicing_features(ctxs, durs_pred)
    X_f0, meta = extract_c1b_f0_features(ctxs, durs_pred, pros_mdl)

    if f0_mdl.mode == "1stage":
        f0_5_raw = X_f0 @ f0_mdl.w_f0_5
    else:
        assert f0_mdl.w_word_f0 is not None
        Xw, w_toks, w_pids = _word_macro_features(phones, ctxs, meta, durs_pred)
        m5 = _render_word_macro_to_phones(Xw @ f0_mdl.w_word_f0, w_toks, w_pids, durs_pred, n_p, tau_ms=f0_mdl.tau_macro_ms)
        f0_5_raw = m5 + (X_f0 @ f0_mdl.w_f0_5)
    f0_5_st = np.clip(float(f0_gain) * f0_5_raw, -12.0, 12.0)

    f0_med_st = np.median(f0_5_st, axis=1)
    X_bap = np.hstack([X_voi, (f0_med_st / 5.0)[:, None]])

    f0_st_fr = np.zeros(n_fr, dtype=np.float64)
    voiced = np.zeros(n_fr, dtype=bool)
    bap = np.full((n_fr, N_BAP), 0.995, dtype=np.float64)
    speech_mask = np.zeros(n_fr, dtype=bool)
    xp5 = np.linspace(0.0, 1.0, N_VOI_BINS, dtype=np.float64)

    for is_pause, pi, a, b in all_spans:
        if is_pause or b <= a:
            continue
        nf = b - a
        speech_mask[a:b] = True
        c = ctxs[pi]
        ph = str(c["allophone"])
        b_ipa = str(c["ipa"])
        cat = _phone_category(b_ipa)
        stress = 3 if b_ipa not in VOWEL_IPAS else (1 if c["stress_b"] == 1 else (2 if c["stress_b"] == 2 else 0))

        u = np.linspace(0.0, 1.0, nf, dtype=np.float64) if nf > 1 else np.array([0.5], dtype=np.float64)
        vp5 = voi_mdl.predict_vp5(ph, b_ipa, X_voi[pi])
        v_mask = _apply_voicing_gate_span(
            vp5, nf, cat, voi_mdl.thr_vowel, voi_mdl.thr_sonorant, voi_mdl.thr_voiced_obs
        )
        voiced[a:b] = v_mask
        f0_st_fr[a:b] = np.interp(u, xp5, f0_5_st[pi])

        if np.any(v_mask):
            b5 = bap_mdl.predict_bap5(ph, b_ipa, stress, X_bap[pi])
            bap_fr = _interp_phase_bins(b5, u, _EN_BIN_CENTERS)
            bap[a:b][v_mask] = np.clip(bap_fr[v_mask], 0.008, 0.985)

    # Smooth F0 over voiced runs cleanly (no voiceless smearing!) and apply mild VOT onset ramp
    f0_smooth = np.zeros(n_fr, dtype=np.float64)
    idx = 0
    while idx < n_fr:
        if not voiced[idx]:
            idx += 1
            continue
        end = idx + 1
        while end < n_fr and voiced[end]:
            end += 1
        f0_smooth[idx:end] = _qta_smooth_2nd_order(f0_st_fr[idx:end], tau_ms=12.0, hop_ms=5.0)
        idx = end

    # VOT onset BAP ramp on uv -> v transitions
    uv_to_v = np.where(voiced & np.concatenate([[True], ~voiced[:-1]]))[0]
    for v0 in uv_to_v:
        for dk, rw in enumerate((0.65, 0.30)):
            fk = v0 + dk
            if fk < n_fr and voiced[fk]:
                bap[fk] = np.maximum(bap[fk], (1.0 - rw) * bap[fk] + rw * _VOT_EDGE_FLOOR)

    f0_hz = np.zeros(n_fr, dtype=np.float64)
    eff_f0 = float(np.clip(base_f0_hz, 60.0, 460.0))
    f0_hz[voiced] = np.clip(eff_f0 * (2.0 ** (f0_smooth[voiced] / 12.0)), 60.0, 460.0)

    ctrl = LarynxControl(
        f0_hz=f0_hz,
        voiced=voiced,
        log_env=np.full((n_fr, 513), -4.0, dtype=np.float64),  # carrier overwritten by ref_env / s10_env
        bap=np.clip(bap, 0.008, 0.995),
        n_samples=n_fr * HOP,
    )
    return ctrl, spans_arr, phones


def freeze_unseen20(out: Path = OUT) -> dict[str, Any]:
    """Freeze 10 short + 10 long unseen LJSpeech sentences disjoint from all prior splits."""
    path = out / "split_unseen20.json"
    if path.is_file():
        return read_json(path)

    excluded_ids: set[str] = set()
    excluded_texts: set[str] = set()

    with TRAIN_TOKENS_PATH.open("rb") as fh:
        t_data = pickle.load(fh)
    excluded_ids.update(str(x) for x in (t_data.get("train_ids") or []))
    excluded_ids.update(str(x) for x in (t_data.get("heldout_ids") or []))

    stage11 = read_json(STAGE11)
    excluded_ids.update(str(x) for x in stage11["train_ids"])
    excluded_ids.update(str(x) for x in stage11["heldout_ids"])
    excluded_texts.update(words(u["text"]) for u in stage11["utterances"])

    short_p, long_p = _factor_cases()
    excluded_ids.update(short_p + long_p)

    prior_splits = (
        SAMPLES / "m15_lj_prosody/split.json",
        SAMPLES / "m16_vowel_spectrum/split.json",
        SAMPLES / "m16_vowel_spectrum/detail_followup/split.json",
        SAMPLES / "m17_vowel_trajectory/split.json",
        SAMPLES / "m17_vowel_trajectory/unvoiced_energy/split.json",
        SAMPLES / "m18_unvoiced_events/split.json",
    )
    for sp_p in prior_splits:
        if not sp_p.is_file():
            continue
        sp = read_json(sp_p)
        for uid in sp.get("fit_ids", ()):
            excluded_ids.add(str(uid))
        for phase in ("dev", "heldout"):
            for r in sp.get(phase, ()):
                excluded_ids.add(str(r["id"]))
                excluded_texts.add(words(r["text"]))
        for r in sp.get("repeats", ()):
            excluded_texts.add(str(r["words"]))

    transcripts: dict[str, str] = {}
    for line in (LJ / "metadata.csv").read_text(encoding="utf-8").splitlines():
        uid, orig, norm = line.split("|")
        transcripts[uid] = (norm or orig).strip()
    for uid in list(excluded_ids):
        if uid in transcripts:
            excluded_texts.add(words(transcripts[uid]))

    counts = Counter(words(txt) for txt in transcripts.values())
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for uid, text in transcripts.items():
        if uid in excluded_ids or uid.startswith("LJ050-"):
            continue
        w_key = words(text)
        n = len(w_key.split())
        if w_key in excluded_texts or counts[w_key] != 1 or not (6 <= n <= 16):
            continue
        if not re.fullmatch(r"[A-Z][A-Za-z', \-]*\.", text) or text.count(",") > 1:
            continue
        if not speech_file(uid).is_file():
            continue
        groups["short" if n <= 10 else "long"].append({"id": uid, "text": text})

    ranked = {
        k: sorted(v, key=lambda r: sha256(("c1b-unseen20/" + r["id"]).encode("utf-8")).digest())
        for k, v in groups.items()
    }
    if len(ranked["short"]) < 10 or len(ranked["long"]) < 10:
        raise ValueError(f"Insufficient unseen LJSpeech sentences: short={len(ranked['short'])}, long={len(ranked['long'])}")

    split = {
        "schema": "c1b-unseen20-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "short": ranked["short"][:10],
        "long": ranked["long"][:10],
    }
    write_json(path, split)
    return split


def _verify_bap_descaling(train_data: dict[str, Any], n_utts: int = 8) -> dict[str, float]:
    """Verify exact bap_scale=1.0 de-scaling against fresh bap_scale=1.0 extraction on 8 train utts."""
    train_ids = set(str(x) for x in (train_data.get("train_ids") or []))
    cands = sorted(
        [u for u in train_data["utterances"] if str(u["id"]) in train_ids and str(u.get("speaker", "")) == "ljspeech" and (REPO_ROOT / str(u["wav_path"])).is_file()],
        key=lambda u: str(u["id"]),
    )
    picks = [cands[int(i)] for i in np.linspace(0, len(cands) - 1, min(n_utts, len(cands)), dtype=int)]
    pick_ids = {str(u["id"]) for u in picks}
    by_utt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tok in train_data["tokens"]:
        if str(tok["utt_id"]) in pick_ids:
            by_utt[str(tok["utt_id"])].append(tok)

    raw_errs, desc_errs = [], []
    for u in picks:
        uid = str(u["id"])
        x, sr_f = v6_voc.read_wav_mono(REPO_ROOT / str(u["wav_path"]))
        if sr_f != SR:
            continue
        xa = x[int(u["trim_s0"]) : int(u["trim_s1"])]
        _, f0, v, bap1 = analyze_true_harmonic_env(xa, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=1.0)
        for tok in by_utt[uid]:
            a, b = int(tok["p_start"]), int(tok["p_end"])
            if b <= a:
                continue
            vp = np.asarray(tok["vp_5"], dtype=np.float64)
            bs = np.asarray(tok["bap_5"], dtype=np.float64)
            desc, valid = descaled_voiced_bap5(bs, vp)
            # Check bins where stored voicing >= 0.85 so mixture noise weight is consistent
            vm = v[a:b] & (f0[a:b] > 40.0)
            if float(np.mean(vp)) >= 0.85 and float(np.mean(vm)) >= 0.85:
                gt = np.mean(bap1[a:b][vm], axis=0)
                mask_v = vp >= 0.85
                if np.any(mask_v & valid):
                    desc_errs.append(float(np.mean(np.abs(np.mean(desc[mask_v], axis=0) - gt))))
                    raw_errs.append(float(np.mean(np.abs(np.mean(bs[mask_v], axis=0) - gt))))

    mean_desc = float(np.mean(desc_errs))
    if mean_desc >= 0.03:
        raise AssertionError(f"BAP de-scaling verification failed: MAE={mean_desc:.4f} >= 0.03")
    return {"n_tokens_checked": len(desc_errs), "raw_bap05_mae": float(np.mean(raw_errs)), "descaled_bap1_mae": mean_desc}


def _evaluate_split(
    cases: Sequence[dict[str, str]],
    *,
    voi_mdl: VoicingModel,
    bap_mdl: BapModel,
    f0_mdl: F0Model,
    kb10: Any,
    ref_f0: float,
    aligner: Any,
) -> dict[str, Any]:
    """Evaluate baseline_src, c1b_src (unscaled), and c1b_src_cal on both ref_env and s10_env."""
    variants = ("baseline_src", "c1b_src", "c1b_src_cal")
    env_types = ("ref_env", "s10_env")

    # Accumulators
    frame_stats: dict[str, dict[str, int]] = {v: defaultdict(int) for v in variants}
    bap_errs: dict[str, dict[str, list[float]]] = {v: defaultdict(list) for v in variants}
    f0_pairs: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {v: [] for v in variants}
    f0_utt_corrs: dict[str, list[float]] = {v: [] for v in variants}
    mel_lsds: dict[str, dict[str, list[float]]] = {et: {v: [] for v in variants} for et in env_types}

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
        masks = build_region_masks(len(ref.voiced), phones, ref_spans, ref.voiced)

        # Build s10_refclock envelope cleanly with Stage 10 predicted prosody phones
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

        # Build C1-B controls warped onto exact same ref_spans clock
        c1b_base, c1b_spans, _ = predict_c1b_source(
            text, seed=seed, base_f0_hz=ref_f0, voi_mdl=voi_mdl, bap_mdl=bap_mdl, f0_mdl=f0_mdl, f0_gain=1.0
        )
        c1b_cal_base, c1b_cal_spans, _ = predict_c1b_source(
            text, seed=seed, base_f0_hz=ref_f0, voi_mdl=voi_mdl, bap_mdl=bap_mdl, f0_mdl=f0_mdl, f0_gain=f0_mdl.cal_gain
        )
        src_ctrls = {
            "baseline_src": clk,
            "c1b_src": put_on_clock(c1b_base, c1b_spans, ref, ref_spans),
            "c1b_src_cal": put_on_clock(c1b_cal_base, c1b_cal_spans, ref, ref_spans),
        }

        sp_m = masks["speech"]
        for v_name, sc in src_ctrls.items():
            st = frame_stats[v_name]
            for reg in ("speech", "vowels", "sonorants", "obstruents"):
                rm = masks[reg]
                st[f"{reg}_n"] += int(np.sum(rm))
                st[f"{reg}_fv"] += int(np.sum(sc.voiced[rm] & (~ref.voiced[rm])))
                st[f"{reg}_fuv"] += int(np.sum((~sc.voiced[rm]) & ref.voiced[rm]))
                st[f"{reg}_verr"] += int(np.sum(sc.voiced[rm] != ref.voiced[rm]))
                # BAP MAE evaluated on reference-voiced speech frames & all region frames (matches B1 definition)
                if np.any(rm):
                    bap_errs[v_name][f"{reg}_all"].append(float(np.mean(np.abs(sc.bap[rm] - ref.bap[rm]))))
                rv_m = rm & ref.voiced
                if np.any(rv_m):
                    bap_errs[v_name][f"{reg}_refv"].append(float(np.mean(np.abs(sc.bap[rv_m] - ref.bap[rv_m]))))

            jv = sp_m & sc.voiced & ref.voiced & (sc.f0_hz > 40.0) & (ref.f0_hz > 40.0)
            if int(np.sum(jv)) >= 2:
                p_st = 12.0 * np.log2(sc.f0_hz[jv])
                r_st = 12.0 * np.log2(ref.f0_hz[jv])
                f0_pairs[v_name].append((p_st, r_st))
                if float(np.std(p_st)) > 1e-6 and float(np.std(r_st)) > 1e-6:
                    f0_utt_corrs[v_name].append(float(np.corrcoef(p_st, r_st)[0, 1]))

            # Pair with ref_env and s10_env and compute in-memory Mel-LSD
            for et, env_mat in (("ref_env", ref.log_env), ("s10_env", s10_ctrl.log_env)):
                c_play = sc.copy()
                c_play.log_env = env_mat.copy()
                mel_lsds[et][v_name].append(mel_lsd_in_memory(mel_ref, render(c_play, seed, subharm)))

    summary: dict[str, Any] = {}
    for v_name in variants:
        st = frame_stats[v_name]
        f0_m = _eval_pooled_f0(f0_pairs[v_name])
        f0_m["per_utt_corr"] = float(np.mean(f0_utt_corrs[v_name])) if f0_utt_corrs[v_name] else 0.0
        reg_tbl = {}
        for reg in ("speech", "vowels", "sonorants", "obstruents"):
            denom = max(1, st[f"{reg}_n"])
            reg_tbl[reg] = {
                "n_frames": st[f"{reg}_n"],
                "false_v_pct": 100.0 * st[f"{reg}_fv"] / denom,
                "false_uv_pct": 100.0 * st[f"{reg}_fuv"] / denom,
                "v_err_pct": 100.0 * st[f"{reg}_verr"] / denom,
                "bap_mae_all": float(np.mean(bap_errs[v_name][f"{reg}_all"])),
                "bap_mae_refv": float(np.mean(bap_errs[v_name][f"{reg}_refv"])),
            }
        summary[v_name] = {
            "regions": reg_tbl,
            "f0": f0_m,
            "mel_lsd_ref_env": float(np.mean(mel_lsds["ref_env"][v_name])),
            "mel_lsd_s10_env": float(np.mean(mel_lsds["s10_env"][v_name])),
        }

    # Gate checks for c1b_src and c1b_src_cal vs baseline_src
    base_sp = summary["baseline_src"]["regions"]["speech"]
    base_v = summary["baseline_src"]["regions"]["vowels"]
    base_s = summary["baseline_src"]["regions"]["sonorants"]
    gates: dict[str, Any] = {}
    for v_name in ("c1b_src", "c1b_src_cal"):
        sp = summary[v_name]["regions"]["speech"]
        vw = summary[v_name]["regions"]["vowels"]
        sn = summary[v_name]["regions"]["sonorants"]
        f0 = summary[v_name]["f0"]
        d_fuv = sp["false_uv_pct"] - base_sp["false_uv_pct"]
        v_drop = 100.0 * (base_v["bap_mae_all"] - vw["bap_mae_all"]) / max(base_v["bap_mae_all"], 1e-9)
        s_drop = 100.0 * (base_s["bap_mae_all"] - sn["bap_mae_all"]) / max(base_s["bap_mae_all"], 1e-9)
        checks = {
            "false_v": (sp["false_v_pct"] <= GATE_THRESHOLDS["max_false_v_pct"], sp["false_v_pct"]),
            "delta_false_uv": (d_fuv <= GATE_THRESHOLDS["max_delta_false_uv_pp"], d_fuv),
            "bap_vowel_drop": (v_drop >= GATE_THRESHOLDS["min_bap_drop_pct"], v_drop),
            "bap_sonorant_drop": (s_drop >= GATE_THRESHOLDS["min_bap_drop_pct"], s_drop),
            "f0_std_ratio": (GATE_THRESHOLDS["f0_std_ratio_lo"] <= f0["std_ratio"] <= GATE_THRESHOLDS["f0_std_ratio_hi"], f0["std_ratio"]),
            "f0_corr": (f0["corr"] >= GATE_THRESHOLDS["min_f0_corr"], f0["corr"]),
            "f0_rmse": (f0["rmse_st"] <= GATE_THRESHOLDS["max_f0_rmse_st"], f0["rmse_st"]),
        }
        gates[v_name] = {
            "all_pass": all(bool(ok) for ok, _ in checks.values()),
            "checks": {k: {"pass": bool(ok), "value": float(val)} for k, (ok, val) in checks.items()},
        }
    return {"variants": summary, "gates": gates}


def run(out: Path = OUT, log=print) -> dict[str, Any]:
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    unseen_split = freeze_unseen20(out)
    unseen_cases = unseen_split["short"] + unseen_split["long"]
    short_p, long_p = _factor_cases()
    ref_rows = {r["id"]: r for r in read_json(SAMPLES / "m17_vowel_trajectory/reference_control/result.json")["rows"]}
    probe_cases = [{"id": uid, "text": ref_rows[uid]["text"]} for uid in (short_p + long_p)]

    log("Loading Stage 10 train tokens & verifying zero leakage...", flush=True)
    with TRAIN_TOKENS_PATH.open("rb") as fh:
        tr_data = pickle.load(fh)
    train_ids = set(str(x) for x in (tr_data.get("train_ids") or []))
    held_ids = set(str(x) for x in (tr_data.get("heldout_ids") or []))
    eval_ids = {r["id"] for r in unseen_cases + probe_cases}
    if train_ids & (held_ids | eval_ids):
        raise AssertionError(f"Leakage detected: {train_ids & (held_ids | eval_ids)}")

    bap_chk = _verify_bap_descaling(tr_data, n_utts=8)
    log(f"BAP de-scaling check ({bap_chk['n_tokens_checked']} tokens): raw MAE={bap_chk['raw_bap05_mae']:.4f} -> descaled MAE={bap_chk['descaled_bap1_mae']:.4f}", flush=True)

    # Group tokens by utterance preserving phone_idx order
    by_utt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tok in tr_data["tokens"]:
        uid = str(tok["utt_id"])
        if uid in held_ids or uid in eval_ids:
            raise AssertionError(f"Leaked eval token {uid}")
        by_utt[uid].append(tok)

    utt_map = {str(u["id"]): u for u in tr_data["utterances"]}
    pros_mdl = get_en_prosody_stage10_model()

    # Build aligned training feature tables + utterance records for 5-fold CV
    X_voi_list, Y_vp_list, X_bap_list, Y_bap_list, bin_w_list = [], [], [], [], []
    X_f0_list, Y_f0_list, f0_has_v_list, f0_w_list, fold_list = [], [], [], [], []
    phones_all, bases_all, stresses_all, cats_all = [], [], [], []
    utt_records: list[dict[str, Any]] = []
    utt_spans_cv: list[tuple[int, int, str, int, int, np.ndarray]] = []
    base_fuv_by_utt: dict[str, tuple[int, int]] = {}

    global_ti = 0
    sorted_train_utts = sorted(uid for uid in by_utt if uid in utt_map)
    for ui, uid in enumerate(sorted_train_utts):
        fold = ui % 5
        u = utt_map[uid]
        toks = sorted(by_utt[uid], key=lambda t: int(t["phone_idx"]))
        ctxs = compute_phone_prosody_context(toks, is_clause_final=True)

        if pros_mdl.loaded:
            X_dur = extract_duration_features(
                ctxs, allo_map=pros_mdl.allo_map, ipa_map=pros_mdl.ipa_map, ctx_map=pros_mdl.ctx_map,
                as_map=pros_mdl.as_map, fw_map=pros_mdl.fw_map, pbg_map=pros_mdl.pbg_map,
                nbg_map=pros_mdl.nbg_map, tbg_map=pros_mdl.tbg_map,
            )
            durs_pred = np.clip(X_dur @ pros_mdl.w_dur, 20.0, 310.0)
        else:
            durs_pred = np.array([_fallback_phone_dur_ms(c) for c in ctxs], dtype=np.float64)

        Xv = extract_voicing_features(ctxs, durs_pred)
        Xf, meta = extract_c1b_f0_features(ctxs, durs_pred, pros_mdl)
        Xw, w_toks, w_pids = _word_macro_features(toks, ctxs, meta, durs_pred)

        ref_voiced = np.asarray(u["voiced"], dtype=bool)
        ref_f0_hz = np.asarray(u["f0_hz"], dtype=np.float64)
        utt_f0_med = max(50.0, float(u.get("utt_f0_med", 174.41)))
        vm_utt = ref_voiced & (ref_f0_hz > 40.0)
        f0_ref_st = np.zeros_like(ref_f0_hz)
        f0_ref_st[vm_utt] = 12.0 * np.log2(ref_f0_hz[vm_utt] / utt_f0_med)

        tok_indices_u: list[int] = []
        tok_is_voiced_u: list[bool] = []
        bounds_u: list[tuple[int, int, int]] = []
        fuv_u = 0
        nf_u = 0
        for j, (tok, c) in enumerate(zip(toks, ctxs)):
            a, b = int(tok["p_start"]), int(tok["p_end"])
            b_ipa = str(c["ipa"])
            ph = str(c["allophone"])
            cat = _phone_category(b_ipa)
            st = 3 if b_ipa not in VOWEL_IPAS else (1 if c["stress_b"] == 1 else (2 if c["stress_b"] == 2 else 0))

            vp5 = np.clip(np.asarray(tok["vp_5"], dtype=np.float64), 0.0, 1.0)
            b5_raw = np.asarray(tok["bap_5"], dtype=np.float64)
            b5_v1, valid_v = descaled_voiced_bap5(b5_raw, vp5)
            bw = np.where(valid_v, vp5, 0.0)

            X_voi_list.append(Xv[j])
            Y_vp_list.append(vp5)
            X_bap_list.append(np.r_[Xv[j], float(tok.get("f0_med_st", 0.0)) / 5.0])
            Y_bap_list.append(b5_v1)
            bin_w_list.append(bw)
            X_f0_list.append(Xf[j])
            Y_f0_list.append(np.asarray(tok["f0_st_5"], dtype=np.float64))
            has_v = bool(tok["f0_has_voiced"]) and (b_ipa not in VOICELESS_OBSTRUENTS)
            f0_has_v_list.append(has_v)
            f0_w_list.append(max(0.25, float(tok["voiced_frac"])))
            fold_list.append(fold)
            phones_all.append(ph)
            bases_all.append(b_ipa)
            stresses_all.append(st)
            cats_all.append(cat)

            if b > a:
                rv_seg = ref_voiced[a:b]
                utt_spans_cv.append((global_ti, fold, uid, a, b, rv_seg))
                nf_u += (b - a)
                if b_ipa in VOICELESS_OBSTRUENTS:
                    fuv_u += int(np.sum(rv_seg))
            tok_indices_u.append(global_ti)
            tok_is_voiced_u.append(b_ipa not in VOICELESS_OBSTRUENTS)
            bounds_u.append((a, int(tok["p_mid"]), b))
            global_ti += 1

        base_fuv_by_utt[uid] = (fuv_u, nf_u)

        # Compute word-level F0 median targets strictly from ref_f0_st inside voiced frames
        y_word = np.zeros(len(w_toks), dtype=np.float64)
        w_has_v = np.zeros(len(w_toks), dtype=bool)
        for wi_l, tlist in enumerate(w_toks):
            vals = []
            for ti_loc in tlist:
                if toks[ti_loc]["ipa"] in VOICELESS_OBSTRUENTS:
                    continue
                aa, bb = int(toks[ti_loc]["p_start"]), int(toks[ti_loc]["p_end"])
                if bb > aa:
                    vm_seg = vm_utt[aa:bb]
                    if np.any(vm_seg):
                        vals.append(f0_ref_st[aa:bb][vm_seg])
            if vals:
                y_word[wi_l] = float(np.median(np.concatenate(vals)))
                w_has_v[wi_l] = True

        utt_records.append({
            "id": uid,
            "fold": fold,
            "tok_indices": tok_indices_u,
            "tok_is_voiced": {ti_g: v_f for ti_g, v_f in zip(tok_indices_u, tok_is_voiced_u)},
            "bounds": bounds_u,
            "f0_ref_st": f0_ref_st,
            "ref_v_mask": vm_utt,
            "X_word": Xw,
            "y_word_f0": y_word,
            "word_has_v": w_has_v,
            "word_toks": [list(tl) for tl in w_toks],
            "word_pids": w_pids,
            "durs_pred": durs_pred,
        })

    # Stack training arrays
    X_voi = np.vstack(X_voi_list)
    Y_vp = np.vstack(Y_vp_list)
    X_bap = np.vstack(X_bap_list)
    Y_bap_v1 = np.stack(Y_bap_list, axis=0)
    bin_w = np.vstack(bin_w_list)
    X_f0 = np.vstack(X_f0_list)
    Y_f0_5 = np.vstack(Y_f0_list)
    f0_has_v = np.asarray(f0_has_v_list, dtype=bool)
    f0_w = np.asarray(f0_w_list, dtype=np.float64)
    folds = np.asarray(fold_list, dtype=np.int32)

    log(f"Fitting Fix 1/2/3 on {len(X_voi)} tokens across {len(utt_records)} train utts...", flush=True)
    voi_mdl, voi_cv = fit_voicing_model(
        X_voi, Y_vp, phones_all, bases_all, cats_all, folds, utt_spans_cv, base_fuv_by_utt, log=log
    )
    bap_mdl, bap_cv = fit_bap_model(
        X_bap, Y_bap_v1, bin_w, phones_all, bases_all, stresses_all, cats_all, folds, log=log
    )
    f0_mdl, f0_cv = fit_f0_model(
        X_f0, Y_f0_5, f0_has_v, f0_w, folds, utt_records, log=log
    )

    kb10 = get_en_stage10_knowledge()
    assert kb10 is not None
    ref_f0 = max(50.0, float(kb10.speaker_f0_med_hz))
    aligner = load_aligner()

    log("Evaluating atomic 3-bug fix on 8 probe sentences...", flush=True)
    eval_probes = _evaluate_split(
        probe_cases, voi_mdl=voi_mdl, bap_mdl=bap_mdl, f0_mdl=f0_mdl, kb10=kb10, ref_f0=ref_f0, aligner=aligner
    )
    log("Evaluating atomic 3-bug fix on 20 unseen acceptance sentences...", flush=True)
    eval_unseen20 = _evaluate_split(
        unseen_cases, voi_mdl=voi_mdl, bap_mdl=bap_mdl, f0_mdl=f0_mdl, kb10=kb10, ref_f0=ref_f0, aligner=aligner
    )

    result = {
        "schema": "c1b-source-fix-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "bap_descaling_check": bap_chk,
        "train_cv": {"voicing": voi_cv, "bap": bap_cv, "f0": f0_cv},
        "eval_probes_8": eval_probes,
        "eval_unseen_20": eval_unseen20,
    }
    write_json(out / "result.json", result)

    # Render concise markdown report
    lines = [
        "# C1-B Atomic 3-Bug Source Fix Offline Verification",
        "",
        f"- Elapsed: `{result['elapsed_s']}s`, 0 runtime edits, 0 NNs, 0 UTMOS22, 0 WAV dumps.",
        f"- BAP de-scaling check ({bap_chk['n_tokens_checked']} train tokens): raw MAE `{bap_chk['raw_bap05_mae']:.4f}` -> descaled `bap_scale=1.0` MAE `{bap_chk['descaled_bap1_mae']:.4f}`.",
        f"- 5-fold TRAIN CV Voicing thresholds: `{voi_cv['thresholds']}`, CV False-V `{voi_cv['cv_false_v_pct']:.2f}%`, False-UV `{voi_cv['cv_false_uv_pct']:.2f}%` (base `{voi_cv['base_false_uv_pct']:.2f}%`).",
        f"- 5-fold TRAIN CV BAP 5-bin MAE (`bap_scale=1.0`): `{bap_cv['cv_bap_mae']:.4f}`.",
        f"- 5-fold TRAIN CV F0 winner: `{f0_cv['winner']['mode']}` (lam=`{f0_cv['winner']['lam']}`), StdRatio `{f0_cv['winner']['std_ratio']:.3f}`, Corr `{f0_cv['winner']['corr']:.3f}` (per-utt `{f0_cv['winner']['per_utt_corr']:.3f}`), RMSE `{f0_cv['winner']['rmse_st']:.3f} st`, CV opt gain `{f0_cv['cv_opt_gain']:.3f}`.",
    ]

    for split_title, ev in (("8 Probe Sentences", eval_probes), ("20 Unseen Acceptance Sentences", eval_unseen20)):
        lines.extend([
            "",
            f"## {split_title}",
            "",
            "| Variant | False-V% (Speech/Vow/Son/Obs) | False-UV% | V-Err% | BAP MAE (Vow/Son/Sp) | F0 StdRatio | F0 Corr (Per-Utt) | F0 RMSE (st) | Mel-LSD (`ref_env` / `s10_env`) |",
            "|---|---|---|---|---|---:|---:|---:|---|",
        ])
        for v_name in ("baseline_src", "c1b_src", "c1b_src_cal"):
            vr = ev["variants"][v_name]
            rg = vr["regions"]
            f0 = vr["f0"]
            lines.append(
                f"| `{v_name}` | {rg['speech']['false_v_pct']:.2f} / {rg['vowels']['false_v_pct']:.2f} / {rg['sonorants']['false_v_pct']:.2f} / {rg['obstruents']['false_v_pct']:.2f} | "
                f"{rg['speech']['false_uv_pct']:.2f}% | {rg['speech']['v_err_pct']:.2f}% | "
                f"{rg['vowels']['bap_mae_all']:.3f} / {rg['sonorants']['bap_mae_all']:.3f} / {rg['speech']['bap_mae_all']:.3f} | "
                f"{f0['std_ratio']:.3f} | {f0['corr']:.3f} ({f0['per_utt_corr']:.3f}) | {f0['rmse_st']:.3f} | "
                f"{vr['mel_lsd_ref_env']:.3f} / {vr['mel_lsd_s10_env']:.3f} |"
            )
        lines.extend([
            "",
            f"### Gate Verdicts ({split_title})",
            "",
            "| Variant | Overall | False-V ≤7% | ΔFalse-UV ≤+1pp | BAP Vow Drop ≥25% | BAP Son Drop ≥25% | F0 StdRatio [0.8,1.2] | F0 Corr ≥0.45 | F0 RMSE ≤4.50 st |",
            "|---|---|---|---|---|---|---|---|---|",
        ])
        for v_name in ("c1b_src", "c1b_src_cal"):
            g = ev["gates"][v_name]
            c = g["checks"]
            def _cell(k: str, fmt: str) -> str:
                tag = "PASS" if c[k]["pass"] else "FAIL"
                return f"{tag} ({format(c[k]['value'], fmt)})"
            lines.append(
                f"| `{v_name}` | **{'PASS' if g['all_pass'] else 'FAIL'}** | "
                f"{_cell('false_v', '.2f')}% | {_cell('delta_false_uv', '+.2f')}pp | "
                f"{_cell('bap_vowel_drop', '.1f')}% | {_cell('bap_sonorant_drop', '.1f')}% | "
                f"{_cell('f0_std_ratio', '.3f')} | {_cell('f0_corr', '.3f')} | {_cell('f0_rmse', '.3f')} |"
            )

    (out / "result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"Saved C1-B verification results to {out} in {result['elapsed_s']}s", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.out)


if __name__ == "__main__":
    main()
