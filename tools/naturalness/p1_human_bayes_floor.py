"""P1: Human-vs-Human Same-Speaker Repeated-Reading Bayes Floor Calibration.

Strictly offline, zero neural networks, zero UTMOS22, zero WAV dumps, zero acoustic DTW
for clock alignment, and zero edits to runtime code.

Protocol:
  1. Discover all LJSpeech-1.1 normalized prompts (>=3 words) with >=2 independent takes
     (8 kHz peak normalized cross-correlation < 0.80) and identical ``plan_en_v2`` IPA.
  2. Annotate train overlap strictly against ``en_stage10_train_tokens.pkl`` ``train_ids``.
  3. On each pair (A, B), evaluate symmetrically in both phone-alignment clock directions
     (``put_on_clock`` ONLY, never acoustic DTW) on the shared covered speech mask:
       - Human B_on_A vs A  and  Human A_on_B vs B  -> pooled MSE(A, B)
       - Theoretical conditional-mean Bayes floor:  RMSE_Bayes = sqrt(MSE(A, B) / 2)
       - Stage 10 ``s10_refclock`` vs A, B
       - Frozen ``C2-Text`` (``c2_text_mlpg_3state``) vs A, B
  4. Average pairs within each prompt (equal weight per prompt) and compute prompt-level
     paired bootstrap 95% CIs (B = 10,000, seed = 2026).
  5. Stop Rule: proceed to a single ``purity_ok`` C2-Text ablation ONLY if the 95% lower
     bound of ``(RMSE_c2 - RMSE_Bayes)`` exceeds ``1.0 dB`` on both ``unseen_neither_in_train``
     and ``all_independent`` (with >=5 unseen prompts). Otherwise freeze monolingual English
     and pivot to C5.

Run (offline evaluation env):
    PYTHONPATH = D:\\ZaWu\\PyBotTTS\\PyBot-TTS;D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-eval-site;D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-ruler-site
    D:\\Anaconda\\python.exe -X utf8 -B -m tools.naturalness.p1_human_bayes_floor
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import combinations
import math
from pathlib import Path
import pickle
import re
import time
from typing import Any, Sequence

import numpy as np
from scipy.signal import correlate, resample_poly

from exp_20_pybot_larynx import EXP_DIR, N_CEP, SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_lj_natural_repeats import lsd
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.crossling.en_prosody_stage10 import predict_en_prosody_stage10
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import (
    build_en_stage10_control,
    get_en_stage10_knowledge,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl, log_env_to_cep

from .b2b_env10 import build_phone_segments
from .c1a_error_attribution import (
    SUBEVENT_NAMES,
    build_physical_subevent_masks,
    compute_subevent_breakdown,
    decompose_env_mse,
    mel_lsd_in_memory,
)
from .c2_text_mlpg import (
    TARGETS_PATH,
    fit_c2_models,
    synthesize_c2_log_envs_for_spans,
)
from .m14_probe import _time_map, put_on_clock, seed_for
from .m14_ruler import decode, level_match
from .m15_lj import align, analyze, load_aligner, speech_file
from .m15_lj_data import TOKENS, write_json
from .m15_lj_model import base_control, render
from .ruler_r1_data import SAMPLES

OUT = SAMPLES / "p1_human_bayes_floor"
LJ_METADATA = EXP_DIR / "crossling_data/ljspeech_raw/LJSpeech-1.1/metadata.csv"

MIN_WORDS = 3
MAX_CORR_8K = 0.80
N_BOOT = 10_000
BOOT_SEED = 2026
HEADROOM_GATE_DB = 1.0
MIN_UNSEEN_PROMPTS = 5

HEADROOM_VERDICT_PASS = "HEADROOM_VERIFIED_RUN_PURITY_ABLATION"
HEADROOM_VERDICT_FREEZE = "AT_FLOOR_OR_INSUFFICIENT_HEADROOM_FREEZE_MONOLINGUAL_PIVOT_C5"


@dataclass
class RecordingEvalCache:
    uid: str
    text: str
    words: str
    in_train: bool
    ref: LarynxControl
    ref_spans: np.ndarray
    mel_ref: np.ndarray
    phones: list[dict[str, Any]]
    speech_mask: np.ndarray
    subevent_masks: dict[str, np.ndarray]
    clk: LarynxControl
    s10_env: np.ndarray
    c2_env: np.ndarray
    s10_refclock_lsd: float
    c2_refclock_lsd: float
    base_text_lsd: float
    c2_text_lsd: float


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 5 or float(np.std(a)) <= 1e-12 or float(np.std(b)) <= 1e-12:
        return None
    val = float(np.corrcoef(a, b)[0, 1])
    return val if math.isfinite(val) else None


def _normalize_words(text: str) -> str:
    return " ".join(re.findall("[a-z]+", text.casefold()))


def _is_warren_title(words: str) -> bool:
    return ("warren commission" in words) or ("assassination of president kennedy" in words)


def _s10_plans_from_segments(s10_segs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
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


def discover_repeat_pairs(
    *,
    metadata_path: Path = LJ_METADATA,
    tokens_path: Path = TOKENS,
    min_words: int = MIN_WORDS,
    max_corr_8k: float = MAX_CORR_8K,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Discover independent same-sentence LJSpeech repeat pairs and train overlap flags."""
    with tokens_path.open("rb") as fh:
        tr_data = pickle.load(fh)
    train_ids = {str(u) for u in tr_data["train_ids"]}

    groups: dict[str, list[str]] = defaultdict(list)
    transcripts: dict[str, str] = {}
    trained_texts: set[str] = set()

    for line in metadata_path.read_text(encoding="utf-8").splitlines():
        parts = line.split("|")
        if len(parts) < 3:
            continue
        uid, orig, norm = parts[0], parts[1], parts[2]
        txt = norm or orig
        words = _normalize_words(txt)
        if uid in train_ids and words:
            trained_texts.add(words)
        if len(words.split()) >= min_words:
            groups[words].append(uid)
            transcripts[uid] = txt

    eligible_groups = {w: ids for w, ids in sorted(groups.items()) if len(ids) >= 2}
    kept_pairs: list[dict[str, Any]] = []
    corr_rejected = 0
    phone_rejected = 0
    eligible_pairs = 0

    for words, ids in eligible_groups.items():
        sigs: dict[str, np.ndarray] = {}
        phone_seqs: dict[str, list[str]] = {}
        for uid in ids:
            wav = decode(speech_file(uid))
            trimmed = _rms_norm(_active_slice(wav, None, None))
            down = resample_poly(trimmed, 1, 3)
            norm_val = float(np.linalg.norm(down))
            sigs[uid] = down / max(norm_val, 1e-12)
            phone_seqs[uid] = [p["ipa"] for p in plan_en_v2(transcripts[uid])["phones"]]

        for a, b in combinations(ids, 2):
            eligible_pairs += 1
            corr = float(np.max(np.abs(correlate(sigs[a], sigs[b], method="fft"))))
            if corr >= max_corr_8k:
                corr_rejected += 1
                continue
            if phone_seqs[a] != phone_seqs[b]:
                phone_rejected += 1
                continue
            neither = (a not in train_ids) and (b not in train_ids)
            kept_pairs.append({
                "a": a,
                "b": b,
                "words": words,
                "text_a": transcripts[a],
                "text_b": transcripts[b],
                "n_words": len(words.split()),
                "n_phones": len(phone_seqs[a]),
                "peak_corr_8k": corr,
                "a_in_train": a in train_ids,
                "b_in_train": b in train_ids,
                "neither_in_train": neither,
                "any_in_train": not neither,
                "prompt_text_in_train": words in trained_texts,
                "is_warren_title": _is_warren_title(words),
            })

    stats = {
        "eligible_prompts": len(eligible_groups),
        "eligible_pairs": eligible_pairs,
        "kept_prompts": len({r["words"] for r in kept_pairs}),
        "kept_pairs": len(kept_pairs),
        "unique_recordings": len({u for r in kept_pairs for u in (r["a"], r["b"])}),
        "corr_rejected_pairs": corr_rejected,
        "phone_mismatch_rejected_pairs": phone_rejected,
        "unseen_prompts": len({r["words"] for r in kept_pairs if r["neither_in_train"]}),
        "unseen_pairs": sum(1 for r in kept_pairs if r["neither_in_train"]),
    }
    return kept_pairs, stats


def build_recording_cache(
    uid_info: dict[str, tuple[str, str, bool]],
    *,
    bundle: Any,
    kb10: Any,
    ref_f0: float,
    aligner: Any,
    log=print,
) -> dict[str, RecordingEvalCache]:
    """Analyze each repeat recording once and precompute s10_refclock, C2-Text, and Mel-LSD."""
    cache: dict[str, RecordingEvalCache] = {}
    sorted_uids = sorted(uid_info)
    for idx, uid in enumerate(sorted_uids, start=1):
        text, words, in_train = uid_info[uid]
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
        s10_plans = _s10_plans_from_segments(s10_segs)
        s10_ctrl, _ = build_en_stage10_control(
            s10_plans,
            clk.f0_hz,
            clk.voiced,
            kb10,
            taper_vec=None,
            contrast_bell_peak=0.0,
            gv_strength=0.0,
            gain_scale=0.14,
            gain_db_frames=None,
        )
        s10_cep64 = log_env_to_cep(s10_ctrl.log_env, n_cep=N_CEP)
        rc_envs, _ = synthesize_c2_log_envs_for_spans(pros_phones, ref_spans, s10_cep64, n_fr, bundle)
        c2_rc_env = rc_envs["c2_text_mlpg_3state"]

        c_s10 = clk.copy()
        c_s10.log_env = s10_ctrl.log_env
        s10_rc_lsd = mel_lsd_in_memory(mel_ref, render(c_s10, seed, subharm))

        c_c2 = clk.copy()
        c_c2.log_env = c2_rc_env
        c2_rc_lsd = mel_lsd_in_memory(mel_ref, render(c_c2, seed, subharm))

        # Pure text-only end-to-end Mel-LSD vs human recording
        base_cep64 = log_env_to_cep(base.log_env, n_cep=N_CEP)
        tx_envs, _ = synthesize_c2_log_envs_for_spans(pros_phones, spans, base_cep64, len(base.voiced), bundle)
        base_tx_lsd = mel_lsd_in_memory(mel_ref, render(base, seed, subharm))
        c_tx_c2 = base.copy()
        c_tx_c2.log_env = tx_envs["c2_text_mlpg_3state"]
        c2_tx_lsd = mel_lsd_in_memory(mel_ref, render(c_tx_c2, seed, subharm))

        cache[uid] = RecordingEvalCache(
            uid=uid,
            text=text,
            words=words,
            in_train=in_train,
            ref=ref,
            ref_spans=ref_spans,
            mel_ref=mel_ref,
            phones=phones,
            speech_mask=speech_mask,
            subevent_masks=subevent_masks,
            clk=clk,
            s10_env=s10_ctrl.log_env,
            c2_env=c2_rc_env,
            s10_refclock_lsd=s10_rc_lsd,
            c2_refclock_lsd=c2_rc_lsd,
            base_text_lsd=base_tx_lsd,
            c2_text_lsd=c2_tx_lsd,
        )
        if idx % 10 == 0 or idx == len(sorted_uids):
            log(f"[P1] Analyzed {idx}/{len(sorted_uids)} recordings...", flush=True)
    return cache


def _extract_env_mses(
    pred_env: np.ndarray,
    ref_env: np.ndarray,
    eval_mask: np.ndarray,
    spans: np.ndarray,
    eval_submasks: dict[str, np.ndarray],
) -> dict[str, Any]:
    dec = decompose_env_mse(pred_env, ref_env, eval_mask, spans)
    sub_bd = compute_subevent_breakdown(pred_env, ref_env, eval_mask, eval_submasks)
    sub_mse: dict[str, float | None] = {}
    for s_name in SUBEVENT_NAMES:
        nf = int(sub_bd[s_name]["n_frames"])
        sub_mse[s_name] = float(sub_bd[s_name]["env_rmse_db"] ** 2) if nf > 0 else None

    return {
        "total_mse": float(dec["total_mse"]),
        "env_no_utt_dc_mse": float(dec["total_mse"] - dec["level_split"]["utt_dc_mse"]),
        "level_mse": float(dec["level_mse"]),
        "shape_mse": float(dec["shape_mse"]),
        "utt_dc_mse": float(dec["level_split"]["utt_dc_mse"]),
        "phone_mean_mse": float(dec["level_split"]["phone_mean_mse"]),
        "intra_phone_mse": float(dec["level_split"]["intra_phone_mse"]),
        "cep1_9_mse": float(dec["shape_split"]["cep1_9_mse"]),
        "cep10_23_mse": float(dec["shape_split"]["cep10_23_mse"]),
        "cep1_23_mse": float(dec["shape_split"]["cep1_9_mse"] + dec["shape_split"]["cep10_23_mse"]),
        "cep24_63_mse": float(dec["shape_split"]["cep24_63_mse"]),
        "cep64_plus_mse": float(dec["shape_split"]["cep64_plus_mse"]),
        "subevents_mse": sub_mse,
    }


def _compute_f0_pair_metrics(
    pred_f0: np.ndarray,
    pred_voiced: np.ndarray,
    ref_f0: np.ndarray,
    ref_voiced: np.ndarray,
    eval_mask: np.ndarray,
) -> dict[str, float | int | None]:
    m = (
        np.asarray(eval_mask, dtype=bool)
        & np.asarray(pred_voiced, dtype=bool)
        & np.asarray(ref_voiced, dtype=bool)
        & (np.asarray(pred_f0, dtype=np.float64) > 40.0)
        & (np.asarray(ref_f0, dtype=np.float64) > 40.0)
    )
    n_f0 = int(np.sum(m))
    if n_f0 < 5:
        return {
            "n_frames": n_f0,
            "mse_st2": None,
            "centered_mse_st2": None,
            "corr": None,
            "std_ratio_pred_over_ref": None,
            "abs_log_std_ratio": None,
        }
    st_p = 12.0 * np.log2(np.asarray(pred_f0, dtype=np.float64)[m])
    st_r = 12.0 * np.log2(np.asarray(ref_f0, dtype=np.float64)[m])
    diff = st_p - st_r
    diff_c = (st_p - float(np.mean(st_p))) - (st_r - float(np.mean(st_r)))
    std_p = float(np.std(st_p))
    std_r = float(np.std(st_r))
    std_ratio = (std_p / std_r) if std_r > 1e-8 else None
    abs_log_sr = abs(math.log(std_ratio)) if (std_ratio is not None and std_ratio > 1e-8) else None
    return {
        "n_frames": n_f0,
        "mse_st2": float(np.mean(diff * diff)),
        "centered_mse_st2": float(np.mean(diff_c * diff_c)),
        "corr": _safe_corr(st_p, st_r),
        "std_ratio_pred_over_ref": std_ratio,
        "abs_log_std_ratio": abs_log_sr,
    }


def evaluate_clock_direction(
    rec_ref: LarynxControl,
    rec_spans: np.ndarray,
    rec_speech_mask: np.ndarray,
    rec_subevent_masks: dict[str, np.ndarray],
    rec_s10_env: np.ndarray,
    rec_c2_env: np.ndarray,
    rec_clk_f0: np.ndarray,
    rec_clk_voiced: np.ndarray,
    don_ref: LarynxControl,
    don_spans: np.ndarray,
) -> dict[str, Any]:
    """Evaluate human donor, s10_refclock, and c2_text on receiver's phone clock ONLY."""
    don_on_rec = put_on_clock(don_ref, don_spans, rec_ref, rec_spans)
    _, covered = _time_map(len(rec_ref.voiced), len(don_ref.voiced), rec_spans, don_spans)
    eval_mask = np.asarray(rec_speech_mask, dtype=bool) & np.asarray(covered, dtype=bool)
    n_speech = int(np.sum(rec_speech_mask))
    n_eval = int(np.sum(eval_mask))
    if n_eval == 0:
        raise ValueError("Shared covered speech_mask is empty after phone-clock mapping")

    eval_submasks = {s: (np.asarray(m, dtype=bool) & eval_mask) for s, m in rec_subevent_masks.items()}

    return {
        "n_speech_frames": n_speech,
        "n_eval_frames": n_eval,
        "covered_frac": float(n_eval) / max(1, n_speech),
        "human": _extract_env_mses(don_on_rec.log_env, rec_ref.log_env, eval_mask, rec_spans, eval_submasks),
        "s10": _extract_env_mses(rec_s10_env, rec_ref.log_env, eval_mask, rec_spans, eval_submasks),
        "c2": _extract_env_mses(rec_c2_env, rec_ref.log_env, eval_mask, rec_spans, eval_submasks),
        "s10_vs_other": _extract_env_mses(rec_s10_env, don_on_rec.log_env, eval_mask, rec_spans, eval_submasks),
        "c2_vs_other": _extract_env_mses(rec_c2_env, don_on_rec.log_env, eval_mask, rec_spans, eval_submasks),
        "f0_human": _compute_f0_pair_metrics(don_on_rec.f0_hz, don_on_rec.voiced, rec_ref.f0_hz, rec_ref.voiced, eval_mask),
        "f0_s10": _compute_f0_pair_metrics(rec_clk_f0, rec_clk_voiced, rec_ref.f0_hz, rec_ref.voiced, eval_mask),
    }


def _avg_opt(values: Sequence[float | None]) -> float | None:
    valid = [float(v) for v in values if v is not None]
    return (sum(valid) / len(valid)) if valid else None


def _sym_avg_mses(d1: dict[str, Any], d2: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d1.items():
        if k == "subevents_mse":
            out[k] = {
                s_name: _avg_opt((d1["subevents_mse"][s_name], d2["subevents_mse"][s_name]))
                for s_name in SUBEVENT_NAMES
            }
        else:
            out[k] = 0.5 * (float(v) + float(d2[k]))
    return out


def evaluate_pair(pair_meta: dict[str, Any], rec_a: RecordingEvalCache, rec_b: RecordingEvalCache) -> dict[str, Any]:
    """Symmetrically evaluate repeat pair (A, B) on both A's and B's phone clocks."""
    dir_b_on_a = evaluate_clock_direction(
        rec_a.ref,
        rec_a.ref_spans,
        rec_a.speech_mask,
        rec_a.subevent_masks,
        rec_a.s10_env,
        rec_a.c2_env,
        rec_a.clk.f0_hz,
        rec_a.clk.voiced,
        rec_b.ref,
        rec_b.ref_spans,
    )
    dir_a_on_b = evaluate_clock_direction(
        rec_b.ref,
        rec_b.ref_spans,
        rec_b.speech_mask,
        rec_b.subevent_masks,
        rec_b.s10_env,
        rec_b.c2_env,
        rec_b.clk.f0_hz,
        rec_b.clk.voiced,
        rec_a.ref,
        rec_a.ref_spans,
    )

    hh_mel_lsd = float(lsd(rec_a.mel_ref, rec_b.mel_ref))
    return {
        **pair_meta,
        "covered_frac_min": min(dir_b_on_a["covered_frac"], dir_a_on_b["covered_frac"]),
        "covered_frac_mean": 0.5 * (dir_b_on_a["covered_frac"] + dir_a_on_b["covered_frac"]),
        "human": _sym_avg_mses(dir_b_on_a["human"], dir_a_on_b["human"]),
        "s10": _sym_avg_mses(dir_b_on_a["s10"], dir_a_on_b["s10"]),
        "c2": _sym_avg_mses(dir_b_on_a["c2"], dir_a_on_b["c2"]),
        "s10_vs_other": _sym_avg_mses(dir_b_on_a["s10_vs_other"], dir_a_on_b["s10_vs_other"]),
        "c2_vs_other": _sym_avg_mses(dir_b_on_a["c2_vs_other"], dir_a_on_b["c2_vs_other"]),
        "f0": {
            "hh_mse_st2": _avg_opt((dir_b_on_a["f0_human"]["mse_st2"], dir_a_on_b["f0_human"]["mse_st2"])),
            "hh_centered_mse_st2": _avg_opt((dir_b_on_a["f0_human"]["centered_mse_st2"], dir_a_on_b["f0_human"]["centered_mse_st2"])),
            "hh_corr": _avg_opt((dir_b_on_a["f0_human"]["corr"], dir_a_on_b["f0_human"]["corr"])),
            "hh_std_ratio_b_over_a": dir_b_on_a["f0_human"]["std_ratio_pred_over_ref"],
            "hh_std_ratio_a_over_b": dir_a_on_b["f0_human"]["std_ratio_pred_over_ref"],
            "hh_abs_log_std_ratio": _avg_opt((dir_b_on_a["f0_human"]["abs_log_std_ratio"], dir_a_on_b["f0_human"]["abs_log_std_ratio"])),
            "s10_mse_st2": _avg_opt((dir_b_on_a["f0_s10"]["mse_st2"], dir_a_on_b["f0_s10"]["mse_st2"])),
            "s10_centered_mse_st2": _avg_opt((dir_b_on_a["f0_s10"]["centered_mse_st2"], dir_a_on_b["f0_s10"]["centered_mse_st2"])),
            "s10_corr": _avg_opt((dir_b_on_a["f0_s10"]["corr"], dir_a_on_b["f0_s10"]["corr"])),
            "s10_std_ratio": _avg_opt((dir_b_on_a["f0_s10"]["std_ratio_pred_over_ref"], dir_a_on_b["f0_s10"]["std_ratio_pred_over_ref"])),
        },
        "mel_lsd_db": {
            "human_a_vs_b": hh_mel_lsd,
            "s10_refclock": 0.5 * (rec_a.s10_refclock_lsd + rec_b.s10_refclock_lsd),
            "c2_refclock": 0.5 * (rec_a.c2_refclock_lsd + rec_b.c2_refclock_lsd),
            "baseline_text": 0.5 * (rec_a.base_text_lsd + rec_b.base_text_lsd),
            "c2_text": 0.5 * (rec_a.c2_text_lsd + rec_b.c2_text_lsd),
        },
    }


def _bootstrap_rmse_comparison(
    hh_mse: np.ndarray,
    s10_mse: np.ndarray,
    c2_mse: np.ndarray,
    idx: np.ndarray,
) -> dict[str, Any]:
    """Compute point estimates and prompt-paired bootstrap 95% CIs using exact sqrt(MSE/2)."""
    hh_m = float(np.mean(hh_mse))
    s10_m = float(np.mean(s10_mse))
    c2_m = float(np.mean(c2_mse))

    hh_rmse = math.sqrt(max(0.0, hh_m))
    bayes_rmse = math.sqrt(max(0.0, hh_m) / 2.0)
    s10_rmse = math.sqrt(max(0.0, s10_m))
    c2_rmse = math.sqrt(max(0.0, c2_m))
    gap_s10 = s10_rmse - bayes_rmse
    gap_c2 = c2_rmse - bayes_rmse
    gain_c2_over_s10 = s10_rmse - c2_rmse

    b_hh = np.sqrt(np.maximum(0.0, np.mean(hh_mse[idx], axis=1)))
    b_bayes = np.sqrt(np.maximum(0.0, np.mean(hh_mse[idx], axis=1)) / 2.0)
    b_s10 = np.sqrt(np.maximum(0.0, np.mean(s10_mse[idx], axis=1)))
    b_c2 = np.sqrt(np.maximum(0.0, np.mean(c2_mse[idx], axis=1)))
    b_gap_s10 = b_s10 - b_bayes
    b_gap_c2 = b_c2 - b_bayes
    b_gain_c2 = b_s10 - b_c2

    def _ci(arr: np.ndarray) -> dict[str, float]:
        return {
            "ci95_lo": float(np.percentile(arr, 2.5)),
            "ci95_hi": float(np.percentile(arr, 97.5)),
        }

    return {
        "hh_rmse": hh_rmse,
        "hh_rmse_ci95": _ci(b_hh),
        "bayes_floor_rmse": bayes_rmse,
        "bayes_floor_ci95": _ci(b_bayes),
        "s10_rmse": s10_rmse,
        "s10_rmse_ci95": _ci(b_s10),
        "c2_rmse": c2_rmse,
        "c2_rmse_ci95": _ci(b_c2),
        "gap_s10_vs_bayes": {"mean": gap_s10, **_ci(b_gap_s10)},
        "gap_c2_vs_bayes": {"mean": gap_c2, **_ci(b_gap_c2)},
        "c2_gain_over_s10": {"mean": gain_c2_over_s10, **_ci(b_gain_c2)},
    }


def _prompt_level_rows(pair_records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    by_prompt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in pair_records:
        by_prompt[str(r["words"])].append(r)

    prompt_rows: list[dict[str, Any]] = []
    for words in sorted(by_prompt):
        rows = by_prompt[words]

        def _avg_arm(arm: str) -> dict[str, Any]:
            res: dict[str, Any] = {}
            for k in (
                "total_mse",
                "env_no_utt_dc_mse",
                "level_mse",
                "shape_mse",
                "utt_dc_mse",
                "phone_mean_mse",
                "intra_phone_mse",
                "cep1_9_mse",
                "cep10_23_mse",
                "cep1_23_mse",
                "cep24_63_mse",
                "cep64_plus_mse",
            ):
                res[k] = float(np.mean([r[arm][k] for r in rows]))
            res["subevents_mse"] = {
                s_name: _avg_opt([r[arm]["subevents_mse"][s_name] for r in rows])
                for s_name in SUBEVENT_NAMES
            }
            return res

        hh_arm = _avg_arm("human")
        s10_arm = _avg_arm("s10")
        c2_arm = _avg_arm("c2")
        s10_other = _avg_arm("s10_vs_other")
        c2_other = _avg_arm("c2_vs_other")

        f0_keys = (
            "hh_mse_st2",
            "hh_centered_mse_st2",
            "hh_corr",
            "hh_std_ratio_b_over_a",
            "hh_std_ratio_a_over_b",
            "hh_abs_log_std_ratio",
            "s10_mse_st2",
            "s10_centered_mse_st2",
            "s10_corr",
            "s10_std_ratio",
        )
        f0_avg = {fk: _avg_opt([r["f0"][fk] for r in rows]) for fk in f0_keys}

        lsd_avg = {
            lk: float(np.mean([r["mel_lsd_db"][lk] for r in rows]))
            for lk in ("human_a_vs_b", "s10_refclock", "c2_refclock", "baseline_text", "c2_text")
        }

        prompt_rows.append({
            "words": words,
            "n_pairs": len(rows),
            "n_words": int(rows[0]["n_words"]),
            "n_phones": int(rows[0]["n_phones"]),
            "any_in_train": any(bool(r["any_in_train"]) for r in rows),
            "all_unseen": all(bool(r["neither_in_train"]) for r in rows),
            "prompt_text_in_train": bool(rows[0]["prompt_text_in_train"]),
            "is_warren_title": bool(rows[0]["is_warren_title"]),
            "covered_frac_min": min(float(r["covered_frac_min"]) for r in rows),
            "human": hh_arm,
            "s10": s10_arm,
            "c2": c2_arm,
            "s10_vs_other": s10_other,
            "c2_vs_other": c2_other,
            "f0": f0_avg,
            "mel_lsd_db": lsd_avg,
            "summary_db": {
                "hh_env_rmse": math.sqrt(hh_arm["total_mse"]),
                "bayes_env_rmse": math.sqrt(hh_arm["total_mse"] / 2.0),
                "s10_env_rmse": math.sqrt(s10_arm["total_mse"]),
                "c2_env_rmse": math.sqrt(c2_arm["total_mse"]),
                "gap_c2_env_db": math.sqrt(c2_arm["total_mse"]) - math.sqrt(hh_arm["total_mse"] / 2.0),
                "bayes_lvl_rmse": math.sqrt(hh_arm["level_mse"] / 2.0),
                "c2_lvl_rmse": math.sqrt(c2_arm["level_mse"]),
                "bayes_shp_rmse": math.sqrt(hh_arm["shape_mse"] / 2.0),
                "c2_shp_rmse": math.sqrt(c2_arm["shape_mse"]),
                "hh_mel_lsd": lsd_avg["human_a_vs_b"],
                "c2_mel_lsd": lsd_avg["c2_refclock"],
            },
        })
    return prompt_rows


def summarize_prompt_subset(
    pair_records: Sequence[dict[str, Any]],
    *,
    n_boot: int = N_BOOT,
    boot_seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Aggregate pairs with equal weight per prompt and run paired prompt-level bootstrap."""
    prompt_rows = _prompt_level_rows(pair_records)
    p_cnt = len(prompt_rows)
    if p_cnt == 0:
        return {"n_prompts": 0, "n_pairs": 0}

    rng = np.random.default_rng(boot_seed)
    boot_idx = rng.integers(0, p_cnt, size=(n_boot, p_cnt))

    metrics: dict[str, Any] = {}
    for label, key in (
        ("env", "total_mse"),
        ("env_no_utt_dc", "env_no_utt_dc_mse"),
        ("level", "level_mse"),
        ("shape", "shape_mse"),
        ("utt_dc", "utt_dc_mse"),
        ("phone_mean", "phone_mean_mse"),
        ("intra_phone", "intra_phone_mse"),
        ("cep1_23", "cep1_23_mse"),
        ("cep24_63", "cep24_63_mse"),
    ):
        hh_arr = np.asarray([pr["human"][key] for pr in prompt_rows], dtype=np.float64)
        s10_arr = np.asarray([pr["s10"][key] for pr in prompt_rows], dtype=np.float64)
        c2_arr = np.asarray([pr["c2"][key] for pr in prompt_rows], dtype=np.float64)
        metrics[label] = _bootstrap_rmse_comparison(hh_arr, s10_arr, c2_arr, boot_idx)

    # Cross-take consistency check (s10/c2 vs the other human take)
    cross_take = {
        "s10_vs_other_env_rmse": math.sqrt(float(np.mean([pr["s10_vs_other"]["total_mse"] for pr in prompt_rows]))),
        "c2_vs_other_env_rmse": math.sqrt(float(np.mean([pr["c2_vs_other"]["total_mse"] for pr in prompt_rows]))),
    }

    # Sub-events (over prompts where all 3 arms have valid frames in that subevent)
    subevents: dict[str, Any] = {}
    for s_name in SUBEVENT_NAMES:
        valid_prs = [
            pr for pr in prompt_rows
            if pr["human"]["subevents_mse"][s_name] is not None
            and pr["s10"]["subevents_mse"][s_name] is not None
            and pr["c2"]["subevents_mse"][s_name] is not None
        ]
        if not valid_prs:
            subevents[s_name] = {"n_prompts": 0}
            continue
        sub_idx = rng.integers(0, len(valid_prs), size=(n_boot, len(valid_prs)))
        hh_s = np.asarray([pr["human"]["subevents_mse"][s_name] for pr in valid_prs], dtype=np.float64)
        s10_s = np.asarray([pr["s10"]["subevents_mse"][s_name] for pr in valid_prs], dtype=np.float64)
        c2_s = np.asarray([pr["c2"]["subevents_mse"][s_name] for pr in valid_prs], dtype=np.float64)
        subevents[s_name] = {
            "n_prompts": len(valid_prs),
            **_bootstrap_rmse_comparison(hh_s, s10_s, c2_s, sub_idx),
        }

    # F0 summary
    f0_hh_prs = [pr for pr in prompt_rows if pr["f0"]["hh_mse_st2"] is not None]
    f0_s10_prs = [pr for pr in prompt_rows if pr["f0"]["s10_mse_st2"] is not None]
    f0_both_prs = [pr for pr in prompt_rows if pr["f0"]["hh_mse_st2"] is not None and pr["f0"]["s10_mse_st2"] is not None]
    f0_summary: dict[str, Any] = {"n_prompts_hh": len(f0_hh_prs), "n_prompts_s10": len(f0_s10_prs)}
    if f0_both_prs:
        f0_idx = rng.integers(0, len(f0_both_prs), size=(n_boot, len(f0_both_prs)))
        hh_f0_m = np.asarray([pr["f0"]["hh_mse_st2"] for pr in f0_both_prs], dtype=np.float64)
        s10_f0_m = np.asarray([pr["f0"]["s10_mse_st2"] for pr in f0_both_prs], dtype=np.float64)
        f0_cmp = _bootstrap_rmse_comparison(hh_f0_m, s10_f0_m, s10_f0_m, f0_idx)
        hh_c_m = np.asarray([pr["f0"]["hh_centered_mse_st2"] for pr in f0_both_prs], dtype=np.float64)
        s10_c_m = np.asarray([pr["f0"]["s10_centered_mse_st2"] for pr in f0_both_prs], dtype=np.float64)
        f0_summary.update({
            "hh_rmse_st": f0_cmp["hh_rmse"],
            "bayes_floor_rmse_st": f0_cmp["bayes_floor_rmse"],
            "bayes_floor_ci95": f0_cmp["bayes_floor_ci95"],
            "s10_rmse_st": f0_cmp["s10_rmse"],
            "s10_rmse_ci95": f0_cmp["s10_rmse_ci95"],
            "gap_s10_vs_bayes_st": f0_cmp["gap_s10_vs_bayes"],
            "hh_centered_rmse_st": math.sqrt(float(np.mean(hh_c_m))),
            "bayes_centered_rmse_st": math.sqrt(float(np.mean(hh_c_m)) / 2.0),
            "s10_centered_rmse_st": math.sqrt(float(np.mean(s10_c_m))),
            "hh_corr_mean": _avg_opt([pr["f0"]["hh_corr"] for pr in f0_both_prs]),
            "s10_corr_mean": _avg_opt([pr["f0"]["s10_corr"] for pr in f0_both_prs]),
            "hh_abs_log_std_ratio_mean": _avg_opt([pr["f0"]["hh_abs_log_std_ratio"] for pr in f0_both_prs]),
            "s10_std_ratio_mean": _avg_opt([pr["f0"]["s10_std_ratio"] for pr in f0_both_prs]),
        })

    # DTW Mel-LSD (note: DTW is nonlinear, so NO / sqrt(2) transformation applied)
    lsd_summary: dict[str, Any] = {}
    for lk in ("human_a_vs_b", "s10_refclock", "c2_refclock", "baseline_text", "c2_text"):
        arr = np.asarray([pr["mel_lsd_db"][lk] for pr in prompt_rows], dtype=np.float64)
        b_arr = np.mean(arr[boot_idx], axis=1)
        lsd_summary[lk] = {
            "mean": float(np.mean(arr)),
            "ci95_lo": float(np.percentile(b_arr, 2.5)),
            "ci95_hi": float(np.percentile(b_arr, 97.5)),
        }

    return {
        "n_prompts": p_cnt,
        "n_pairs": len(pair_records),
        "covered_frac_min": min(float(pr["covered_frac_min"]) for pr in prompt_rows),
        "metrics": metrics,
        "cross_take": cross_take,
        "subevents": subevents,
        "f0": f0_summary,
        "mel_lsd_db": lsd_summary,
        "prompts": prompt_rows,
    }


def apply_stop_rule(subsets: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Apply Codex-audited P1 stop rule strictly from unseen & all prompt bootstrap CIs."""
    unseen = subsets.get("unseen_neither_in_train", {})
    all_sub = subsets.get("all_independent", {})

    n_unseen = int(unseen.get("n_prompts", 0))
    unseen_gap = unseen.get("metrics", {}).get("env", {}).get("gap_c2_vs_bayes", {})
    all_gap = all_sub.get("metrics", {}).get("env", {}).get("gap_c2_vs_bayes", {})

    unseen_lo = float(unseen_gap.get("ci95_lo", float("-inf")))
    all_lo = float(all_gap.get("ci95_lo", float("-inf")))

    passes = bool(
        n_unseen >= MIN_UNSEEN_PROMPTS
        and unseen_lo > HEADROOM_GATE_DB
        and all_lo > HEADROOM_GATE_DB
    )
    verdict = HEADROOM_VERDICT_PASS if passes else HEADROOM_VERDICT_FREEZE
    return {
        "verdict": verdict,
        "passes_headroom_gate": passes,
        "gate_threshold_db": HEADROOM_GATE_DB,
        "min_unseen_prompts": MIN_UNSEEN_PROMPTS,
        "unseen_n_prompts": n_unseen,
        "unseen_gap_c2_env_db": unseen_gap,
        "all_gap_c2_env_db": all_gap,
    }


def _render_markdown(result: dict[str, Any]) -> str:
    st = result["discovery"]
    vr = result["stop_rule"]
    un = result["subsets"]["unseen_neither_in_train"]
    al = result["subsets"]["all_independent"]

    lines = [
        "# P1: Human-vs-Human Repeated-Reading Bayes Floor Calibration",
        "",
        f"- Elapsed: `{result['elapsed_s']}s`, pairs: `{st['kept_pairs']}` kept / `{st['eligible_pairs']}` eligible (`{st['kept_prompts']}` prompts, `{st['unique_recordings']}` unique wavs; corr-rejected `{st['corr_rejected_pairs']}`, phone-mismatch `{st['phone_mismatch_rejected_pairs']}`).",
        f"- Strictly unseen (`neither_in_train`): `{st['unseen_prompts']}` prompts / `{st['unseen_pairs']}` pairs.",
        f"- Bayes Floor Identity (exact MSE): `RMSE_Bayes = sqrt(MSE(A, B) / 2)`. Equal weight per prompt; prompt-level paired bootstrap (`B={N_BOOT}`, seed `{BOOT_SEED}`).",
        f"- **Stop-Rule Verdict**: **`{vr['verdict']}`** (gate: `unseen_prompts >= {MIN_UNSEEN_PROMPTS}` AND `ci95_lo(gap_c2_env) > {HEADROOM_GATE_DB:.1f} dB` on both unseen & all).",
        "",
    ]

    for title, sub in (
        (f"Primary Unseen Subset (`unseen_neither_in_train`, {un['n_prompts']} prompts / {un['n_pairs']} pairs)", un),
        (f"All Independent Repeats (`all_independent`, {al['n_prompts']} prompts / {al['n_pairs']} pairs)", al),
    ):
        if sub.get("n_prompts", 0) == 0:
            continue
        lines.extend([
            f"## {title}",
            "",
            f"- Min phone-clock covered speech fraction: `{sub['covered_frac_min']:.4f}`",
            "",
            "| Component (dB RMSE ↓) | H-vs-H | Bayes Floor `sqrt(MSE/2)` | `s10_refclock` | `c2_text_mlpg_3state` | `gap(c2 - Bayes)` [95% CI] | `Δ(s10 -> c2)` [95% CI] |",
            "|---|---:|---:|---:|---:|---|---|",
        ])
        for label in ("env", "env_no_utt_dc", "level", "shape", "utt_dc", "phone_mean", "intra_phone", "cep1_23", "cep24_63"):
            m = sub["metrics"][label]
            gc = m["gap_c2_vs_bayes"]
            dc = m["c2_gain_over_s10"]
            lines.append(
                f"| `{label}` | {m['hh_rmse']:.2f} | {m['bayes_floor_rmse']:.2f} | {m['s10_rmse']:.2f} | {m['c2_rmse']:.2f} | "
                f"{gc['mean']:+.2f} [{gc['ci95_lo']:+.2f}, {gc['ci95_hi']:+.2f}] | "
                f"{dc['mean']:+.2f} [{dc['ci95_lo']:+.2f}, {dc['ci95_hi']:+.2f}] |"
            )

        lines.extend([
            "",
            f"### 6 Disjoint Physical Sub-Events (`{title}`)",
            "",
            "| Sub-Event | Prompts | H-vs-H | Bayes Floor | `s10` | `c2` | `gap(c2 - Bayes)` [95% CI] |",
            "|---|---:|---:|---:|---:|---:|---|",
        ])
        for s_name in SUBEVENT_NAMES:
            sb = sub["subevents"][s_name]
            if sb.get("n_prompts", 0) == 0:
                continue
            gc = sb["gap_c2_vs_bayes"]
            lines.append(
                f"| `{s_name}` | {sb['n_prompts']} | {sb['hh_rmse']:.2f} | {sb['bayes_floor_rmse']:.2f} | "
                f"{sb['s10_rmse']:.2f} | {sb['c2_rmse']:.2f} | "
                f"{gc['mean']:+.2f} [{gc['ci95_lo']:+.2f}, {gc['ci95_hi']:+.2f}] |"
            )

        f0 = sub["f0"]
        ls = sub["mel_lsd_db"]
        if "bayes_floor_rmse_st" in f0:
            fg = f0["gap_s10_vs_bayes_st"]
            lines.extend([
                "",
                f"### F0 & DTW Mel-LSD (`{title}`)",
                "",
                f"- **F0 RMSE (st)**: H-vs-H `{f0['hh_rmse_st']:.2f}`, Bayes Floor `{f0['bayes_floor_rmse_st']:.2f}`, `s10_refclock` `{f0['s10_rmse_st']:.2f}`, `gap(s10 - Bayes)` `{fg['mean']:+.2f} [{fg['ci95_lo']:+.2f}, {fg['ci95_hi']:+.2f}]` st.",
                f"- **F0 Centered / Corr / StdRatio**: H-vs-H centered `{f0['hh_centered_rmse_st']:.2f}` st (Bayes `{f0['bayes_centered_rmse_st']:.2f}`), `s10` `{f0['s10_centered_rmse_st']:.2f}` st; Corr H-vs-H `{f0['hh_corr_mean']:.3f}` vs `s10` `{f0['s10_corr_mean']:.3f}`; `s10` StdRatio `{f0['s10_std_ratio_mean']:.3f}`.",
                f"- **DTW Mel-LSD (dB, raw symmetric)**: H-vs-H `{ls['human_a_vs_b']['mean']:.3f}`, `s10_refclock` `{ls['s10_refclock']['mean']:.3f}`, `c2_refclock` `{ls['c2_refclock']['mean']:.3f}`, `baseline_text` `{ls['baseline_text']['mean']:.3f}`, `c2_text` `{ls['c2_text']['mean']:.3f}`.",
                "",
            ])

    lines.extend([
        "## Per-Prompt Breakdown (`all_independent`)",
        "",
        "| Prompt | Pairs | Unseen | Title | Phones | H-vs-H Env | Bayes Env | `s10` Env | `c2` Env | `gap(c2-B)` | Bayes Lvl | `c2` Lvl | Bayes Shp | `c2` Shp | H-vs-H LSD | `c2` LSD |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for pr in al["prompts"]:
        sd = pr["summary_db"]
        short_w = pr["words"] if len(pr["words"]) <= 54 else (pr["words"][:51] + "...")
        lines.append(
            f"| {short_w} | {pr['n_pairs']} | {'Y' if pr['all_unseen'] else 'N'} | {'Y' if pr['is_warren_title'] else 'N'} | "
            f"{pr['n_phones']} | {sd['hh_env_rmse']:.2f} | {sd['bayes_env_rmse']:.2f} | {sd['s10_env_rmse']:.2f} | "
            f"{sd['c2_env_rmse']:.2f} | {sd['gap_c2_env_db']:+.2f} | {sd['bayes_lvl_rmse']:.2f} | {sd['c2_lvl_rmse']:.2f} | "
            f"{sd['bayes_shp_rmse']:.2f} | {sd['c2_shp_rmse']:.2f} | {sd['hh_mel_lsd']:.3f} | {sd['c2_mel_lsd']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def run(
    *,
    out: Path = OUT,
    targets_path: Path = TARGETS_PATH,
    tokens_path: Path = TOKENS,
    n_boot: int = N_BOOT,
    log=print,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if not targets_path.is_file():
        raise FileNotFoundError(f"Missing {targets_path}; run `c2_text_mlpg extract` first")

    log("[P1] Discovering LJSpeech repeat pairs...", flush=True)
    pairs, disc_stats = discover_repeat_pairs(tokens_path=tokens_path)
    log(
        f"[P1] Discovered {disc_stats['kept_pairs']} pairs across {disc_stats['kept_prompts']} prompts "
        f"({disc_stats['unseen_prompts']} unseen prompts / {disc_stats['unseen_pairs']} unseen pairs).",
        flush=True,
    )

    log("[P1] Fitting frozen C2-Text models from cached targets...", flush=True)
    with tokens_path.open("rb") as fh:
        tr_data = pickle.load(fh)
    bundle, cv_summary = fit_c2_models(tr_data, targets_path=targets_path, log=log)

    kb10 = get_en_stage10_knowledge()
    assert kb10 is not None
    ref_f0 = max(50.0, float(kb10.speaker_f0_med_hz))
    aligner = load_aligner()

    uid_info: dict[str, tuple[str, str, bool]] = {}
    for p in pairs:
        uid_info[p["a"]] = (p["text_a"], p["words"], p["a_in_train"])
        uid_info[p["b"]] = (p["text_b"], p["words"], p["b_in_train"])

    cache = build_recording_cache(uid_info, bundle=bundle, kb10=kb10, ref_f0=ref_f0, aligner=aligner, log=log)
    pair_records = [evaluate_pair(pm, cache[pm["a"]], cache[pm["b"]]) for pm in pairs]

    subset_defs = {
        "unseen_neither_in_train": [r for r in pair_records if r["neither_in_train"]],
        "all_independent": pair_records,
        "non_title_prose": [r for r in pair_records if not r["is_warren_title"]],
        "warren_titles": [r for r in pair_records if r["is_warren_title"]],
    }
    subsets = {
        name: summarize_prompt_subset(recs, n_boot=n_boot, boot_seed=BOOT_SEED)
        for name, recs in subset_defs.items()
    }
    stop_rule = apply_stop_rule(subsets)

    result = {
        "schema": "p1-human-bayes-floor-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "discovery": disc_stats,
        "c2_train_cv": cv_summary,
        "stop_rule": stop_rule,
        "subsets": subsets,
        "pairs": [
            {
                "a": r["a"],
                "b": r["b"],
                "words": r["words"],
                "neither_in_train": r["neither_in_train"],
                "is_warren_title": r["is_warren_title"],
                "peak_corr_8k": r["peak_corr_8k"],
                "covered_frac_min": r["covered_frac_min"],
                "hh_env_rmse": math.sqrt(r["human"]["total_mse"]),
                "bayes_env_rmse": math.sqrt(r["human"]["total_mse"] / 2.0),
                "s10_env_rmse": math.sqrt(r["s10"]["total_mse"]),
                "c2_env_rmse": math.sqrt(r["c2"]["total_mse"]),
                "mel_lsd_db": r["mel_lsd_db"],
            }
            for r in pair_records
        ],
    }

    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "result.json", result)
    (out / "result.md").write_text(_render_markdown(result), encoding="utf-8")
    log(f"[P1] Finished in {result['elapsed_s']}s -> {stop_rule['verdict']}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    args = parser.parse_args()
    run(out=args.out, n_boot=args.n_boot)


if __name__ == "__main__":
    main()
