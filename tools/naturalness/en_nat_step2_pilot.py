"""Step 2 Pilot: G2/G3 Audit + Zero-Leakage 200-Utt Viterbi Unit-Selection Pilot.

Implements the two-part diagnostic and small-scale pilot requested after Step 2 v1:
  1. Paired audit of Step 1 `G2_transition` vs `G3_both` (`step1_g2_g3_audit.json`),
     including an equal-ms control window to rule out F5 timing inflation. No Step 1
     files are modified.
  2. Small-scale zero-leakage pilot (`pilot_lj200_bank.npz`, 200 LJSpeech `train` utts)
     reusing `exp_20_pybot_larynx.clone.unit_selection`, evaluated cleanly across 4
     paired pure-text arms (`Base`, `Matched_mean`, `Viterbi_traj`, `Local_rev_placebo`)
     inside the real Stage 10 -> donor transport -> BDL clone -> `_render_larynx_v2`
     pipeline, with 0.0 MB runtime neural network weights and ZERO blind-HTML churn.

Run:
    PYTHONPATH = D:\\ZaWu\\PyBotTTS\\PyBot-TTS;D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-eval-site;D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-ruler-site
    D:\\Anaconda\\python.exe -X utf8 -B -m tools.naturalness.en_nat_step2_pilot
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import pickle
from time import perf_counter
from typing import Any, Sequence
from unittest.mock import patch

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, HOP, N_BAP, N_BINS, N_FFT, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.calibration_utils import read_wav_24k
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.clone.profile import extract_clone_profile_from_wavs
from exp_20_pybot_larynx.clone.unit_selection import (
    QuerySpan,
    UnitRecord,
    UnitSelectionVoiceBank,
    _CMED_DIM,
    _FREQS,
    _SEAM_CEP_DIM,
    _VOICED_HF_TAPER,
    _cepstral_lifter_env,
    _target_costs_for_pool,
    _viterbi_chain_winners,
    _warp_array,
    apply_unit_selection_to_control,
    en_plans_to_query_spans,
)
from exp_20_pybot_larynx.crossling import en_stage10_renderer as _s10_renderer
from exp_20_pybot_larynx.crossling.en_articulation import VOICELESS_OBSTRUENTS, resolve_en_allophone
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import (
    get_en_stage10_knowledge,
    normalize_stress,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_20_pybot_larynx.multilingual.schema import lookup_ipa_info
from exp_v5_eval.metrics import check_wav_sanity
from exp_v9_timbre_v3.eq_decoupler import normalize_env_shared_band
from pybot_webui.engine import LarynxStudioEngine

from .en_nat_step1 import (
    DEV_KEYS,
    RULER_AUDIO,
    RULER_MANIFEST,
    STUDIO_SEED,
    _STOP_IPAS,
    apply_delivery_controls,
    apply_stop_vowel_transitions,
    build_phone_events_for_spans,
    log_frame_level,
)
from .m14_data import Case, PAIRED, analyze, corpus, normalized, reference_spans
from .m14_localize import phone_components
from .m14_probe import DB_PER_NEPER, equalized_wavs, load_aligner, put_on_clock, wave_metrics
from .m15_lj_data import write_json

OUT = EXP_DIR / "samples" / "en_nat_step2_pilot"
TRAIN_TOKENS_PKL = EXP_DIR / "crossling_data" / "en_stage10_train_tokens.pkl"
HELDOUT_PKL = EXP_DIR / "crossling_data" / "en_stage10_heldout.pkl"
STEP1_RESULTS_PATH = EXP_DIR / "samples" / "en_nat_step1" / "results.json"

PILOT_ARMS: tuple[str, ...] = ("Base", "Matched_mean", "Viterbi_traj", "Local_rev_placebo")
_ENV_MIN = -16.0
_ENV_MAX = 5.0
_VOICED_CEP_LIFTER = 88
_UNVOICED_CEP_LIFTER = 18


def _resample_frames(arr: np.ndarray, target_len: int) -> np.ndarray:
    src_len = arr.shape[0]
    if src_len == target_len:
        return arr.copy()
    if src_len <= 1 or target_len <= 1:
        return np.repeat(arr[:1], max(1, target_len), axis=0)[:target_len]
    src_t = np.linspace(0.0, 1.0, src_len)
    tgt_t = np.linspace(0.0, 1.0, target_len)
    return np.column_stack([np.interp(tgt_t, src_t, arr[:, c]) for c in range(arr.shape[1])])


def _apply_tx_windows(
    ctrl: LarynxControl,
    own_spans_arr: np.ndarray,
    f5_ctrl: LarynxControl,
    f5_spans_arr: np.ndarray,
    events: Sequence[Any],
    *,
    cap_rel_fr: int | None = None,
    cap_on_fr: int | None = None,
    fixed_wins: dict[int, tuple[int, int]] | None = None,
) -> tuple[LarynxControl, list[dict[str, Any]], list[dict[str, Any]], np.ndarray]:
    """Apply G2/G3 stop-release -> vowel-onset edits and return detailed per-pair stats."""
    out = ctrl.copy()
    n_py = len(out.voiced)
    n_f5 = len(f5_ctrl.voiced)
    tx_mask = np.zeros(n_py, dtype=bool)
    applied: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for idx in range(len(events) - 1):
        ev_s = events[idx]
        ev_v = events[idx + 1]
        if ev_s.ipa not in _STOP_IPAS:
            continue
        if lookup_ipa_info(ev_v.ipa).manner not in ("vowel", "diphthong"):
            continue

        sa, sb = int(own_spans_arr[idx, 0]), int(own_spans_arr[idx, 1])
        va, vb = int(own_spans_arr[idx + 1, 0]), int(own_spans_arr[idx + 1, 1])
        fsa, fsb = int(f5_spans_arr[idx, 0]), int(f5_spans_arr[idx, 1])
        fva, fvb = int(f5_spans_arr[idx + 1, 0]), int(f5_spans_arr[idx + 1, 1])
        gap_py = va - sb
        gap_f5 = fva - fsb
        pair_tag = f"{ev_s.ipa}->{ev_v.ipa}@{idx}"

        if gap_py >= 4 or gap_f5 >= 4 or gap_py < 0 or gap_f5 < 0:
            skipped.append({"idx": idx, "pair": pair_tag, "reason": f"gap(py={gap_py},f5={gap_f5})"})
            continue
        if (sb - sa) < 2 or (fsb - fsa) < 2 or (vb - va) < 4 or (fvb - fva) < 4:
            skipped.append({"idx": idx, "pair": pair_tag, "reason": "too_short"})
            continue

        vc0 = va + int(0.30 * (vb - va))
        vc1 = max(vc0 + 1, va + int(0.70 * (vb - va)))
        fvc0 = fva + int(0.30 * (fvb - fva))
        fvc1 = max(fvc0 + 1, fva + int(0.70 * (fvb - fva)))

        py_core_mask = out.voiced[vc0:vc1] & (out.f0_hz[vc0:vc1] > 40.0)
        f5_core_mask = f5_ctrl.voiced[fvc0:fvc1] & (f5_ctrl.f0_hz[fvc0:fvc1] > 40.0)
        if not np.any(py_core_mask):
            py_core_mask = out.voiced[va:vb] & (out.f0_hz[va:vb] > 40.0)
            vc0, vc1 = va, vb
        if not np.any(f5_core_mask):
            f5_core_mask = f5_ctrl.voiced[fva:fvb] & (f5_ctrl.f0_hz[fva:fvb] > 40.0)
            fvc0, fvc1 = fva, fvb
        if (not np.any(py_core_mask)) or (not np.any(f5_core_mask)):
            skipped.append({"idx": idx, "pair": pair_tag, "reason": "unvoiced_vowel_core"})
            continue

        py_env_core = np.mean(out.log_env[vc0:vc1][py_core_mask], axis=0)
        f5_env_core = np.mean(f5_ctrl.log_env[fvc0:fvc1][f5_core_mask], axis=0)
        py_bap_core = np.mean(out.bap[vc0:vc1][py_core_mask], axis=0)
        f5_bap_core = np.mean(f5_ctrl.bap[fvc0:fvc1][f5_core_mask], axis=0)

        if fixed_wins is not None and idx in fixed_wins:
            k_rel, k_on = fixed_wins[idx]
            f_rel, f_on = k_rel, k_on
        else:
            k_rel = min(6, max(2, (sb - sa) // 2))
            f_rel = min(6, max(2, (fsb - fsa) // 2))
            k_on = min(8, max(3, (vb - va) // 2))
            f_on = min(8, max(3, (fvb - fva) // 2))
            if cap_rel_fr is not None:
                k_rel = min(k_rel, cap_rel_fr)
            if cap_on_fr is not None:
                k_on = min(k_on, cap_on_fr)

        r0, r1 = max(0, sb - k_rel), min(n_py, sb)
        fr0, fr1 = max(0, fsb - f_rel), min(n_f5, fsb)
        o0, o1 = max(0, va), min(n_py, va + k_on)
        fo0, fo1 = max(0, fva), min(n_f5, fva + f_on)
        if r1 <= r0 or fr1 <= fr0 or o1 <= o0 or fo1 <= fo0:
            skipped.append({"idx": idx, "pair": pair_tag, "reason": "empty_slice"})
            continue

        f5_rel_delta_env = _resample_frames(f5_ctrl.log_env[fr0:fr1] - f5_env_core[None, :], r1 - r0)
        f5_rel_delta_bap = _resample_frames(f5_ctrl.bap[fr0:fr1] - f5_bap_core[None, :], r1 - r0)
        raw_rel_env = py_env_core[None, :] + np.clip(f5_rel_delta_env, -4.5, 4.5)
        tgt_rel_env = ctrl.log_env[r0:r1] + np.clip(raw_rel_env - ctrl.log_env[r0:r1], -2.2, 2.2)
        rel_lvl_shift = np.clip(
            log_frame_level(tgt_rel_env) - log_frame_level(ctrl.log_env[r0:r1]),
            -0.9,
            0.9,
        )
        tgt_rel_env = tgt_rel_env + (
            rel_lvl_shift - (log_frame_level(tgt_rel_env) - log_frame_level(ctrl.log_env[r0:r1]))
        )[:, None]
        tgt_rel_bap = np.clip(py_bap_core[None, :] + f5_rel_delta_bap, 0.002, 0.995)
        w_rel = np.linspace(0.35, 1.0, r1 - r0)[:, None]
        out.log_env[r0:r1] = np.clip((1.0 - w_rel) * ctrl.log_env[r0:r1] + w_rel * tgt_rel_env, -16.0, 5.0)
        out.bap[r0:r1] = np.clip((1.0 - w_rel) * ctrl.bap[r0:r1] + w_rel * tgt_rel_bap, 0.002, 0.995)

        f5_on_delta_env = _resample_frames(f5_ctrl.log_env[fo0:fo1] - f5_env_core[None, :], o1 - o0)
        f5_on_delta_bap = _resample_frames(f5_ctrl.bap[fo0:fo1] - f5_bap_core[None, :], o1 - o0)
        raw_on_env = py_env_core[None, :] + np.clip(f5_on_delta_env, -3.5, 3.5)
        tgt_on_env = ctrl.log_env[o0:o1] + np.clip(raw_on_env - ctrl.log_env[o0:o1], -2.0, 2.0)
        on_lvl_shift = np.clip(
            log_frame_level(tgt_on_env) - log_frame_level(ctrl.log_env[o0:o1]),
            -0.8,
            0.8,
        )
        tgt_on_env = tgt_on_env + (
            on_lvl_shift - (log_frame_level(tgt_on_env) - log_frame_level(ctrl.log_env[o0:o1]))
        )[:, None]
        tgt_on_bap = np.clip(py_bap_core[None, :] + f5_on_delta_bap, 0.002, 0.995)
        w_on = (0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, o1 - o0))))[:, None]
        out.log_env[o0:o1] = np.clip((1.0 - w_on) * ctrl.log_env[o0:o1] + w_on * tgt_on_env, -16.0, 5.0)
        out.bap[o0:o1] = np.clip((1.0 - w_on) * ctrl.bap[o0:o1] + w_on * tgt_on_bap, 0.002, 0.995)

        win_mask = np.zeros(n_py, dtype=bool)
        win_mask[r0:r1] = True
        win_mask[o0:o1] = True
        tx_mask |= win_mask
        win_rms_db = float(np.sqrt(np.mean(((out.log_env[win_mask] - ctrl.log_env[win_mask]) * DB_PER_NEPER) ** 2)))

        applied.append({
            "idx": idx,
            "pair": pair_tag,
            "stop_frames": int(sb - sa),
            "vowel_frames": int(vb - va),
            "release_frames": int(r1 - r0),
            "onset_frames": int(o1 - o0),
            "release_ms": round(float((r1 - r0) * 5.0), 1),
            "onset_ms": round(float((o1 - o0) * 5.0), 1),
            "total_window_ms": round(float((r1 - r0 + o1 - o0) * 5.0), 1),
            "release_frac": round(float(r1 - r0) / float(max(1, sb - sa)), 4),
            "onset_frac": round(float(o1 - o0) / float(max(1, vb - va)), 4),
            "win_rms_db": round(win_rms_db, 3),
        })
    return out, applied, skipped, tx_mask


def audit_step1_g2_vs_g3(out_dir: Path = OUT, *, log=print) -> dict[str, Any]:
    """Paired audit of existing Step 1 `G2_transition` vs `G3_both` (+ equal-ms control)."""
    step1_res = json.loads(STEP1_RESULTS_PATH.read_text(encoding="utf-8"))
    step1_by_key = {str(r["key"]): r for r in step1_res["rows"]}
    mf = json.loads(RULER_MANIFEST.read_text(encoding="utf-8"))
    by_key = {str(t["key"]): t for t in mf["trials"]}

    bdl_enroll = [REPO_ROOT / p for p in mf["enrollment"]["bdl"]]
    bdl_prof = extract_clone_profile_from_wavs(bdl_enroll, name="bdl_audit", profile_id="step2_pilot_bdl")
    eng = LarynxStudioEngine()
    eng.ensure_ready()
    with eng._clone_lock:
        eng._clone_profiles["step2_pilot_bdl"] = bdl_prof

    data = corpus()
    aligner = load_aligner(data)
    paired_rows: list[dict[str, Any]] = []
    sent_summaries: list[dict[str, Any]] = []

    for key in DEV_KEYS:
        tr = by_key[key]
        text = str(tr["text"])
        uid = str(tr["uid"])
        cap: dict[str, Any] = {}

        def _tap(ctrl_in, spans):
            cap["ctrl"] = ctrl_in.copy()
            cap["spans"] = list(spans)
            return ctrl_in.copy()

        eng.synthesize_segment(
            text,
            {
                "engine_mode": "studio",
                "clone_profile_id": "step2_pilot_bdl",
                "clone_f0": True,
                "clone_rate": False,
                "seed": STUDIO_SEED,
            },
            english_phone_transform=_tap,
        )
        base_ctrl = cap["ctrl"]
        base_sp = np.asarray([(int(s.start), int(s.end)) for s in cap["spans"]], dtype=int)
        events, _ = build_phone_events_for_spans(text, cap["spans"])

        f5_case = Case("en", "bdl", uid, text, RULER_AUDIO / key / "f5.flac", "GMM")
        f5_wave, f5_ctrl = analyze(f5_case)
        f5_sp = reference_spans(f5_case, data, aligner, f5_wave, f5_ctrl, events, force_align=True)
        c1, _ = apply_delivery_controls(base_ctrl, base_sp, f5_ctrl, f5_sp)

        g2_ctrl, g2_app, g2_skp, _ = _apply_tx_windows(base_ctrl, base_sp, f5_ctrl, f5_sp, events)
        g3_ctrl, g3_app, g3_skp, _ = _apply_tx_windows(c1, f5_sp, f5_ctrl, f5_sp, events)
        if [p["idx"] for p in g2_app] != [p["idx"] for p in g3_app]:
            raise RuntimeError(f"G2 vs G3 applied pair indices diverged on {key}")

        # Verify numerical match with frozen Step 1 production run
        g2_canon, _ = apply_stop_vowel_transitions(base_ctrl, events, base_sp, f5_ctrl, f5_sp)
        if float(np.max(np.abs(g2_ctrl.log_env - g2_canon.log_env))) > 1e-9:
            raise RuntimeError(f"_apply_tx_windows diverged from en_nat_step1 on {key}")

        # Equal-ms control: fix each pair's (release_frames, onset_frames) to min(G2, G3) on BOTH clocks
        fixed_wins = {
            p2["idx"]: (
                min(p2["release_frames"], p3["release_frames"]),
                min(p2["onset_frames"], p3["onset_frames"]),
            )
            for p2, p3 in zip(g2_app, g3_app)
        }
        _, g2_eq_app, _, _ = _apply_tx_windows(base_ctrl, base_sp, f5_ctrl, f5_sp, events, fixed_wins=fixed_wins)
        _, g3_eq_app, _, _ = _apply_tx_windows(c1, f5_sp, f5_ctrl, f5_sp, events, fixed_wins=fixed_wins)

        for p2, p3, p2e, p3e in zip(g2_app, g3_app, g2_eq_app, g3_eq_app):
            paired_rows.append({
                "key": key,
                "idx": p2["idx"],
                "pair": p2["pair"],
                "g2": p2,
                "g3": p3,
                "g2_eqms": p2e,
                "g3_eqms": p3e,
                "delta_ms_g3_minus_g2": round(p3["total_window_ms"] - p2["total_window_ms"], 1),
                "delta_rms_db_g3_minus_g2": round(p3["win_rms_db"] - p2["win_rms_db"], 3),
                "delta_rms_db_g3eq_minus_g2eq": round(p3e["win_rms_db"] - p2e["win_rms_db"], 3),
            })

        s1r = step1_by_key[key]
        sent_summaries.append({
            "key": key,
            "n_applied_g2": len(g2_app),
            "n_applied_g3": len(g3_app),
            "n_skipped": len(g2_skp),
            "skipped": g2_skp,
            "step1_recorded_g2_rms_db": s1r["g2_inside_env_rms_db"],
            "step1_recorded_g3_rms_db": s1r["g3_inside_env_rms_db"],
            "base_dur_s": s1r["base_duration_s"],
            "delivery_dur_s": s1r["delivery_duration_s"],
        })

    def _agg(sub: str, field: str) -> float:
        return round(float(np.mean([r[sub][field] for r in paired_rows])), 3)

    summary = {
        "schema": "en-nat-step1-g2-g3-paired-audit-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_sentences": len(DEV_KEYS),
        "n_paired_stop_vowel": len(paired_rows),
        "n_skipped_total": sum(s["n_skipped"] for s in sent_summaries),
        "own_boundary_definition": (
            "Step 1 G2 used base Studio spans, G3 used F5-clock spans; both applied identical "
            "formula k_rel=min(6,max(2,stop//2)), k_on=min(8,max(3,vowel//2)) relative to each arm's vowel core."
        ),
        "means": {
            "g2_release_ms": _agg("g2", "release_ms"),
            "g3_release_ms": _agg("g3", "release_ms"),
            "g2_onset_ms": _agg("g2", "onset_ms"),
            "g3_onset_ms": _agg("g3", "onset_ms"),
            "g2_total_window_ms": _agg("g2", "total_window_ms"),
            "g3_total_window_ms": _agg("g3", "total_window_ms"),
            "g2_release_frac": _agg("g2", "release_frac"),
            "g3_release_frac": _agg("g3", "release_frac"),
            "g2_onset_frac": _agg("g2", "onset_frac"),
            "g3_onset_frac": _agg("g3", "onset_frac"),
            "g2_win_rms_db": _agg("g2", "win_rms_db"),
            "g3_win_rms_db": _agg("g3", "win_rms_db"),
            "g2_eqms_win_rms_db": _agg("g2_eqms", "win_rms_db"),
            "g3_eqms_win_rms_db": _agg("g3_eqms", "win_rms_db"),
            "eqms_window_ms": _agg("g2_eqms", "total_window_ms"),
        },
        "sentence_summaries": sent_summaries,
        "paired_stop_vowel_events": paired_rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "step1_g2_g3_audit.json", summary)
    log(
        f"[Step1-Audit] {len(paired_rows)} pairs: G2 win={summary['means']['g2_total_window_ms']}ms "
        f"({summary['means']['g2_win_rms_db']}dB) vs G3 win={summary['means']['g3_total_window_ms']}ms "
        f"({summary['means']['g3_win_rms_db']}dB) | equal-ms={summary['means']['eqms_window_ms']}ms "
        f"(G2_eq={summary['means']['g2_eqms_win_rms_db']}dB, G3_eq={summary['means']['g3_eqms_win_rms_db']}dB)",
        flush=True,
    )
    return summary


def verify_pilot_zero_leakage(
    selected_utts: Sequence[dict[str, Any]],
    *,
    train_ids: set[str],
    heldout_utts: Sequence[dict[str, Any]],
    split_data: dict[str, Any],
    ruler_mf: dict[str, Any],
) -> dict[str, int]:
    """Assert strictly zero overlap with held-out LJSpeech or ARCTIC dev/test/judge texts."""
    sel_ids = {str(u["id"]) for u in selected_utts}
    held_ids = {str(u["id"]) for u in heldout_utts}
    if not sel_ids <= train_ids:
        raise AssertionError(f"Selected utterances outside train_ids: {len(sel_ids - train_ids)}")
    if sel_ids & held_ids:
        raise AssertionError(f"Selected utterances overlap heldout_ids: {sel_ids & held_ids}")

    sel_norms = {normalized(str(u["text"])) for u in selected_utts}
    held_lj_norms = {normalized(str(u["text"])) for u in heldout_utts}
    if sel_norms & held_lj_norms:
        raise AssertionError("Selected LJSpeech texts overlap en_stage10_heldout.pkl")

    ar_texts = split_data["texts"]
    ar_ids = split_data["ids"]
    ar_held_norms = (
        {normalized(ar_texts[i]) for i in ar_ids["dev"]}
        | {normalized(ar_texts[i]) for i in ar_ids["test"]}
        | {normalized(ar_texts[i]) for i in ar_ids["judge"]}
    )
    if sel_norms & ar_held_norms:
        raise AssertionError("Selected LJSpeech texts overlap ARCTIC dev/test/judge")

    dev_norms = {normalized(str(t["text"])) for t in ruler_mf["trials"] if t["key"] in DEV_KEYS}
    if sel_norms & dev_norms:
        raise AssertionError("Selected LJSpeech texts overlap BDL DEV_KEYS")

    return {
        "n_selected_utts": len(selected_utts),
        "overlap_heldout_ids": 0,
        "overlap_heldout_texts": 0,
        "overlap_arctic_held_texts": 0,
        "overlap_bdl_dev_texts": 0,
    }


def _prune_buckets_by_centroid(
    records: Sequence[UnitRecord],
    raw_buckets: dict[str, list[int]],
    purity_pct: float = 85.0,
) -> dict[str, list[int]]:
    pct = float(np.clip(purity_pct, 50.0, 100.0))
    buckets: dict[str, list[int]] = {}
    for k, idxs in raw_buckets.items():
        if len(idxs) >= 5:
            med = np.median(np.stack([records[i].c_med for i in idxs], axis=0), axis=0)
            ds = [float(np.linalg.norm(records[i].c_med - med)) for i in idxs]
            thr = float(np.percentile(ds, pct))
            kept = [i for i, d in zip(idxs, ds) if d <= thr]
            buckets[k] = kept if kept else [idxs[int(np.argmin(ds))]]
        else:
            buckets[k] = list(idxs)
    return buckets


def build_pilot_lj_bank(
    n_utts: int = 200,
    *,
    out_path: Path = OUT / "pilot_lj200_bank.npz",
    purity_pct: float = 85.0,
    log=print,
) -> tuple[UnitSelectionVoiceBank, dict[str, Any]]:
    """Build 200-utterance zero-leakage LJSpeech coupled-envelope unit bank (`0.0 MB` ML)."""
    t0 = perf_counter()
    kb10 = get_en_stage10_knowledge()
    if kb10 is None:
        raise RuntimeError("Stage 10 EN acoustic knowledge is required")

    with TRAIN_TOKENS_PKL.open("rb") as f:
        tr = pickle.load(f)
    with HELDOUT_PKL.open("rb") as f:
        ho = pickle.load(f)
    split_data = json.loads((PAIRED / "split.json").read_text(encoding="utf-8"))
    ruler_mf = json.loads(RULER_MANIFEST.read_text(encoding="utf-8"))

    avail = [u for u in sorted(tr["utterances"], key=lambda x: str(x["id"])) if (REPO_ROOT / u["wav_path"]).is_file()]
    selected = avail[: int(n_utts)]
    if len(selected) < int(n_utts):
        raise RuntimeError(f"Requested {n_utts} LJSpeech utterances, found only {len(selected)}")

    leak_proof = verify_pilot_zero_leakage(
        selected,
        train_ids={str(x) for x in tr["train_ids"]},
        heldout_utts=ho["utterances"],
        split_data=split_data,
        ruler_mf=ruler_mf,
    )

    records: list[UnitRecord] = []
    env_chunks: list[np.ndarray] = []
    bap_chunks: list[np.ndarray] = []
    raw_buckets: dict[str, list[int]] = {}
    utt_ids: list[str] = []
    offset = 0
    bad_utts: list[str] = []

    for u_idx, utt in enumerate(selected):
        uid = str(utt["id"])
        utt_ids.append(uid)
        wav = read_wav_24k(REPO_ROOT / utt["wav_path"])
        s0, s1 = int(utt["trim_s0"]), int(utt["trim_s1"])
        xa = np.asarray(wav[s0:s1], dtype=np.float64)
        ref_env, ref_f0, ref_voi, ref_bap = analyze_true_harmonic_env(
            xa, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=0.50
        )
        n_ref = len(ref_env)
        if n_ref < 4 or abs(n_ref - int(utt["n_frames"])) > 3:
            bad_utts.append(uid)
            continue

        # Preserve true within-utterance coupled cep[0] + cep[1:64] dynamics on Stage 10 canonical scale!
        rel_env = ref_env - float(utt["utt_log_ref"]) + float(kb10.ref_log_amp)

        for s_idx, ph in enumerate(utt["phones"]):
            if not ph.get("purity_ok", False):
                continue
            p_start = int(ph["p_start"])
            p_end = int(ph["p_end"])
            if p_start < 0 or p_end > n_ref or (p_end - p_start) < 2:
                continue

            seg_e = np.clip(rel_env[p_start:p_end], _ENV_MIN, _ENV_MAX)
            seg_b = ref_bap[p_start:p_end]
            # Normalize per-unit shared band strictly for retrieval keys (`c_med`, `entry_cep`, `exit_cep`)
            sn = normalize_env_shared_band(seg_e, _FREQS)
            cep = log_env_to_cep(sn, n_cep=1 + _SEAM_CEP_DIM)
            c_med = np.median(cep[:, 1 : 1 + _CMED_DIM], axis=0).astype(np.float32)
            entry_cep = cep[0, 1 : 1 + _SEAM_CEP_DIM].astype(np.float32)
            exit_cep = cep[-1, 1 : 1 + _SEAM_CEP_DIM].astype(np.float32)

            ipa = str(ph.get("ipa", "ə"))
            allo = str(ph.get("allophone") or resolve_en_allophone(ipa, ph.get("next_ipa"), False))
            stress = int(normalize_stress(ph.get("stress"), allo))
            lkeys = tuple(dict.fromkeys((f"en:{allo}|s{stress}", f"en:{allo}", f"en:{ipa}")))
            is_uv = ipa in VOICELESS_OBSTRUENTS
            vf_seg = ref_f0[p_start:p_end][ref_voi[p_start:p_end] & (ref_f0[p_start:p_end] > 40.0)]
            f0_med = float(np.median(vf_seg)) if vf_seg.size else 0.0
            r_len = p_end - p_start

            rec_idx = len(records)
            records.append(
                UnitRecord(
                    unit_key=lkeys[0],
                    utt_idx=u_idx,
                    span_idx=s_idx,
                    stress_or_tone=stress,
                    prev_cls=int(ph.get("prev_cls", 0)),
                    next_cls=int(ph.get("next_cls", 0)),
                    is_unvoiced=is_uv,
                    env_offset=offset,
                    env_len=r_len,
                    dur_ms=float(r_len * (HOP * 1000.0 / SR)),
                    f0_med_hz=f0_med,
                    voiced_frac=float(ph.get("voiced_frac", 0.0)),
                    purity_err=0.0,
                    c_med=c_med,
                    entry_cep=entry_cep,
                    exit_cep=exit_cep,
                    lookup_keys=lkeys,
                )
            )
            env_chunks.append(np.asarray(seg_e, dtype=np.float32))
            bap_chunks.append(np.asarray(seg_b, dtype=np.float32))
            for k in lkeys:
                raw_buckets.setdefault(k, []).append(rec_idx)
            offset += r_len

    if len(bad_utts) > max(1, int(0.05 * len(selected))):
        raise RuntimeError(f"Too many LJSpeech frame mismatches in pilot bank: {len(bad_utts)}/{len(selected)}")

    env_pool = np.vstack(env_chunks) if env_chunks else np.zeros((0, N_BINS), dtype=np.float32)
    bap_pool = np.vstack(bap_chunks) if bap_chunks else np.zeros((0, N_BAP), dtype=np.float32)
    buckets = _prune_buckets_by_centroid(records, raw_buckets, purity_pct=purity_pct)
    bank = UnitSelectionVoiceBank("ljspeech_pilot200", "en", records, env_pool, bap_pool, utt_ids, buckets)
    bank.save_npz(out_path)

    meta = {
        "schema": "en-nat-step2-pilot-bank-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "build_time_s": round(perf_counter() - t0, 2),
        "n_utts": len(selected),
        "n_bad_utts": len(bad_utts),
        "bad_utts": bad_utts,
        "utt_ids": utt_ids,
        "bank_npz": str(out_path),
        "bank_size_mb": round(out_path.stat().st_size / 1e6, 3),
        "bank_sha256": sha256(out_path.read_bytes()).hexdigest(),
        "zero_leakage_proof": leak_proof,
        "summary": bank.summary(),
    }
    write_json(out_path.parent / "bank_meta.json", meta)
    log(
        f"[Step2-Pilot-Bank] Built {meta['summary']['n_units']} units from {len(selected)} utts "
        f"({meta['bank_size_mb']} MB, allow_pickle=False, build={meta['build_time_s']}s)",
        flush=True,
    )
    return bank, meta


def _apply_voiced_utterance_power_align(
    out_env: np.ndarray,
    ref_env: np.ndarray,
    voiced_mask: np.ndarray,
    covered_mask: np.ndarray,
) -> float:
    """Apply a single scalar shift so overall covered voiced level matches baseline."""
    vm = covered_mask & voiced_mask
    if not np.any(vm):
        return 0.0
    ref_med = float(np.median(log_frame_level(ref_env[vm])))
    cur_med = float(np.median(log_frame_level(out_env[vm])))
    shift = float(np.clip(ref_med - cur_med, -2.5, 2.5))
    out_env[covered_mask] = np.clip(out_env[covered_mask] + shift, _ENV_MIN, _ENV_MAX)
    return round(shift * DB_PER_NEPER, 3)


def _compute_chain_viterbi_info(
    ctrl: LarynxControl,
    qspans: Sequence[QuerySpan],
    bank: UnitSelectionVoiceBank,
) -> dict[str, Any]:
    """Compute exact Viterbi choices & contiguous/seam boundaries matching `apply_unit_selection_to_control`."""
    n_fr = len(ctrl.log_env)
    covered_mask = np.zeros(n_fr, dtype=bool)
    non_diphone_voiced_seams: list[int] = []
    diphone_voiced_joins: list[int] = []
    winners_by_idx: dict[int, int] = {}

    idx = 0
    n_q = len(qspans)
    while idx < n_q:
        q0 = qspans[idx]
        c0 = bank.candidates(q0.resolved_keys())
        a0, b0 = max(0, min(n_fr, q0.start_fr)), max(0, min(n_fr, q0.end_fr))
        if not c0 or b0 <= a0:
            idx += 1
            continue

        chain_q: list[QuerySpan] = [q0]
        chain_c: list[list[int]] = [c0]
        chain_idx: list[int] = [idx]
        j = idx + 1
        while j < n_q:
            q_prev = qspans[j - 1]
            q_cur = qspans[j]
            c_cur = bank.candidates(q_cur.resolved_keys())
            a_c, b_c = max(0, min(n_fr, q_cur.start_fr)), max(0, min(n_fr, q_cur.end_fr))
            if not c_cur or b_c <= a_c or q_cur.start_fr > q_prev.end_fr:
                break
            chain_q.append(q_cur)
            chain_c.append(c_cur)
            chain_idx.append(j)
            j += 1

        t_costs: list[np.ndarray] = []
        for q, cands in zip(chain_q, chain_c):
            a, b = max(0, min(n_fr, q.start_fr)), max(0, min(n_fr, q.end_fr))
            cq = np.median(
                log_env_to_cep(normalize_env_shared_band(ctrl.log_env[a:b], _FREQS), n_cep=26)[:, 1 : 1 + _CMED_DIM],
                axis=0,
            )
            t_costs.append(_target_costs_for_pool(q, b - a, cq, cands, bank.records))

        win_pos = _viterbi_chain_winners(bank.records, chain_c, t_costs)
        top1_recs = [chain_c[t][win_pos[t]] for t in range(len(chain_q))]
        for pos, (q, qi, rec_idx) in enumerate(zip(chain_q, chain_idx, top1_recs)):
            a, b = max(0, min(n_fr, q.start_fr)), max(0, min(n_fr, q.end_fr))
            covered_mask[a:b] = True
            winners_by_idx[qi] = rec_idx
            if pos > 0 and a > 0 and ctrl.voiced[a - 1] and ctrl.voiced[a]:
                prev_r = bank.records[top1_recs[pos - 1]]
                cur_r = bank.records[rec_idx]
                if cur_r.utt_idx == prev_r.utt_idx and cur_r.span_idx == prev_r.span_idx + 1:
                    diphone_voiced_joins.append(a)
                else:
                    non_diphone_voiced_seams.append(a)
        idx = j

    return {
        "covered_mask": covered_mask,
        "winners_by_idx": winners_by_idx,
        "diphone_voiced_joins": diphone_voiced_joins,
        "non_diphone_voiced_seams": non_diphone_voiced_seams,
    }


def _apply_custom_span_envelopes(
    ctrl: LarynxControl,
    qspans: Sequence[QuerySpan],
    bank: UnitSelectionVoiceBank,
    *,
    mode: str,
    viterbi_winners: dict[int, int] | None = None,
) -> tuple[LarynxControl, dict[str, Any]]:
    """Shared path for `Matched_mean` & `Local_rev_placebo` matching `apply_unit_selection_to_control`."""
    out = ctrl.copy()
    n_fr = len(out.log_env)
    covered_mask = np.zeros(n_fr, dtype=bool)
    covered_units = 0
    total_joins = 0
    diphone_joins = 0
    seam_bounds: list[tuple[int, int, int]] = []
    non_diphone_voiced_seams: list[int] = []
    diphone_voiced_joins: list[int] = []

    prev_covered = False
    prev_len = 0
    prev_end = -1
    prev_rec_idx: int | None = None

    for qi, q in enumerate(qspans):
        a, b = max(0, min(n_fr, q.start_fr)), max(0, min(n_fr, q.end_fr))
        cands = bank.candidates(q.resolved_keys())
        if not cands or b <= a:
            prev_covered = False
            prev_rec_idx = None
            continue
        n_seg = b - a

        if mode == "Matched_mean":
            cq = np.median(
                log_env_to_cep(normalize_env_shared_band(ctrl.log_env[a:b], _FREQS), n_cep=26)[:, 1 : 1 + _CMED_DIM],
                axis=0,
            )
            tc = _target_costs_for_pool(q, n_seg, cq, cands, bank.records)
            order = np.argsort(tc)[: min(16, len(cands))]
            sel_tc = tc[order]
            ws = np.exp(-1.0 * (sel_tc - np.min(sel_tc)))
            ws /= np.sum(ws)
            re = sum(w * _warp_array(bank.unit_env(bank.records[cands[int(p)]]), n_seg) for w, p in zip(ws, order))
            cur_rec_idx = None
        elif mode == "Local_rev_placebo":
            assert viterbi_winners is not None and qi in viterbi_winners
            cur_rec_idx = viterbi_winners[qi]
            re = _warp_array(bank.unit_env(bank.records[cur_rec_idx]), n_seg)[::-1].copy()
        else:
            raise ValueError(f"Unsupported custom arm mode: {mode}")

        lifter_n = _UNVOICED_CEP_LIFTER if q.is_unvoiced else _VOICED_CEP_LIFTER
        re = _cepstral_lifter_env(re, lifter_n)
        if q.is_unvoiced:
            out.log_env[a:b] = np.clip(0.35 * out.log_env[a:b] + 0.65 * re, _ENV_MIN, _ENV_MAX)
        else:
            re = (1.0 - _VOICED_HF_TAPER[None, :]) * re + _VOICED_HF_TAPER[None, :] * np.minimum(
                re, out.log_env[a:b] + 0.18
            )
            out.log_env[a:b] = np.clip(re, _ENV_MIN, _ENV_MAX)

        covered_mask[a:b] = True
        covered_units += 1

        if prev_covered and a <= prev_end:
            total_joins += 1
            is_diph = False
            if prev_rec_idx is not None and cur_rec_idx is not None:
                pr = bank.records[prev_rec_idx]
                cr = bank.records[cur_rec_idx]
                is_diph = cr.utt_idx == pr.utt_idx and cr.span_idx == pr.span_idx + 1
            if is_diph:
                diphone_joins += 1
                if a > 0 and out.voiced[a - 1] and out.voiced[a]:
                    diphone_voiced_joins.append(a)
            else:
                if prev_len >= 2 and n_seg >= 2 and a > 0 and out.voiced[a - 1] == out.voiced[a]:
                    seam_bounds.append((a, prev_len, n_seg))
                if a > 0 and out.voiced[a - 1] and out.voiced[a]:
                    non_diphone_voiced_seams.append(a)

        prev_covered = True
        prev_len = n_seg
        prev_end = b
        prev_rec_idx = cur_rec_idx

    for a_b, p_len, c_len in seam_bounds:
        l1, r1 = out.log_env[a_b - 1].copy(), out.log_env[a_b].copy()
        out.log_env[a_b - 1] = 0.68 * l1 + 0.32 * r1
        out.log_env[a_b] = 0.32 * l1 + 0.68 * r1
        if p_len >= 3 and c_len >= 3 and a_b >= 2 and a_b + 1 < n_fr:
            l2, r2 = out.log_env[a_b - 2].copy(), out.log_env[a_b + 1].copy()
            out.log_env[a_b - 2] = 0.87 * l2 + 0.13 * r2
            out.log_env[a_b + 1] = 0.13 * l2 + 0.87 * r2

    eligible = sum(max(0, min(n_fr, q.end_fr) - max(0, q.start_fr)) for q in qspans)
    return out, {
        "covered_units": covered_units,
        "total_units": len(qspans),
        "covered_frames": int(np.sum(covered_mask)),
        "eligible_speech_frames": eligible,
        "coverage_ratio": round(float(np.sum(covered_mask) / max(1, eligible)), 4),
        "diphone_joins": diphone_joins,
        "total_joins": total_joins,
        "covered_mask": covered_mask,
        "diphone_voiced_joins": diphone_voiced_joins,
        "non_diphone_voiced_seams": non_diphone_voiced_seams,
    }


def apply_pilot_arm(
    en_ctrl: LarynxControl,
    phone_plans: Sequence[dict[str, Any]],
    bank: UnitSelectionVoiceBank,
    arm: str,
) -> tuple[LarynxControl, dict[str, Any]]:
    """Transform Stage 10 native LJSpeech `LarynxControl` per pilot arm (`Base`/`Matched_mean`/`Viterbi_traj`/`Local_rev_placebo`)."""
    if arm not in PILOT_ARMS:
        raise ValueError(f"Unsupported pilot arm: {arm!r}")

    qspans = en_plans_to_query_spans(phone_plans, en_ctrl.f0_hz)
    speech_fr = sum(max(0, min(len(en_ctrl.log_env), q.end_fr) - max(0, q.start_fr)) for q in qspans)
    if arm == "Base" or not qspans:
        return en_ctrl.copy(), {
            "arm": arm,
            "covered_units": len(qspans),
            "total_units": len(qspans),
            "covered_frames": speech_fr,
            "eligible_speech_frames": speech_fr,
            "coverage_ratio": 1.0,
            "diphone_joins": 0,
            "total_joins": max(0, len(qspans) - 1),
            "power_align_db": 0.0,
            "bap_max_diff": 0.0,
            "diphone_voiced_joins": [],
            "non_diphone_voiced_seams": [],
        }

    v_info = _compute_chain_viterbi_info(en_ctrl, qspans, bank)
    if arm == "Viterbi_traj":
        out, us_diag = apply_unit_selection_to_control(
            en_ctrl,
            qspans,
            bank,
            k_soft=1,
            preserve_tts_energy=False,
            seam_smooth=True,
            replace_unvoiced=True,
            bap_blend=0.0,
            voiced_cep_lifter=_VOICED_CEP_LIFTER,
            unvoiced_cep_lifter=_UNVOICED_CEP_LIFTER,
            voiced_smooth_w=0.0,
            max_cep_dist=None,
            max_dur_stretch=None,
        )
        cov_mask = v_info["covered_mask"]
        diph_v = v_info["diphone_voiced_joins"]
        seam_v = v_info["non_diphone_voiced_seams"]
        diag_core = us_diag
    elif arm == "Matched_mean":
        out, diag_core = _apply_custom_span_envelopes(en_ctrl, qspans, bank, mode="Matched_mean")
        cov_mask = diag_core.pop("covered_mask")
        diph_v = diag_core.pop("diphone_voiced_joins")
        seam_v = diag_core.pop("non_diphone_voiced_seams")
    else:  # Local_rev_placebo
        out, diag_core = _apply_custom_span_envelopes(
            en_ctrl, qspans, bank, mode="Local_rev_placebo", viterbi_winners=v_info["winners_by_idx"]
        )
        cov_mask = diag_core.pop("covered_mask")
        diph_v = diag_core.pop("diphone_voiced_joins")
        seam_v = diag_core.pop("non_diphone_voiced_seams")

    pwr_db = _apply_voiced_utterance_power_align(out.log_env, en_ctrl.log_env, out.voiced, cov_mask)
    if not np.all(np.isfinite(out.log_env)):
        raise ValueError(f"Non-finite log_env produced in arm={arm}")
    bap_diff = float(np.max(np.abs(out.bap - en_ctrl.bap))) if len(out.bap) else 0.0
    return out, {
        "arm": arm,
        **diag_core,
        "power_align_db": pwr_db,
        "bap_max_diff": round(bap_diff, 8),
        "diphone_voiced_joins": diph_v,
        "non_diphone_voiced_seams": seam_v,
    }


@contextmanager
def patch_stage10_pilot_arm(bank: UnitSelectionVoiceBank, arm: str, diag_out: dict[str, Any] | None = None):
    """Patch `build_en_stage10_control` inside `en_stage10_renderer` cleanly for one synthesis call."""
    real_fn = _s10_renderer.build_en_stage10_control

    def _wrapped_build(phone_plans, f0_hz, voiced, knowledge, **kw):
        ctrl, meta = real_fn(phone_plans, f0_hz, voiced, knowledge, **kw)
        mod_ctrl, arm_diag = apply_pilot_arm(ctrl, phone_plans, bank, arm)
        if diag_out is not None:
            diag_out.update(arm_diag)
            diag_out["phone_plans"] = list(phone_plans)
        return mod_ctrl, meta

    with patch.object(_s10_renderer, "build_en_stage10_control", _wrapped_build):
        yield


def evaluate_heldout_lj_trajectories(
    bank: UnitSelectionVoiceBank,
    *,
    n_utts: int = 10,
    log=print,
) -> dict[str, Any]:
    """Offline check on held-out LJSpeech: verify `Viterbi_traj` vs `Matched_mean` vs `Local_rev_placebo`."""
    with HELDOUT_PKL.open("rb") as f:
        ho = pickle.load(f)
    kb10 = get_en_stage10_knowledge()
    utts = sorted(ho["utterances"], key=lambda u: str(u["id"]))[: int(n_utts)]

    arm_metrics: dict[str, list[dict[str, float]]] = {a: [] for a in PILOT_ARMS}
    for utt in utts:
        text = str(utt["text"])
        real_env = np.asarray(utt["log_env"], dtype=np.float64) - float(utt["utt_log_ref"]) + float(kb10.ref_log_amp)
        real_f0 = np.asarray(utt["f0_hz"], dtype=np.float64)
        real_voi = np.asarray(utt["voiced"], dtype=bool)
        real_bap = np.asarray(utt["bap6"], dtype=np.float64)
        real_ctrl = LarynxControl(
            f0_hz=real_f0,
            voiced=real_voi,
            log_env=np.clip(real_env, _ENV_MIN, _ENV_MAX),
            bap=real_bap,
            glottal_tilt_db_per_oct=np.zeros(len(real_voi)),
            jitter_frac=np.full(len(real_voi), 0.005),
            shimmer_frac=np.full(len(real_voi), 0.025),
            n_samples=len(real_voi) * HOP,
        )
        real_sp = np.asarray([(int(p["p_start"]), int(p["p_end"])) for p in utt["phones"]], dtype=int)

        plans, syn_f0, syn_voi, gain_fr, _ = _s10_renderer._predict_en_prosody_stage10_or_fallback(
            text,
            base_f0_hz=float(kb10.speaker_f0_med_hz),
            speed=1.0,
            pause_scale=1.0,
            range_sc=1.0,
            clause_pos=(0.0, 1.0),
            is_clause_final=True,
            is_question=None,
            focus_spans=None,
            seed=STUDIO_SEED,
        )
        base_ctrl, _ = _s10_renderer.build_en_stage10_control(
            plans,
            syn_f0,
            syn_voi,
            kb10,
            taper_vec=_s10_renderer._NATIVE_LJSPEECH_TAPER_24,
            contrast_bell_peak=0.0,
            gv_strength=0.0,
            gain_scale=0.14,
            gain_db_frames=gain_fr,
        )
        syn_sp = np.asarray([(int(p["start_fr"]), int(p["end_fr"])) for p in plans if not p.get("is_pause")], dtype=int)
        if len(syn_sp) != len(real_sp):
            continue

        n_r = len(real_voi)
        speech = np.zeros(n_r, dtype=bool)
        for a, b in real_sp:
            speech[max(0, a) : min(n_r, b)] = True
        r_lvl = log_frame_level(real_ctrl.log_env)
        active = speech & (real_voi | (r_lvl > np.percentile(r_lvl[speech], 90) - 34.0 / DB_PER_NEPER))
        _, ref_motion = phone_components(real_ctrl.log_env, real_sp, active, real_voi)

        for arm in PILOT_ARMS:
            mod_ctrl, _ = apply_pilot_arm(base_ctrl, plans, bank, arm)
            on_real = put_on_clock(mod_ctrl, syn_sp, real_ctrl, real_sp)
            matched = active & (on_real.voiced == real_voi)
            err = (on_real.log_env - real_ctrl.log_env) * DB_PER_NEPER
            shape_on = on_real.log_env - on_real.log_env.mean(axis=1, keepdims=True)
            shape_re = real_ctrl.log_env - real_ctrl.log_env.mean(axis=1, keepdims=True)
            _, arm_motion = phone_components(on_real.log_env, real_sp, matched, real_voi)
            mot_err = (arm_motion - ref_motion) * DB_PER_NEPER
            arm_metrics[arm].append({
                "env_rmse_db": float(np.sqrt(np.mean(err[matched] ** 2))),
                "shape_rmse_db": float(np.sqrt(np.mean(((shape_on - shape_re)[matched] * DB_PER_NEPER) ** 2))),
                "motion_rms_db": float(np.sqrt(np.mean((arm_motion[matched] * DB_PER_NEPER) ** 2))),
                "motion_err_db": float(np.sqrt(np.mean(mot_err[matched] ** 2))),
            })

    summary = {
        arm: {
            k: round(float(np.mean([r[k] for r in rows])), 3)
            for k in ("env_rmse_db", "shape_rmse_db", "motion_rms_db", "motion_err_db")
        }
        if rows
        else {}
        for arm, rows in arm_metrics.items()
    }
    log(f"[Step2-Pilot-LJHeldout] n={len(arm_metrics['Base'])} | {summary}", flush=True)
    return summary


def _measure_cepstral_dynamics(wav_path: Path) -> dict[str, dict[str, float]]:
    """Measure temporal std & frame-to-frame flux across cepstral bands matching Step 1c diagnostics."""
    w = read_wav_24k(wav_path)
    env, _, voiced, _ = analyze_true_harmonic_env(w, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=0.50)
    lvl = log_frame_level(env)
    act = voiced | (lvl > np.percentile(lvl, 90) - 34.0 / DB_PER_NEPER)
    m2 = act[:-1] & act[1:]
    cep = log_env_to_cep(env, n_cep=64)
    out: dict[str, dict[str, float]] = {}
    for name, lo, hi in (("c0", 0, 1), ("c1_7", 1, 8), ("c8_23", 8, 24), ("c24_63", 24, 64)):
        c_sub = np.zeros_like(cep)
        c_sub[:, lo:hi] = cep[:, lo:hi]
        e_sub = cep_to_log_env(c_sub, n_bins=env.shape[1]) * DB_PER_NEPER
        ea = e_sub[act]
        std_val = float(np.sqrt(np.mean((ea - ea.mean(axis=0, keepdims=True)) ** 2)))
        flux_val = float(np.sqrt(np.mean(np.diff(e_sub, axis=0)[m2] ** 2))) if np.any(m2) else 0.0
        out[name] = {"temporal_std_db": round(std_val, 3), "frame_flux_db": round(flux_val, 3)}
    return out


def _l2_norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-12 else v


def _seam_jump_stats(
    voc_ctrl: LarynxControl,
    phone_plans: Sequence[dict[str, Any]],
    diphone_voiced: Sequence[int],
    seam_voiced: Sequence[int],
) -> dict[str, list[float]]:
    """Compute shape & power frame-to-frame jumps on post-projection LarynxControl."""
    env = voc_ctrl.log_env
    sh = env - env.mean(axis=1, keepdims=True)
    diff_sh = np.sqrt(np.mean((np.diff(sh, axis=0) * DB_PER_NEPER) ** 2, axis=1))
    diph_set = {f - 1 for f in diphone_voiced if 0 < f < len(env)}
    seam_set = {f - 1 for f in seam_voiced if 0 < f < len(env)}

    speech = np.zeros(len(env), dtype=bool)
    for p in phone_plans:
        if not p.get("is_pause", False):
            speech[max(0, int(p["start_fr"])) : min(len(env), int(p["end_fr"]))] = True

    diph_vals = [float(diff_sh[i]) for i in sorted(diph_set)]
    seam_vals = [float(diff_sh[i]) for i in sorted(seam_set)]
    interior_vals = [
        float(diff_sh[i])
        for i in range(len(diff_sh))
        if (i not in diph_set)
        and (i not in seam_set)
        and speech[i]
        and speech[i + 1]
        and voc_ctrl.voiced[i]
        and voc_ctrl.voiced[i + 1]
    ]
    return {"diphone": diph_vals, "seam": seam_vals, "interior": interior_vals}


def evaluate_pilot_bdl_dev(
    bank: UnitSelectionVoiceBank,
    *,
    out_dir: Path = OUT,
    run_judge: bool = True,
    log=print,
) -> dict[str, Any]:
    """Synthesize 4 arms x 10 BDL DEV_KEYS and run full post-render audit (no HTML pack yet)."""
    mf = json.loads(RULER_MANIFEST.read_text(encoding="utf-8"))
    by_key = {str(t["key"]): t for t in mf["trials"]}
    bdl_enroll = [REPO_ROOT / p for p in mf["enrollment"]["bdl"]]
    rms_enroll = [REPO_ROOT / p for p in mf["enrollment"]["rms"]]
    bdl_prof = extract_clone_profile_from_wavs(bdl_enroll, name="bdl_pilot", profile_id="en_nat_step2_pilot_bdl")

    with HELDOUT_PKL.open("rb") as f:
        ho = pickle.load(f)
    lj_donor_refs = [REPO_ROOT / u["wav_path"] for u in ho["utterances"][:12]]

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    with eng._clone_lock:
        eng._clone_profiles["en_nat_step2_pilot_bdl"] = bdl_prof

    from pybot_webui import crossling as _cw
    real_s10 = _cw.build_stage10_en_control
    real_render = eng._render_larynx_v2

    def _synth(text: str, arm: str, extra: dict[str, Any] | None = None):
        s10_hits = 0
        captured_voc: list[LarynxControl] = []
        diag: dict[str, Any] = {}

        def _s10_spy(*a, **kw):
            nonlocal s10_hits
            s10_hits += 1
            return real_s10(*a, **kw)

        def _render_spy(ctrl, **kw):
            captured_voc.append(ctrl.copy())
            return real_render(ctrl, **kw)

        vp = {
            "engine_mode": "studio",
            "clone_profile_id": "en_nat_step2_pilot_bdl",
            "clone_f0": True,
            "clone_rate": False,
            "seed": STUDIO_SEED,
        }
        if extra:
            vp.update(extra)

        with patch.object(_cw, "build_stage10_en_control", _s10_spy), patch.object(
            eng, "_render_larynx_v2", _render_spy
        ), patch_stage10_pilot_arm(bank, arm, diag):
            clip = eng.synthesize_segment(text, vp)
        if s10_hits != 1 or len(captured_voc) != 1:
            raise RuntimeError(f"Expected 1 Stage10 & 1 vocoder call, got {s10_hits}, {len(captured_voc)}")
        return clip, captured_voc[0], diag

    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    agg_jumps: dict[str, dict[str, list[float]]] = {
        a: {"diphone": [], "seam": [], "interior": []} for a in PILOT_ARMS
    }
    agg_dyn: dict[str, list[dict[str, Any]]] = {a: [] for a in PILOT_ARMS}
    wav_map: dict[tuple[str, str], Path] = {}

    for key in DEV_KEYS:
        tr = by_key[key]
        text = str(tr["text"])
        human_mel = mel_frames(visible_wave(sf.read(REPO_ROOT / tr["human"], dtype="float64")[0]), SR)
        f5_mel = mel_frames(visible_wave(sf.read(RULER_AUDIO / key / "f5.flac", dtype="float64")[0]), SR)

        sounds: dict[str, np.ndarray] = {}
        arm_diags: dict[str, dict[str, Any]] = {}
        voc_ctrls: dict[str, LarynxControl] = {}
        for arm in PILOT_ARMS:
            clip, v_ctrl, dg = _synth(text, arm)
            sounds[arm] = clip.samples
            arm_diags[arm] = dg
            voc_ctrls[arm] = v_ctrl

        tmp_eq = out_dir / "_tmp_eq" / key
        eq_db = equalized_wavs(tmp_eq, sounds, target_db=-20.0)
        mel_h, mel_f5, sanity, durs, jumps_row = {}, {}, {}, {}, {}

        base_plans = arm_diags["Base"].get("phone_plans", [])
        vit_diph = arm_diags["Viterbi_traj"].get("diphone_voiced_joins", [])
        vit_seam = arm_diags["Viterbi_traj"].get("non_diphone_voiced_seams", [])

        for arm in PILOT_ARMS:
            src_w = tmp_eq / f"{arm}.wav"
            dst_w = audio_dir / f"{key}__{arm}.wav"
            dst_w.write_bytes(src_w.read_bytes())
            src_w.unlink()
            wav_map[(key, arm)] = dst_w

            w_arr, _ = sf.read(dst_w, dtype="float64")
            sanity[arm] = bool(check_wav_sanity(w_arr, SR)["ok"])
            mel_h[arm] = round(float(wave_metrics(w_arr, human_mel)["mel_lsd_db"]), 3)
            mel_f5[arm] = round(float(wave_metrics(w_arr, f5_mel)["mel_lsd_db"]), 3)
            durs[arm] = round(len(sounds[arm]) / float(SR), 4)

            if abs(durs[arm] - durs["Base"]) > 0.005:
                raise RuntimeError(f"Post-render timing drift on {key}/{arm}: {durs[arm]} vs {durs['Base']}")

            agg_dyn[arm].append(_measure_cepstral_dynamics(dst_w))
            if arm in ("Viterbi_traj", "Local_rev_placebo"):
                js = _seam_jump_stats(voc_ctrls[arm], base_plans, vit_diph, vit_seam)
            elif arm == "Matched_mean":
                js = _seam_jump_stats(
                    voc_ctrls[arm],
                    base_plans,
                    arm_diags["Matched_mean"].get("diphone_voiced_joins", []),
                    arm_diags["Matched_mean"].get("non_diphone_voiced_seams", []),
                )
            else:
                js = _seam_jump_stats(voc_ctrls[arm], base_plans, vit_diph, vit_seam)
            for k_j, vals in js.items():
                agg_jumps[arm][k_j].extend(vals)
            jumps_row[arm] = {
                k_j: (round(float(np.mean(vals)), 3) if vals else None) for k_j, vals in js.items()
            }

        tmp_eq.rmdir()
        rows.append({
            "key": key,
            "text": text,
            "durations_s": durs,
            "equalized_dbfs": round(eq_db, 3),
            "wav_sanity_ok": sanity,
            "coverage_ratio": {
                a: arm_diags[a]["coverage_ratio"] for a in ("Matched_mean", "Viterbi_traj", "Local_rev_placebo")
            },
            "viterbi_diphone_joins": arm_diags["Viterbi_traj"]["diphone_joins"],
            "viterbi_total_joins": arm_diags["Viterbi_traj"]["total_joins"],
            "power_align_db": {
                a: arm_diags[a]["power_align_db"] for a in ("Matched_mean", "Viterbi_traj", "Local_rev_placebo")
            },
            "bap_max_diff": {
                a: arm_diags[a]["bap_max_diff"] for a in ("Matched_mean", "Viterbi_traj", "Local_rev_placebo")
            },
            "mel_lsd_vs_human_db": mel_h,
            "mel_lsd_vs_f5_db": mel_f5,
            "mean_jump_db_fr": jumps_row,
        })

    if (out_dir / "_tmp_eq").is_dir():
        (out_dir / "_tmp_eq").rmdir()

    # Controllability check on Viterbi_traj (2 sentences)
    ctrl_checks: list[dict[str, Any]] = []
    for key in ("bdl_a0051", "bdl_a0223"):
        txt = str(by_key[key]["text"])
        c_s085, _, _ = _synth(txt, "Viterbi_traj", {"speed": 0.85})
        c_s100, _, _ = _synth(txt, "Viterbi_traj", {"speed": 1.00})
        c_s118, _, _ = _synth(txt, "Viterbi_traj", {"speed": 1.18})
        c_p060, _, _ = _synth(txt, "Viterbi_traj", {"pause_scale": 0.60})
        c_p160, _, _ = _synth(txt, "Viterbi_traj", {"pause_scale": 1.60})
        c_pm3, _, _ = _synth(txt, "Viterbi_traj", {"pitch_shift_st": -3.0})
        c_pp3, _, _ = _synth(txt, "Viterbi_traj", {"pitch_shift_st": 3.0})
        c_pr07, v_lo, _ = _synth(txt, "Viterbi_traj", {"pitch_range": 0.70})
        c_pr14, v_hi, _ = _synth(txt, "Viterbi_traj", {"pitch_range": 1.40})

        speed_ok = c_s085.duration_s > c_s100.duration_s > c_s118.duration_s
        pause_ok = c_p160.duration_s > c_p060.duration_s
        shift_st = 12.0 * float(np.log2(c_pp3.f0_median_hz / max(1.0, c_pm3.f0_median_hz)))
        pitch_ok = (c_pm3.f0_median_hz < c_s100.f0_median_hz < c_pp3.f0_median_hz) and (5.0 <= shift_st <= 7.0)
        f_lo = 12.0 * np.log2(v_lo.f0_hz[v_lo.voiced & (v_lo.f0_hz > 40.0)])
        f_hi = 12.0 * np.log2(v_hi.f0_hz[v_hi.voiced & (v_hi.f0_hz > 40.0)])
        iqr_lo = float(np.percentile(f_lo, 75) - np.percentile(f_lo, 25))
        iqr_hi = float(np.percentile(f_hi, 75) - np.percentile(f_hi, 25))
        ctrl_checks.append({
            "key": key,
            "speed_durs_s": [round(c_s085.duration_s, 3), round(c_s100.duration_s, 3), round(c_s118.duration_s, 3)],
            "speed_ok": speed_ok,
            "pause_durs_s": [round(c_p060.duration_s, 3), round(c_p160.duration_s, 3)],
            "pause_ok": pause_ok,
            "pitch_shift_meds_hz": [round(c_pm3.f0_median_hz, 2), round(c_s100.f0_median_hz, 2), round(c_pp3.f0_median_hz, 2)],
            "pitch_shift_span_st": round(shift_st, 2),
            "pitch_shift_ok": pitch_ok,
            "pitch_range_iqr_st": [round(iqr_lo, 2), round(iqr_hi, 2)],
            "pitch_range_ok": iqr_hi > iqr_lo,
        })

    # Separate axes: Whisper ASR intelligibility + ECAPA (BDL target, LJSpeech donor leakage, RMS foil)
    asr_summary: dict[str, Any] = {}
    ecapa_summary: dict[str, Any] = {}
    if run_judge:
        from tools.judge.judge_cli import (
            JudgeModels,
            _edit_distance,
            compute_asr_error,
            load_audio_16k_mono,
            normalize_for_wer,
        )

        jm = JudgeModels(load_asr=True)
        centroids: dict[str, np.ndarray] = {}
        for ref_name, paths in (("bdl", bdl_enroll), ("lj_donor", lj_donor_refs), ("rms_foil", rms_enroll)):
            embs = [jm.embed(load_audio_16k_mono(p)) for p in paths]
            centroids[ref_name] = _l2_norm(np.mean(np.stack(embs, axis=0), axis=0))

        per_item_judge: dict[str, list[dict[str, Any]]] = {a: [] for a in PILOT_ARMS}
        for key in DEV_KEYS:
            txt = str(by_key[key]["text"])
            ref_words = normalize_for_wer(txt)
            for arm in PILOT_ARMS:
                wp = wav_map[(key, arm)]
                w16 = load_audio_16k_mono(wp)
                hyp = jm.transcribe(w16, "en")
                hyp_words = normalize_for_wer(hyp)
                edits = _edit_distance(ref_words, hyp_words)
                _, wer = compute_asr_error(txt, hyp, "en")
                emb = jm.embed(w16)
                per_item_judge[arm].append({
                    "key": key,
                    "wer": round(wer, 4),
                    "edits": int(edits),
                    "ref_words": len(ref_words),
                    "asr_text": hyp,
                    "sim_bdl": float(np.dot(emb, centroids["bdl"])),
                    "sim_lj_donor": float(np.dot(emb, centroids["lj_donor"])),
                    "sim_rms_foil": float(np.dot(emb, centroids["rms_foil"])),
                })

        for arm in PILOT_ARMS:
            its = per_item_judge[arm]
            tot_ref = sum(i["ref_words"] for i in its)
            tot_ed = sum(i["edits"] for i in its)
            mean_bdl = float(np.mean([i["sim_bdl"] for i in its]))
            mean_lj = float(np.mean([i["sim_lj_donor"] for i in its]))
            mean_rms = float(np.mean([i["sim_rms_foil"] for i in its]))
            asr_summary[arm] = {
                "mean_wer": round(float(np.mean([i["wer"] for i in its])), 4),
                "total_edits": int(tot_ed),
                "total_ref_words": int(tot_ref),
                "corpus_wer": round(float(tot_ed / max(1, tot_ref)), 4),
                "per_sentence": [{"key": i["key"], "edits": i["edits"], "wer": i["wer"], "asr": i["asr_text"]} for i in its],
            }
            ecapa_summary[arm] = {
                "sim_bdl": round(mean_bdl, 4),
                "sim_lj_donor": round(mean_lj, 4),
                "sim_rms_foil": round(mean_rms, 4),
                "bdl_vs_rms_margin": round(mean_bdl - mean_rms, 4),
                "bdl_vs_lj_margin": round(mean_bdl - mean_lj, 4),
            }

        edits_vit = np.array([i["edits"] for i in per_item_judge["Viterbi_traj"]])
        edits_bas = np.array([i["edits"] for i in per_item_judge["Base"]])
        edits_mpm = np.array([i["edits"] for i in per_item_judge["Matched_mean"]])
        asr_summary["paired_edit_diffs"] = {
            "viterbi_minus_base": int(np.sum(edits_vit - edits_bas)),
            "viterbi_minus_matched_mean": int(np.sum(edits_vit - edits_mpm)),
        }

    # Aggregate continuity & dynamics
    jump_summary = {
        arm: {
            k: {
                "n": len(vals),
                "mean_db_fr": round(float(np.mean(vals)), 3) if vals else None,
                "p95_db_fr": round(float(np.percentile(vals, 95)), 3) if vals else None,
            }
            for k, vals in kinds.items()
        }
        for arm, kinds in agg_jumps.items()
    }
    dyn_summary = {
        arm: {
            band: {
                m: round(float(np.mean([r[band][m] for r in agg_dyn[arm]])), 3)
                for m in ("temporal_std_db", "frame_flux_db")
            }
            for band in ("c0", "c1_7", "c8_23", "c24_63")
        }
        for arm in PILOT_ARMS
    }

    lj_heldout = evaluate_heldout_lj_trajectories(bank, n_utts=10, log=log)

    audit_doc = {
        "schema": "en-nat-step2-pilot-audit-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rerun_command": r"D:\Anaconda\python.exe -X utf8 -B -m tools.naturalness.en_nat_step2_pilot",
        "runtime_neural_weights_mb": 0.0,
        "n_dev_sentences": len(rows),
        "coverage_mean": round(float(np.mean([r["coverage_ratio"]["Viterbi_traj"] for r in rows])), 4),
        "diphone_join_rate": round(
            float(sum(r["viterbi_diphone_joins"] for r in rows) / max(1, sum(r["viterbi_total_joins"] for r in rows))),
            4,
        ),
        "all_wav_sanity_ok": all(all(r["wav_sanity_ok"].values()) for r in rows),
        "max_duration_drift_s": round(
            max(abs(r["durations_s"][a] - r["durations_s"]["Base"]) for r in rows for a in PILOT_ARMS), 4
        ),
        "seam_jump_stats": jump_summary,
        "cepstral_dynamics": dyn_summary,
        "mean_mel_lsd_vs_human_db": {
            a: round(float(np.mean([r["mel_lsd_vs_human_db"][a] for r in rows])), 3) for a in PILOT_ARMS
        },
        "mean_mel_lsd_vs_f5_db": {
            a: round(float(np.mean([r["mel_lsd_vs_f5_db"][a] for r in rows])), 3) for a in PILOT_ARMS
        },
        "lj_heldout_trajectory_check": lj_heldout,
        "whisper_intelligibility": asr_summary,
        "ecapa_speaker_and_donor_leakage": ecapa_summary,
        "controllability_checks": ctrl_checks,
        "all_controllability_passed": all(
            c["speed_ok"] and c["pause_ok"] and c["pitch_shift_ok"] and c["pitch_range_ok"] for c in ctrl_checks
        ),
        "rows": rows,
    }
    write_json(out_dir / "pilot_audit.json", audit_doc)
    _write_summary_md(out_dir / "summary.md", audit_doc)
    return audit_doc


def _write_summary_md(path: Path, doc: dict[str, Any]) -> None:
    lines = [
        "# Step 2 Zero-Leakage Viterbi Pilot Audit (200 LJSpeech utts)",
        "",
        f"- Runtime ML weights: `{doc['runtime_neural_weights_mb']} MB`",
        f"- Coverage: `{doc['coverage_mean']}` | Contiguous diphone rate: `{doc['diphone_join_rate']}` | Max timing drift: `{doc['max_duration_drift_s']} s`",
        f"- WAV sanity OK: `{doc['all_wav_sanity_ok']}` | Controllability OK: `{doc['all_controllability_passed']}`",
        "",
        "## Cepstral Dynamics (`temporal_std` / `frame_flux`, dB)",
        "",
        "| Arm | c0 std / flux | c1..7 std / flux | c8..23 std / flux | c24..63 std / flux |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in PILOT_ARMS:
        d = doc["cepstral_dynamics"][arm]
        lines.append(
            f"| `{arm}` | {d['c0']['temporal_std_db']} / {d['c0']['frame_flux_db']} | "
            f"{d['c1_7']['temporal_std_db']} / {d['c1_7']['frame_flux_db']} | "
            f"{d['c8_23']['temporal_std_db']} / {d['c8_23']['frame_flux_db']} | "
            f"{d['c24_63']['temporal_std_db']} / {d['c24_63']['frame_flux_db']} |"
        )
    if doc["whisper_intelligibility"]:
        lines.extend(["", "## Intelligibility & Donor Leakage (Separate Axes)", "", "| Arm | Corpus WER (edits) | sim_bdl | sim_lj_donor | sim_rms_foil | bdl-rms | bdl-lj |", "|---|---:|---:|---:|---:|---:|---:|"])
        for arm in PILOT_ARMS:
            w = doc["whisper_intelligibility"][arm]
            e = doc["ecapa_speaker_and_donor_leakage"][arm]
            lines.append(
                f"| `{arm}` | {w['corpus_wer']} ({w['total_edits']}/{w['total_ref_words']}) | "
                f"{e['sim_bdl']} | {e['sim_lj_donor']} | {e['sim_rms_foil']} | "
                f"{e['bdl_vs_rms_margin']} | {e['bdl_vs_lj_margin']} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 2 Pilot: G2/G3 audit + 200-utt Viterbi pilot.")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--n-utts", type=int, default=200)
    ap.add_argument("--skip-step1-audit", action="store_true")
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--reuse-bank", action="store_true")
    args = ap.parse_args()

    if not args.skip_step1_audit:
        audit_step1_g2_vs_g3(out_dir=args.out_dir)

    bank_path = args.out_dir / "pilot_lj200_bank.npz"
    if args.reuse_bank and bank_path.is_file():
        bank = UnitSelectionVoiceBank.load_npz(bank_path)
    else:
        bank, _ = build_pilot_lj_bank(n_utts=args.n_utts, out_path=bank_path)

    doc = evaluate_pilot_bdl_dev(bank, out_dir=args.out_dir, run_judge=(not args.skip_judge))
    print(
        f"[Step2-Pilot-Done] cov={doc['coverage_mean']} diph={doc['diphone_join_rate']} "
        f"c8_23_vit={doc['cepstral_dynamics']['Viterbi_traj']['c8_23']} "
        f"ecapa={doc['ecapa_speaker_and_donor_leakage']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
