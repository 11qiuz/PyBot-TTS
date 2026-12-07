"""Step 3 Quantitative Pre-Screen: Stage A (taper trace), Stage B (controllability), Stage C (ablations).

Strictly 0.0 MB runtime neural network weights (`en_nat_step3_diag` runs all synthesis
before optionally loading Whisper/ECAPA judges). Makes zero edits to production files
and generates zero blind listening packs.

Run:
    PYTHONPATH = D:\\ZaWu\\PyBotTTS\\PyBot-TTS;D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-eval-site;D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-ruler-site
    D:\\Anaconda\\python.exe -X utf8 -B -m tools.naturalness.en_nat_step3_diag
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any
from unittest.mock import patch

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, REPO_ROOT, SR
from exp_20_pybot_larynx.clone import xling_profile as _xp
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile, extract_clone_profile_from_wavs
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.multilingual import knowledge_ipa_native as _kn
from exp_20_pybot_larynx.multilingual import renderer as _mr
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui import engine as _eng_mod
from pybot_webui.engine import LarynxStudioEngine, apply_voice_params

from .en_nat_step1 import DEV_KEYS, RULER_MANIFEST, STUDIO_SEED, log_frame_level
from .en_nat_step1b_diag import DIAG_KEYS
from .en_nat_step2_clone_ab import _band_stats_wav, _l2_norm, _to_16k
from .m14_probe import DB_PER_NEPER
from .m15_lj_data import write_json

OUT = EXP_DIR / "samples" / "en_nat_step3_diag"
STAGE_A_2_KEYS: tuple[str, ...] = ("bdl_a0051", "bdl_a0286")
PILOT_5_KEYS: tuple[str, ...] = DIAG_KEYS
DISJOINT_DEV_5_KEYS: tuple[str, ...] = tuple(k for k in DEV_KEYS if k not in set(DIAG_KEYS))
NEURAL_MODULES: tuple[str, ...] = (
    "torch",
    "onnxruntime",
    "faster_whisper",
    "speechbrain",
    "transformers",
    "ctranslate2",
)

# Studio_release vs MultiS13_male_hq baseline deficit on PILOT_5_KEYS:
# c1..7 std: 7.350 - 6.627 = 0.723 -> half = 0.36
# c1..7 flux: 2.006 - 1.878 = 0.128 -> half = 0.065
TAPER_STD_HALF_DEFICIT = 0.36
TAPER_FLUX_HALF_DEFICIT = 0.065


def band_stats_ctrl(ctrl: LarynxControl) -> dict[str, Any]:
    """Compute exact Step 2 cepstral band dynamics directly on a `LarynxControl`."""
    env = np.asarray(ctrl.log_env, dtype=np.float64)
    voiced = np.asarray(ctrl.voiced, dtype=bool)
    lvl = log_frame_level(env)
    act = voiced | (lvl > np.percentile(lvl, 90) - 34.0 / DB_PER_NEPER)
    m2 = act[:-1] & act[1:]
    cep = log_env_to_cep(env, n_cep=64)
    q8 = float(np.median(np.linalg.norm(cep[voiced, 8:24], axis=1))) if np.any(voiced) else 0.0
    out: dict[str, Any] = {
        "q8_24": round(q8, 3),
        "voiced_frames": int(np.sum(voiced)),
        "total_frames": int(len(voiced)),
    }
    for name, lo, hi in (("c1_7", 1, 8), ("c8_23", 8, 24)):
        c_sub = np.zeros_like(cep)
        c_sub[:, lo:hi] = cep[:, lo:hi]
        e_sub = cep_to_log_env(c_sub, n_bins=env.shape[1]) * DB_PER_NEPER
        ea = e_sub[act]
        std_val = float(np.sqrt(np.mean((ea - ea.mean(axis=0, keepdims=True)) ** 2))) if len(ea) else 0.0
        flux_val = float(np.sqrt(np.mean(np.diff(e_sub, axis=0)[m2] ** 2))) if np.any(m2) else 0.0
        out[name] = {
            "temporal_std_db": round(std_val, 3),
            "frame_flux_db": round(flux_val, 3),
        }
    return out


def make_isolated_contrast_profile(
    base_prof: VoiceCloneProfile,
    *,
    profile_id: str,
    f0_ratio: float = 1.0,
    rate_ratio: float = 1.0,
) -> VoiceCloneProfile:
    """Create a profile differing ONLY in F0 or ONLY in syllable rate (spectral fields untouched)."""
    habit = dict(base_prof.speaking_habit) if isinstance(base_prof.speaking_habit, dict) else {}
    new_f0_med = float(base_prof.f0_median_hz) * float(f0_ratio)
    new_f0_p10 = float(base_prof.f0_p10_hz) * float(f0_ratio) if base_prof.f0_p10_hz > 0.0 else 0.0
    new_f0_p90 = float(base_prof.f0_p90_hz) * float(f0_ratio) if base_prof.f0_p90_hz > 0.0 else 0.0
    new_rate = float(base_prof.syllable_rate_hz) * float(rate_ratio)
    if habit:
        if f0_ratio != 1.0:
            habit["f0_median_hz"] = new_f0_med
        if rate_ratio != 1.0:
            habit["syllables_per_sec"] = new_rate
    return replace(
        base_prof,
        profile_id=profile_id,
        name=profile_id,
        f0_median_hz=new_f0_med,
        f0_p10_hz=new_f0_p10,
        f0_p90_hz=new_f0_p90,
        syllable_rate_hz=new_rate,
        speaking_habit=habit,
    )


def _voiced_f0_stats(ctrl: LarynxControl) -> dict[str, float]:
    voiced = np.asarray(ctrl.voiced, dtype=bool) & (np.asarray(ctrl.f0_hz, dtype=np.float64) > 40.0)
    if not np.any(voiced):
        return {"f0_med_hz": 0.0, "f0_p90_p10_st": 0.0, "f0_std_st": 0.0, "n_voiced": 0}
    f0 = np.asarray(ctrl.f0_hz, dtype=np.float64)[voiced]
    st = 12.0 * np.log2(f0 / float(np.median(f0)))
    return {
        "f0_med_hz": round(float(np.median(f0)), 3),
        "f0_p90_p10_st": round(float(np.percentile(st, 90) - np.percentile(st, 10)), 4),
        "f0_std_st": round(float(np.std(st)), 4),
        "n_voiced": int(np.sum(voiced)),
    }


def _longest_internal_unvoiced_gap_frames(ctrl: LarynxControl) -> int:
    v = np.asarray(ctrl.voiced, dtype=bool)
    idx = np.flatnonzero(v)
    if len(idx) < 2:
        return 0
    sub = v[idx[0] : idx[-1] + 1]
    best = 0
    cur = 0
    for val in sub:
        if not val:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return int(best)


def _mean_band_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "q8_24": round(float(np.mean([r["q8_24"] for r in rows])), 3),
        "c1_7": {
            "temporal_std_db": round(float(np.mean([r["c1_7"]["temporal_std_db"] for r in rows])), 3),
            "frame_flux_db": round(float(np.mean([r["c1_7"]["frame_flux_db"] for r in rows])), 3),
        },
        "c8_23": {
            "temporal_std_db": round(float(np.mean([r["c8_23"]["temporal_std_db"] for r in rows])), 3),
            "frame_flux_db": round(float(np.mean([r["c8_23"]["frame_flux_db"] for r in rows])), 3),
        },
    }


def evaluate_stage_a_taper_gate(
    default_stats: dict[str, Any],
    zero_c1_7_stats: dict[str, Any],
) -> dict[str, Any]:
    """Check whether zeroing c1..7 English taper recovers >= half the Studio-to-Multi deficit."""
    d_std = float(zero_c1_7_stats["c1_7"]["temporal_std_db"]) - float(default_stats["c1_7"]["temporal_std_db"])
    d_flux = float(zero_c1_7_stats["c1_7"]["frame_flux_db"]) - float(default_stats["c1_7"]["frame_flux_db"])
    std_pass = d_std >= TAPER_STD_HALF_DEFICIT
    flux_pass = d_flux >= TAPER_FLUX_HALF_DEFICIT
    return {
        "delta_c1_7_std_db": round(d_std, 3),
        "delta_c1_7_flux_db": round(d_flux, 3),
        "threshold_std_db": TAPER_STD_HALF_DEFICIT,
        "threshold_flux_db": TAPER_FLUX_HALF_DEFICIT,
        "std_pass": bool(std_pass),
        "flux_pass": bool(flux_pass),
        "taper_primary_pass": bool(std_pass and flux_pass),
    }


def evaluate_stage_c_gates(
    *,
    pilot_asr: dict[str, dict[str, Any]],
    pilot_ecapa: dict[str, dict[str, Any]],
    pilot_dyn: dict[str, dict[str, Any]],
    disjoint_asr: dict[str, dict[str, Any]],
    pooled_asr: dict[str, dict[str, Any]],
    pooled_ecapa: dict[str, dict[str, Any]],
    addon_controls_ok: dict[str, bool],
) -> dict[str, Any]:
    """Evaluate Codex kill criteria for Fixed_Male_HQ and single-variable add-ons."""
    fm_p_ed = int(pilot_asr["Fixed_Male_HQ"]["total_edits"])
    fm_p_sim = float(pilot_ecapa["Fixed_Male_HQ"]["sim_bdl"])
    fm_p_mar = float(pilot_ecapa["Fixed_Male_HQ"]["bdl_vs_rms_margin"])
    fm_p_c8 = float(pilot_dyn["Fixed_Male_HQ"]["c8_23"]["temporal_std_db"])
    pilot_repl_ok = (fm_p_ed <= 2) and (fm_p_sim >= 0.37) and (fm_p_mar >= 0.30) and (fm_p_c8 >= 3.80)

    old_dis_ed = int(disjoint_asr["Old_PyBot_Studio"]["total_edits"])
    fm_dis_ed = int(disjoint_asr["Fixed_Male_HQ"]["total_edits"])
    disjoint_noninferior_ok = fm_dis_ed <= old_dis_ed

    base_pool_ed = int(pooled_asr["Fixed_Male_HQ"]["total_edits"])
    base_pool_sim = float(pooled_ecapa["Fixed_Male_HQ"]["sim_bdl"])
    addon_verdicts: dict[str, Any] = {}
    for arm in ("Route_AutoMultiReg_HQ", "Fixed_Male_HQ_Habit0", "Fixed_Male_HQ_DeepHabit"):
        if arm not in pooled_asr:
            continue
        ed = int(pooled_asr[arm]["total_edits"])
        sim = float(pooled_ecapa[arm]["sim_bdl"])
        ctrl_ok = bool(addon_controls_ok.get(arm, True))
        edits_ok = ed <= base_pool_ed
        sim_ok = (sim - base_pool_sim) >= -0.01
        keep = bool(ctrl_ok and edits_ok and sim_ok)
        addon_verdicts[arm] = {
            "pooled_edits": ed,
            "delta_edits_vs_fixed": ed - base_pool_ed,
            "pooled_sim_bdl": round(sim, 4),
            "delta_sim_vs_fixed": round(sim - base_pool_sim, 4),
            "controls_ok": ctrl_ok,
            "edits_ok": edits_ok,
            "sim_ok": sim_ok,
            "verdict": "KEEP" if keep else "DISCARD",
        }

    return {
        "fixed_male_hq_pilot_replication": {
            "edits": fm_p_ed,
            "sim_bdl": round(fm_p_sim, 4),
            "bdl_vs_rms_margin": round(fm_p_mar, 4),
            "c8_23_std_db": round(fm_p_c8, 3),
            "passed": bool(pilot_repl_ok),
        },
        "fixed_male_hq_disjoint_dev": {
            "fixed_male_hq_edits": fm_dis_ed,
            "old_pybot_edits": old_dis_ed,
            "noninferior_passed": bool(disjoint_noninferior_ok),
        },
        "addon_verdicts": addon_verdicts,
    }


def _synth_s13(
    eng: LarynxStudioEngine,
    text: str,
    *,
    profile_id: str | None = "en_nat_s3_bdl",
    base_voice_policy: str = "male_s16",
    quality_tier: str = "hq",
    deep_habit: bool = False,
    habit_strength: float | None = None,
    clone_f0: bool = True,
    clone_rate: bool = False,
    speed: float = 1.0,
    pitch_shift_st: float = 0.0,
    pitch_range: float = 1.0,
    pause_scale: float = 1.0,
) -> Any:
    payload: dict[str, Any] = {
        "engine_mode": "multilingual_s13",
        "quality_tier": quality_tier,
        "base_voice_policy": base_voice_policy,
        "deep_habit": bool(deep_habit),
        "clone_f0": bool(clone_f0),
        "clone_rate": bool(clone_rate),
        "speed": float(speed),
        "pitch_shift_st": float(pitch_shift_st),
        "pitch_range": float(pitch_range),
        "pause_scale": float(pause_scale),
        "seed": STUDIO_SEED,
    }
    if profile_id:
        payload["clone_profile_id"] = profile_id
    if habit_strength is not None:
        payload["habit_imitation_strength"] = float(habit_strength)
    return eng.synthesize_segment(text, payload)


def run_stage_a(
    eng: LarynxStudioEngine,
    by_key: dict[str, Any],
    *,
    log=print,
) -> tuple[dict[str, Any], list[tuple[str, str, str, np.ndarray]]]:
    """Stage A: 6-stage low-band trace on 2 dev sentences + c1..7 taper counterfactual."""
    log("[Stage A] Running low-band c1..7 trace and taper counterfactual...", flush=True)
    real_native = _mr.build_multilingual_native_control
    real_utt = _mr.build_multilingual_native_utterance
    real_hq = _xp._apply_hq_stage
    real_clone_run = _xp._clone_single_run

    trace_rows: list[dict[str, Any]] = []
    for key in STAGE_A_2_KEYS:
        text = str(by_key[key]["text"])
        captured: dict[str, Any] = {}

        def _wrap_native(*args, **kwargs):
            kw0 = {**kwargs, "taper_vec": np.zeros(24, dtype=np.float64)}
            ctrl_0, meta_0 = real_native(*args, **kw0)
            captured["0_pre_taper_medoid"] = band_stats_ctrl(ctrl_0)
            captured["dp_meta_0"] = meta_0
            ctrl_1, meta_1 = real_native(*args, **kwargs)
            captured["1_post_taper_native"] = band_stats_ctrl(ctrl_1)
            captured["dp_meta_1"] = meta_1
            return ctrl_1, meta_1

        def _wrap_utt(*args, **kwargs):
            ctrl_2, meta_2 = real_utt(*args, **kwargs)
            captured["2_post_rules_pre_clone"] = band_stats_ctrl(ctrl_2)
            captured["utt_meta"] = {
                "base_id": meta_2.get("base_id"),
                "base_spec_id": meta_2.get("base_spec_id"),
                "dp_stats": meta_2.get("dp_stats"),
            }
            return ctrl_2, meta_2

        def _wrap_clone_run(*args, **kwargs):
            out = real_clone_run(*args, **kwargs)
            captured["clone_run"] = {
                "is_cross_lingual": bool(out[2].get("is_cross_lingual")),
                "src_profile_id": out[2].get("src_profile_id"),
                "manifold_mode": out[2].get("manifold_mode"),
                "xling_split_lsf": out[2].get("xling_split_lsf"),
                "mel_coral_ot": out[2].get("mel_coral_ot"),
                "speaking_habit": out[2].get("speaking_habit"),
            }
            return out

        def _wrap_hq(ctrl_in, *args, **kwargs):
            captured["3_post_clone_pre_hq"] = band_stats_ctrl(ctrl_in)
            ctrl_out, hq_meta = real_hq(ctrl_in, *args, **kwargs)
            captured["4_post_hq_pre_render"] = band_stats_ctrl(ctrl_out)
            v = np.asarray(ctrl_in.voiced, dtype=bool) & np.asarray(ctrl_out.voiced, dtype=bool)
            bap_diff = float(np.max(np.abs(ctrl_out.bap - ctrl_in.bap)))
            f0_med_in = float(np.median(ctrl_in.f0_hz[v])) if np.any(v) else 0.0
            f0_med_out = float(np.median(ctrl_out.f0_hz[v])) if np.any(v) else 0.0
            captured["hq_guard"] = {
                "voiced_changed": int(np.sum(ctrl_in.voiced != ctrl_out.voiced)),
                "bap_max_abs_diff": round(bap_diff, 6),
                "f0_med_delta_hz": round(f0_med_out - f0_med_in, 4),
                "hq_meta": hq_meta,
            }
            return ctrl_out, hq_meta

        with (
            patch("exp_20_pybot_larynx.multilingual.renderer.build_multilingual_native_control", _wrap_native),
            patch("exp_20_pybot_larynx.multilingual.renderer.build_multilingual_native_utterance", _wrap_utt),
            patch("exp_20_pybot_larynx.clone.xling_profile._clone_single_run", _wrap_clone_run),
            patch("exp_20_pybot_larynx.clone.xling_profile._apply_hq_stage", _wrap_hq),
        ):
            rec = _synth_s13(eng, text, profile_id="en_nat_s3_bdl", base_voice_policy="male_s16")
        captured["5_post_render_wav"] = _band_stats_wav(rec.samples)
        trace_rows.append({"key": key, "text": text, **captured})
        log(
            f"[Stage A Trace] {key}: "
            f"preT={captured['0_pre_taper_medoid']['c1_7']['temporal_std_db']}/{captured['0_pre_taper_medoid']['c1_7']['frame_flux_db']} -> "
            f"postT={captured['1_post_taper_native']['c1_7']['temporal_std_db']}/{captured['1_post_taper_native']['c1_7']['frame_flux_db']} -> "
            f"postR={captured['2_post_rules_pre_clone']['c1_7']['temporal_std_db']}/{captured['2_post_rules_pre_clone']['c1_7']['frame_flux_db']} -> "
            f"postC={captured['3_post_clone_pre_hq']['c1_7']['temporal_std_db']}/{captured['3_post_clone_pre_hq']['c1_7']['frame_flux_db']} -> "
            f"postHQ={captured['4_post_hq_pre_render']['c1_7']['temporal_std_db']}/{captured['4_post_hq_pre_render']['c1_7']['frame_flux_db']} -> "
            f"wav={captured['5_post_render_wav']['c1_7']['temporal_std_db']}/{captured['5_post_render_wav']['c1_7']['frame_flux_db']}",
            flush=True,
        )

    taper_zero_c1_7 = _kn.DEFAULT_MULTILINGUAL_TAPER_24.copy()
    taper_zero_c1_7[1:8] = 0.0
    taper_zero_c0_7 = _kn.DEFAULT_MULTILINGUAL_TAPER_24.copy()
    taper_zero_c0_7[0:8] = 0.0
    variants: dict[str, np.ndarray | None] = {
        "default_taper": None,
        "zero_c1_7_taper": taper_zero_c1_7,
        "zero_c0_7_taper": taper_zero_c0_7,
    }
    eval_keys = tuple(dict.fromkeys(STAGE_A_2_KEYS + PILOT_5_KEYS))
    cf_rows: dict[str, dict[str, Any]] = {v: {} for v in variants}
    judge_jobs: list[tuple[str, str, str, np.ndarray]] = []

    for vname, tvec in variants.items():
        if tvec is None:
            for key in eval_keys:
                text = str(by_key[key]["text"])
                rec = _synth_s13(eng, text, profile_id="en_nat_s3_bdl", base_voice_policy="male_s16")
                st = _band_stats_wav(rec.samples)
                cf_rows[vname][key] = st
                if key in PILOT_5_KEYS:
                    judge_jobs.append((f"stage_a::{vname}", key, text, _to_16k(rec.samples)))
        else:
            def _wrap_taper(*args, _tv=tvec, **kwargs):
                return real_native(*args, **{**kwargs, "taper_vec": _tv})

            with patch("exp_20_pybot_larynx.multilingual.renderer.build_multilingual_native_control", _wrap_taper):
                for key in eval_keys:
                    text = str(by_key[key]["text"])
                    rec = _synth_s13(eng, text, profile_id="en_nat_s3_bdl", base_voice_policy="male_s16")
                    st = _band_stats_wav(rec.samples)
                    cf_rows[vname][key] = st
                    if key in PILOT_5_KEYS and vname == "zero_c1_7_taper":
                        judge_jobs.append((f"stage_a::{vname}", key, text, _to_16k(rec.samples)))

    pilot_means = {v: _mean_band_summary([cf_rows[v][k] for k in PILOT_5_KEYS]) for v in variants}
    two_means = {v: _mean_band_summary([cf_rows[v][k] for k in STAGE_A_2_KEYS]) for v in variants}
    gate_5 = evaluate_stage_a_taper_gate(pilot_means["default_taper"], pilot_means["zero_c1_7_taper"])
    gate_2 = evaluate_stage_a_taper_gate(two_means["default_taper"], two_means["zero_c1_7_taper"])

    stage_a_data = {
        "schema": "en-nat-step3-stage-a-v1",
        "trace_keys": list(STAGE_A_2_KEYS),
        "pilot_keys": list(PILOT_5_KEYS),
        "default_taper_24": [round(float(x), 4) for x in _kn.DEFAULT_MULTILINGUAL_TAPER_24.tolist()],
        "stage_trace": trace_rows,
        "counterfactual_per_key": cf_rows,
        "counterfactual_2sent_mean": two_means,
        "counterfactual_pilot5_mean": pilot_means,
        "kill_gate_2sent": gate_2,
        "kill_gate_pilot5": gate_5,
    }
    return stage_a_data, judge_jobs


def run_stage_b(
    eng: LarynxStudioEngine,
    by_key: dict[str, Any],
    bdl_prof: VoiceCloneProfile,
    *,
    log=print,
) -> dict[str, Any]:
    """Stage B: MultiS13_male_hq delivery-entry controllability qualification."""
    log("[Stage B] Running delivery-entry controllability qualification...", flush=True)
    real_avp = _eng_mod.apply_voice_params
    avp_calls = 0
    avp_exceptions: list[str] = []
    captured_ctrls: list[LarynxControl] = []
    captured_utts: list[tuple[list[Any], np.ndarray]] = []
    real_synth_v2 = _mr.synthesize_larynx_v2
    real_utt = _mr.build_multilingual_native_utterance

    def _spy_avp(ctrl, params, seed):
        nonlocal avp_calls
        avp_calls += 1
        try:
            res = real_avp(ctrl, params, seed)
            captured_ctrls.append(res)
            return res
        except Exception as exc:
            avp_exceptions.append(f"{type(exc).__name__}: {exc}")
            raise

    def _capture_render(ctrl, *args, **kwargs):
        captured_ctrls.append(ctrl)
        return real_synth_v2(ctrl, *args, **kwargs)

    def _capture_utt(*args, **kwargs):
        ctrl, meta = real_utt(*args, **{**kwargs, "return_events": True})
        captured_utts.append((list(meta.get("events") or []), np.asarray(ctrl.voiced, dtype=bool)))
        return ctrl, meta

    f0_lo = make_isolated_contrast_profile(bdl_prof, profile_id="en_nat_s3_f0_lo", f0_ratio=2.0 ** (-2.0 / 12.0))
    f0_hi = make_isolated_contrast_profile(bdl_prof, profile_id="en_nat_s3_f0_hi", f0_ratio=2.0 ** (+2.0 / 12.0))
    rt_slow = make_isolated_contrast_profile(bdl_prof, profile_id="en_nat_s3_rate_slow", rate_ratio=0.82)
    rt_fast = make_isolated_contrast_profile(bdl_prof, profile_id="en_nat_s3_rate_fast", rate_ratio=1.18)
    with eng._clone_lock:
        for p in (f0_lo, f0_hi, rt_slow, rt_fast):
            eng._clone_profiles[p.profile_id] = p

    failed_checks: list[str] = []
    sweeps: dict[str, Any] = {}

    def _run_one(text: str, **kw) -> tuple[Any, LarynxControl, list[Any]]:
        captured_ctrls.clear()
        captured_utts.clear()
        rec = _synth_s13(eng, text, **kw)
        ctrl = captured_ctrls[-1]
        evs = captured_utts[-1][0] if captured_utts else []
        return rec, ctrl, evs

    with (
        patch("pybot_webui.engine.apply_voice_params", _spy_avp),
        patch("exp_20_pybot_larynx.multilingual.renderer.synthesize_larynx_v2", _capture_render),
        patch("exp_20_pybot_larynx.multilingual.renderer.build_multilingual_native_utterance", _capture_utt),
    ):
        for cond_name, prof_id in (("no_clone", None), ("with_bdl_clone", "en_nat_s3_bdl")):
            cond_res: dict[str, Any] = {"speed": {}, "pitch_shift_st": {}, "pitch_range": {}, "pause_scale": {}}
            for key in STAGE_A_2_KEYS:
                text = str(by_key[key]["text"])

                # 1. speed: 0.85, 1.0, 1.20
                durs = {}
                for sp in (0.85, 1.0, 1.20):
                    rec, _, _ = _run_one(text, profile_id=prof_id, speed=sp, clone_rate=False)
                    durs[str(sp)] = round(float(rec.duration_s), 4)
                sp_ok = durs["0.85"] > durs["1.0"] > durs["1.2"]
                if not sp_ok:
                    failed_checks.append(f"{cond_name}.{key}.speed")
                cond_res["speed"][key] = {"durations_s": durs, "passed": sp_ok}

                # 2. pitch_shift_st: -3, 0, +3
                f0s = {}
                for ps in (-3.0, 0.0, 3.0):
                    rec, ctrl, _ = _run_one(text, profile_id=prof_id, pitch_shift_st=ps, clone_f0=True)
                    st = _voiced_f0_stats(ctrl)
                    f0s[str(ps)] = {"ctrl_f0_med_hz": st["f0_med_hz"], "clip_f0_med_hz": round(float(rec.f0_median_hz), 3)}
                d_lo = 12.0 * math.log2(f0s["0.0"]["ctrl_f0_med_hz"] / f0s["-3.0"]["ctrl_f0_med_hz"])
                d_hi = 12.0 * math.log2(f0s["3.0"]["ctrl_f0_med_hz"] / f0s["0.0"]["ctrl_f0_med_hz"])
                ps_ok = (abs(d_lo - 3.0) <= 0.5) and (abs(d_hi - 3.0) <= 0.5)
                if not ps_ok:
                    failed_checks.append(f"{cond_name}.{key}.pitch_shift_st")
                cond_res["pitch_shift_st"][key] = {
                    "points": f0s,
                    "step_lo_st": round(d_lo, 4),
                    "step_hi_st": round(d_hi, 4),
                    "passed": ps_ok,
                }

                # 3. pitch_range: 0.7 -> 1.3
                rng_res = {}
                for pr in (0.7, 1.3):
                    _, ctrl, _ = _run_one(text, profile_id=prof_id, pitch_range=pr, clone_f0=True)
                    rng_res[str(pr)] = _voiced_f0_stats(ctrl)
                d_spread = rng_res["1.3"]["f0_p90_p10_st"] - rng_res["0.7"]["f0_p90_p10_st"]
                pr_ok = d_spread >= 0.5
                if not pr_ok:
                    failed_checks.append(f"{cond_name}.{key}.pitch_range")
                cond_res["pitch_range"][key] = {
                    "points": rng_res,
                    "delta_p90_p10_st": round(d_spread, 4),
                    "passed": pr_ok,
                }

            # 4. pause_scale: 0.6 -> 1.6 on punctuation-rich bdl_a0051
            p_key = "bdl_a0051"
            p_text = str(by_key[p_key]["text"])
            p_res = {}
            for ps_val in (0.6, 1.6):
                rec, ctrl, evs = _run_one(p_text, profile_id=prof_id, pause_scale=ps_val, clone_rate=False)
                pause_evs = [
                    {"start_fr": int(e.start_fr), "end_fr": int(e.end_fr), "frames": int(e.end_fr - e.start_fr)}
                    for e in evs
                    if bool(getattr(e, "is_pause", False))
                ]
                tot_pause_fr = int(sum(x["frames"] for x in pause_evs))
                gap_fr = _longest_internal_unvoiced_gap_frames(ctrl)
                p_res[str(ps_val)] = {
                    "duration_s": round(float(rec.duration_s), 4),
                    "pause_events": pause_evs,
                    "total_pause_event_frames": tot_pause_fr,
                    "longest_internal_unvoiced_gap_frames": gap_fr,
                }
            grow_ev = p_res["1.6"]["total_pause_event_frames"] - p_res["0.6"]["total_pause_event_frames"]
            grow_gap = p_res["1.6"]["longest_internal_unvoiced_gap_frames"] - p_res["0.6"]["longest_internal_unvoiced_gap_frames"]
            pause_ok = (grow_ev >= 1 or grow_gap >= 1) and (p_res["1.6"]["duration_s"] > p_res["0.6"]["duration_s"])
            if not pause_ok:
                failed_checks.append(f"{cond_name}.{p_key}.pause_scale")
            cond_res["pause_scale"][p_key] = {
                "points": p_res,
                "pause_event_growth_frames": grow_ev,
                "internal_gap_growth_frames": grow_gap,
                "passed": pause_ok,
            }
            sweeps[cond_name] = cond_res

        # 5. Enrollment clone_f0 & clone_rate contrast tests
        clone_flag_tests: dict[str, Any] = {"clone_f0": {}, "clone_rate": {}, "clone_rate_habit0": {}}
        for key in STAGE_A_2_KEYS:
            text = str(by_key[key]["text"])
            f0_row = {}
            for cf_val in (False, True):
                _, c_lo, _ = _run_one(text, profile_id="en_nat_s3_f0_lo", clone_f0=cf_val, clone_rate=False)
                _, c_hi, _ = _run_one(text, profile_id="en_nat_s3_f0_hi", clone_f0=cf_val, clone_rate=False)
                m_lo = _voiced_f0_stats(c_lo)["f0_med_hz"]
                m_hi = _voiced_f0_stats(c_hi)["f0_med_hz"]
                delta_st = 12.0 * math.log2(m_hi / m_lo)
                f0_ok = (abs(delta_st) <= 0.2) if not cf_val else (delta_st >= 1.0)
                if not f0_ok:
                    failed_checks.append(f"clone_f0_{cf_val}.{key}")
                f0_row[str(cf_val)] = {
                    "f0_lo_hz": m_lo,
                    "f0_hi_hz": m_hi,
                    "delta_st": round(delta_st, 4),
                    "passed": f0_ok,
                }
            clone_flag_tests["clone_f0"][key] = f0_row

            expected_rate_frac = 1.0 - (0.82 / 1.18)  # 0.3051
            cr_row = {}
            for cr_val in (False, True):
                r_sl, _, _ = _run_one(text, profile_id="en_nat_s3_rate_slow", clone_f0=True, clone_rate=cr_val)
                r_fs, _, _ = _run_one(text, profile_id="en_nat_s3_rate_fast", clone_f0=True, clone_rate=cr_val)
                d_sl = float(r_sl.duration_s)
                d_fs = float(r_fs.duration_s)
                rel_diff = (d_sl - d_fs) / max(1e-6, d_sl)
                cr_ok = (abs(rel_diff) <= 0.02) if not cr_val else (rel_diff >= 0.25 * expected_rate_frac)
                if not cr_ok:
                    failed_checks.append(f"clone_rate_{cr_val}.{key}")
                cr_row[str(cr_val)] = {
                    "dur_slow_s": round(d_sl, 4),
                    "dur_fast_s": round(d_fs, 4),
                    "rel_reduction": round(rel_diff, 4),
                    "passed": cr_ok,
                }
            clone_flag_tests["clone_rate"][key] = cr_row

            # Diagnostic reference at habit_strength=0.0 as well
            h0_row = {}
            for cr_val in (False, True):
                r_sl, _, _ = _run_one(
                    text, profile_id="en_nat_s3_rate_slow", clone_f0=True, clone_rate=cr_val, habit_strength=0.0
                )
                r_fs, _, _ = _run_one(
                    text, profile_id="en_nat_s3_rate_fast", clone_f0=True, clone_rate=cr_val, habit_strength=0.0
                )
                rel_diff = (float(r_sl.duration_s) - float(r_fs.duration_s)) / max(1e-6, float(r_sl.duration_s))
                h0_row[str(cr_val)] = {
                    "dur_slow_s": round(float(r_sl.duration_s), 4),
                    "dur_fast_s": round(float(r_fs.duration_s), 4),
                    "rel_reduction": round(rel_diff, 4),
                }
            clone_flag_tests["clone_rate_habit0"][key] = h0_row

    loaded_neural = [m for m in NEURAL_MODULES if m in sys.modules]
    if avp_exceptions or avp_calls == 0:
        failed_checks.append("apply_voice_params_spy")
    if loaded_neural:
        failed_checks.append("runtime_neural_weights_zero")

    return {
        "schema": "en-nat-step3-stage-b-v1",
        "apply_voice_params_calls": avp_calls,
        "apply_voice_params_exceptions": avp_exceptions,
        "runtime_neural_modules_loaded": loaded_neural,
        "runtime_neural_weight_bytes": 0 if not loaded_neural else -1,
        "fixture_contrasts": {
            "f0_contrast_st": 4.0,
            "rate_contrast_pct": round((1.18 / 0.82 - 1.0) * 100.0, 2),
        },
        "delivery_sweeps": sweeps,
        "clone_flag_tests": clone_flag_tests,
        "failed_checks": failed_checks,
        "all_passed": len(failed_checks) == 0,
    }


def run_stage_c(
    eng: LarynxStudioEngine,
    by_key: dict[str, Any],
    *,
    log=print,
) -> tuple[dict[str, Any], list[tuple[str, str, str, np.ndarray]]]:
    """Stage C: Baseline replication + single-variable routing/deep_habit ablations."""
    log("[Stage C] Running baseline replication & single-variable ablations (10 sents)...", flush=True)
    arm_configs: dict[str, dict[str, Any]] = {
        "Old_PyBot_Studio": {"engine_mode": "studio"},
        "Fixed_Male_HQ": {
            "engine_mode": "multilingual_s13",
            "quality_tier": "hq",
            "base_voice_policy": "male_s16",
            "deep_habit": False,
        },
        "Route_AutoMultiReg_HQ": {
            "engine_mode": "multilingual_s13",
            "quality_tier": "hq",
            "base_voice_policy": "auto_multiregister",
            "deep_habit": False,
        },
        "Fixed_Male_HQ_Habit0": {
            "engine_mode": "multilingual_s13",
            "quality_tier": "hq",
            "base_voice_policy": "male_s16",
            "habit_imitation_strength": 0.0,
            "deep_habit": False,
        },
        "Fixed_Male_HQ_DeepHabit": {
            "engine_mode": "multilingual_s13",
            "quality_tier": "hq",
            "base_voice_policy": "male_s16",
            "deep_habit": True,
        },
    }

    real_s13 = _mr.synthesize_multilingual_native
    s13_meta_log: dict[str, dict[str, Any]] = {}
    all_keys = PILOT_5_KEYS + DISJOINT_DEV_5_KEYS
    clip_records: list[dict[str, Any]] = []
    judge_jobs: list[tuple[str, str, str, np.ndarray]] = []
    agg_dyn: dict[str, dict[str, list[dict[str, Any]]]] = {
        a: {"pilot": [], "disjoint": [], "pooled": []} for a in arm_configs
    }

    for key in all_keys:
        split = "pilot" if key in PILOT_5_KEYS else "disjoint"
        text = str(by_key[key]["text"])
        for arm, cfg in arm_configs.items():
            last_meta: dict[str, Any] = {}

            def _wrap_s13(*args, **kwargs):
                wav, ctrl, meta = real_s13(*args, **kwargs)
                last_meta.clear()
                last_meta.update(
                    {
                        "base_id": meta.get("base_id"),
                        "base_spec_id": meta.get("base_spec_id"),
                        "base_policy": meta.get("base_policy"),
                        "base_route_reason": meta.get("base_route_reason"),
                        "habit_strength": meta.get("habit_strength"),
                        "deep_habit": meta.get("deep_habit"),
                        "is_cross_lingual": (meta.get("clone") or {}).get("is_cross_lingual"),
                        "src_profile_id": (meta.get("clone") or {}).get("src_profile_id"),
                    }
                )
                return wav, ctrl, meta

            payload = {
                **cfg,
                "clone_profile_id": "en_nat_s3_bdl",
                "clone_f0": True,
                "clone_rate": False,
                "seed": STUDIO_SEED,
            }
            with patch("exp_20_pybot_larynx.multilingual.renderer.synthesize_multilingual_native", _wrap_s13):
                rec = eng.synthesize_segment(text, payload)
            ok = bool(check_wav_sanity(rec.samples, SR)["ok"])
            if not ok:
                raise RuntimeError(f"WAV sanity check failed for Stage C {key}/{arm}")
            st = _band_stats_wav(rec.samples)
            agg_dyn[arm][split].append(st)
            agg_dyn[arm]["pooled"].append(st)
            if last_meta:
                s13_meta_log.setdefault(arm, {})[key] = last_meta
            clip_records.append(
                {
                    "split": split,
                    "key": key,
                    "arm": arm,
                    "duration_s": round(float(rec.duration_s), 4),
                    "cepstral_dynamics": st,
                    "s13_meta": last_meta or None,
                }
            )
            judge_jobs.append((f"stage_c::{arm}", key, text, _to_16k(rec.samples)))

    # Quick control preservation spot-check on bdl_a0051 for the add-ons
    addon_controls: dict[str, Any] = {}
    p_text = str(by_key["bdl_a0051"]["text"])
    real_synth_v2 = _mr.synthesize_larynx_v2
    ctrl_box: list[LarynxControl] = []

    def _cap_v2(ctrl, *args, **kwargs):
        ctrl_box.append(ctrl)
        return real_synth_v2(ctrl, *args, **kwargs)

    with patch("exp_20_pybot_larynx.multilingual.renderer.synthesize_larynx_v2", _cap_v2):
        for arm in ("Route_AutoMultiReg_HQ", "Fixed_Male_HQ_Habit0", "Fixed_Male_HQ_DeepHabit"):
            cfg = arm_configs[arm]
            base_kw = {
                "profile_id": "en_nat_s3_bdl",
                "base_voice_policy": cfg["base_voice_policy"],
                "quality_tier": cfg["quality_tier"],
                "deep_habit": cfg["deep_habit"],
                "habit_strength": cfg.get("habit_imitation_strength"),
            }
            r_slow = _synth_s13(eng, p_text, **{**base_kw, "speed": 0.85})
            r_fast = _synth_s13(eng, p_text, **{**base_kw, "speed": 1.20})
            speed_ok = float(r_slow.duration_s) > float(r_fast.duration_s)

            ctrl_box.clear()
            _synth_s13(eng, p_text, **{**base_kw, "pitch_shift_st": -3.0})
            f0_lo = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
            ctrl_box.clear()
            _synth_s13(eng, p_text, **{**base_kw, "pitch_shift_st": 3.0})
            f0_hi = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
            d_st = 12.0 * math.log2(f0_hi / f0_lo)
            pitch_ok = abs(d_st - 6.0) <= 1.0

            ctrl_box.clear()
            _synth_s13(eng, p_text, **{**base_kw, "profile_id": "en_nat_s3_f0_lo", "clone_f0": False})
            cf_off_lo = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
            ctrl_box.clear()
            _synth_s13(eng, p_text, **{**base_kw, "profile_id": "en_nat_s3_f0_hi", "clone_f0": False})
            cf_off_hi = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
            leak_st = abs(12.0 * math.log2(cf_off_hi / cf_off_lo))
            cf_off_ok = leak_st <= 0.2

            addon_controls[arm] = {
                "speed_085_120_dur": [round(float(r_slow.duration_s), 4), round(float(r_fast.duration_s), 4)],
                "speed_ok": speed_ok,
                "pitch_shift_m3_p3_delta_st": round(d_st, 4),
                "pitch_ok": pitch_ok,
                "clone_f0_off_leak_st": round(leak_st, 4),
                "clone_f0_off_ok": cf_off_ok,
                "all_ok": bool(speed_ok and pitch_ok and cf_off_ok),
            }

    dyn_summary = {
        split: {arm: _mean_band_summary(agg_dyn[arm][split]) for arm in arm_configs}
        for split in ("pilot", "disjoint", "pooled")
    }
    routing_summary = {
        arm: sorted(
            {
                (
                    str(v.get("base_id")),
                    str(v.get("base_spec_id")),
                    str(v.get("base_route_reason")),
                )
                for v in rows.values()
            }
        )
        for arm, rows in s13_meta_log.items()
    }
    stage_c_data = {
        "schema": "en-nat-step3-stage-c-v1",
        "arms": list(arm_configs.keys()),
        "pilot_keys": list(PILOT_5_KEYS),
        "disjoint_keys": list(DISJOINT_DEV_5_KEYS),
        "cepstral_dynamics_mean": dyn_summary,
        "routing_summary": routing_summary,
        "addon_control_spot_check": addon_controls,
        "clips": clip_records,
    }
    return stage_c_data, judge_jobs


def _score_judge_jobs(
    jobs: list[tuple[str, str, str, np.ndarray]],
    bdl_enroll: list[Path],
    rms_enroll: list[Path],
    *,
    log=print,
) -> dict[str, dict[str, Any]]:
    """Run Whisper EN WER and ECAPA BDL/RMS cosine similarity on collected clips."""
    from tools.judge.judge_cli import (
        JudgeModels,
        _edit_distance,
        load_audio_16k_mono,
        normalize_for_wer,
    )

    log(f"[Judge] Loading Whisper + ECAPA to score {len(jobs)} clips...", flush=True)
    jm = JudgeModels(load_asr=True)
    bdl_cent = _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in bdl_enroll], axis=0), axis=0))
    rms_cent = _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in rms_enroll], axis=0), axis=0))

    embs = {(tag, key): jm.embed(w16) for tag, key, _, w16 in jobs}
    with ThreadPoolExecutor(max_workers=6) as pool:
        asrs = dict(pool.map(lambda j: ((j[0], j[1]), jm.transcribe(j[3], "en")), jobs))

    per_tag: dict[str, list[dict[str, Any]]] = {}
    for tag, key, ref_txt, _ in jobs:
        rw = normalize_for_wer(ref_txt)
        hyp = asrs[(tag, key)]
        hw = normalize_for_wer(hyp)
        ed = _edit_distance(rw, hw)
        emb = embs[(tag, key)]
        per_tag.setdefault(tag, []).append(
            {
                "key": key,
                "edits": int(ed),
                "ref_words": int(len(rw)),
                "asr": hyp,
                "sim_bdl": float(np.dot(emb, bdl_cent)),
                "sim_rms": float(np.dot(emb, rms_cent)),
            }
        )

    out: dict[str, dict[str, Any]] = {}
    for tag, items in per_tag.items():
        def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
            tot_ed = sum(x["edits"] for x in subset)
            tot_ref = sum(x["ref_words"] for x in subset)
            mb = float(np.mean([x["sim_bdl"] for x in subset])) if subset else 0.0
            mr = float(np.mean([x["sim_rms"] for x in subset])) if subset else 0.0
            return {
                "asr": {
                    "corpus_wer": round(float(tot_ed / max(1, tot_ref)), 4),
                    "total_edits": int(tot_ed),
                    "total_ref_words": int(tot_ref),
                },
                "ecapa": {
                    "sim_bdl": round(mb, 4),
                    "sim_rms_foil": round(mr, 4),
                    "bdl_vs_rms_margin": round(mb - mr, 4),
                },
                "per_sentence": subset,
            }

        pilot_sub = [x for x in items if x["key"] in PILOT_5_KEYS]
        dis_sub = [x for x in items if x["key"] in DISJOINT_DEV_5_KEYS]
        out[tag] = {
            "pooled": _agg(items),
            "pilot": _agg(pilot_sub) if pilot_sub else None,
            "disjoint": _agg(dis_sub) if dis_sub else None,
        }
    return out


def run_all(*, out_dir: Path = OUT, skip_judge: bool = False, log=print) -> dict[str, Any]:
    """Run Stage A, Stage B, Stage C before any neural judge import, then score & summarize."""
    mf = json.loads(RULER_MANIFEST.read_text(encoding="utf-8"))
    by_key = {str(t["key"]): t for t in mf["trials"]}
    bdl_enroll = [REPO_ROOT / p for p in mf["enrollment"]["bdl"]]
    rms_enroll = [REPO_ROOT / p for p in mf["enrollment"]["rms"]]
    bdl_prof = extract_clone_profile_from_wavs(bdl_enroll, name="bdl_step3_diag", profile_id="en_nat_s3_bdl")

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    with eng._clone_lock:
        eng._clone_profiles["en_nat_s3_bdl"] = bdl_prof

    stage_a, jobs_a = run_stage_a(eng, by_key, log=log)
    stage_b = run_stage_b(eng, by_key, bdl_prof, log=log)
    stage_c, jobs_c = run_stage_c(eng, by_key, log=log)

    if not skip_judge:
        scores = _score_judge_jobs(jobs_a + jobs_c, bdl_enroll, rms_enroll, log=log)
        stage_a["judge_pilot5"] = {
            v: scores[f"stage_a::{v}"]["pilot"]
            for v in ("default_taper", "zero_c1_7_taper")
            if f"stage_a::{v}" in scores
        }
        arms = stage_c["arms"]
        stage_c["whisper_intelligibility"] = {
            split: {arm: scores[f"stage_c::{arm}"][split]["asr"] for arm in arms}
            for split in ("pilot", "disjoint", "pooled")
        }
        stage_c["ecapa_speaker"] = {
            split: {arm: scores[f"stage_c::{arm}"][split]["ecapa"] for arm in arms}
            for split in ("pilot", "disjoint", "pooled")
        }
        stage_c["per_sentence_judge"] = {arm: scores[f"stage_c::{arm}"]["pooled"]["per_sentence"] for arm in arms}
        stage_c["kill_gates"] = evaluate_stage_c_gates(
            pilot_asr=stage_c["whisper_intelligibility"]["pilot"],
            pilot_ecapa=stage_c["ecapa_speaker"]["pilot"],
            pilot_dyn=stage_c["cepstral_dynamics_mean"]["pilot"],
            disjoint_asr=stage_c["whisper_intelligibility"]["disjoint"],
            pooled_asr=stage_c["whisper_intelligibility"]["pooled"],
            pooled_ecapa=stage_c["ecapa_speaker"]["pooled"],
            addon_controls_ok={k: bool(v["all_ok"]) for k, v in stage_c["addon_control_spot_check"].items()},
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "stage_a_taper_trace.json", stage_a)
    write_json(out_dir / "stage_b_controllability.json", stage_b)
    write_json(out_dir / "stage_c_ablation.json", stage_c)

    summary = {
        "schema": "en-nat-step3-diag-summary-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "stage_a_kill_gate_pilot5": stage_a["kill_gate_pilot5"],
        "stage_a_counterfactual_pilot5_mean": stage_a["counterfactual_pilot5_mean"],
        "stage_a_judge_pilot5": stage_a.get("judge_pilot5"),
        "stage_b_all_passed": stage_b["all_passed"],
        "stage_b_failed_checks": stage_b["failed_checks"],
        "stage_b_runtime_neural_weight_bytes": stage_b["runtime_neural_weight_bytes"],
        "stage_c_routing_summary": stage_c["routing_summary"],
        "stage_c_addon_control_spot_check": stage_c["addon_control_spot_check"],
        "stage_c_cepstral_dynamics_pooled": stage_c["cepstral_dynamics_mean"]["pooled"],
        "stage_c_whisper_pooled": (stage_c.get("whisper_intelligibility") or {}).get("pooled"),
        "stage_c_ecapa_pooled": (stage_c.get("ecapa_speaker") or {}).get("pooled"),
        "stage_c_kill_gates": stage_c.get("kill_gates"),
    }
    write_json(out_dir / "summary.json", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 3 quantitative pre-screen: Stage A + B + C.")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()
    summary = run_all(out_dir=args.out_dir, skip_judge=args.skip_judge)
    print(
        f"[Step3Diag-Done] stageA_taper_pass={summary['stage_a_kill_gate_pilot5']['taper_primary_pass']} "
        f"stageB_all_passed={summary['stage_b_all_passed']} "
        f"stageB_failed={summary['stage_b_failed_checks']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
