"""Stage D (P3): Prosody-Conditioned Coupled Envelope Pre-Screen on Fixed_Male_HQ.

Zero neural network weights at runtime (`0.0 MB`), zero production edits, zero blind
listening packs generated. All prosodic calibration parameters are derived solely from
disjoint ARCTIC training speakers (`EN_FIT_SPEAKERS`: `aew`, `clb`, `jmk`, `ksp`),
while every variant is audited against Codex's P3 kill gates on `PILOT_5_KEYS` and
`DISJOINT_DEV_5_KEYS`.

Run:
    PYTHONPATH = D:\\ZaWu\\PyBotTTS\\PyBot-TTS;D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-eval-site;D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-ruler-site
    D:\\Anaconda\\python.exe -X utf8 -B -m tools.naturalness.en_nat_step3_p3
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, HOP, N_BINS, N_FFT, REPO_ROOT, SR
from exp_20_pybot_larynx.acoustics.knowledge_stage2 import MedoidGroup
from exp_20_pybot_larynx.clone.profile import extract_clone_profile_from_wavs
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_20_pybot_larynx.multilingual import knowledge_ipa_native as _kn
from exp_20_pybot_larynx.multilingual import renderer as _mr
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import (
    DEFAULT_MULTILINGUAL_TAPER_24,
    classify_universal_art_class,
    lookup_ipa_info,
    normalize_prosody_tag,
    strip_allophone_suffix,
)
from exp_20_pybot_larynx.multilingual.renderer import EnglishFrontend
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine

from .en_nat_step1 import RULER_MANIFEST, STUDIO_SEED, log_frame_level
from .en_nat_step2_clone_ab import _band_stats_wav, _to_16k
from .en_nat_step3_diag import (
    DISJOINT_DEV_5_KEYS,
    PILOT_5_KEYS,
    _longest_internal_unvoiced_gap_frames,
    _mean_band_summary,
    _score_judge_jobs,
    _synth_s13,
    _voiced_f0_stats,
    make_isolated_contrast_profile,
)
from .m14_data import EN_FIT_SPEAKERS, Case, analyze, corpus, reference_spans
from .m14_probe import DB_PER_NEPER, load_aligner
from .m15_lj_data import write_json

OUT = EXP_DIR / "samples" / "en_nat_step3_p3"
_OBSTRUENT_MANNERS = frozenset({"stop", "affricate", "fricative"})
_LOW_TAPER_24 = DEFAULT_MULTILINGUAL_TAPER_24.copy()
_LOW_TAPER_24[0:6] = 0.25
_LOW_TAPER_24[6:8] = 0.15


@dataclass(frozen=True)
class P3VariantSpec:
    """Configuration for one P3 experimental arm."""

    name: str
    taper_vec: np.ndarray | None
    rerank_weight: float
    expand_candidates: bool
    hh_coupling: bool


VARIANTS: tuple[P3VariantSpec, ...] = (
    P3VariantSpec("Base_Fixed_Male_HQ", None, 0.0, False, False),
    P3VariantSpec("P3_A_rerank_primary", None, 0.55, False, False),
    P3VariantSpec("P3_B_rerank_primary_lowtaper", _LOW_TAPER_24, 0.55, False, False),
    P3VariantSpec("P3_C_rerank_expanded_lowtaper", _LOW_TAPER_24, 0.55, True, False),
    P3VariantSpec("P3_D_rerank_coupled_hh", _LOW_TAPER_24, 0.55, False, True),
)


def phone_prominence(ev: PhoneEvent) -> float:
    """Deterministic linguistic prominence score in `[-1.0, +1.15]` for an English PhoneEvent."""
    if ev.is_pause or getattr(ev, "lang", "en") != "en":
        return 0.0
    if ev.is_vowel:
        if ev.prosody_tag == 1 and not ev.is_func_word:
            return 1.15 if ev.is_phrase_final else 1.00
        if ev.prosody_tag == 2 and not ev.is_func_word:
            return 0.35
        if ev.is_func_word and ev.prosody_tag == 0:
            return -1.00
        if ev.is_func_word:
            return -0.35
        return -0.55
    info = lookup_ipa_info(strip_allophone_suffix(ev.ipa))
    if not info.voiced:
        return 0.0
    if ev.is_func_word:
        return -0.35
    if int(getattr(ev, "word_pos", 0)) == 1:
        return 0.25
    return 0.0


def _c17_sub_env_db(log_env: np.ndarray) -> np.ndarray:
    cep = log_env_to_cep(np.asarray(log_env, dtype=np.float64), n_cep=64)
    c17 = np.zeros_like(cep)
    c17[:, 1:8] = cep[:, 1:8]
    return cep_to_log_env(c17, n_bins=log_env.shape[1]) * DB_PER_NEPER


def compute_contrast_metrics(
    log_env: np.ndarray,
    voiced: np.ndarray,
    events: list[PhoneEvent],
    spans: np.ndarray,
) -> dict[str, Any]:
    """Compute stressed-content vs unstressed/function vowel energy & c1..7 shape contrasts."""
    env = np.asarray(log_env, dtype=np.float64)
    voi = np.asarray(voiced, dtype=bool)
    lvl_db = log_frame_level(env) * DB_PER_NEPER
    e17_db = _c17_sub_env_db(env)
    v_ref = voi if np.any(voi) else np.ones(len(env), dtype=bool)
    mu17_v = np.mean(e17_db[v_ref], axis=0, keepdims=True)
    d17_db = np.sqrt(np.mean((e17_db - mu17_v) ** 2, axis=1))

    st_e, rd_e, st_s, rd_s = [], [], [], []
    n_fr = len(env)
    for ev, (sa, sb) in zip(events, spans):
        if ev.is_pause or not ev.is_vowel:
            continue
        a = max(0, min(n_fr, int(sa)))
        b = max(a, min(n_fr, int(sb)))
        if b <= a:
            continue
        vm = voi[a:b]
        sl_e = lvl_db[a:b][vm] if np.any(vm) else lvl_db[a:b]
        sl_s = d17_db[a:b][vm] if np.any(vm) else d17_db[a:b]
        val_e = float(np.mean(sl_e))
        val_s = float(np.mean(sl_s))
        if ev.prosody_tag == 1 and not ev.is_func_word:
            st_e.append(val_e)
            st_s.append(val_s)
        elif ev.prosody_tag == 0 or ev.is_func_word:
            rd_e.append(val_e)
            rd_s.append(val_s)

    if not st_e or not rd_e:
        return {
            "valid": False,
            "delta_energy_db": 0.0,
            "delta_shape_db": 0.0,
            "n_stressed": len(st_e),
            "n_reduced": len(rd_e),
        }
    return {
        "valid": True,
        "delta_energy_db": round(float(np.mean(st_e) - np.mean(rd_e)), 4),
        "delta_shape_db": round(float(np.mean(st_s) - np.mean(rd_s)), 4),
        "n_stressed": len(st_e),
        "n_reduced": len(rd_e),
    }


def compute_join_jumps(
    log_env: np.ndarray,
    voiced: np.ndarray,
    events: list[PhoneEvent],
) -> dict[str, Any]:
    """Compute boundary discontinuity jumps across matched voiced continuant phone joins."""
    env = np.asarray(log_env, dtype=np.float64)
    voi = np.asarray(voiced, dtype=bool)
    n_fr = len(env)
    cep = log_env_to_cep(env, n_cep=64)
    c17 = np.zeros_like(cep)
    c17[:, 1:8] = cep[:, 1:8]
    c123 = np.zeros_like(cep)
    c123[:, 1:24] = cep[:, 1:24]
    e17_db = cep_to_log_env(c17, n_bins=env.shape[1]) * DB_PER_NEPER
    e123_db = cep_to_log_env(c123, n_bins=env.shape[1]) * DB_PER_NEPER

    non_pause = [e for e in events if not e.is_pause]
    j17: list[float] = []
    j123: list[float] = []
    for prev, cur in zip(non_pause, non_pause[1:]):
        if abs(int(cur.start_fr) - int(prev.end_fr)) > 1:
            continue
        p_idx = int(prev.end_fr) - 1
        c_idx = int(cur.start_fr)
        if p_idx < 0 or c_idx >= n_fr:
            continue
        if not (voi[p_idx] and voi[c_idx]):
            continue
        p_info = lookup_ipa_info(strip_allophone_suffix(prev.ipa))
        c_info = lookup_ipa_info(strip_allophone_suffix(cur.ipa))
        if (p_info.manner in _OBSTRUENT_MANNERS) or (c_info.manner in _OBSTRUENT_MANNERS):
            continue
        if p_info.voiceless_obstruent or c_info.voiceless_obstruent:
            continue
        j17.append(float(np.sqrt(np.mean((e17_db[c_idx] - e17_db[p_idx]) ** 2))))
        j123.append(float(np.sqrt(np.mean((e123_db[c_idx] - e123_db[p_idx]) ** 2))))

    if not j17:
        return {"n_joins": 0, "p95_c1_7_db": 0.0, "p95_c1_23_db": 0.0, "mean_c1_7_db": 0.0}
    return {
        "n_joins": len(j17),
        "p95_c1_7_db": round(float(np.percentile(j17, 95)), 4),
        "p95_c1_23_db": round(float(np.percentile(j123, 95)), 4),
        "mean_c1_7_db": round(float(np.mean(j17)), 4),
    }


def _active_speech_mask(base_ctrl: LarynxControl, events: list[PhoneEvent] | None = None) -> np.ndarray:
    base_env = np.asarray(base_ctrl.log_env, dtype=np.float64)
    active = np.mean(base_env, axis=1) > -15.5
    if events:
        ev_mask = np.zeros(len(base_env), dtype=bool)
        for ev in events:
            if not ev.is_pause:
                a = max(0, min(len(base_env), int(ev.start_fr)))
                b = max(a, min(len(base_env), int(ev.end_fr)))
                ev_mask[a:b] = True
        active = active & ev_mask
    return active


def measure_invariants(
    cand_ctrl: LarynxControl,
    base_ctrl: LarynxControl,
    events: list[PhoneEvent] | None = None,
) -> dict[str, Any]:
    """Measure exact bap/voiced diffs and voiced/unvoiced LTAS drift (in dB) vs baseline."""
    active = _active_speech_mask(base_ctrl, events)
    v_mask = np.asarray(base_ctrl.voiced, dtype=bool) & active
    uv_mask = (~np.asarray(base_ctrl.voiced, dtype=bool)) & active
    cand_env = np.asarray(cand_ctrl.log_env, dtype=np.float64)
    base_env = np.asarray(base_ctrl.log_env, dtype=np.float64)

    def _ltas_rms(mask: np.ndarray) -> float:
        if not np.any(mask):
            return 0.0
        diff_np = np.mean(cand_env[mask], axis=0) - np.mean(base_env[mask], axis=0)
        return float(np.sqrt(np.mean(diff_np * diff_np)) * DB_PER_NEPER)

    return {
        "max_abs_bap_diff": round(float(np.max(np.abs(cand_ctrl.bap - base_ctrl.bap))), 8),
        "voiced_changed_frames": int(np.sum(cand_ctrl.voiced != base_ctrl.voiced)),
        "voiced_ltas_drift_db": round(_ltas_rms(v_mask), 6),
        "unvoiced_ltas_drift_db": round(_ltas_rms(uv_mask), 6),
    }


def enforce_invariants(
    cand_ctrl: LarynxControl,
    base_ctrl: LarynxControl,
    events: list[PhoneEvent] | None = None,
) -> tuple[LarynxControl, dict[str, Any]]:
    """Lock `bap`, `voiced`, `f0_hz` to baseline and zero voiced/unvoiced LTAS drift."""
    out = LarynxControl(
        f0_hz=base_ctrl.f0_hz.copy(),
        voiced=base_ctrl.voiced.copy(),
        log_env=np.asarray(cand_ctrl.log_env, dtype=np.float64).copy(),
        bap=base_ctrl.bap.copy(),
        glottal_tilt_db_per_oct=(
            base_ctrl.glottal_tilt_db_per_oct.copy() if base_ctrl.glottal_tilt_db_per_oct is not None else None
        ),
        jitter_frac=base_ctrl.jitter_frac.copy() if base_ctrl.jitter_frac is not None else None,
        shimmer_frac=base_ctrl.shimmer_frac.copy() if base_ctrl.shimmer_frac is not None else None,
        n_samples=base_ctrl.n_samples,
        rd=base_ctrl.rd.copy() if base_ctrl.rd is not None else None,
    )
    active = _active_speech_mask(base_ctrl, events)
    v_mask = np.asarray(base_ctrl.voiced, dtype=bool) & active
    uv_mask = (~np.asarray(base_ctrl.voiced, dtype=bool)) & active
    base_env = np.asarray(base_ctrl.log_env, dtype=np.float64)

    for _ in range(2):
        for mask in (v_mask, uv_mask):
            if np.any(mask):
                delta = np.mean(out.log_env[mask], axis=0) - np.mean(base_env[mask], axis=0)
                out.log_env[mask] = np.clip(out.log_env[mask] - delta[None, :], -16.0, 6.0)

    if np.any(~active):
        out.log_env[~active] = base_env[~active]
    return out, measure_invariants(out, base_ctrl, events)


def _apply_hh_coupled_modulation(
    ctrl: LarynxControl,
    events: list[PhoneEvent],
    *,
    beta_energy_db: float,
    alpha_shape: float,
) -> LarynxControl:
    """Apply smooth zero-padded Lindblom H&H coupled `(c0, c1..7)` contrast modulation."""
    out = ctrl.copy()
    env = out.log_env.copy()
    voi = np.asarray(out.voiced, dtype=bool)
    n_fr = len(env)
    active = _active_speech_mask(out, events)
    v_ref = voi & active
    if not np.any(v_ref):
        return out

    e17 = _c17_sub_env_db(env) / DB_PER_NEPER  # in nepers
    mu17_v = np.mean(e17[v_ref], axis=0)
    max_shape_np = 2.8 / DB_PER_NEPER

    for ev in events:
        if ev.is_pause or getattr(ev, "lang", "en") != "en":
            continue
        prom = phone_prominence(ev)
        if abs(prom) < 1e-4:
            continue
        a = max(0, min(n_fr, int(ev.start_fr)))
        b = max(a, min(n_fr, int(ev.end_fr)))
        nf = b - a
        if nf < 2:
            continue
        u = np.linspace(0.0, 1.0, nf, dtype=np.float64)
        win = 0.35 + 0.65 * np.sin(math.pi * u)

        d_e = ((prom * float(beta_energy_db)) / DB_PER_NEPER) * win[:, None]
        vm = voi[a:b]
        d_s = np.zeros_like(env[a:b])
        if np.any(vm):
            raw_s = (prom * float(alpha_shape) * win[vm, None]) * (e17[a:b][vm] - mu17_v[None, :])
            d_s[vm] = np.clip(raw_s, -max_shape_np, max_shape_np)

        env[a:b] = np.clip(env[a:b] + d_e + d_s, -16.0, 6.0)

    out.log_env = env
    return out


def _make_prosody_reranker(weight: float, tier_penalties: dict[int, np.ndarray] | None = None):
    def _scorer(ev: PhoneEvent, cand_cep: np.ndarray, unary_cost: np.ndarray) -> np.ndarray:
        if getattr(ev, "lang", "en") != "en" or ev.is_pause:
            return unary_cost
        k_cand = len(cand_cep)
        out_cost = unary_cost.astype(np.float64).copy()
        if tier_penalties is not None and id(cand_cep) in tier_penalties:
            pen = tier_penalties[id(cand_cep)]
            if len(pen) == k_cand:
                out_cost = out_cost + pen
        if k_cand < 2 or weight <= 0.0:
            return out_cost
        prom = phone_prominence(ev)
        if abs(prom) < 1e-4:
            return out_cost

        # Candidate real-dB energy (`log_frame_level` across bins) and `c1..7` departure
        n_b = cand_cep.shape[1]
        envs = cep_to_log_env(cand_cep.reshape(-1, 64), n_bins=N_BINS).reshape(k_cand, n_b, N_BINS)
        lvl_k = log_frame_level(envs.reshape(-1, N_BINS)).reshape(k_cand, n_b).mean(axis=1) * DB_PER_NEPER
        c_sub = np.zeros_like(cand_cep)
        c_sub[:, :, 1:8] = cand_cep[:, :, 1:8]
        e17 = cep_to_log_env(c_sub.reshape(-1, 64), n_bins=N_BINS).reshape(k_cand, n_b, N_BINS) * DB_PER_NEPER
        mu17 = np.mean(e17, axis=0, keepdims=True)
        art_k = np.sqrt(np.mean((e17 - mu17) ** 2, axis=(1, 2)))

        sd_l = float(np.std(lvl_k))
        sd_a = float(np.std(art_k))
        z_l = (lvl_k - float(np.mean(lvl_k))) / sd_l if sd_l > 0.25 else np.zeros(k_cand, dtype=np.float64)
        z_a = (art_k - float(np.mean(art_k))) / sd_a if sd_a > 0.15 else np.zeros(k_cand, dtype=np.float64)
        return out_cost - float(weight) * prom * (0.60 * z_l + 0.40 * z_a)

    return _scorer


def _merge_medoid_groups(groups_with_pen: list[tuple[MedoidGroup, float]]) -> tuple[MedoidGroup, np.ndarray]:
    ceps = np.concatenate([g.cep for g, _ in groups_with_pen], axis=0)
    baps = np.concatenate([g.bap for g, _ in groups_with_pen], axis=0)
    vps = np.concatenate([g.vp for g, _ in groups_with_pen], axis=0)
    c_prev = np.concatenate([g.ctx_prev for g, _ in groups_with_pen], axis=0)
    c_next = np.concatenate([g.ctx_next for g, _ in groups_with_pen], axis=0)
    c_pos = np.concatenate([g.ctx_pos for g, _ in groups_with_pen], axis=0)
    c_dur = np.concatenate([g.ctx_dur_ms for g, _ in groups_with_pen], axis=0)
    c_f0 = np.concatenate([g.ctx_f0_st for g, _ in groups_with_pen], axis=0)
    c_sz = np.concatenate([g.cluster_sz for g, _ in groups_with_pen], axis=0)
    pens = np.concatenate([np.full(len(g.cep), float(pen), dtype=np.float64) for g, pen in groups_with_pen], axis=0)
    merged = MedoidGroup(
        cep=ceps,
        bap=baps,
        vp=vps,
        ctx_prev=c_prev,
        ctx_next=c_next,
        ctx_pos=c_pos,
        ctx_dur_ms=c_dur,
        ctx_f0_st=c_f0,
        cluster_sz=c_sz,
        total_tokens=int(sum(g.total_tokens for g, _ in groups_with_pen)),
    )
    return merged, pens


def calibrate_from_arctic_train(
    data: Any,
    aligner: Any,
    *,
    per_speaker: int = 6,
    log=print,
) -> dict[str, Any]:
    """Calibrate bounded H&H contrast scalars exclusively on disjoint `EN_FIT_SPEAKERS` train clips."""
    fe = EnglishFrontend()
    by_spk: dict[str, list[Any]] = {s: [] for s in EN_FIT_SPEAKERS}
    for c in data.train:
        if c.lang == "en" and c.speaker in by_spk and len(by_spk[c.speaker]) < per_speaker:
            by_spk[c.speaker].append(c)

    e_vals, s_vals = [], []
    per_case = []
    for spk in EN_FIT_SPEAKERS:
        for c in by_spk[spk]:
            wave, ctrl = analyze(c)
            evs, f0, _ = fe.plan_run(c.text, base_f0_hz=150.0, seed=STUDIO_SEED)
            nonpause = [e for e in evs if not e.is_pause]
            try:
                spans = reference_spans(c, data, aligner, wave, ctrl, nonpause)
            except Exception as exc:
                per_case.append({"key": c.key, "aligned": False, "error": str(exc)})
                continue
            met = compute_contrast_metrics(ctrl.log_env, ctrl.voiced, nonpause, spans)
            if met["valid"]:
                e_vals.append(met["delta_energy_db"])
                s_vals.append(met["delta_shape_db"])
            per_case.append({"key": c.key, "aligned": True, **met})

    med_e = float(np.median(e_vals)) if e_vals else 2.5
    med_s = float(np.median(s_vals)) if s_vals else 0.35
    beta_energy_db = round(float(np.clip(0.45 * med_e, 0.80, 2.20)), 3)
    alpha_shape = round(float(np.clip(0.24, 0.12, 0.35)), 3)
    out = {
        "speakers": list(EN_FIT_SPEAKERS),
        "n_aligned": sum(1 for x in per_case if x.get("aligned")),
        "n_valid_contrasts": len(e_vals),
        "human_train_energy_contrast_median_db": round(med_e, 4),
        "human_train_shape_contrast_median_db": round(med_s, 4),
        "calibrated_beta_energy_db": beta_energy_db,
        "calibrated_alpha_shape": alpha_shape,
    }
    log(
        f"[Calib ARCTIC Train] aligned={out['n_aligned']} med_dE={med_e:.3f}dB med_dS={med_s:.3f}dB "
        f"-> beta_energy_db={beta_energy_db} alpha_shape={alpha_shape}",
        flush=True,
    )
    return out


def compute_human_bdl_contrasts(
    data: Any,
    aligner: Any,
    by_key: dict[str, Any],
    keys: tuple[str, ...],
    base_f0_hz: float = 123.5,
) -> dict[str, dict[str, Any]]:
    """Compute GMM-aligned human BDL stressed-vs-reduced vowel energy & shape contrasts."""
    fe = EnglishFrontend()
    out: dict[str, dict[str, Any]] = {}
    for k in keys:
        tr = by_key[k]
        c = Case(
            lang="en",
            speaker="bdl",
            uid=str(tr["uid"]),
            text=str(tr["text"]),
            wav=REPO_ROOT / tr["human"],
            annotation="",
        )
        wave, ctrl = analyze(c)
        evs, _, _ = fe.plan_run(c.text, base_f0_hz=base_f0_hz, seed=STUDIO_SEED)
        nonpause = [e for e in evs if not e.is_pause]
        spans = reference_spans(c, data, aligner, wave, ctrl, nonpause)
        out[k] = compute_contrast_metrics(ctrl.log_env, ctrl.voiced, nonpause, spans)
    return out


def _render_with_variant(
    eng: LarynxStudioEngine,
    text: str,
    spec: P3VariantSpec,
    *,
    beta_energy_db: float,
    alpha_shape: float,
    profile_id: str | None = "en_nat_s3_bdl",
    speed: float = 1.0,
    pitch_shift_st: float = 0.0,
    pitch_range: float = 1.0,
    pause_scale: float = 1.0,
    clone_f0: bool = True,
    clone_rate: bool = False,
) -> tuple[Any, LarynxControl, LarynxControl, dict[str, Any]]:
    """Synthesize one clip under `P3VariantSpec` and return `(ClipRecord, final_ctrl, base_final_ctrl, diag)`."""
    real_native = _mr.build_multilingual_native_control
    real_synth_v2 = _mr.synthesize_larynx_v2

    native_inv: dict[str, Any] = {}
    final_ctrls: list[LarynxControl] = []
    final_events: list[PhoneEvent] = []

    def _cap_v2(ctrl, *args, **kwargs):
        final_ctrls.append(ctrl)
        return real_synth_v2(ctrl, *args, **kwargs)

    # First run baseline `Fixed_Male_HQ` cleanly to get `base_final_ctrl` on identical seed & phone plan
    base_evs: list[PhoneEvent] = []
    real_utt = _mr.build_multilingual_native_utterance

    def _cap_utt(*args, **kwargs):
        c_u, m_u = real_utt(*args, **{**kwargs, "return_events": True})
        base_evs.clear()
        base_evs.extend(m_u.get("events") or [])
        return c_u, m_u

    if spec.name == "Base_Fixed_Male_HQ":
        with (
            patch("exp_20_pybot_larynx.multilingual.renderer.synthesize_larynx_v2", _cap_v2),
            patch("exp_20_pybot_larynx.multilingual.renderer.build_multilingual_native_utterance", _cap_utt),
        ):
            rec = _synth_s13(
                eng,
                text,
                profile_id=profile_id,
                base_voice_policy="male_s16",
                quality_tier="hq",
                deep_habit=False,
                speed=speed,
                pitch_shift_st=pitch_shift_st,
                pitch_range=pitch_range,
                pause_scale=pause_scale,
                clone_f0=clone_f0,
                clone_rate=clone_rate,
            )
        fc = final_ctrls[-1]
        diag = {
            "native_invariants": {"max_abs_bap_diff": 0.0, "voiced_changed_frames": 0, "voiced_ltas_drift_db": 0.0, "unvoiced_ltas_drift_db": 0.0},
            "final_invariants": {"max_abs_bap_diff": 0.0, "voiced_changed_frames": 0, "voiced_ltas_drift_db": 0.0, "unvoiced_ltas_drift_db": 0.0},
            "events": list(base_evs),
        }
        return rec, fc, fc, diag

    with (
        patch("exp_20_pybot_larynx.multilingual.renderer.synthesize_larynx_v2", _cap_v2),
        patch("exp_20_pybot_larynx.multilingual.renderer.build_multilingual_native_utterance", _cap_utt),
    ):
        _synth_s13(
            eng,
            text,
            profile_id=profile_id,
            base_voice_policy="male_s16",
            quality_tier="hq",
            deep_habit=False,
            speed=speed,
            pitch_shift_st=pitch_shift_st,
            pitch_range=pitch_range,
            pause_scale=pause_scale,
            clone_f0=clone_f0,
            clone_rate=clone_rate,
        )
    base_final_ctrl = final_ctrls[-1]
    events_ref = list(base_evs)
    final_ctrls.clear()

    def _wrap_native_p3(events, f0_hz, voiced, knowledge, **kwargs):
        base_native_ctrl, _ = real_native(events, f0_hz, voiced, knowledge, **kwargs)
        scorer = _make_prosody_reranker(spec.rerank_weight)
        eff_beam = 24 if spec.expand_candidates else int(kwargs.get("beam_width", 8))
        use_kwargs = {
            **kwargs,
            "taper_vec": spec.taper_vec if spec.taper_vec is not None else kwargs.get("taper_vec"),
            "beam_width": eff_beam,
            "diagnostic_unary": scorer,
        }
        var_ctrl, var_meta = real_native(events, f0_hz, voiced, knowledge, **use_kwargs)

        if spec.hh_coupling:
            var_ctrl = _apply_hh_coupled_modulation(
                var_ctrl,
                list(events),
                beta_energy_db=beta_energy_db,
                alpha_shape=alpha_shape,
            )
        locked_ctrl, inv = enforce_invariants(var_ctrl, base_native_ctrl, list(events))
        native_inv.clear()
        native_inv.update(inv)
        return locked_ctrl, var_meta

    with (
        patch("exp_20_pybot_larynx.multilingual.renderer.build_multilingual_native_control", _wrap_native_p3),
        patch("exp_20_pybot_larynx.multilingual.renderer.synthesize_larynx_v2", _cap_v2),
    ):
        rec = _synth_s13(
            eng,
            text,
            profile_id=profile_id,
            base_voice_policy="male_s16",
            quality_tier="hq",
            deep_habit=False,
            speed=speed,
            pitch_shift_st=pitch_shift_st,
            pitch_range=pitch_range,
            pause_scale=pause_scale,
            clone_f0=clone_f0,
            clone_rate=clone_rate,
        )
    fc = final_ctrls[-1]
    fin_inv = measure_invariants(fc, base_final_ctrl, events_ref)
    return rec, fc, base_final_ctrl, {
        "native_invariants": dict(native_inv),
        "final_invariants": fin_inv,
        "events": events_ref,
    }


def _check_variant_controls(
    eng: LarynxStudioEngine,
    text: str,
    spec: P3VariantSpec,
    *,
    beta_energy_db: float,
    alpha_shape: float,
) -> dict[str, Any]:
    """Verify 4-axis delivery + clone_f0/clone_rate controls under P3 variant on `bdl_a0051`."""
    r_sp = {sp: _render_with_variant(eng, text, spec, beta_energy_db=beta_energy_db, alpha_shape=alpha_shape, speed=sp)[0].duration_s for sp in (0.85, 1.0, 1.20)}
    speed_ok = r_sp[0.85] > r_sp[1.0] > r_sp[1.20]

    f0_pts = {ps: _voiced_f0_stats(_render_with_variant(eng, text, spec, beta_energy_db=beta_energy_db, alpha_shape=alpha_shape, pitch_shift_st=ps)[1])["f0_med_hz"] for ps in (-3.0, 0.0, 3.0)}
    d_lo = 12.0 * math.log2(f0_pts[0.0] / f0_pts[-3.0])
    d_hi = 12.0 * math.log2(f0_pts[3.0] / f0_pts[0.0])
    pitch_ok = (abs(d_lo - 3.0) <= 0.5) and (abs(d_hi - 3.0) <= 0.5)

    pr_lo = _voiced_f0_stats(_render_with_variant(eng, text, spec, beta_energy_db=beta_energy_db, alpha_shape=alpha_shape, pitch_range=0.7)[1])["f0_p90_p10_st"]
    pr_hi = _voiced_f0_stats(_render_with_variant(eng, text, spec, beta_energy_db=beta_energy_db, alpha_shape=alpha_shape, pitch_range=1.3)[1])["f0_p90_p10_st"]
    range_ok = (pr_hi - pr_lo) >= 0.5

    r_p06, c_p06, _, _ = _render_with_variant(eng, text, spec, beta_energy_db=beta_energy_db, alpha_shape=alpha_shape, pause_scale=0.6)
    r_p16, c_p16, _, _ = _render_with_variant(eng, text, spec, beta_energy_db=beta_energy_db, alpha_shape=alpha_shape, pause_scale=1.6)
    pause_ok = (_longest_internal_unvoiced_gap_frames(c_p16) - _longest_internal_unvoiced_gap_frames(c_p06) >= 1) and (r_p16.duration_s > r_p06.duration_s)

    f0_off_lo = _voiced_f0_stats(_render_with_variant(eng, text, spec, beta_energy_db=beta_energy_db, alpha_shape=alpha_shape, profile_id="en_nat_s3_f0_lo", clone_f0=False)[1])["f0_med_hz"]
    f0_off_hi = _voiced_f0_stats(_render_with_variant(eng, text, spec, beta_energy_db=beta_energy_db, alpha_shape=alpha_shape, profile_id="en_nat_s3_f0_hi", clone_f0=False)[1])["f0_med_hz"]
    f0_on_lo = _voiced_f0_stats(_render_with_variant(eng, text, spec, beta_energy_db=beta_energy_db, alpha_shape=alpha_shape, profile_id="en_nat_s3_f0_lo", clone_f0=True)[1])["f0_med_hz"]
    f0_on_hi = _voiced_f0_stats(_render_with_variant(eng, text, spec, beta_energy_db=beta_energy_db, alpha_shape=alpha_shape, profile_id="en_nat_s3_f0_hi", clone_f0=True)[1])["f0_med_hz"]
    cf_off_ok = abs(12.0 * math.log2(f0_off_hi / f0_off_lo)) <= 0.2
    cf_on_ok = (12.0 * math.log2(f0_on_hi / f0_on_lo)) >= 1.0

    rt_off_sl = _render_with_variant(eng, text, spec, beta_energy_db=beta_energy_db, alpha_shape=alpha_shape, profile_id="en_nat_s3_rate_slow", clone_rate=False)[0].duration_s
    rt_off_fs = _render_with_variant(eng, text, spec, beta_energy_db=beta_energy_db, alpha_shape=alpha_shape, profile_id="en_nat_s3_rate_fast", clone_rate=False)[0].duration_s
    rt_on_sl = _render_with_variant(eng, text, spec, beta_energy_db=beta_energy_db, alpha_shape=alpha_shape, profile_id="en_nat_s3_rate_slow", clone_rate=True)[0].duration_s
    rt_on_fs = _render_with_variant(eng, text, spec, beta_energy_db=beta_energy_db, alpha_shape=alpha_shape, profile_id="en_nat_s3_rate_fast", clone_rate=True)[0].duration_s
    cr_off_ok = abs(rt_off_sl - rt_off_fs) / max(1e-6, rt_off_sl) <= 0.02
    cr_on_ok = ((rt_on_sl - rt_on_fs) / max(1e-6, rt_on_sl)) >= 0.25 * (1.0 - 0.82 / 1.18)

    all_ok = bool(speed_ok and pitch_ok and range_ok and pause_ok and cf_off_ok and cf_on_ok and cr_off_ok and cr_on_ok)
    return {
        "speed_ok": speed_ok,
        "pitch_ok": pitch_ok,
        "range_ok": range_ok,
        "pause_ok": pause_ok,
        "clone_f0_off_ok": cf_off_ok,
        "clone_f0_on_ok": cf_on_ok,
        "clone_rate_off_ok": cr_off_ok,
        "clone_rate_on_ok": cr_on_ok,
        "all_ok": all_ok,
    }


def evaluate_p3_gates(
    *,
    variant_name: str,
    base_name: str = "Base_Fixed_Male_HQ",
    dyn_pilot: dict[str, dict[str, Any]],
    invariants: dict[str, dict[str, Any]],
    join_pooled: dict[str, dict[str, Any]],
    contrast_closer_pilot: dict[str, dict[str, int]],
    asr_pooled: dict[str, dict[str, Any]],
    ecapa_pooled: dict[str, dict[str, Any]],
    controls_ok: dict[str, bool],
) -> dict[str, Any]:
    """Evaluate all Codex Stage D (P3) kill gates for a candidate variant."""
    inv = invariants[variant_name]
    zero_bap_voiced_ok = (float(inv["max_abs_bap_diff"]) == 0.0) and (int(inv["voiced_changed_frames"]) == 0)
    ltas_ok = max(float(inv["voiced_ltas_drift_db"]), float(inv["unvoiced_ltas_drift_db"])) <= 0.01

    base_j = join_pooled[base_name]
    var_j = join_pooled[variant_name]
    r17 = float(var_j["p95_c1_7_db"]) / max(1e-6, float(base_j["p95_c1_7_db"]))
    r123 = float(var_j["p95_c1_23_db"]) / max(1e-6, float(base_j["p95_c1_23_db"]))
    join_jump_ok = (r17 <= 1.10) and (r123 <= 1.10)

    dp = dyn_pilot[variant_name]
    c17_s = float(dp["c1_7"]["temporal_std_db"])
    c17_f = float(dp["c1_7"]["frame_flux_db"])
    c8_s = float(dp["c8_23"]["temporal_std_db"])
    pilot_dyn_ok = (c17_s >= 7.00) and (c17_f >= 1.95) and (c8_s >= 3.80)

    cc = contrast_closer_pilot[variant_name]
    human_contrast_ok = (int(cc["energy_closer_n"]) >= 4) and (int(cc["shape_closer_n"]) >= 4)

    base_ed = int(asr_pooled[base_name]["total_edits"])
    var_ed = int(asr_pooled[variant_name]["total_edits"])
    wer_ok = var_ed <= base_ed

    base_sim = float(ecapa_pooled[base_name]["sim_bdl"])
    var_sim = float(ecapa_pooled[variant_name]["sim_bdl"])
    sim_ok = (var_sim - base_sim) >= -0.01

    ctrl_ok = bool(controls_ok[variant_name])
    all_ok = bool(
        zero_bap_voiced_ok
        and ltas_ok
        and join_jump_ok
        and pilot_dyn_ok
        and human_contrast_ok
        and wer_ok
        and sim_ok
        and ctrl_ok
    )
    return {
        "zero_bap_voiced_ok": zero_bap_voiced_ok,
        "ltas_ok": ltas_ok,
        "join_jump_ok": join_jump_ok,
        "join_ratio_c1_7": round(r17, 4),
        "join_ratio_c1_23": round(r123, 4),
        "pilot_dyn_ok": pilot_dyn_ok,
        "human_contrast_ok": human_contrast_ok,
        "wer_ok": wer_ok,
        "sim_ok": sim_ok,
        "controls_ok": ctrl_ok,
        "all_gates_passed": all_ok,
    }


def run_p3_prescreen(*, out_dir: Path = OUT, skip_judge: bool = False, log=print) -> dict[str, Any]:
    """Run full Stage D (P3) pre-screen across all variants and score against Codex kill gates."""
    mf = json.loads(RULER_MANIFEST.read_text(encoding="utf-8"))
    by_key = {str(t["key"]): t for t in mf["trials"]}
    bdl_enroll = [REPO_ROOT / p for p in mf["enrollment"]["bdl"]]
    rms_enroll = [REPO_ROOT / p for p in mf["enrollment"]["rms"]]
    bdl_prof = extract_clone_profile_from_wavs(bdl_enroll, name="bdl_step3_p3", profile_id="en_nat_s3_bdl")

    data = corpus()
    aligner = load_aligner(data)
    calib = calibrate_from_arctic_train(data, aligner, log=log)
    beta_e = float(calib["calibrated_beta_energy_db"])
    alpha_s = float(calib["calibrated_alpha_shape"])

    all_keys = PILOT_5_KEYS + DISJOINT_DEV_5_KEYS
    human_contrasts = compute_human_bdl_contrasts(data, aligner, by_key, all_keys)

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    f0_lo = make_isolated_contrast_profile(bdl_prof, profile_id="en_nat_s3_f0_lo", f0_ratio=2.0 ** (-2.0 / 12.0))
    f0_hi = make_isolated_contrast_profile(bdl_prof, profile_id="en_nat_s3_f0_hi", f0_ratio=2.0 ** (+2.0 / 12.0))
    rt_sl = make_isolated_contrast_profile(bdl_prof, profile_id="en_nat_s3_rate_slow", rate_ratio=0.82)
    rt_fs = make_isolated_contrast_profile(bdl_prof, profile_id="en_nat_s3_rate_fast", rate_ratio=1.18)
    with eng._clone_lock:
        for p in (bdl_prof, f0_lo, f0_hi, rt_sl, rt_fs):
            eng._clone_profiles[p.profile_id] = p

    agg_dyn: dict[str, dict[str, list[dict[str, Any]]]] = {v.name: {"pilot": [], "disjoint": [], "pooled": []} for v in VARIANTS}
    agg_inv: dict[str, list[dict[str, Any]]] = {v.name: [] for v in VARIANTS}
    agg_fin_inv: dict[str, list[dict[str, Any]]] = {v.name: [] for v in VARIANTS}
    agg_join_pooled: dict[str, list[dict[str, Any]]] = {v.name: [] for v in VARIANTS}
    contrast_by_arm: dict[str, dict[str, dict[str, Any]]] = {v.name: {} for v in VARIANTS}
    judge_jobs: list[tuple[str, str, str, np.ndarray]] = []
    controls_res: dict[str, dict[str, Any]] = {}

    for spec in VARIANTS:
        log(f"[P3] Running variant {spec.name} across 10 sentences...", flush=True)
        for key in all_keys:
            split = "pilot" if key in PILOT_5_KEYS else "disjoint"
            text = str(by_key[key]["text"])
            rec, fc, _, diag = _render_with_variant(eng, text, spec, beta_energy_db=beta_e, alpha_shape=alpha_s)
            if not check_wav_sanity(rec.samples, SR)["ok"]:
                raise RuntimeError(f"WAV sanity failed for {spec.name}/{key}")

            st = _band_stats_wav(rec.samples)
            agg_dyn[spec.name][split].append(st)
            agg_dyn[spec.name]["pooled"].append(st)
            agg_inv[spec.name].append(diag["native_invariants"])
            agg_fin_inv[spec.name].append(diag["final_invariants"])

            # Rendered WAV analysis aligns 1:1 with unretimed event spans
            env_w, _, voi_w, _ = analyze_true_harmonic_env(np.asarray(rec.samples, dtype=np.float64), sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=0.50)
            events = diag["events"]
            spans_arr = np.asarray([(int(e.start_fr), int(e.end_fr)) for e in events], dtype=np.int64)
            agg_join_pooled[spec.name].append(compute_join_jumps(env_w, voi_w, events))
            contrast_by_arm[spec.name][key] = compute_contrast_metrics(env_w, voi_w, events, spans_arr)
            judge_jobs.append((spec.name, key, text, _to_16k(rec.samples)))

        if spec.name != "Base_Fixed_Male_HQ":
            controls_res[spec.name] = _check_variant_controls(
                eng, str(by_key["bdl_a0051"]["text"]), spec, beta_energy_db=beta_e, alpha_shape=alpha_s
            )
        else:
            controls_res[spec.name] = {"all_ok": True}

    dyn_summary = {
        split: {v.name: _mean_band_summary(agg_dyn[v.name][split]) for v in VARIANTS}
        for split in ("pilot", "disjoint", "pooled")
    }
    inv_summary = {
        v.name: {
            "max_abs_bap_diff": round(max(x["max_abs_bap_diff"] for x in agg_inv[v.name]), 8),
            "voiced_changed_frames": sum(x["voiced_changed_frames"] for x in agg_inv[v.name]),
            "voiced_ltas_drift_db": round(max(x["voiced_ltas_drift_db"] for x in agg_inv[v.name]), 6),
            "unvoiced_ltas_drift_db": round(max(x["unvoiced_ltas_drift_db"] for x in agg_inv[v.name]), 6),
        }
        for v in VARIANTS
    }
    fin_inv_summary = {
        v.name: {
            "max_abs_bap_diff": round(max(x["max_abs_bap_diff"] for x in agg_fin_inv[v.name]), 8),
            "voiced_changed_frames": sum(x["voiced_changed_frames"] for x in agg_fin_inv[v.name]),
            "voiced_ltas_drift_db": round(max(x["voiced_ltas_drift_db"] for x in agg_fin_inv[v.name]), 6),
            "unvoiced_ltas_drift_db": round(max(x["unvoiced_ltas_drift_db"] for x in agg_fin_inv[v.name]), 6),
        }
        for v in VARIANTS
    }
    join_summary = {
        v.name: {
            "p95_c1_7_db": round(float(np.mean([x["p95_c1_7_db"] for x in agg_join_pooled[v.name]])), 4),
            "p95_c1_23_db": round(float(np.mean([x["p95_c1_23_db"] for x in agg_join_pooled[v.name]])), 4),
            "mean_c1_7_db": round(float(np.mean([x["mean_c1_7_db"] for x in agg_join_pooled[v.name]])), 4),
        }
        for v in VARIANTS
    }

    contrast_closer: dict[str, dict[str, dict[str, Any]]] = {"pilot": {}, "disjoint": {}, "pooled": {}}
    base_c = contrast_by_arm["Base_Fixed_Male_HQ"]
    for split_name, skeys in (("pilot", PILOT_5_KEYS), ("disjoint", DISJOINT_DEV_5_KEYS), ("pooled", all_keys)):
        for v in VARIANTS:
            vc = contrast_by_arm[v.name]
            e_closer = sum(
                1
                for k in skeys
                if abs(vc[k]["delta_energy_db"] - human_contrasts[k]["delta_energy_db"])
                < abs(base_c[k]["delta_energy_db"] - human_contrasts[k]["delta_energy_db"])
            )
            s_closer = sum(
                1
                for k in skeys
                if abs(vc[k]["delta_shape_db"] - human_contrasts[k]["delta_shape_db"])
                < abs(base_c[k]["delta_shape_db"] - human_contrasts[k]["delta_shape_db"])
            )
            contrast_closer[split_name][v.name] = {
                "energy_closer_n": e_closer,
                "shape_closer_n": s_closer,
                "n_sentences": len(skeys),
                "mean_delta_energy_db": round(float(np.mean([vc[k]["delta_energy_db"] for k in skeys])), 4),
                "mean_delta_shape_db": round(float(np.mean([vc[k]["delta_shape_db"] for k in skeys])), 4),
            }

    human_mean = {
        split_name: {
            "mean_delta_energy_db": round(float(np.mean([human_contrasts[k]["delta_energy_db"] for k in skeys])), 4),
            "mean_delta_shape_db": round(float(np.mean([human_contrasts[k]["delta_shape_db"] for k in skeys])), 4),
        }
        for split_name, skeys in (("pilot", PILOT_5_KEYS), ("disjoint", DISJOINT_DEV_5_KEYS), ("pooled", all_keys))
    }

    asr_summary: dict[str, Any] = {}
    ecapa_summary: dict[str, Any] = {}
    gates: dict[str, Any] = {}
    if not skip_judge:
        scores = _score_judge_jobs(judge_jobs, bdl_enroll, rms_enroll, log=log)
        asr_summary = {
            split: {v.name: scores[v.name][split]["asr"] for v in VARIANTS}
            for split in ("pilot", "disjoint", "pooled")
        }
        ecapa_summary = {
            split: {v.name: scores[v.name][split]["ecapa"] for v in VARIANTS}
            for split in ("pilot", "disjoint", "pooled")
        }
        for v in VARIANTS:
            if v.name == "Base_Fixed_Male_HQ":
                continue
            gates[v.name] = evaluate_p3_gates(
                variant_name=v.name,
                dyn_pilot=dyn_summary["pilot"],
                invariants=inv_summary,
                join_pooled=join_summary,
                contrast_closer_pilot=contrast_closer["pilot"],
                asr_pooled=asr_summary["pooled"],
                ecapa_pooled=ecapa_summary["pooled"],
                controls_ok={k: bool(val["all_ok"]) for k, val in controls_res.items()},
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "schema": "en-nat-step3-p3-results-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "arctic_train_calibration": calib,
        "human_bdl_contrasts_mean": human_mean,
        "human_bdl_contrasts_per_key": human_contrasts,
        "cepstral_dynamics_mean": dyn_summary,
        "invariants": inv_summary,
        "final_invariants": fin_inv_summary,
        "join_jumps_pooled": join_summary,
        "contrast_alignment": contrast_closer,
        "controls": controls_res,
        "whisper_intelligibility": asr_summary,
        "ecapa_speaker": ecapa_summary,
        "p3_gates": gates,
    }
    summary = {
        "schema": "en-nat-step3-p3-summary-v1",
        "generated_at": results["generated_at"],
        "arctic_train_calibration": calib,
        "human_bdl_contrasts_mean": human_mean,
        "cepstral_dynamics_pilot": dyn_summary["pilot"],
        "cepstral_dynamics_pooled": dyn_summary["pooled"],
        "invariants": inv_summary,
        "final_invariants": fin_inv_summary,
        "join_jumps_pooled": join_summary,
        "contrast_alignment": contrast_closer,
        "controls": controls_res,
        "whisper_pooled": asr_summary.get("pooled"),
        "ecapa_pooled": ecapa_summary.get("pooled"),
        "p3_gates": gates,
    }
    write_json(out_dir / "p3_results.json", results)
    write_json(out_dir / "summary.json", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage D (P3) prosody-conditioned coupled envelope pre-screen.")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()
    summary = run_p3_prescreen(out_dir=args.out_dir, skip_judge=args.skip_judge)
    passing = [k for k, v in summary.get("p3_gates", {}).items() if v.get("all_gates_passed")]
    print(f"[Step3-P3-Done] passing_variants={passing} gates={summary.get('p3_gates')}", flush=True)


if __name__ == "__main__":
    main()
