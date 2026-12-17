"""Stage P9 Phase 3A: Controlled-Factor Decomposition of `L3_f5_c0 -> L4_f5_bank_n500`.

Measures ECAPA + CAM++ across 18 controlled synthesis arms over the 10 frozen
targets (`dev10` @ 30s reference tier, skip ASR) to attribute where speaker
similarity is lost between `L3` (F5 + C0 vocoder) and `L4` (F5 dedicated bank).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.fft import rfftfreq

from exp_20_pybot_larynx import HOP, N_BINS, N_FFT, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.profile import (
    _dequantize_cep_int8,
    load_voiced_pool,
    log_env_to_mel_dct,
    mel_dct_to_log_env,
    normalize_env_shared_band,
)
from exp_20_pybot_larynx.expressive import parse_expressive_text
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import build_multilingual_native_control
from exp_20_pybot_larynx.multilingual.native_rules import apply_multilingual_native_rules
from exp_20_pybot_larynx.multilingual.renderer import (
    _concat_controls,
    _parse_language_runs,
    _silence_control,
    build_multilingual_native_utterance,
    register_default_frontends,
)
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent, get_language_frontend

from .en_nat_step1 import STUDIO_SEED
from .m15_lj_data import read_json, write_json
from .zh_nat_p6_bank import _read_24k_pcm, load_p6_zh_eval_texts
from .zh_p9_bank_batch import F5_BANKS_DIR
from .zh_p9_ceiling_ladder import (
    _ScoringRig,
    _dtw_align_voiced_indices,
    _load_bank_assets,
    _swap_mel_shape_groups,
    _write_pcm24,
)
from .zh_p9_heldout import MANIFEST_PATH, OUT_ROOT

GATE_DIR = REPO_ROOT / "docs" / "gates" / "zh_nat_p9"
_FREQS = rfftfreq(N_FFT, 1.0 / SR)

ALL_ARMS: tuple[str, ...] = (
    "A0_L4_base",
    "A1_L4_raw_voc",
    "A2_L4_no_rules",
    "A3_L4_no_ridge",
    "A4_L4_no_ridge_with_rules",
    "A5_L4_bank_ltas_gv",
    "B0_L3_base",
    "B1_L3_cep64",
    "B2_L3_with_coh",
    "B3_L3_on_L4_timing",
    "C1_L4_plus_L3_f0",
    "C2_L4_plus_L3_bap",
    "C3_L4_plus_L3_env_v",
    "C4_L4_plus_L3_static_ltas",
    "C5_L4_plus_L3_mel1_7",
    "C6_L4_plus_L3_mel8_23",
    "C7_L4_plus_L3_mel1_23",
    "C8_L4_plus_L3_mel24p",
    "D1_L3_mel64",
    "D2_L3_cep128",
    "D3_L4_plus_L3_v_all",
    "D4_L4_plus_L3_env_all",
    "D5_L4_plus_L3_voi_f0",
    "D6_L4_zero_oracle_f0_cal",
)


def _raw_ctrl(ctrl: LarynxControl) -> LarynxControl:
    """Strip Stage 8/P8 glottal modulation fields to match exact `L3` vocoder inputs."""
    return LarynxControl(
        f0_hz=ctrl.f0_hz,
        voiced=ctrl.voiced,
        log_env=ctrl.log_env,
        bap=ctrl.bap,
    )


def _synth_raw(ctrl: LarynxControl, *, seed: int = STUDIO_SEED) -> np.ndarray:
    return synthesize_larynx_v2(
        _raw_ctrl(ctrl),
        glottal_mode="dynamic_coherent",
        coherent_phasor=None,
        uv_level_boost_db=0.0,
        seed=seed,
    )


def _synth_coh(ctrl: LarynxControl, coh: np.ndarray | None, *, seed: int) -> np.ndarray:
    return synthesize_larynx_v2(
        ctrl,
        glottal_mode="dynamic_coherent",
        coherent_phasor=coh,
        uv_level_boost_db=0.35,
        seed=seed,
    )


def _build_custom_native_ctrl(
    kb: Any,
    text: str,
    *,
    seed: int,
    taper_vec: np.ndarray | None = None,
    bap_ridge_w: float = 0.25,
    apply_rules: bool = False,
) -> LarynxControl:
    """Build native `LarynxControl` mirroring `renderer.py` with controllable Ridge & rule switches."""
    register_default_frontends()
    base_f0 = float(kb.speaker_f0_med_hz)
    segs = parse_expressive_text(text, emotion_mode="auto", emotion_intensity=0.75, stability=0.55, auto_breath=True)
    chunks: list[tuple[LarynxControl, float]] = [(_silence_control(8), 0.0)]
    for s_idx, seg in enumerate(segs):
        if seg.kind != "speech":
            continue
        _norm_seg, runs = _parse_language_runs(seg.text, allow_english=True)
        if not runs:
            continue
        seg_pause = float(seg.pause_after_ms) if s_idx < len(segs) - 1 else 0.0
        seg_events: list[PhoneEvent] = []
        seg_f0_parts: list[np.ndarray] = []
        seg_voi_parts: list[np.ndarray] = []
        cur_fr = 0
        total_r = max(1, len(runs))
        for r_idx, (lang, payload) in enumerate(runs):
            fe = get_language_frontend(lang)
            if fe is None:
                raise KeyError(f"Language frontend {lang!r} is not registered.")
            extra_kw: dict[str, Any] = {}
            if lang == "zh":
                extra_kw["expressive_seg"] = seg if seg.intensity > 1e-4 else None
                extra_kw["stability"] = 0.55
                extra_kw["continues_after"] = r_idx < total_r - 1
            r_evs, r_f0, r_voi = fe.plan_run(
                payload,
                base_f0_hz=base_f0,
                speed=1.0,
                pause_scale=1.0,
                seed=seed + s_idx * 31 + r_idx,
                clause_pos=(r_idx / float(total_r), (r_idx + 1) / float(total_r)),
                is_clause_final=(r_idx == total_r - 1),
                start_fr=cur_fr,
                **extra_kw,
            )
            seg_events.extend(r_evs)
            seg_f0_parts.append(r_f0)
            seg_voi_parts.append(r_voi)
            cur_fr += len(r_f0)
        if cur_fr == 0:
            continue
        ctrl_seg, _ = build_multilingual_native_control(
            seg_events,
            np.concatenate(seg_f0_parts),
            np.concatenate(seg_voi_parts),
            kb,
            taper_vec=taper_vec,
            bap_ridge_w=bap_ridge_w,
        )
        if apply_rules:
            ctrl_seg, _ = apply_multilingual_native_rules(
                seg_events,
                ctrl_seg,
                base_f0,
                expressive_drive=0.0,
                bridge_cross_lingual=True,
            )
        chunks.append((ctrl_seg, seg_pause))
    chunks.append((_silence_control(14), 0.0))
    return _concat_controls(chunks)


def _load_pool_env_stats(bank_dir: Path, bank_name: str) -> tuple[np.ndarray, np.ndarray] | None:
    pool = load_voiced_pool(bank_dir / f"{bank_name}_zh_pool.npz")
    if pool is None:
        return None
    mel48 = _dequantize_cep_int8(pool["mel48_mid"], pool["mel48_half"], pool["mel48_q"])
    env = normalize_env_shared_band(mel_dct_to_log_env(mel48, n_bins=N_BINS, sr=SR), _FREQS)
    mu = np.mean(env, axis=0)
    std = np.maximum(np.std(env, axis=0), 1e-4)
    return mu, std


def _match_band_ltas_gv(
    env_v: np.ndarray,
    tgt_mu: np.ndarray,
    tgt_std: np.ndarray,
    *,
    clip_ratio: tuple[float, float] | None,
    use_band_norm: bool,
) -> np.ndarray:
    """Match per-bin mean and std on voiced frames, preserving frame energy when `use_band_norm=True`."""
    if len(env_v) < 2:
        return env_v.copy()
    if use_band_norm:
        norm_src = normalize_env_shared_band(env_v, _FREQS)
        dc_off = env_v - norm_src
    else:
        norm_src = env_v
        dc_off = np.zeros_like(env_v)
    mu_s = np.mean(norm_src, axis=0, keepdims=True)
    std_s = np.maximum(np.std(norm_src, axis=0, keepdims=True), 1e-4)
    ratio = tgt_std[None, :] / std_s
    if clip_ratio is not None:
        ratio = np.clip(ratio, clip_ratio[0], clip_ratio[1])
    matched = tgt_mu[None, :] + (norm_src - mu_s) * ratio
    return np.clip(matched + dc_off, -16.0, 6.0)


def _compute_ref_f0_log_stats(ref_paths: Sequence[Path]) -> tuple[float, float] | None:
    """Compute `(ref_f0_med_hz, ref_f0_log2_std)` purely from enrollment reference WAVs."""
    f0_vals: list[np.ndarray] = []
    for rp in ref_paths:
        w, _ = _read_24k_pcm(rp)
        _, f0, voi, _ = analyze_true_harmonic_env(w, sr=SR, hop=HOP, n_fft=N_FFT)
        vm = voi & (f0 > 40.0)
        if np.any(vm):
            f0_vals.append(f0[vm])
    if not f0_vals:
        return None
    all_f0 = np.concatenate(f0_vals)
    return float(np.median(all_f0)), float(np.std(np.log2(all_f0)))


def _synthesize_arm_item(
    arm: str,
    *,
    txt: str,
    seed: int,
    kb: Any,
    coh: np.ndarray | None,
    pool_stats: tuple[np.ndarray, np.ndarray] | None,
    ref_f0_stats: tuple[float, float] | None,
    l3_feats: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    l4_base_ctrl: LarynxControl,
) -> np.ndarray:
    le_l3, f0_l3, voi_l3, bap_l3 = l3_feats
    if arm == "A0_L4_base":
        return _synth_coh(l4_base_ctrl, coh, seed=seed)
    if arm == "A1_L4_raw_voc":
        return _synth_raw(l4_base_ctrl, seed=seed)
    if arm == "A2_L4_no_rules":
        c = _build_custom_native_ctrl(kb, txt, seed=seed, taper_vec=None, bap_ridge_w=0.25, apply_rules=False)
        return _synth_raw(c, seed=seed)
    if arm == "A3_L4_no_ridge":
        c = _build_custom_native_ctrl(
            kb, txt, seed=seed, taper_vec=np.zeros(24, dtype=np.float64), bap_ridge_w=0.0, apply_rules=False
        )
        return _synth_raw(c, seed=seed)
    if arm == "A4_L4_no_ridge_with_rules":
        c = _build_custom_native_ctrl(
            kb, txt, seed=seed, taper_vec=np.zeros(24, dtype=np.float64), bap_ridge_w=0.0, apply_rules=True
        )
        return _synth_coh(c, coh, seed=seed)
    if arm == "A5_L4_bank_ltas_gv":
        c = l4_base_ctrl.copy()
        vm = c.voiced & (c.f0_hz > 40.0)
        if pool_stats is not None and int(np.sum(vm)) >= 4:
            c.log_env[vm] = _match_band_ltas_gv(
                c.log_env[vm], pool_stats[0], pool_stats[1], clip_ratio=(0.6, 1.8), use_band_norm=True
            )
        return _synth_coh(c, coh, seed=seed)
    if arm == "B0_L3_base":
        return synthesize_larynx_v2(
            LarynxControl(f0_hz=f0_l3, voiced=voi_l3, log_env=le_l3, bap=bap_l3),
            glottal_mode="dynamic_coherent",
            seed=STUDIO_SEED,
        )
    if arm == "B1_L3_cep64":
        le_c64 = np.clip(cep_to_log_env(log_env_to_cep(le_l3, n_cep=64), n_bins=N_BINS), -16.0, 6.0)
        return synthesize_larynx_v2(
            LarynxControl(f0_hz=f0_l3, voiced=voi_l3, log_env=le_c64, bap=bap_l3),
            glottal_mode="dynamic_coherent",
            seed=STUDIO_SEED,
        )
    if arm == "B2_L3_with_coh":
        return _synth_coh(LarynxControl(f0_hz=f0_l3, voiced=voi_l3, log_env=le_l3, bap=bap_l3), coh, seed=STUDIO_SEED)
    if arm == "B3_L3_on_L4_timing":
        l3_m = log_env_to_mel_dct(le_l3, n_dim=16, sr=SR)
        l4_m = log_env_to_mel_dct(l4_base_ctrl.log_env, n_dim=16, sr=SR)
        idx_f = _dtw_align_voiced_indices(l3_m, l4_m)
        return _synth_raw(
            LarynxControl(
                f0_hz=f0_l3[idx_f],
                voiced=voi_l3[idx_f],
                log_env=le_l3[idx_f],
                bap=bap_l3[idx_f],
            ),
            seed=STUDIO_SEED,
        )
    if arm == "D1_L3_mel64":
        le_m64 = np.clip(mel_dct_to_log_env(log_env_to_mel_dct(le_l3, n_dim=64, sr=SR), n_bins=N_BINS, sr=SR), -16.0, 6.0)
        return synthesize_larynx_v2(
            LarynxControl(f0_hz=f0_l3, voiced=voi_l3, log_env=le_m64, bap=bap_l3),
            glottal_mode="dynamic_coherent",
            seed=STUDIO_SEED,
        )
    if arm == "D2_L3_cep128":
        le_c128 = np.clip(cep_to_log_env(log_env_to_cep(le_l3, n_cep=128), n_bins=N_BINS), -16.0, 6.0)
        return synthesize_larynx_v2(
            LarynxControl(f0_hz=f0_l3, voiced=voi_l3, log_env=le_c128, bap=bap_l3),
            glottal_mode="dynamic_coherent",
            seed=STUDIO_SEED,
        )
    if arm in ("D4_L4_plus_L3_env_all", "D5_L4_plus_L3_voi_f0"):
        l3_m = log_env_to_mel_dct(le_l3, n_dim=16, sr=SR)
        l4_m = log_env_to_mel_dct(l4_base_ctrl.log_env, n_dim=16, sr=SR)
        idx_f = _dtw_align_voiced_indices(l3_m, l4_m)
        c = _raw_ctrl(l4_base_ctrl).copy()
        if arm == "D4_L4_plus_L3_env_all":
            c.log_env = le_l3[idx_f].copy()
        else:
            c.voiced = voi_l3[idx_f].copy()
            c.f0_hz = f0_l3[idx_f].copy()
        return _synth_raw(c, seed=seed)
    if arm == "D6_L4_zero_oracle_f0_cal":
        c = l4_base_ctrl.copy()
        vm = c.voiced & (c.f0_hz > 40.0)
        if ref_f0_stats is not None and int(np.sum(vm)) >= 4:
            ref_f0_med, ref_f0_log_std = ref_f0_stats
            lf = np.log2(c.f0_hz[vm])
            ratio = float(np.clip(ref_f0_log_std / max(float(np.std(lf)), 1e-3), 0.55, 1.55))
            lf_new = np.log2(ref_f0_med) + (lf - float(np.median(lf))) * ratio
            c.f0_hz[vm] = np.clip(2.0 ** lf_new, 60.0, 500.0)
        return _synth_coh(c, coh, seed=seed)

    # C-arms: DTW voiced frames from L3 onto A1_L4_raw_voc
    c = _raw_ctrl(l4_base_ctrl).copy()
    vm4 = c.voiced & (c.f0_hz > 40.0)
    vm3 = voi_l3 & (f0_l3 > 40.0)
    if int(np.sum(vm4)) >= 2 and int(np.sum(vm3)) >= 2:
        pr_v = c.log_env[vm4]
        l3_v = le_l3[vm3]
        idx_v = _dtw_align_voiced_indices(
            log_env_to_mel_dct(l3_v, n_dim=16, sr=SR)[:, 1:16],
            log_env_to_mel_dct(pr_v, n_dim=16, sr=SR)[:, 1:16],
        )
        al_env = l3_v[idx_v]
        if arm == "C1_L4_plus_L3_f0":
            c.f0_hz[vm4] = f0_l3[vm3][idx_v]
        elif arm == "C2_L4_plus_L3_bap":
            c.bap[vm4] = bap_l3[vm3][idx_v]
        elif arm == "C3_L4_plus_L3_env_v":
            c.log_env[vm4] = al_env
        elif arm == "C4_L4_plus_L3_static_ltas":
            mu_3 = np.mean(l3_v, axis=0)
            std_3 = np.maximum(np.std(l3_v, axis=0), 1e-4)
            c.log_env[vm4] = _match_band_ltas_gv(pr_v, mu_3, std_3, clip_ratio=None, use_band_norm=False)
        elif arm == "C5_L4_plus_L3_mel1_7":
            c.log_env[vm4] = _swap_mel_shape_groups(pr_v, al_env, "mel1_7")
        elif arm == "C6_L4_plus_L3_mel8_23":
            c.log_env[vm4] = _swap_mel_shape_groups(pr_v, al_env, "mel8_23")
        elif arm == "C7_L4_plus_L3_mel1_23":
            c.log_env[vm4] = _swap_mel_shape_groups(pr_v, al_env, "mel1_23")
        elif arm == "C8_L4_plus_L3_mel24p":
            c.log_env[vm4] = _swap_mel_shape_groups(pr_v, al_env, "mel24p")
        elif arm == "D3_L4_plus_L3_v_all":
            c.log_env[vm4] = al_env
            c.f0_hz[vm4] = f0_l3[vm3][idx_v]
            c.bap[vm4] = bap_l3[vm3][idx_v]
        else:
            raise ValueError(f"Unknown arm: {arm!r}")
    return _synth_raw(c, seed=seed)


def run_phase3a_diag(
    *,
    f5_dir: Path,
    manifest_path: Path = MANIFEST_PATH,
    f5_banks_dir: Path = F5_BANKS_DIR,
    targets: Sequence[str] | None = None,
    arms: Sequence[str] | None = None,
    out_root: Path = OUT_ROOT,
    out_tag: str = "p9_phase3a_diag",
    log=print,
) -> dict[str, Any]:
    """Run controlled-factor decomposition (`L3 -> L4`) and write JSON + Markdown reports."""
    mf = read_json(manifest_path)
    all_targets = mf["targets"]
    sel_targets = list(targets) if targets else list(all_targets.keys())
    sel_arms = list(arms) if arms else list(ALL_ARMS)
    dev10, _ = load_p6_zh_eval_texts()

    f5_mf = read_json(f5_dir / "manifest.json")
    f5_dev_map: dict[tuple[str, str], Path] = {}
    for rec in f5_mf.get("records", []):
        if rec.get("split_kind") == "dev10" and rec.get("sanity_ok", True):
            f5_dev_map[(str(rec["target"]), str(rec["id"]))] = f5_dir / str(rec["wav"])

    wav_root = out_root / "p3a_diag_wavs"
    rig = _ScoringRig(load_asr=False)
    scores: dict[str, dict[str, Any]] = {}

    for tgt in sel_targets:
        bname = f"f5_{tgt}_n500"
        bdir = f5_banks_dir / f"{tgt}_n500"
        kb, dry_prof = _load_bank_assets(bdir, bname)
        coh = dry_prof.reconstruct_coherent_phasor()
        pool_stats = _load_pool_env_stats(bdir, bname)
        ref_ps = [Path(c["wav"]) for c in all_targets[tgt]["ref_tiers"]["30s"]["clips"]]

        # Check cache completeness before loading controls / F5 analysis
        items_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in sel_arms}
        need_any = any(
            not (wav_root / a / tgt / f"{uid}.wav").is_file()
            for a in sel_arms
            for uid, _ in dev10
        )
        if need_any:
            log(f"[P9-P3A] Synthesizing missing arms for {tgt}...", flush=True)
            need_ref_f0 = any(
                a == "D6_L4_zero_oracle_f0_cal" and not (wav_root / a / tgt / f"{uid}.wav").is_file()
                for a in sel_arms
                for uid, _ in dev10
            )
            ref_f0_stats = _compute_ref_f0_log_stats(ref_ps) if need_ref_f0 else None
            for i_u, (uid, txt) in enumerate(dev10):
                seed = STUDIO_SEED + i_u
                f5_wp = f5_dev_map[(tgt, uid)]
                w_l3 = None
                l3_feats = None
                l4_base_ctrl = None
                for a in sel_arms:
                    dst = wav_root / a / tgt / f"{uid}.wav"
                    if dst.is_file():
                        continue
                    if l3_feats is None:
                        w_l3, _ = _read_24k_pcm(f5_wp)
                        l3_feats = analyze_true_harmonic_env(w_l3, sr=SR, hop=HOP, n_fft=N_FFT)
                    if l4_base_ctrl is None and a not in ("B0_L3_base", "B1_L3_cep64", "B2_L3_with_coh", "D1_L3_mel64", "D2_L3_cep128"):
                        l4_base_ctrl, _ = build_multilingual_native_utterance(
                            txt, knowledge=kb, seam_params=None, seed=seed
                        )
                    wav = _synthesize_arm_item(
                        a,
                        txt=txt,
                        seed=seed,
                        kb=kb,
                        coh=coh,
                        pool_stats=pool_stats,
                        ref_f0_stats=ref_f0_stats,
                        l3_feats=l3_feats,
                        l4_base_ctrl=l4_base_ctrl if l4_base_ctrl is not None else _silence_control(1),
                    )
                    _write_pcm24(dst, wav)
        for a in sel_arms:
            for uid, txt in dev10:
                items_by_arm[a].append({"id": uid, "text": txt, "wav": str(wav_root / a / tgt / f"{uid}.wav")})

        log(f"[P9-P3A] Scoring {tgt} ({len(sel_arms)} arms @ 30s)...", flush=True)
        scores[tgt] = {}
        for a in sel_arms:
            r = rig.score_group(items=items_by_arm[a], ref_paths=ref_ps, run_asr=False)
            scores[tgt][a] = {
                "ecapa_mean": r["ecapa_mean"],
                "ecapa_ci95": r["ecapa_ci95"],
                "campplus_mean": r["campplus_mean"],
                "campplus_ci95": r["campplus_ci95"],
            }

    def _agg(split_name: str | None) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        tgts = [t for t in sel_targets if split_name is None or all_targets[t]["split"] == split_name]
        if not tgts:
            return out
        a0_e = float(np.mean([scores[t]["A0_L4_base"]["ecapa_mean"] for t in tgts])) if "A0_L4_base" in sel_arms else None
        a0_c = float(np.mean([scores[t]["A0_L4_base"]["campplus_mean"] for t in tgts])) if "A0_L4_base" in sel_arms else None
        b0_e = float(np.mean([scores[t]["B0_L3_base"]["ecapa_mean"] for t in tgts])) if "B0_L3_base" in sel_arms else None
        b0_c = float(np.mean([scores[t]["B0_L3_base"]["campplus_mean"] for t in tgts])) if "B0_L3_base" in sel_arms else None
        for a in sel_arms:
            ec = float(np.mean([scores[t][a]["ecapa_mean"] for t in tgts]))
            cm = float(np.mean([scores[t][a]["campplus_mean"] for t in tgts]))
            rec_e = ((ec - a0_e) / (b0_e - a0_e)) if (a0_e is not None and b0_e is not None and abs(b0_e - a0_e) > 1e-6) else None
            rec_c = ((cm - a0_c) / (b0_c - a0_c)) if (a0_c is not None and b0_c is not None and abs(b0_c - a0_c) > 1e-6) else None
            out[a] = {
                "n_targets": len(tgts),
                "ecapa_mean": round(ec, 4),
                "campplus_mean": round(cm, 4),
                "delta_ecapa_vs_A0": round(ec - a0_e, 4) if a0_e is not None else None,
                "delta_cam_vs_A0": round(cm - a0_c, 4) if a0_c is not None else None,
                "recovery_ecapa": round(rec_e, 4) if rec_e is not None else None,
                "recovery_cam": round(rec_c, 4) if rec_c is not None else None,
            }
        return out

    summary = {"dev": _agg("dev"), "heldout": _agg("heldout"), "all": _agg(None)}
    report = {
        "schema": "zh-nat-p9-phase3a-diag-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "targets": sel_targets,
        "arms": sel_arms,
        "summary": summary,
        "per_target": scores,
    }
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    write_json(GATE_DIR / f"{out_tag}.json", report)
    md = _render_md(report, all_targets)
    (GATE_DIR / f"{out_tag}.md").write_text(md, encoding="utf-8")
    log(f"[P9-P3A] Wrote {GATE_DIR / (out_tag + '.md')}", flush=True)
    return report


def _render_md(report: dict[str, Any], all_targets: dict[str, Any]) -> str:
    lines = [
        "# Stage P9 Phase 3A：L3 → L4 悬崖控制变量归因报告（30s 参考，ECAPA + CAM++）",
        "",
        f"- 生成时间：`{report['generated_at']}`",
        f"- 目标：`{', '.join(report['targets'])}`",
        "",
        "## 一、全局与分割汇总（Recovery = `(sim - A0_L4_base) / (B0_L3_base - A0_L4_base)`）",
        "",
        "| 实验臂 | All ECAPA | ΔECAPA | Rec_E | All CAM++ | ΔCAM++ | Rec_C | Dev E / C | Heldout E / C |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    sum_all = report["summary"]["all"]
    sum_dev = report["summary"].get("dev", {})
    sum_ho = report["summary"].get("heldout", {})
    for a in report["arms"]:
        r = sum_all[a]
        de = f"{r['delta_ecapa_vs_A0']:+.4f}" if r["delta_ecapa_vs_A0"] is not None else "-"
        dc = f"{r['delta_cam_vs_A0']:+.4f}" if r["delta_cam_vs_A0"] is not None else "-"
        re = f"{r['recovery_ecapa']:+.1%}" if r["recovery_ecapa"] is not None else "-"
        rc = f"{r['recovery_cam']:+.1%}" if r["recovery_cam"] is not None else "-"
        dv = f"{sum_dev[a]['ecapa_mean']:.4f} / {sum_dev[a]['campplus_mean']:.4f}" if a in sum_dev else "-"
        ho = f"{sum_ho[a]['ecapa_mean']:.4f} / {sum_ho[a]['campplus_mean']:.4f}" if a in sum_ho else "-"
        lines.append(f"| `{a}` | {r['ecapa_mean']:.4f} | {de} | {re} | {r['campplus_mean']:.4f} | {dc} | {rc} | {dv} | {ho} |")

    hard_targets = [t for t in ("ssb0073", "welt", "ascend_spk17", "ssb0578") if t in report["per_target"]]
    extra = [t for t in report["targets"] if t not in hard_targets]
    for sec_title, tgts in (("二、最难目标明细（ssb0073 / welt / ascend_spk17 / ssb0578）", hard_targets), ("三、其余目标明细", extra)):
        if not tgts:
            continue
        lines += ["", f"## {sec_title}", "", "| 目标 | 分割 | 实验臂 | ECAPA | CAM++ | ΔECAPA vs A0 | ΔCAM++ vs A0 |", "|---|---|---|---:|---:|---:|---:|"]
        for t in tgts:
            sp = all_targets[t]["split"]
            a0 = report["per_target"][t].get("A0_L4_base", {})
            a0e = a0.get("ecapa_mean")
            a0c = a0.get("campplus_mean")
            for a in report["arms"]:
                row = report["per_target"][t][a]
                de = f"{row['ecapa_mean'] - a0e:+.4f}" if a0e is not None else "-"
                dc = f"{row['campplus_mean'] - a0c:+.4f}" if a0c is not None else "-"
                lines.append(f"| `{t}` | `{sp}` | `{a}` | {row['ecapa_mean']:.4f} | {row['campplus_mean']:.4f} | {de} | {dc} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage P9 Phase 3A L3->L4 factor decomposition")
    parser.add_argument("--f5-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--targets", type=str, default="all")
    parser.add_argument("--arms", type=str, default="all")
    parser.add_argument("--out-tag", type=str, default="p9_phase3a_diag")
    args = parser.parse_args(argv)

    tgts = None if args.targets.strip().lower() == "all" else [t.strip() for t in args.targets.split(",") if t.strip()]
    arms = None if args.arms.strip().lower() == "all" else [a.strip() for a in args.arms.split(",") if a.strip()]
    run_phase3a_diag(f5_dir=args.f5_dir, manifest_path=args.manifest, targets=tgts, arms=arms, out_tag=args.out_tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
