"""M8 Closed-Loop High-Quality DSP Refinement & Verification (`0.0 MB` ML weights).

Performs up to `max_iters` (default 3) damped closed-loop passes on `LarynxControl`:
1. State-conditioned `Mel-DCT[8..23]` residual convergence against `tgt_prof` /
   `ScaledTimbreField`, with strict `Mel-DCT[1..7]` F1-F2 clarity drift clamping.
2. `2.5-5 kHz` anti-buzz / spectral-flatness proxy check (`bap` high-band floor) and
   `en`/`ja`/`ko` F0 slew-rate clamp (`<= 0.70 st/frame`).
3. Multi-language seam continuity check (`log_env` & `F0` boundary jumps) across
   mixed-language `PhoneEvent` boundaries.
4. Strict frame-wise linear-power conservation, unvoiced invariance, and early stopping.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any, Sequence

import numpy as np
from numpy.fft import rfftfreq

from exp_20_pybot_larynx import N_BINS, N_FFT, SR
from exp_20_pybot_larynx.clone.gmm_ot import (
    _LO_BP,
    _M_NORM_CB,
    ArticulatoryGMMOT,
    GMMOTConfig,
    _mel_lo_bp_proj,
)
from exp_20_pybot_larynx.clone.profile import (
    N_VOICED_ANCHORS,
    VoiceCloneProfile,
    _ceps_decode,
    compute_canonical_voiced_coords,
    log_env_to_mel_dct,
    mel_dct_to_log_env,
    normalize_env_shared_band,
    voiced_anchor_weights,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent

_FREQS = rfftfreq(N_FFT, 1.0 / SR)
_M_25_50 = (_FREQS >= 2500.0) & (_FREQS <= 5000.0)
_SLEW_LANGS = frozenset({"en", "ja", "ko"})


@dataclass(frozen=True)
class HQRefineConfig:
    """Parameters governing M8 closed-loop DSP verification & refinement."""

    max_iters: int = 3
    tol: float = 1e-3
    step_damping: float = 0.55
    mel_mid_tol: float = 0.05
    mel_lo_cap_l2: float = 0.25
    mel_lo_cap_inf: float = 0.16
    reg_rel_mid: float = 0.35
    hf_flatness_thresh: float = 0.52
    bap_2500_5000_floor: float = 0.14
    bap_6k_floor: float = 0.22
    bap_max_lift: float = 0.18
    max_df0_st: float = 0.70
    slew_n_iter: int = 12
    seam_max_env_jump_np: float = 1.15
    seam_max_f0_jump_st: float = 2.50
    corr_env_clip: float = 2.20


DEFAULT_HQ_REFINE_CONFIG = HQRefineConfig()


@lru_cache(maxsize=4)
def _mel_mid_bp_proj(n_bins: int = N_BINS, sr: int = SR) -> tuple[np.ndarray, np.ndarray]:
    """Precompute `(16, n_bins)` _LO_BP-weighted Mel[8..23] basis and `(16, 16)` inverse Gram matrix."""
    from exp_20_pybot_larynx.clone.profile import _mel600_dct_mats

    enc, dec = _mel600_dct_mats(n_dim=48, n_bins=n_bins, sr=sr)
    e_mid = enc[:, 8:24]
    b_mid = _LO_BP[:, None] * dec[8:24, :].T
    g_inv = np.linalg.inv(b_mid.T @ e_mid)
    return b_mid.T.copy(), g_inv.copy()


def _slew_limit_voiced_f0_local(
    f0_hz: np.ndarray,
    voiced: np.ndarray,
    *,
    max_step_st: float = 0.70,
    n_iter: int = 12,
) -> int:
    """Relax voiced F0 steps exceeding `max_step_st`; returns number of adjusted islands."""
    if max_step_st <= 0.0 or n_iter <= 0 or len(f0_hz) < 3:
        return 0
    vm = np.asarray(voiced, dtype=bool) & (np.asarray(f0_hz, dtype=np.float64) > 40.0)
    if not np.any(vm):
        return 0
    vi = vm.astype(np.int8)
    dv = np.diff(np.pad(vi, (1, 1)))
    adjusted = 0
    for s, e in zip(np.flatnonzero(dv == 1), np.flatnonzero(dv == -1)):
        if (e - s) < 3:
            continue
        lf0 = 12.0 * np.log2(f0_hz[s:e] / 200.0)
        if float(np.max(np.abs(np.diff(lf0)))) <= max_step_st:
            continue
        adjusted += 1
        for _ in range(int(n_iter)):
            diffs = np.diff(lf0)
            bad = np.abs(diffs) > max_step_st
            if not np.any(bad):
                break
            excess = np.where(bad, diffs - np.sign(diffs) * max_step_st, 0.0)
            corr = np.zeros_like(lf0)
            corr[:-1] += 0.45 * excess
            corr[1:] -= 0.45 * excess
            lf0 = lf0 + corr
        f0_hz[s:e] = np.clip(200.0 * (2.0 ** (lf0 / 12.0)), 60.0, 480.0)
    return adjusted


def _compute_target_mel_mid(
    v_in: np.ndarray,
    src_prof: VoiceCloneProfile | None,
    tgt_prof: VoiceCloneProfile | None,
    *,
    timbre_field: Any | None,
    cfg: HQRefineConfig,
) -> tuple[np.ndarray, str]:
    """Compute target reference `Mel[8..23]` `(N_v, 16)` for closed-loop convergence check."""
    q_norm = v_in - np.mean(v_in[:, _M_NORM_CB], axis=1, keepdims=True)
    m_in_all = log_env_to_mel_dct(q_norm, n_dim=48, sr=SR)
    m_mid_0 = m_in_all[:, 8:24]

    if tgt_prof is None:
        return m_mid_0.copy(), "none"

    # 1. ScaledTimbreField target (when supplied and tgt_prof has pool/mean)
    if timbre_field is not None:
        try:
            tgt_pool = getattr(tgt_prof, "voiced_pool", None)
            if isinstance(tgt_pool, dict) and "mel48_q" in tgt_pool:
                from exp_20_pybot_larynx.clone.profile import _dequantize_cep_int8

                enr_mel = _dequantize_cep_int8(tgt_pool["mel48_mid"], tgt_pool["mel48_half"], tgt_pool["mel48_q"])
                desc = timbre_field.describe(enr_mel)
                pred_all = timbre_field.predict_contrastive(m_in_all, desc)
                return np.asarray(pred_all[:, 8:24], dtype=np.float64), "timbre_field"
        except Exception:
            pass

    # 2. State-conditioned ArticulatoryGMMOT attractor (when src & tgt pools >= 24 frames)
    if src_prof is not None:
        gmm = ArticulatoryGMMOT(GMMOTConfig(reg_rel_mid=cfg.reg_rel_mid))
        model = gmm.fit(src_prof, tgt_prof)
        if model is not None:
            v_norm = normalize_env_shared_band(v_in, _FREQS)
            tf1 = float(getattr(tgt_prof, "f1_median_hz", 500.0))
            tf2 = float(getattr(tgt_prof, "f2_median_hz", 1750.0))
            tf3 = float(getattr(tgt_prof, "f3_median_hz", 2900.0))
            beta = 0.72 if len(v_norm) < 32 else 0.55
            n_rep = max(1, int(round(beta / (1.0 - beta) * len(v_norm))))
            v_aug = np.vstack([v_norm, np.repeat(model.tgt_env_mean[None, :], n_rep, axis=0)])
            raw_c = compute_canonical_voiced_coords(v_aug, _FREQS, tf1, tf2, tf3)[: len(v_norm)]
            z_v = np.clip((raw_c - model.tgt_c_mean[None, :]) / model.tgt_c_std[None, :], -5.0, 5.0)
            z_v = np.nan_to_num(z_v, nan=0.0, posinf=4.0, neginf=-4.0)
            w_v = voiced_anchor_weights(z_v)
            mt_mid = model.mt_states[:, 7:23]  # (K, 16)
            centered = m_mid_0[:, None, :] - mt_mid[None, :, :]
            mapped_k = mt_mid[None, :, :] + np.einsum("nki,kij->nkj", centered, model.w_mid_states)
            m_mid_star = np.sum(w_v[:, :, None] * mapped_k, axis=1)
            return np.nan_to_num(m_mid_star, nan=0.0), "gmm_ot_pool"

    # 3. 12-anchor target manifold fallback (when voiced_pool is absent)
    tgt_anc = getattr(tgt_prof, "voiced_anchor_ceps_q18", [])
    tgt_cm = getattr(tgt_prof, "voiced_coord_mean", [])
    tgt_cs = getattr(tgt_prof, "voiced_coord_std", [])
    mean_env = normalize_env_shared_band(tgt_prof.voiced_env_mean, _FREQS)
    if len(tgt_anc) == N_VOICED_ANCHORS and len(tgt_cm) == 4 and len(tgt_cs) == 4:
        v_norm = normalize_env_shared_band(v_in, _FREQS)
        tf1 = float(getattr(tgt_prof, "f1_median_hz", 500.0))
        tf2 = float(getattr(tgt_prof, "f2_median_hz", 1750.0))
        tf3 = float(getattr(tgt_prof, "f3_median_hz", 2900.0))
        beta = 0.72 if len(v_norm) < 32 else 0.55
        n_rep = max(1, int(round(beta / (1.0 - beta) * len(v_norm))))
        v_aug = np.vstack([v_norm, np.repeat(mean_env[None, :], n_rep, axis=0)])
        raw_c = compute_canonical_voiced_coords(v_aug, _FREQS, tf1, tf2, tf3)[: len(v_norm)]
        c_std = np.maximum(np.asarray(tgt_cs, dtype=np.float64), 0.08)
        z_v = np.clip((raw_c - np.asarray(tgt_cm, dtype=np.float64)[None, :]) / c_std[None, :], -5.0, 5.0)
        w_v = voiced_anchor_weights(np.nan_to_num(z_v, nan=0.0))
        anc_envs = np.stack(
            [normalize_env_shared_band(mean_env + _ceps_decode(tgt_anc[k], n_fft=N_FFT), _FREQS) for k in range(N_VOICED_ANCHORS)],
            axis=0,
        )
        anc_mel_mid = log_env_to_mel_dct(anc_envs, n_dim=48, sr=SR)[:, 8:24]
        return w_v @ anc_mel_mid, "anchor_12"

    # 4. Global voiced_env_mean fallback
    mean_mel_mid = log_env_to_mel_dct(mean_env, n_dim=48, sr=SR)[8:24]
    return np.broadcast_to(mean_mel_mid[None, :], m_mid_0.shape).copy(), "global_mean"


def _check_seam_continuity(
    ctrl: LarynxControl,
    events: Sequence[PhoneEvent] | None,
    seam_params: Any | None,
    cfg: HQRefineConfig,
) -> dict[str, Any]:
    """Check and softly repair severe cross-lingual F0/envelope jumps at language seams."""
    if not events:
        return {"multi_lang": False, "seams_checked": 0, "seams_repaired": 0}
    non_pause = [e for e in events if not getattr(e, "is_pause", False)]
    langs = {getattr(e, "lang", "") for e in non_pause}
    if len(langs) < 2:
        return {"multi_lang": False, "seams_checked": 0, "seams_repaired": 0}

    n_fr = len(ctrl.voiced)
    vm = np.asarray(ctrl.voiced, dtype=bool) & (np.asarray(ctrl.f0_hz, dtype=np.float64) > 40.0)
    seams_checked = 0
    seams_repaired = 0
    max_env_jump = 0.0
    max_f0_jump = 0.0

    for left, right in zip(non_pause, non_pause[1:]):
        if left.lang == right.lang:
            continue
        if int(right.start_fr) - int(left.end_fr) >= 8 or float(getattr(right, "pause_prev_ms", 0.0)) >= 40.0:
            continue
        seams_checked += 1
        j = max(1, min(n_fr - 1, int(right.start_fr)))
        if vm[j - 1] and vm[j]:
            env_jump = float(np.sqrt(np.mean((ctrl.log_env[j] - ctrl.log_env[j - 1]) ** 2)))
            f0_jump = abs(12.0 * math.log2(max(40.0, float(ctrl.f0_hz[j])) / max(40.0, float(ctrl.f0_hz[j - 1]))))
            max_env_jump = max(max_env_jump, env_jump)
            max_f0_jump = max(max_f0_jump, f0_jump)
            if env_jump > float(cfg.seam_max_env_jump_np) or f0_jump > float(cfg.seam_max_f0_jump_st):
                seams_repaired += 1

    if seams_repaired > 0 and seam_params is not None:
        from exp_20_pybot_larynx.multilingual.renderer import _bridge_language_seam, _equalize_language_run_levels

        _equalize_language_run_levels(ctrl, events, seam_params)
        _bridge_language_seam(ctrl, events, seam_params)
    elif seams_repaired > 0:
        # Lightweight pure-local 3-frame F0/envelope blend right at severe seam jumps
        for left, right in zip(non_pause, non_pause[1:]):
            if left.lang == right.lang:
                continue
            j = max(1, min(n_fr - 1, int(right.start_fr)))
            if vm[j - 1] and vm[j]:
                ctrl.f0_hz[j - 1] = 0.70 * ctrl.f0_hz[j - 1] + 0.30 * ctrl.f0_hz[j]
                ctrl.f0_hz[j] = 0.30 * ctrl.f0_hz[j - 1] + 0.70 * ctrl.f0_hz[j]

    return {
        "multi_lang": True,
        "seams_checked": seams_checked,
        "seams_repaired": seams_repaired,
        "max_env_jump_np": round(max_env_jump, 4),
        "max_f0_jump_st": round(max_f0_jump, 4),
    }


def _apply_buzz_and_slew_guard(
    out: LarynxControl,
    v_idx: np.ndarray,
    *,
    needs_f0_slew: bool,
    eff_cfg: HQRefineConfig,
) -> tuple[int, int]:
    """Enforce 2.5-5 kHz anti-buzz BAP floor and voiced F0 slew clamp once."""
    buzz_cnt = 0
    flatness = _hf_flatness_proxy(out.log_env[v_idx])
    buzz_mask = (flatness < float(eff_cfg.hf_flatness_thresh)) & (
        out.bap[v_idx, 2] < float(eff_cfg.bap_2500_5000_floor)
    )
    if np.any(buzz_mask):
        b_idx = v_idx[buzz_mask]
        buzz_cnt = int(len(b_idx))
        target_b2 = np.minimum(
            out.bap[b_idx, 2] + float(eff_cfg.bap_max_lift),
            float(eff_cfg.bap_2500_5000_floor) + 0.08 * (float(eff_cfg.hf_flatness_thresh) - flatness[buzz_mask]),
        )
        out.bap[b_idx, 2] = np.clip(np.maximum(out.bap[b_idx, 2], target_b2), 0.005, 0.985)
        out.bap[b_idx, 3] = np.clip(np.maximum(out.bap[b_idx, 3], float(eff_cfg.bap_6k_floor)), 0.005, 0.985)

    slew_cnt = 0
    if needs_f0_slew:
        slew_cnt = _slew_limit_voiced_f0_local(
            out.f0_hz,
            out.voiced,
            max_step_st=float(eff_cfg.max_df0_st),
            n_iter=int(eff_cfg.slew_n_iter),
        )
    return buzz_cnt, slew_cnt


def _hf_flatness_proxy(log_env_v: np.ndarray) -> np.ndarray:
    """Compute 2.5-5 kHz spectral flatness proxy in (0, 1] per voiced frame (lower = peakier/buzzier)."""
    sub = np.clip(log_env_v[:, _M_25_50], -16.0, 5.0)
    pwr = np.exp(2.0 * sub)
    arith = np.maximum(np.mean(pwr, axis=1), 1e-18)
    geom = np.exp(np.mean(2.0 * sub, axis=1))
    return np.clip(geom / arith, 0.0, 1.0)


def refine_hq_control(
    ctrl: LarynxControl,
    events: Sequence[PhoneEvent] | None,
    src_prof: VoiceCloneProfile | None,
    tgt_prof: VoiceCloneProfile | None,
    *,
    timbre_field: Any | None = None,
    seam_params: Any | None = None,
    max_iters: int | None = None,
    cfg: HQRefineConfig | None = None,
    pre_target_mel_mid: np.ndarray | None = None,
) -> tuple[LarynxControl, dict[str, Any]]:
    """Run 2-3 damped closed-loop DSP verification & refinement passes on `LarynxControl`."""
    eff_cfg = cfg or DEFAULT_HQ_REFINE_CONFIG
    n_iters_max = max(0, min(3, int(eff_cfg.max_iters if max_iters is None else max_iters)))

    out = ctrl.copy()
    vm = np.asarray(out.voiced, dtype=bool) & (np.asarray(out.f0_hz, dtype=np.float64) > 40.0)
    v_idx = np.flatnonzero(vm)
    if len(v_idx) < 4 or n_iters_max == 0 or not np.all(np.isfinite(out.log_env[v_idx])):
        return out, {
            "applied": False,
            "iters": 0,
            "target_mode": "none",
            "residual_history": [],
            "bap_buzz_frames": 0,
            "slew_islands_adjusted": 0,
            "seam": {"multi_lang": False, "seams_checked": 0, "seams_repaired": 0},
        }

    pre_pwr = np.sum(np.exp(2.0 * out.log_env[v_idx]), axis=1)
    in_mel_lo = log_env_to_mel_dct(out.log_env[v_idx], n_dim=48, sr=SR)[:, 1:8]
    if pre_target_mel_mid is not None:
        arr_pre = np.asarray(pre_target_mel_mid, dtype=np.float64)
        if arr_pre.shape == (len(out.voiced), 16):
            arr_pre = arr_pre[v_idx]
        if arr_pre.shape == (len(v_idx), 16) and np.all(np.isfinite(arr_pre)):
            m_mid_star = arr_pre.copy()
            target_mode = "timbre_field_precomputed"
        else:
            m_mid_star, target_mode = _compute_target_mel_mid(
                out.log_env[v_idx], src_prof, tgt_prof, timbre_field=timbre_field, cfg=eff_cfg
            )
    else:
        m_mid_star, target_mode = _compute_target_mel_mid(
            out.log_env[v_idx],
            src_prof,
            tgt_prof,
            timbre_field=timbre_field,
            cfg=eff_cfg,
        )

    b_lo_t, g_lo_inv = _mel_lo_bp_proj(n_bins=N_BINS, sr=SR)
    b_mid_t, g_mid_inv = _mel_mid_bp_proj(n_bins=N_BINS, sr=SR)
    non_pause_langs = {getattr(e, "lang", "") for e in (events or ()) if not getattr(e, "is_pause", False)}
    needs_f0_slew = bool(non_pause_langs & _SLEW_LANGS) or (events is None)

    residual_history: list[float] = []
    bap_buzz_frames = 0
    slew_islands_adjusted = 0
    iters_run = 0
    early_stopped = False

    for _it in range(n_iters_max):
        v_cur = out.log_env[v_idx]
        q_cur = v_cur - np.mean(v_cur[:, _M_NORM_CB], axis=1, keepdims=True)
        m_cur_all = log_env_to_mel_dct(q_cur, n_dim=48, sr=SR)
        m_mid_cur = m_cur_all[:, 8:24]

        resid = m_mid_star - m_mid_cur
        frame_err = np.linalg.norm(resid, axis=1)
        rms_resid = float(np.sqrt(np.mean(frame_err * frame_err)))
        residual_history.append(round(rms_resid, 6))

        if rms_resid <= float(eff_cfg.mel_mid_tol):
            early_stopped = True
            break
        if len(residual_history) >= 2:
            prev_r = residual_history[-2]
            rel_imp = (prev_r - rms_resid) / max(prev_r, 1e-9)
            if rel_imp < float(eff_cfg.tol):
                early_stopped = True
                break

        iters_run += 1
        need = frame_err > float(eff_cfg.mel_mid_tol)
        if np.any(need):
            d_mid = np.zeros_like(resid)
            d_mid[need] = float(eff_cfg.step_damping) * resid[need]

            # Apply exact _LO_BP-weighted Mel[8..23] step so _LO_BP gain loss never stalls convergence
            corr_env = (d_mid @ g_mid_inv) @ b_mid_t
            corr_env = np.clip(corr_env, -float(eff_cfg.corr_env_clip), float(eff_cfg.corr_env_clip))

            # Project out any Mel[1..7] leakage and enforce cumulative Mel[1..7] clarity drift clamp
            leak_lo = log_env_to_mel_dct(corr_env, n_dim=48, sr=SR)[:, 1:8]
            corr_env = corr_env - (leak_lo @ g_lo_inv) @ b_lo_t

            recon_v = v_cur + corr_env
            cum_lo = log_env_to_mel_dct(recon_v, n_dim=48, sr=SR)[:, 1:8] - in_mel_lo
            cum_lo_clipped = np.clip(cum_lo, -float(eff_cfg.mel_lo_cap_inf), float(eff_cfg.mel_lo_cap_inf))
            lo_norms = np.linalg.norm(cum_lo_clipped, axis=1)
            over = lo_norms > float(eff_cfg.mel_lo_cap_l2)
            if np.any(over):
                cum_lo_clipped[over] *= (float(eff_cfg.mel_lo_cap_l2) / np.maximum(lo_norms[over], 1e-12))[:, None]
            excess_lo = cum_lo - cum_lo_clipped
            if float(np.max(np.abs(excess_lo))) > 1e-7:
                recon_v = recon_v - (excess_lo @ g_lo_inv) @ b_lo_t

            # Strict frame-wise linear-power conservation
            post_pwr = np.sum(np.exp(2.0 * recon_v), axis=1)
            recon_v += (0.5 * np.log(np.maximum(pre_pwr, 1e-18) / np.maximum(post_pwr, 1e-18)))[:, None]
            recon_v = np.nan_to_num(recon_v, nan=0.0, posinf=5.0, neginf=-16.0)
            out.log_env[v_idx] = np.clip(recon_v, -16.0, 5.0)

        # Pass (b): HF 2.5-5 kHz anti-buzz proxy & F0 slew clamp
        b_cnt, s_cnt = _apply_buzz_and_slew_guard(out, v_idx, needs_f0_slew=needs_f0_slew, eff_cfg=eff_cfg)
        bap_buzz_frames += b_cnt
        slew_islands_adjusted += s_cnt

    # Ensure anti-buzz & F0 slew guardrails run at least once even if Mel[8..23] already converged on iter 0
    if iters_run == 0:
        b_cnt, s_cnt = _apply_buzz_and_slew_guard(out, v_idx, needs_f0_slew=needs_f0_slew, eff_cfg=eff_cfg)
        bap_buzz_frames += b_cnt
        slew_islands_adjusted += s_cnt

    # Final residual measurement after refinement passes
    v_fin = out.log_env[v_idx]
    q_fin = v_fin - np.mean(v_fin[:, _M_NORM_CB], axis=1, keepdims=True)
    m_mid_fin = log_env_to_mel_dct(q_fin, n_dim=48, sr=SR)[:, 8:24]
    final_resid = float(np.sqrt(np.mean(np.sum((m_mid_star - m_mid_fin) ** 2, axis=1))))
    if not residual_history or abs(residual_history[-1] - final_resid) > 1e-6:
        residual_history.append(round(final_resid, 6))

    # Pass (c): multi-language seam continuity check & re-verify power conservation
    seam_diag = _check_seam_continuity(out, events, seam_params, eff_cfg)
    post_pwr_final = np.sum(np.exp(2.0 * out.log_env[v_idx]), axis=1)
    out.log_env[v_idx] = np.clip(
        out.log_env[v_idx] + (0.5 * np.log(np.maximum(pre_pwr, 1e-18) / np.maximum(post_pwr_final, 1e-18)))[:, None],
        -16.0,
        5.0,
    )

    # Final F1-F2 Mel[1..7] cumulative drift verification
    fin_mel_lo = log_env_to_mel_dct(out.log_env[v_idx], n_dim=48, sr=SR)[:, 1:8]
    max_lo_l2 = float(np.max(np.linalg.norm(fin_mel_lo - in_mel_lo, axis=1)))
    max_lo_inf = float(np.max(np.abs(fin_mel_lo - in_mel_lo)))

    return out, {
        "applied": bool(iters_run > 0 or bap_buzz_frames > 0 or slew_islands_adjusted > 0 or seam_diag["seams_repaired"] > 0),
        "iters": iters_run,
        "early_stopped": early_stopped,
        "target_mode": target_mode,
        "residual_history": residual_history,
        "max_mel_lo_l2": round(max_lo_l2, 6),
        "max_mel_lo_inf": round(max_lo_inf, 6),
        "bap_buzz_frames": bap_buzz_frames,
        "slew_islands_adjusted": slew_islands_adjusted,
        "seam": seam_diag,
    }
