"""Zero-ML glottal excitation & high-band phase/BAP naturalizer for PyBot-Larynx.

Diagnosed causes of residual electric-mic buzz in `synth_v2.py` + `adapter.py`:
1. Halved 6-band BAP (`bap_scale=0.50` in `analyze_true_harmonic_env` and codebook
   extraction) caps upper-band aperiodicity (`>= 3.5 kHz`, bands 3..5) around
   0.48-0.62 instead of target 0.90-0.985. In `synthesize_larynx_v2`, this both
   inflates `harm_gain = sqrt(1 - ap^2)` (~0.83 vs ~0.30) and halves AR(1) HF
   phase randomization `jit_phases = ar_hf_phases * hf_rand_scale * ap_full`,
   leaving upper harmonics strongly phase-locked to static chirp dispersion.
2. Residual static phase locking > 2.4-3.5 kHz in blended `coherent_phasor`
   (from base `glottal_bank.coherent_phasor`) and bin-to-bin phase roughness.
3. Unclamped low `rd` (< 1.0) from `dyn_rd_gain` on loud frames: causes pressed
   buzzsaw GCI spikes on bass males (< 165 Hz) and adult-fold stridency on
   high sopranos (280-380 Hz).
4. Inflated `bap[:, 0]` (0.06-0.10 vs target 0.02) and excess jitter/shimmer on
   clean sopranos/females degrade 0-1 kHz harmonic-to-interharmonic ratio (HIR),
   while unsmoothed frame-to-frame BAP jumps (`bap_j95`) add warble/roughness.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.fft import rfftfreq

from exp_20_pybot_larynx import N_BAP
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile
from exp_20_pybot_larynx.larynx.synth import LarynxControl

_BAP_MIN = 0.004
_BAP_MAX = 0.985
_RD_MIN = 0.55
_RD_MAX = 2.05


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, _BAP_MIN, _BAP_MAX)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -12.0, 12.0)))


def _smooth_voiced_runs(
    arr: np.ndarray,
    v_mask: np.ndarray,
    w_side: float = 0.20,
    passes: int = 1,
) -> np.ndarray:
    """Apply 3-tap symmetric temporal smoothing strictly inside contiguous voiced segments."""
    if w_side <= 0.0 or passes <= 0 or len(arr) < 3:
        return arr.copy()
    out = arr.copy()
    mi = v_mask.astype(np.int8)
    dv = np.diff(np.pad(mi, (1, 1)))
    for s, e in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
        if e - s < 3:
            continue
        seg = out[s:e]
        pad_arg: Any = ((1, 1), (0, 0)) if seg.ndim == 2 else (1, 1)
        for _ in range(passes):
            p = np.pad(seg, pad_arg, mode="edge")
            seg = w_side * p[:-2] + (1.0 - 2.0 * w_side) * p[1:-1] + w_side * p[2:]
        out[s:e] = seg
    return out


def _bap_jump_p95(bap: np.ndarray, v_mask: np.ndarray) -> float:
    """Measure 95th percentile frame-to-frame |diff(bap)| across adjacent voiced frames."""
    adj = v_mask[:-1] & v_mask[1:]
    if not np.any(adj):
        return 0.0
    return float(np.percentile(np.abs(bap[1:][adj] - bap[:-1][adj]), 95))


def _polish_coherent_phasor(
    phasor: np.ndarray,
    freqs: np.ndarray,
    strength: float,
    hi_f0_w: float,
) -> np.ndarray:
    """Smooth chest-band phase and damp static high-band phase locking (>2.2-3.5 kHz)."""
    ph = np.nan_to_num(np.asarray(phasor, dtype=np.complex128), nan=1.0, posinf=1.0, neginf=1.0)
    ph = ph / np.maximum(np.abs(ph), 1e-8)

    pad_p = np.pad(ph, (1, 1), mode="edge")
    ph_sm = 0.20 * pad_p[:-2] + 0.60 * pad_p[1:-1] + 0.20 * pad_p[2:]
    ph_sm /= np.maximum(np.abs(ph_sm), 1e-8)
    ph = (1.0 - 0.70 * strength) * ph + (0.70 * strength) * ph_sm
    ph /= np.maximum(np.abs(ph), 1e-8)

    f_lo = 1850.0 - 300.0 * hi_f0_w
    f_hi = 3450.0 - 500.0 * hi_f0_w
    u_hi = np.clip((freqs - f_lo) / max(200.0, f_hi - f_lo), 0.0, 1.0)
    w_neutral = strength * 0.5 * (1.0 - np.cos(math.pi * u_hi))

    if hi_f0_w > 0.0:
        u_mid = np.clip((freqs - 700.0) / 1100.0, 0.0, 1.0)
        w_neutral = np.maximum(w_neutral, strength * 0.45 * hi_f0_w * 0.5 * (1.0 - np.cos(math.pi * u_mid)))

    ph_out = (1.0 - w_neutral) * ph + w_neutral * (1.0 + 0.0j)
    return ph_out / np.maximum(np.abs(ph_out), 1e-8)


def _polish_bap_voiced(
    bap_full: np.ndarray,
    v_mask: np.ndarray,
    target_profile: VoiceCloneProfile,
    strength: float,
    low_f0_w: float,
    hi_f0_w: float,
) -> tuple[np.ndarray, float, float]:
    """Target-match 6-band BAP with anti-buzz high-band floors, clean BAP0, and smooth runs."""
    raw_j95 = _bap_jump_p95(bap_full, v_mask)
    bap_out = bap_full.copy()
    bap_v = np.clip(bap_out[v_mask], _BAP_MIN, _BAP_MAX)

    tgt_bap_raw = getattr(target_profile, "bap6_voiced_median", None)
    has_tgt_bap = bool(tgt_bap_raw is not None and len(tgt_bap_raw) == N_BAP)
    is_noisy_c0 = raw_j95 > 0.075

    if has_tgt_bap:
        tgt_b = np.clip(np.asarray(tgt_bap_raw, dtype=np.float64), _BAP_MIN, _BAP_MAX)
        cur_med = np.clip(np.median(bap_v, axis=0), _BAP_MIN, _BAP_MAX)
        band_w = (
            np.array([0.70, 0.22, 0.42, 0.85, 0.90, 0.90], dtype=np.float64)
            if is_noisy_c0
            else np.array([0.85, 0.80, 0.85, 0.88, 0.92, 0.92], dtype=np.float64)
        ) * strength
        d_logit = np.clip(_logit(tgt_b) - _logit(cur_med), -2.6, 2.6)
        bap_v = _sigmoid(_logit(bap_v) + (band_w * d_logit)[None, :])

        # Low-band HIR cleanliness guardrail for clean/bright voices vs husky low-F0 males
        if tgt_b[0] <= 0.045:
            cap0 = max(0.018, float(tgt_b[0]) * 1.45)
            bap_v[:, 0] = np.minimum(bap_v[:, 0], (1.0 - strength) * bap_v[:, 0] + strength * np.minimum(bap_v[:, 0], cap0))
        elif low_f0_w > 0.0:
            bap_v[:, 0] = np.clip(bap_v[:, 0], _BAP_MIN, 0.44)

        hi_floors = np.maximum(
            np.array([0.72, 0.82, 0.86], dtype=np.float64),
            tgt_b[3:6] * (0.84 + 0.08 * hi_f0_w),
        )
    else:
        hi_floors = np.array([0.72, 0.82, 0.86], dtype=np.float64)

    for idx_b, fl_b in enumerate(hi_floors, start=3):
        bap_v[:, idx_b] = np.maximum(bap_v[:, idx_b], (1.0 - strength) * bap_v[:, idx_b] + strength * fl_b)

    bap_out[v_mask] = np.clip(bap_v, _BAP_MIN, _BAP_MAX)
    n_passes = 2 if raw_j95 > 0.060 else 1
    bap_out = np.clip(_smooth_voiced_runs(bap_out, v_mask, w_side=0.20 * strength, passes=n_passes), _BAP_MIN, _BAP_MAX)
    return bap_out, raw_j95, _bap_jump_p95(bap_out, v_mask)


def _polish_rd_and_perturbation(
    out: LarynxControl,
    v_mask: np.ndarray,
    target_profile: VoiceCloneProfile,
    strength: float,
    low_f0_w: float,
    hi_f0_w: float,
    *,
    is_noisy_c0: bool = False,
) -> None:
    """Apply anti-buzzsaw/silky-head-voice LF Rd bounds and clean-HIR jitter/shimmer calibration."""
    tgt_ope = float(getattr(target_profile, "ope_h1_h2_db", 4.0) or 4.0)
    tgt_hnr = float(getattr(target_profile, "hnr_median_db", 12.0) or 12.0)
    tgt_bap_raw = getattr(target_profile, "bap6_voiced_median", None)
    tgt_bap0 = float(tgt_bap_raw[0]) if (tgt_bap_raw is not None and len(tgt_bap_raw) == N_BAP) else 0.05

    if out.rd is not None:
        rd_v = np.clip(np.nan_to_num(out.rd[v_mask], nan=1.0), _RD_MIN, _RD_MAX)
        ope_shift = float(np.clip((tgt_ope - 4.0) * 0.045, -0.10, 0.16))
        rd_floor = 0.98 + 0.10 * low_f0_w + (0.20 + 0.5 * ope_shift) * hi_f0_w
        rd_ceil = 1.72 + 0.23 * hi_f0_w
        rd_target = np.clip(np.maximum(rd_v, rd_floor), rd_floor, rd_ceil)

        if hi_f0_w > 0.1:
            f0_hi_frame = np.clip((out.f0_hz[v_mask] - 240.0) / 110.0, 0.0, 1.0)
            rd_silky = 1.24 + 0.22 * f0_hi_frame + 0.5 * max(0.0, ope_shift)
            rd_target = np.maximum(rd_target, rd_silky * hi_f0_w + rd_target * (1.0 - hi_f0_w))

        out.rd[v_mask] = np.clip((1.0 - strength) * rd_v + strength * rd_target, _RD_MIN, _RD_MAX)
        out.rd = np.clip(_smooth_voiced_runs(out.rd, v_mask, w_side=0.18 * strength, passes=1), _RD_MIN, _RD_MAX)

    # Use low-band BAP0 cleanliness + HNR so airy sopranos (clean 0-1 kHz, airy >2 kHz)
    # get low jitter/shimmer and crystal HIR, while husky bass males retain natural vocal grit.
    clean_bap0_w = float(np.clip((0.12 - tgt_bap0) / 0.09, 0.0, 1.0))
    clean_hnr_w = float(np.clip((tgt_hnr - 8.5) / 5.5, 0.0, 1.0))
    clean_w = max(clean_bap0_w * 0.85 + 0.15 * clean_hnr_w, clean_hnr_w)

    jit_tgt = 0.0054 - 0.0014 * clean_w - 0.0018 * hi_f0_w
    shim_tgt = 0.026 - 0.006 * clean_w - 0.009 * hi_f0_w
    jit_cap = 0.0068 - 0.0016 * clean_w - 0.0022 * hi_f0_w
    shim_cap = 0.034 - 0.007 * clean_w - 0.012 * hi_f0_w
    # Apply jitter/shimmer clamping aggressively for high sopranos (>230 Hz) or noisy C0
    # inputs; for mid-F0/low-F0 V10 controls whose HF BAP is already naturalized in adapter.py,
    # preserve natural frame-level perturbation (only temporal smoothing) so HNR isn't over-cleaned.
    js_soprano_w = float(np.clip((hi_f0_w - 0.15) / 0.55, 0.0, 1.0))
    js_strength = strength * max(js_soprano_w, 1.0 if is_noisy_c0 else 0.0)
    guard_w = min(1.0, js_strength / 0.85)

    if out.jitter_frac is not None:
        j_v = np.clip(np.nan_to_num(out.jitter_frac[v_mask], nan=0.0055), 0.0008, 0.03)
        j_pol = 0.25 * j_v + 0.75 * jit_tgt
        j_ceil = (1.0 - guard_w) * 0.03 + guard_w * jit_cap
        j_blend = np.clip((1.0 - js_strength) * j_v + js_strength * j_pol, 0.0008, j_ceil)
        out.jitter_frac[v_mask] = np.clip(j_blend, 0.0008, 0.03)
        out.jitter_frac = np.clip(_smooth_voiced_runs(out.jitter_frac, v_mask, w_side=0.18 * strength, passes=1), 0.0008, 0.03)

    if out.shimmer_frac is not None:
        sh_v = np.clip(np.nan_to_num(out.shimmer_frac[v_mask], nan=0.025), 0.004, 0.12)
        sh_pol = 0.25 * sh_v + 0.75 * shim_tgt
        sh_ceil = (1.0 - guard_w) * 0.12 + guard_w * shim_cap
        sh_blend = np.clip((1.0 - js_strength) * sh_v + js_strength * sh_pol, 0.004, sh_ceil)
        out.shimmer_frac[v_mask] = np.clip(sh_blend, 0.004, 0.12)
        out.shimmer_frac = np.clip(_smooth_voiced_runs(out.shimmer_frac, v_mask, w_side=0.18 * strength, passes=1), 0.004, 0.12)


def polish_voice_source(
    ctrl: LarynxControl,
    target_profile: VoiceCloneProfile,
    *,
    coherent_phasor: np.ndarray | None = None,
    strength: float = 0.85,
) -> tuple[LarynxControl, np.ndarray | None, dict[str, Any]]:
    """Naturalize glottal excitation & HF phase/BAP coherence to eliminate electric-mic buzz.

    Preserves vocal-tract spectral identity (`ctrl.log_env`) and pitch contour (`ctrl.f0_hz`)
    while polishing:
      - `coherent_phasor`: smooths chest-band phase and damps static phase locking > 2.2-3.5 kHz.
      - `bap`: restores target-matched 6-band aperiodicity (un-halving `bap_scale=0.50`), enforces
        high-band anti-buzz floors so `synth_v2` HF phase dispersion activates, enforces clean
        low-band BAP0 for high-HIR sopranos/females, and smooths frame-to-frame BAP jumps.
      - `rd`: prevents pressed buzzsaw closure (`rd < 1.0`) on bass males and promotes silky
        open-quotient head-voice closure on high sopranos (`280-380 Hz`).
      - `jitter_frac` & `shimmer_frac`: target-calibrated cycle perturbations preserving low-band
        HIR on clean voices and natural vocal grit on husky low-F0 males.
    """
    out = ctrl.copy()
    s = float(np.clip(strength, 0.0, 1.0))
    n_fr = len(out.f0_hz)
    ph_out = None if coherent_phasor is None else np.asarray(coherent_phasor, dtype=np.complex128).copy()
    if s <= 1e-4 or n_fr == 0:
        return out, ph_out, {
            "strength": 0.0,
            "bap_j95_before": 0.0,
            "bap_j95_after": 0.0,
            "recommended_subharm_strength": 0.0,
            "ml_weights_mb": 0.0,
        }

    sr = int(out.sr)
    n_fft = int(out.n_fft)
    freqs = rfftfreq(n_fft, 1.0 / sr)
    v_mask = out.voiced & (out.f0_hz > 40.0)

    tgt_f0 = float(getattr(target_profile, "f0_median_hz", 0.0) or 0.0)
    f0_med = float(np.median(out.f0_hz[v_mask])) if np.any(v_mask) else (tgt_f0 if tgt_f0 > 40.0 else 180.0)
    low_f0_w = float(np.clip((165.0 - f0_med) / 55.0, 0.0, 1.0))
    hi_f0_w = float(np.clip((f0_med - 220.0) / 70.0, 0.0, 1.0))

    if ph_out is not None and len(ph_out) == len(freqs):
        ph_out = _polish_coherent_phasor(ph_out, freqs, s, hi_f0_w)

    bap_j95_before = 0.0
    bap_j95_after = 0.0
    if np.any(v_mask):
        out.bap, bap_j95_before, bap_j95_after = _polish_bap_voiced(
            out.bap, v_mask, target_profile, s, low_f0_w, hi_f0_w
        )
        _polish_rd_and_perturbation(
            out,
            v_mask,
            target_profile,
            s,
            low_f0_w,
            hi_f0_w,
            is_noisy_c0=(bap_j95_before > 0.075),
        )
        if out.glottal_tilt_db_per_oct is not None and np.any(np.abs(out.glottal_tilt_db_per_oct[v_mask]) > 1e-6):
            out.glottal_tilt_db_per_oct = np.clip(
                _smooth_voiced_runs(out.glottal_tilt_db_per_oct, v_mask, w_side=0.15 * s, passes=1),
                -8.0,
                8.0,
            )

    creak = float(getattr(target_profile, "creak_subharm_score", 0.0) or 0.0)
    rec_subh = float(np.clip(s * low_f0_w * min(0.14, creak), 0.0, 0.14)) if low_f0_w > 0.0 else 0.0

    return out, ph_out, {
        "strength": round(s, 3),
        "f0_med_hz": round(f0_med, 2),
        "low_f0_w": round(low_f0_w, 3),
        "hi_f0_w": round(hi_f0_w, 3),
        "bap_j95_before": round(bap_j95_before, 5),
        "bap_j95_after": round(bap_j95_after, 5),
        "rd_median": round(float(np.median(out.rd[v_mask])), 3) if (out.rd is not None and np.any(v_mask)) else 1.0,
        "bap6_median": [round(float(x), 4) for x in np.median(out.bap[v_mask], axis=0)] if np.any(v_mask) else [],
        "recommended_subharm_strength": round(rec_subh, 4),
        "ml_weights_mb": 0.0,
    }


__all__ = ["polish_voice_source"]
