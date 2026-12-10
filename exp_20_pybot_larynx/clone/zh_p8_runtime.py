"""Stage P8 Production Runtime: Pure-DSP Mandarin Cloning (`p8_full`, 0.0 MB ML weights).

Productionizes Stage P8 v3 across three orthogonal modules into a single zero-ML,
zero-pickle (`allow_pickle=False`) runtime module:
  - Track 8A (Spectral): `K = 15` split-nasal (`NASAL_FRONT` vs `NASAL_BACK`) alignment,
    low-band (`< 2.1 kHz`) CV/VOT/coda articulation protection, strictly above-F2
    (`>= 2.35 kHz`) speaker geometry transfer, adaptive gender/base dynamic variance
    restoration (`var_w = 0.55` male / `0.25` female), closed-loop 6-band EQ, blended
    A-weighted + full-band energy conservation, and un-halved `bap_pool_full` guard.
  - Track 8B (Prosody): Zero-transcript, tone-topology-preserving monotonic Q10 F0
    quantile mapping with adaptive narrow-IQR damping, gentle canonical declination,
    and JSON-byte zero-pickle sidecar serialization (`p8_prosody_{to,from}_json_bytes`).
  - Track 8C (Glottal & Excitation): Target `coherent_phasor` blending, relaxed `Rd`
    floor, deep-bass (`f0_med < 122.0 Hz`) boundary ringdown (`7.5 dB/hop`) + Band-0/1
    cushion + `-0.12 dB/oct` tilt trim + continuous inter-pulse hop cushion.
"""

from __future__ import annotations

from dataclasses import replace as dc_replace
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.clone.adapter import _build_3formant_knots, _viterbi_select_pool, estimate_clone_vtln
from exp_20_pybot_larynx.clone.audio_io import load_wav_file_to_24k_mono
from exp_20_pybot_larynx.clone.lsf_ops import (
    enforce_lsf_spacing,
    env_to_lpc,
    lpc_to_log_env,
    lpc_to_lsf_fast,
    lsf_to_lpc_batch,
    sharpen_lsf_formant_gaps_2band,
)
from exp_20_pybot_larynx.clone.profile import log_env_to_mel_dct, normalize_env_shared_band
from exp_20_pybot_larynx.clone.speaking_habit import (
    _CDF_PROBS,
    _DEFAULT_F0_CDF_Q10,
    _LANG_ELASTICITY,
    SpeakingHabitProfile,
    _check_topology_invariants,
    _safe_f0_cdf_q10,
    _safe_float,
    _split_breath_groups,
    extract_speaking_habit,
    habit_from_voice_profile,
)
from exp_20_pybot_larynx.clone.zh_p7_runtime import (
    _AW2,
    _FREQS,
    _HI_TAPER,
    EIGEN_PHONE_CLASSES,
    GRID_N,
    LPC_ORDER,
    LSF_DIM,
    N_CEP_EIGEN,
    N_EIGEN_CLASSES,
    _get_warped_source_templates,
    _piecewise_cosine_curve,
    _warp_with_spec,
    apply_eigenvtract_unvoiced_ltas3b,
    apply_glottal_dynamics_to_ctrl,
    apply_monge_ot,
    apply_voiced_bap_hi_transfer,
    apply_voiced_cep_std_restore,
    classify_frames_acoustic,
    glottal_dynamics_from_profile,
    ipa_to_eigen_class,
    smooth_glottal_boundaries,
    soft_limit_crest,
    stabilize_syllable_loudness,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env, log_env_to_cep, retime
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent, lookup_ipa_info, strip_allophone_suffix

ZH_P8_PRESET_NAME = "p8_full"
P8_GLOTTAL_SCHEMA = "p8-glottal-v3"

P8_PHONE_CLASSES: tuple[str, ...] = (*EIGEN_PHONE_CLASSES[:12], "NASAL_FRONT", EIGEN_PHONE_CLASSES[13], "NASAL_BACK")
N_P8_CLASSES = len(P8_PHONE_CLASSES)  # 15
NASAL_FRONT_ID = 12
NASAL_BACK_ID = 14

P8_SPECTRAL_PRESETS: tuple[str, ...] = ("p8_decoupled_bal", "p8_decoupled_hi")
P8_DEFAULT_PRESET = "p8_decoupled_bal"

_P8_CFG: dict[str, dict[str, float]] = {
    "p8_decoupled_bal": {
        "w_lsf_lo": 0.44,
        "w_lsf_hi": 0.86,
        "w_res_lo": 0.34,
        "w_res_hi": 0.80,
        "gap_sh": 0.18,
        "vtln_w": 0.98,
        "cep_mid_ot_w": 0.0,
        "cep_lo_w": 0.88,
        "lsf_ot_w": 0.78,
        "lsf_prior_w": 0.62,
        "delta_cep_w": 0.0,
        "hi_man_w": 0.42,
        "hi_sigma": 1.5,
        "var_w": 0.55,
        "full_norm_w": 0.35,
        "tilt_w": 1.0,
        "eq_pwr_blend": 0.0,
        "cep_std_w": 0.0,
        "bap_hi_w": 0.0,
        "uv_ltas_w": 0.0,
    },
    "p8_decoupled_hi": {
        "w_lsf_lo": 0.48,
        "w_lsf_hi": 0.90,
        "w_res_lo": 0.38,
        "w_res_hi": 0.84,
        "gap_sh": 0.18,
        "vtln_w": 1.0,
        "cep_mid_ot_w": 0.0,
        "cep_lo_w": 0.92,
        "lsf_ot_w": 0.85,
        "lsf_prior_w": 0.70,
        "delta_cep_w": 0.12,
        "hi_man_w": 0.60,
        "hi_sigma": 1.5,
        "var_w": 0.55,
        "full_norm_w": 0.35,
        "tilt_w": 1.0,
        "eq_pwr_blend": 0.25,
        "cep_std_w": 0.0,
        "bap_hi_w": 0.0,
        "uv_ltas_w": 0.0,
    },
}

_OBSTRUENT_CONSONANTS = frozenset({
    "p", "pʰ", "t", "tʰ", "k", "kʰ",
    "ts", "tsʰ", "tʂ", "tʂʰ", "tɕ", "tɕʰ",
    "f", "s", "ʂ", "ɕ", "x", "h",
})

_M_NASAL_LO = (_FREQS >= 220.0) & (_FREQS <= 680.0)
_M_NASAL_MID = (_FREQS >= 1050.0) & (_FREQS <= 2200.0)
_M_TILT_LO = (_FREQS >= 100.0) & (_FREQS <= 1200.0)
_M_TILT_HI = (_FREQS >= 2800.0) & (_FREQS <= 7500.0)
_FULL_BAND_MASK = (_FREQS >= 80.0) & (_FREQS <= 7800.0)
_EQ6_BANDS: tuple[np.ndarray, ...] = (
    (_FREQS >= 80.0) & (_FREQS < 600.0),
    (_FREQS >= 600.0) & (_FREQS < 1100.0),
    (_FREQS >= 1100.0) & (_FREQS < 1800.0),
    (_FREQS >= 1800.0) & (_FREQS < 2600.0),
    (_FREQS >= 2600.0) & (_FREQS < 4500.0),
    (_FREQS >= 4500.0) & (_FREQS <= 7800.0),
)
_EQ6_KNOTS_HZ = np.array([80.0, 340.0, 850.0, 1450.0, 2200.0, 3550.0, 6150.0, 9500.0], dtype=np.float64)

_LSF_IDX = np.arange(LSF_DIM, dtype=np.float64)
_LSF_BAND_RAMP = 0.5 * (1.0 - np.cos(math.pi * np.clip((_LSF_IDX - 11.0) / 5.0, 0.0, 1.0)))
_RES_BAND_RAMP = 0.5 * (1.0 - np.cos(math.pi * np.clip((_FREQS - 2050.0) / 500.0, 0.0, 1.0)))
_HI_MAN_RAMP = (
    0.5 * (1.0 - np.cos(math.pi * np.clip((_FREQS - 2350.0) / 500.0, 0.0, 1.0)))
    * np.where(_FREQS > 7800.0, np.clip(1.0 - (_FREQS - 7800.0) / 2200.0, 0.35, 1.0), 1.0)
)

_ZH_LIMITS = _LANG_ELASTICITY["zh"]
_DEFAULT_ZH_CDF = np.asarray(_DEFAULT_F0_CDF_Q10, dtype=np.float64)
_PROBS_ARR = np.asarray(_CDF_PROBS, dtype=np.float64)

_DEFAULT_SYNTH_KW: dict[str, float] = {
    "subharm_strength": 0.0,
    "ap_glottal_mod": 0.55,
    "coh_mix": 0.55,
}


# ---------------------------------------------------------------------------
# Track 8A: Dual-Band Decoupled Spectral Conversion + Articulation Protection
# ---------------------------------------------------------------------------


def ipa_to_p8_class(ipa: str | None) -> int:
    """Map an IPA/allophone label to `K = 15` P8 buckets splitting front (`m/n`) vs back (`ŋ`) nasals."""
    base = strip_allophone_suffix(ipa)
    if any(ch in base for ch in ("ŋ", "ɴ")):
        return NASAL_BACK_ID
    if any(ch in base for ch in ("m", "n", "ɲ")):
        return NASAL_FRONT_ID
    return ipa_to_eigen_class(ipa)


def align_events_to_p8_buckets(
    events: Sequence[Any] | None,
    n_frames: int,
    *,
    fallback_classes: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Map synthesis `PhoneEvent` spans to `(hard_cls[n_frames], soft_w[n_frames, 15])`."""
    n_fr = max(0, int(n_frames))
    if n_fr == 0:
        return np.zeros(0, dtype=np.int32), np.zeros((0, N_P8_CLASSES), dtype=np.float64)

    hard = np.full(n_fr, -1, dtype=np.int32)
    is_non_pause = np.zeros(n_fr, dtype=bool)
    for ev in events or ():
        if bool(getattr(ev, "is_pause", False)):
            continue
        sa = max(0, min(n_fr, int(getattr(ev, "start_fr", 0))))
        sb = max(sa, min(n_fr, int(getattr(ev, "end_fr", 0))))
        if sb <= sa:
            continue
        ipa = getattr(ev, "ipa", None) or getattr(ev, "allophone", None)
        hard[sa:sb] = ipa_to_p8_class(ipa)
        is_non_pause[sa:sb] = True

    miss = hard < 0
    if np.any(miss):
        if fallback_classes is not None and len(fallback_classes) == n_fr:
            hard[miss] = np.clip(np.asarray(fallback_classes, dtype=np.int32)[miss], 0, N_P8_CLASSES - 1)
        else:
            hard[miss] = 4

    soft = np.zeros((n_fr, N_P8_CLASSES), dtype=np.float64)
    soft[np.arange(n_fr), hard] = 1.0

    if n_fr >= 3:
        raw_soft = soft.copy()
        for t in range(1, n_fr - 1):
            if not (is_non_pause[t - 1] and is_non_pause[t] and is_non_pause[t + 1]):
                continue
            if hard[t] != hard[t - 1] or hard[t] != hard[t + 1]:
                soft[t] = 0.15 * raw_soft[t - 1] + 0.70 * raw_soft[t] + 0.15 * raw_soft[t + 1]
        soft /= np.maximum(np.sum(soft, axis=1, keepdims=True), 1e-12)

    return hard, soft


def compute_articulation_lo_mask(
    events: Sequence[Any] | None,
    v_mask: np.ndarray,
    *,
    onset_frames: int = 3,
    coda_frames: int = 2,
    vot_frames: int = 3,
    min_weight: float = 0.45,
) -> np.ndarray:
    """Compute per-voiced-frame articulation protection taper `[min_weight, 1.0]` for `< 2.1 kHz`."""
    vm = np.asarray(v_mask, dtype=bool)
    n_total = len(vm)
    n_v = int(np.count_nonzero(vm))
    if n_total == 0 or n_v == 0:
        return np.ones(n_v, dtype=np.float64)

    w_full = np.ones(n_total, dtype=np.float64)
    evs = list(events or ())
    floor = float(np.clip(min_weight, 0.10, 1.0))

    dv = np.diff(np.pad(vm.astype(np.int8), (1, 1)))
    for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
        k_on = min(int(onset_frames), int(e_i - s_i))
        if k_on > 0:
            ramp = floor + (1.0 - floor) * 0.5 * (1.0 - np.cos(math.pi * np.linspace(0.0, 1.0, k_on, endpoint=True)))
            w_full[s_i : s_i + k_on] = np.minimum(w_full[s_i : s_i + k_on], ramp)

    for idx, ev in enumerate(evs):
        if bool(getattr(ev, "is_pause", False)):
            continue
        sa = max(0, min(n_total, int(getattr(ev, "start_fr", 0))))
        sb = max(sa, min(n_total, int(getattr(ev, "end_fr", 0))))
        if sb <= sa:
            continue
        ipa = strip_allophone_suffix(getattr(ev, "ipa", None) or getattr(ev, "allophone", None))
        is_vowel = bool(getattr(ev, "is_vowel", False))
        is_coda = bool(getattr(ev, "is_coda", False))

        if ipa in _OBSTRUENT_CONSONANTS:
            w_full[sa:sb] = np.minimum(w_full[sa:sb], floor)
            vb = min(n_total, sb + int(vot_frames))
            if vb > sb:
                ramp = floor + (1.0 - floor) * 0.5 * (1.0 - np.cos(math.pi * np.linspace(0.0, 1.0, vb - sb, endpoint=True)))
                w_full[sb:vb] = np.minimum(w_full[sb:vb], ramp)

        if is_vowel and idx > 0:
            prev_ipa = strip_allophone_suffix(getattr(evs[idx - 1], "ipa", None) or getattr(evs[idx - 1], "allophone", None))
            prev_vow = bool(getattr(evs[idx - 1], "is_vowel", False))
            if not prev_vow and prev_ipa != "":
                k_cv = min(int(onset_frames), sb - sa)
                ramp = floor + (1.0 - floor) * 0.5 * (1.0 - np.cos(math.pi * np.linspace(0.0, 1.0, k_cv, endpoint=True)))
                w_full[sa : sa + k_cv] = np.minimum(w_full[sa : sa + k_cv], ramp)

        if is_coda or any(ch in ipa for ch in ("m", "n", "ŋ", "ɲ", "ɴ")):
            w_full[sa:sb] = np.minimum(w_full[sa:sb], max(floor, 0.65))

        if is_vowel and idx + 1 < len(evs):
            nxt = evs[idx + 1]
            nxt_ipa = strip_allophone_suffix(getattr(nxt, "ipa", None) or getattr(nxt, "allophone", None))
            if bool(getattr(nxt, "is_coda", False)) or bool(getattr(nxt, "is_pause", False)) or any(ch in nxt_ipa for ch in ("m", "n", "ŋ")):
                k_cd = min(int(coda_frames), sb - sa)
                if k_cd > 0:
                    c_ramp = 1.0 - (1.0 - max(floor, 0.55)) * 0.5 * (
                        1.0 - np.cos(math.pi * np.linspace(0.0, 1.0, k_cd, endpoint=True))
                    )
                    w_full[sb - k_cd : sb] = np.minimum(w_full[sb - k_cd : sb], c_ramp)

    return w_full[vm]


def compute_delta_cep_contiguous(cep: np.ndarray, next_idx: np.ndarray | None = None) -> np.ndarray:
    """Compute first-order temporal derivative of `(T, D)` cepstra respecting contiguous run boundaries."""
    arr = np.asarray(cep, dtype=np.float64)
    n = len(arr)
    if n <= 1:
        return np.zeros_like(arr)
    if next_idx is None:
        return np.gradient(arr, axis=0)

    nxt = np.asarray(next_idx, dtype=np.int32)
    if len(nxt) != n:
        return np.gradient(arr, axis=0)

    d = np.zeros_like(arr)
    prev_idx = np.full(n, -1, dtype=np.int32)
    valid_n = (nxt >= 0) & (nxt < n)
    prev_idx[nxt[valid_n]] = np.where(valid_n)[0]

    has_p = (prev_idx >= 0) & (prev_idx < n)
    has_n = valid_n
    both = has_p & has_n
    only_n = (~has_p) & has_n
    only_p = has_p & (~has_n)
    if np.any(both):
        d[both] = 0.5 * (arr[nxt[both]] - arr[prev_idx[both]])
    if np.any(only_n):
        d[only_n] = arr[nxt[only_n]] - arr[only_n]
    if np.any(only_p):
        d[only_p] = arr[only_p] - arr[prev_idx[only_p]]
    return d


def _split_nasal_posteriors(env: np.ndarray, post_w14: np.ndarray) -> np.ndarray:
    """Split class 12 (`NASAL_ALL`) posteriors into `NASAL_FRONT` (12) and `NASAL_BACK` (14)."""
    n = len(post_w14)
    out = np.zeros((n, N_P8_CLASSES), dtype=np.float64)
    out[:, :N_EIGEN_CLASSES] = np.asarray(post_w14, dtype=np.float64)
    nas = out[:, NASAL_FRONT_ID].copy()
    mask = nas > 0.20
    if int(np.count_nonzero(mask)) < 4:
        out[:, NASAL_FRONT_ID] = 0.5 * nas
        out[:, NASAL_BACK_ID] = 0.5 * nas
        return out

    e_lo = np.mean(env[:, _M_NASAL_LO], axis=1)
    e_mid = np.mean(env[:, _M_NASAL_MID], axis=1)
    score = e_mid - 0.85 * e_lo
    med = float(np.median(score[mask]))
    sd = max(0.25, float(np.std(score[mask])))
    z = np.clip((score - med) / sd, -6.0, 6.0)
    p_front = 1.0 / (1.0 + np.exp(-1.6 * z))
    out[:, NASAL_FRONT_ID] = nas * p_front
    out[:, NASAL_BACK_ID] = nas * (1.0 - p_front)
    return out


def prepare_p8_target_model(p7_data: dict[str, Any]) -> dict[str, Any]:
    """Build and cache pure linear-algebra P8 `K = 15` templates & `delta_cep` pool descriptors."""
    env = np.asarray(p7_data["env"], dtype=np.float64)
    cache = p7_data.get("_p8_cache")
    if isinstance(cache, dict) and cache.get("n_env") == len(env) and cache.get("prior_hash") == p7_data.get("prior_hash", ""):
        return cache

    post14 = np.asarray(p7_data["post_w"], dtype=np.float64)
    post15 = _split_nasal_posteriors(env, post14)

    class_cep15 = np.zeros((N_P8_CLASSES, p7_data["class_cep64"].shape[1]), dtype=np.float64)
    class_lsf15 = np.zeros((N_P8_CLASSES, LSF_DIM), dtype=np.float64)
    class_cep15[:N_EIGEN_CLASSES] = np.asarray(p7_data["class_cep64"], dtype=np.float64)
    class_lsf15[:N_EIGEN_CLASSES] = np.asarray(p7_data["class_lsf48"], dtype=np.float64)
    class_cep15[NASAL_BACK_ID] = class_cep15[NASAL_FRONT_ID]
    class_lsf15[NASAL_BACK_ID] = class_lsf15[NASAL_FRONT_ID]

    alpha15 = np.zeros(N_P8_CLASSES, dtype=np.float64)
    alpha15[:N_EIGEN_CLASSES] = np.asarray(p7_data["alpha_shrink"], dtype=np.float64)
    alpha15[NASAL_BACK_ID] = alpha15[NASAL_FRONT_ID]

    cep64_body = np.asarray(p7_data["cep64"], dtype=np.float64)[:, 1:N_CEP_EIGEN]
    lsf_pool = np.asarray(p7_data["lsf_pool"], dtype=np.float64)
    for cid in (NASAL_FRONT_ID, NASAL_BACK_ID):
        cnt = float(np.sum(post15[:, cid]))
        if cnt >= 4.0:
            w = post15[:, cid] / cnt
            sh_a = cnt / (cnt + 10.0)
            obs_c = w @ cep64_body
            obs_l = w @ lsf_pool
            class_cep15[cid] = sh_a * obs_c + (1.0 - sh_a) * class_cep15[cid]
            class_lsf15[cid] = enforce_lsf_spacing(np.sort(sh_a * obs_l + (1.0 - sh_a) * class_lsf15[cid])[None, :], min_sep=0.007)[0]
            alpha15[cid] = cnt / (cnt + 12.0)

    cep18 = np.asarray(p7_data["cep64"], dtype=np.float64)[:, 1:19]
    d_cep18 = compute_delta_cep_contiguous(cep18, p7_data.get("next_idx"))
    tgt_dcep_sd = np.maximum(np.std(d_cep18, axis=0), 0.025)
    pool_dcep_z = d_cep18 / tgt_dcep_sd[None, :]

    pool_f_spec = np.asarray(p7_data["pool_f_spec"], dtype=np.float64)
    pool_m24 = p7_data.get("pool_f_mel24")
    if pool_m24 is None:
        tm24 = log_env_to_mel_dct(env, n_dim=48, sr=SR)[:, 1:25]
        mu24 = np.mean(tm24, axis=0)
        sd24 = np.maximum(np.std(tm24, axis=0), 0.04)
        pool_m24 = (tm24 - mu24[None, :]) / sd24[None, :]
    else:
        pool_m24 = np.asarray(pool_m24, dtype=np.float64)
        mu24 = np.asarray(p7_data.get("tgt_mel24_mu", np.zeros(24)), dtype=np.float64)
        sd24 = np.maximum(np.asarray(p7_data.get("tgt_mel24_sd", np.ones(24)), dtype=np.float64), 0.04)

    bap_pool = np.asarray(
        p7_data.get("bap_pool_full", p7_data.get("bap_pool", np.full((1, 6), 0.15))),
        dtype=np.float64,
    )
    bap_med_hi = np.median(bap_pool[:, 2:], axis=0) if len(bap_pool) > 0 else np.full(4, 0.20)
    env_norm = normalize_env_shared_band(env, _FREQS)
    tgt_env_std = (
        np.maximum(np.std(env_norm, axis=0), 0.05)
        if len(env_norm) > 1
        else np.ones(N_BINS, dtype=np.float64)
    )
    tgt_env_pwr_mean = (
        0.5 * np.log(np.maximum(np.mean(np.exp(2.0 * np.clip(env_norm, -16.0, 5.0)), axis=0), 1e-18))
        if len(env_norm) > 0
        else np.zeros(N_BINS, dtype=np.float64)
    )

    out = {
        "n_env": len(env),
        "prior_hash": p7_data.get("prior_hash", ""),
        "post_w15": post15,
        "class_cep64_15": class_cep15,
        "class_lsf48_15": class_lsf15,
        "alpha_shrink_15": alpha15,
        "tgt_dcep_sd": tgt_dcep_sd,
        "pool_dcep_z": pool_dcep_z,
        "pool_f_spec": pool_f_spec,
        "pool_f_mel24": pool_m24,
        "tgt_mel24_mu": mu24,
        "tgt_mel24_sd": sd24,
        "bap_med_hi": bap_med_hi,
        "tgt_env_std": tgt_env_std,
        "tgt_env_pwr_mean": tgt_env_pwr_mean,
    }
    p7_data["_p8_cache"] = out
    return out


def compute_measured_tilt_bias(
    tgt_env_mean: np.ndarray,
    src_w_mean: np.ndarray,
    h_voc: np.ndarray,
) -> float:
    """Compute bounded measured spectral tilt compensation bias (Np) from `H_voc` and target/source LTAS."""
    tgt_hl = float(np.mean(tgt_env_mean[_M_TILT_HI]) - np.mean(tgt_env_mean[_M_TILT_LO]))
    src_hl = float(np.mean(src_w_mean[_M_TILT_HI]) - np.mean(src_w_mean[_M_TILT_LO]))
    h_hl = float(np.mean(h_voc[_M_TILT_HI]) - np.mean(h_voc[_M_TILT_LO]))
    raw_bias = -0.45 * h_hl + 0.02 * float(np.clip(tgt_hl - src_hl, -1.6, 1.6)) - 0.12
    return float(np.clip(raw_bias, -0.22, 0.04))


def apply_binwise_variance_restore(
    y_re: np.ndarray,
    tgt_env_std: np.ndarray | None,
    *,
    strength: float,
    var_w: float = 0.55,
) -> np.ndarray:
    """Restore per-frequency dynamic spectral contrast (`std`) damped by LSF/residual smoothing."""
    s = float(np.clip(strength, 0.0, 1.0))
    vw = float(np.clip(var_w, 0.0, 1.0))
    if len(y_re) < 4 or s <= 1e-4 or vw <= 1e-4 or tgt_env_std is None:
        return y_re
    tsd = np.asarray(tgt_env_std, dtype=np.float64)
    if len(tsd) != y_re.shape[1]:
        return y_re
    yn = normalize_env_shared_band(y_re, _FREQS)
    ym = np.mean(yn, axis=0)
    ysd = np.maximum(np.std(yn, axis=0), 0.05)
    ratio = gaussian_filter1d(np.clip(tsd / ysd, 0.85, 1.38), sigma=6.0)
    gain = 1.0 + vw * s * (ratio - 1.0)
    return ym[None, :] + gain[None, :] * (yn - ym[None, :])


def apply_closed_loop_eq6(
    y_re: np.ndarray,
    tgt_env_mean: np.ndarray,
    *,
    strength: float,
    tgt_env_pwr_mean: np.ndarray | None = None,
    eq_pwr_blend: float = 0.0,
    tilt_bias_np: float = 0.0,
    max_eq_np: float = 0.633,
) -> np.ndarray:
    """Closed-loop post-reconstruction smooth 6-band EQ bounded to `+-5.5 dB` (`0.633 Np`)."""
    s = min(1.0, float(np.clip(strength, 0.0, 1.0)) / 0.90)
    if len(y_re) == 0 or s <= 1e-4:
        return y_re
    y_norm = normalize_env_shared_band(y_re, _FREQS)
    y_log_m = np.mean(y_norm, axis=0)
    t_log_m = np.asarray(tgt_env_mean, dtype=np.float64)

    ep = float(np.clip(eq_pwr_blend, 0.0, 1.0))
    if ep > 1e-4 and tgt_env_pwr_mean is not None and len(tgt_env_pwr_mean) == N_BINS:
        y_pwr_m = 0.5 * np.log(np.maximum(np.mean(np.exp(2.0 * np.clip(y_norm, -16.0, 5.0)), axis=0), 1e-18))
        d_raw = (1.0 - ep) * (t_log_m - y_log_m) + ep * (np.asarray(tgt_env_pwr_mean, dtype=np.float64) - y_pwr_m)
    else:
        d_raw = t_log_m - y_log_m

    ds = [float(np.mean(d_raw[m])) for m in _EQ6_BANDS]
    lim = float(abs(max_eq_np))
    knot_vals = np.clip(
        np.array([ds[0], ds[0], ds[1], ds[2], ds[3], ds[4], ds[5], ds[5] * 0.72], dtype=np.float64),
        -lim,
        lim,
    )
    curve = _piecewise_cosine_curve(_FREQS, _EQ6_KNOTS_HZ, knot_vals)
    if abs(float(tilt_bias_np)) > 1e-5:
        t_curve = _piecewise_cosine_curve(
            _FREQS,
            np.array([80.0, 600.0, 1800.0, 3500.0, 7500.0], dtype=np.float64),
            np.array([-0.5, -0.35, 0.0, 0.35, 0.60], dtype=np.float64) * float(tilt_bias_np),
        )
        curve = np.clip(curve + t_curve, -lim, lim)
    return normalize_env_shared_band(y_re + (s * curve)[None, :], _FREQS)


def apply_measured_bap_antiguard(
    bap_ctrl: np.ndarray,
    v_mask: np.ndarray,
    tgt_bap_med_hi: np.ndarray,
    *,
    strength: float,
) -> np.ndarray:
    """Apply bounded measured target-vs-source high-band BAP guard on `bap[:, 2:]`."""
    out = np.asarray(bap_ctrl, dtype=np.float64).copy()
    vm = np.asarray(v_mask, dtype=bool)
    s = float(np.clip(strength, 0.0, 1.0))
    if not np.any(vm) or s <= 1e-4 or out.shape[1] < 3:
        return out

    src_med = np.maximum(np.median(out[vm, 2:], axis=0), 0.02)
    tgt_med = np.asarray(tgt_bap_med_hi, dtype=np.float64)
    if len(tgt_med) != out.shape[1] - 2:
        return out

    ratio = np.clip((tgt_med * 1.10) / src_med, 0.78, 1.08)
    eff_scale = 1.0 + s * (ratio - 1.0)
    ceil_hi = np.clip(np.maximum(tgt_med * 1.35, 0.42), 0.25, 0.78)
    scaled = out[vm, 2:] * eff_scale[None, :]
    guarded = np.minimum(scaled, ceil_hi[None, :])
    out[vm, 2:] = np.clip((1.0 - s) * out[vm, 2:] + s * np.maximum(guarded, 0.005), 0.005, 0.985)
    return out


def _smooth_contiguous_runs(mat: np.ndarray, vm: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth `(T_v, D)` trajectories along contiguous voiced runs via Gaussian filter."""
    if sigma <= 1e-4 or len(mat) < 3:
        return mat
    out = mat.copy()
    if len(vm) > 0 and int(np.count_nonzero(vm)) == len(mat):
        dv = np.diff(np.pad(vm.astype(np.int8), (1, 1)))
        pos = 0
        for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
            sl = int(e_i - s_i)
            if sl >= 3:
                out[pos : pos + sl] = gaussian_filter1d(mat[pos : pos + sl], sigma=sigma, axis=0, mode="nearest")
            pos += sl
        return out
    return gaussian_filter1d(mat, sigma=sigma, axis=0, mode="nearest")


def _resolve_adaptive_var_w(
    src_stats: dict[str, Any],
    base_id: str | None,
    default_var_w: float,
) -> float:
    """Select gender/base-adaptive variance restoration (`0.55` male base, `0.25` female base)."""
    if base_id is not None:
        bid = str(base_id).strip().lower()
        if bid in ("female", "sf", "female_sf", "f5_zh_female_500") or "female" in bid:
            return 0.25
        if bid in ("male", "male_s16", "studio_zh_male_500", "f5_zh_male_v2_500") or "male" in bid:
            return 0.55
    bank = str(src_stats.get("bank_name", "") or "").strip().lower()
    if bank in ("sf", "female_sf") or "female" in bank:
        return 0.25
    if "male" in bank:
        return 0.55
    src_f0 = float(src_stats.get("f0_med_hz", 0.0) or 0.0)
    if src_f0 > 40.0:
        return 0.55 if src_f0 < 170.0 else 0.25
    return float(default_var_w)


def _apply_p8_spectral_core(
    raw_v_env: np.ndarray,
    events: Sequence[Any],
    v_mask: np.ndarray,
    src_stats: dict[str, Any],
    p7_data: dict[str, Any],
    *,
    strength: float = 0.90,
    preset: str = P8_DEFAULT_PRESET,
    var_w_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply Stage P8 decoupled dual-band spectral conversion returning `(ctrl_v_env, idx_sel)`."""
    if preset not in _P8_CFG:
        raise ValueError(f"Unknown Stage P8 spectral preset {preset!r}; expected one of {P8_SPECTRAL_PRESETS}")
    arr = np.asarray(raw_v_env, dtype=np.float64)
    s = float(np.clip(strength, 0.0, 1.0))
    if len(arr) == 0 or s <= 1e-4:
        return arr.copy(), np.zeros(len(arr), dtype=np.int32)

    cfg = _P8_CFG[preset]
    p8_tgt = prepare_p8_target_model(p7_data)
    pre_aw = np.sum(np.exp(2.0 * arr) * _AW2[None, :], axis=1)

    h_voc = np.asarray(src_stats["h_voc"], dtype=np.float64)
    src_prof = src_stats["prof"]
    tgt_prof = p7_data["prof"]
    prior = p7_data["prior"]

    alpha_raw, _ = estimate_clone_vtln(src_prof, tgt_prof)
    knots_3f = _build_3formant_knots(src_prof, tgt_prof, alpha_raw, strength=1.0, sr=SR)

    x_re = normalize_env_shared_band(arr, _FREQS) - h_voc[None, :]
    s_w = normalize_env_shared_band(
        _warp_with_spec(x_re, knots_3f=knots_3f, alpha_raw=alpha_raw, strength=s * cfg["vtln_w"]),
        _FREQS,
    )
    src_tpl = _get_warped_source_templates(src_stats, p7_data, prior, knots_3f, alpha_raw, s)

    vm = np.asarray(v_mask, dtype=bool)
    fb_cls14, _ = classify_frames_acoustic(s_w, src_tpl["warped_prof"], prior)
    if events and len(vm) > 0 and int(np.count_nonzero(vm)) == len(arr):
        fb_full = np.full(len(vm), 4, dtype=np.int32)
        fb_full[vm] = fb_cls14
        _, soft_full = align_events_to_p8_buckets(events, len(vm), fallback_classes=fb_full)
        soft_w15 = soft_full[vm]
    elif events and len(vm) == len(arr):
        _, soft_w15 = align_events_to_p8_buckets(events, len(arr), fallback_classes=fb_cls14)
    else:
        soft_w15 = _split_nasal_posteriors(s_w, np.eye(N_EIGEN_CLASSES, dtype=np.float64)[fb_cls14])

    w_art_lo = compute_articulation_lo_mask(events, vm)
    if len(w_art_lo) != len(arr):
        w_art_lo = np.ones(len(arr), dtype=np.float64)

    raw_ltas = np.clip(p7_data["env_mean"] - src_tpl["src_w_mean"], -1.6, 1.6)
    ltas64 = cep_to_log_env(log_env_to_cep(raw_ltas[None, :], n_cep=N_CEP_EIGEN), n_bins=N_BINS)[0] * _HI_TAPER
    s_ltas = normalize_env_shared_band(s_w + (0.90 * s * ltas64)[None, :], _FREQS)

    src_class_cep15 = np.zeros((N_P8_CLASSES, src_tpl["class_cep64"].shape[1]), dtype=np.float64)
    src_class_cep15[:N_EIGEN_CLASSES] = src_tpl["class_cep64"]
    src_class_cep15[NASAL_BACK_ID] = src_tpl["class_cep64"][NASAL_FRONT_ID]
    tgt_rel_cep = p8_tgt["class_cep64_15"] - p7_data["global_cep64_mean"][None, :]
    src_rel_cep = src_class_cep15 - src_tpl["global_cep64_mean"][None, :]
    delta_rel_cep = np.clip(tgt_rel_cep - src_rel_cep, -0.85, 0.85)

    c_base = log_env_to_cep(s_ltas, n_cep=N_CEP_EIGEN)
    c_base[:, 1:25] += (s * cfg["cep_lo_w"]) * (soft_w15 @ delta_rel_cep[:, :24])
    if cfg.get("cep_mid_ot_w", 0.0) > 1e-4:
        ot_mid_cache = src_stats.setdefault("_p8_ot_mid_cache", {})
        mid_key = (
            str(src_stats.get("bank_name", "")),
            str(p7_data.get("prior_hash", "")),
            str(getattr(tgt_prof, "profile_id", "")),
            len(p7_data["env"]),
            round(s, 2),
        )
        ot_mid = ot_mid_cache.get(mid_key)
        if ot_mid is None:
            ot_mid = fit_monge_ot(src_tpl["src_w_cep64"][:, 9:25], p7_data["cep64"][:, 9:25], reg=0.14, max_eig_ratio=2.1)
            ot_mid_cache[mid_key] = ot_mid
        c_base[:, 9:25] = apply_monge_ot(c_base[:, 9:25], *ot_mid, blend=min(1.0, cfg["cep_mid_ot_w"] * s))
    c_base[:, 25:N_CEP_EIGEN] += s * (soft_w15 @ delta_rel_cep[:, 24:])
    c_base[:, 25:N_CEP_EIGEN] = apply_monge_ot(c_base[:, 25:N_CEP_EIGEN], *src_tpl["ot_cep_hi"], blend=min(1.0, 0.88 * s))
    s_cond = normalize_env_shared_band(cep_to_log_env(c_base, n_bins=N_BINS), _FREQS)

    a_q, g_q = env_to_lpc(s_cond, order=LPC_ORDER, n_fft=N_FFT)
    lsf_q = lpc_to_lsf_fast(a_q, grid_n=GRID_N)
    res_q = s_cond - lpc_to_log_env(a_q, g_q, n_fft=N_FFT)

    lsf_ot = enforce_lsf_spacing(np.sort(apply_monge_ot(lsf_q, *src_tpl["ot_lsf"], blend=cfg["lsf_ot_w"] * s), axis=1), min_sep=0.007)
    src_class_lsf15 = np.zeros((N_P8_CLASSES, LSF_DIM), dtype=np.float64)
    src_class_lsf15[:N_EIGEN_CLASSES] = src_tpl["class_lsf48"]
    src_class_lsf15[NASAL_BACK_ID] = src_tpl["class_lsf48"][NASAL_FRONT_ID]
    tgt_rel_lsf = p8_tgt["class_lsf48_15"] - p7_data["global_lsf48_mean"][None, :]
    src_rel_lsf = src_class_lsf15 - src_tpl["global_lsf48_mean"][None, :]
    delta_rel_lsf = np.clip(tgt_rel_lsf - src_rel_lsf, -0.14, 0.14)
    lsf_prior = enforce_lsf_spacing(np.sort(lsf_ot + (cfg["lsf_prior_w"] * s) * (soft_w15 @ delta_rel_lsf), axis=1), min_sep=0.007)

    a_swq, _ = env_to_lpc(s_w, order=LPC_ORDER, n_fft=N_FFT)
    lsf_swq = lpc_to_lsf_fast(a_swq, grid_n=GRID_N)
    mel_swq = log_env_to_mel_dct(s_w, n_dim=48, sr=SR)[:, 1:15]
    k_lf = int(p7_data["k_lf"])
    q_f_raw = np.hstack([lsf_swq[:, :k_lf] / p7_data["tgt_lsf_sd"][None, :], (mel_swq / p7_data["tgt_mel_sd"][None, :]) * 0.65])
    q_f_spec = apply_monge_ot(q_f_raw, *src_tpl["ot_feat_vit"], blend=min(1.0, s))

    q_cep18 = log_env_to_cep(s_w, n_cep=24)[:, 1:19]
    q_next: np.ndarray | None = None
    if len(vm) > 0 and int(np.count_nonzero(vm)) == len(arr):
        q_next = np.full(len(arr), -1, dtype=np.int32)
        dv = np.diff(np.pad(vm.astype(np.int8), (1, 1)))
        pos = 0
        for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
            sl = int(e_i - s_i)
            if sl > 1:
                q_next[pos : pos + sl - 1] = np.arange(pos + 1, pos + sl, dtype=np.int32)
            pos += sl
    q_dcep = compute_delta_cep_contiguous(q_cep18, q_next)
    q_dcep_z = (q_dcep / p8_tgt["tgt_dcep_sd"][None, :]) * cfg["delta_cep_w"]
    p_dcep_z = p8_tgt["pool_dcep_z"] * cfg["delta_cep_w"]

    q_vit = np.hstack([q_f_spec, q_dcep_z])
    p_vit = np.hstack([p8_tgt["pool_f_spec"], p_dcep_z])

    p_vit_n2 = np.sum(p_vit * p_vit, axis=1)
    d2_spec = np.maximum(np.sum(q_vit * q_vit, axis=1, keepdims=True) + p_vit_n2[None, :] - 2.0 * (q_vit @ p_vit.T), 0.0)
    cls_aff = soft_w15 @ p8_tgt["post_w15"].T
    cls_aff_norm = cls_aff / np.maximum(np.max(cls_aff, axis=1, keepdims=True), 1e-6)
    d2 = d2_spec + 85.0 * (1.0 - cls_aff_norm)

    pool_next = p7_data["next_idx"]
    idx_sel = np.zeros(len(arr), dtype=np.int32)
    if len(vm) > 0 and int(np.count_nonzero(vm)) == len(arr):
        dv = np.diff(np.pad(vm.astype(np.int8), (1, 1)))
        pos = 0
        for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
            sl = int(e_i - s_i)
            if sl > 0:
                idx_sel[pos : pos + sl] = _viterbi_select_pool(
                    d2[pos : pos + sl], p_vit, q_vit[pos : pos + sl], pool_next, k_cand=12, lam_slope=0.35, beta_contig=1.55
                )
            pos += sl
    else:
        idx_sel = _viterbi_select_pool(d2, p_vit, q_vit, pool_next, k_cand=12, lam_slope=0.35, beta_contig=1.55)

    obs_conf = np.clip(soft_w15 @ p8_tgt["alpha_shrink_15"], 0.0, 1.0)
    lsf_pool_hit = p7_data["lsf_pool"][idx_sel]
    lsf_tgt_guided = obs_conf[:, None] * lsf_pool_hit + (1.0 - obs_conf[:, None]) * lsf_prior

    w_lsf_lo_t = (s * cfg["w_lsf_lo"]) * w_art_lo[:, None]
    w_lsf_hi_s = s * cfg["w_lsf_hi"]
    w_lsf_mat = w_lsf_lo_t * (1.0 - _LSF_BAND_RAMP[None, :]) + w_lsf_hi_s * _LSF_BAND_RAMP[None, :]
    lsf_mix = (1.0 - w_lsf_mat) * lsf_prior + w_lsf_mat * lsf_tgt_guided
    lsf_mix = enforce_lsf_spacing(np.sort(lsf_mix, axis=1), min_sep=0.007)
    lsf_sharp = sharpen_lsf_formant_gaps_2band(
        lsf_mix,
        p7_data["lsf_pool"],
        sr=SR,
        strength=cfg["gap_sh"] * s,
        min_sep=0.007,
        ref_gap_meds=p7_data["gap_med_2b"],
    )

    w_res_lo_t = (s * cfg["w_res_lo"]) * w_art_lo[:, None]
    w_res_hi_s = s * cfg["w_res_hi"]
    w_res_mat = obs_conf[:, None] * (w_res_lo_t * (1.0 - _RES_BAND_RAMP[None, :]) + w_res_hi_s * _RES_BAND_RAMP[None, :])
    res_out = (1.0 - w_res_mat) * res_q + w_res_mat * p7_data["res_pool"][idx_sel]
    y_base = normalize_env_shared_band(lpc_to_log_env(lsf_to_lpc_batch(lsf_sharp), g_q, n_fft=N_FFT) + res_out, _FREQS)

    if cfg["hi_man_w"] > 1e-4:
        delta_hi = p7_data["env"][idx_sel] - y_base
        delta_hi_sm = _smooth_contiguous_runs(delta_hi, vm, sigma=cfg["hi_sigma"])
        y_re = y_base + (s * cfg["hi_man_w"] * _HI_MAN_RAMP)[None, :] * delta_hi_sm
    else:
        y_re = y_base

    eff_var_w = float(cfg.get("var_w", 0.55)) if var_w_override is None else float(var_w_override)
    y_re = apply_binwise_variance_restore(
        y_re,
        p8_tgt.get("tgt_env_std"),
        strength=s,
        var_w=eff_var_w,
    )

    voc_bias = compute_measured_tilt_bias(p7_data["env_mean"], src_tpl["src_w_mean"], h_voc)
    y_anc = apply_closed_loop_eq6(
        y_re,
        p7_data["env_mean"],
        strength=s,
        tgt_env_pwr_mean=p8_tgt.get("tgt_env_pwr_mean"),
        eq_pwr_blend=float(cfg.get("eq_pwr_blend", 0.0)),
        tilt_bias_np=voc_bias,
    )
    tw = float(cfg["tilt_w"])
    y_re = y_anc if tw >= 0.999 else ((1.0 - tw) * y_re + tw * y_anc)

    ctrl_out = y_re + h_voc[None, :]
    post_aw = np.sum(np.exp(2.0 * ctrl_out) * _AW2[None, :], axis=1)
    sh_aw = 0.5 * np.log(np.maximum(pre_aw, 1e-18) / np.maximum(post_aw, 1e-18))
    fn_w = float(np.clip(cfg.get("full_norm_w", 0.0), 0.0, 1.0))
    if fn_w > 1e-4:
        pre_fb = np.sum(np.exp(2.0 * arr[:, _FULL_BAND_MASK]), axis=1)
        post_fb = np.sum(np.exp(2.0 * ctrl_out[:, _FULL_BAND_MASK]), axis=1)
        sh_fb = 0.5 * np.log(np.maximum(pre_fb, 1e-18) / np.maximum(post_fb, 1e-18))
        sh = (1.0 - fn_w) * sh_aw + fn_w * sh_fb
    else:
        sh = sh_aw
    ctrl_out = ctrl_out + sh[:, None]
    return np.clip(np.nan_to_num(ctrl_out, nan=0.0, posinf=5.0, neginf=-16.0), -16.0, 5.0), idx_sel


def apply_zh_p8_spectral_to_control(
    raw_ctrl: LarynxControl,
    cloned_ctrl: LarynxControl,
    events: Sequence[Any],
    src_stats: dict[str, Any],
    p7_data: dict[str, Any],
    *,
    strength: float = 0.90,
    clone_f0: bool = True,
    preset: str = P8_DEFAULT_PRESET,
    base_id: str | None = None,
    enable_unvoiced: bool = True,
    enable_cep_std: bool = True,
) -> tuple[LarynxControl, dict[str, Any]]:
    """Apply Stage P8 Track 8A decoupled spectral + adaptive variance/BAP conversion onto `cloned_ctrl`."""
    if preset not in _P8_CFG:
        raise ValueError(f"Unknown Stage P8 spectral preset {preset!r}; expected one of {P8_SPECTRAL_PRESETS}")
    out_ctrl = cloned_ctrl.copy()
    s = float(np.clip(strength, 0.0, 1.0))
    if (not clone_f0) or s <= 1e-4:
        return out_ctrl, {"p8a_spectral": False, "p8a_preset": preset}

    cfg = _P8_CFG[preset]
    p8_tgt = prepare_p8_target_model(p7_data)
    eff_var_w = _resolve_adaptive_var_w(src_stats, base_id, float(cfg.get("var_w", 0.55)))
    raw_env = np.asarray(raw_ctrl.log_env, dtype=np.float64)
    raw_tilt = (
        None
        if getattr(raw_ctrl, "glottal_tilt_db_per_oct", None) is None
        else np.asarray(raw_ctrl.glottal_tilt_db_per_oct, dtype=np.float64).copy()
    )
    v_mask = np.asarray(raw_ctrl.voiced, dtype=bool) & (np.asarray(raw_ctrl.f0_hz, dtype=np.float64) > 40.0)

    if np.any(v_mask):
        new_v_env, _ = _apply_p8_spectral_core(
            raw_env[v_mask],
            events,
            v_mask,
            src_stats,
            p7_data,
            strength=s,
            preset=preset,
            var_w_override=eff_var_w,
        )
        if enable_cep_std and cfg["cep_std_w"] > 1e-4:
            new_v_env = apply_voiced_cep_std_restore(
                new_v_env,
                np.asarray(src_stats["h_voc"], dtype=np.float64),
                p7_data,
                strength=s,
                cep_std_w=cfg["cep_std_w"],
            )
        out_ctrl.log_env[v_mask] = new_v_env

        if raw_tilt is not None:
            centered_tilt = raw_tilt[v_mask] - float(np.mean(raw_tilt[v_mask]))
            adj_tilt = raw_tilt.copy()
            adj_tilt[v_mask] = (1.0 - s) * raw_tilt[v_mask] + s * centered_tilt
            out_ctrl.glottal_tilt_db_per_oct = adj_tilt

        if cfg["bap_hi_w"] > 1e-4:
            out_ctrl.bap = apply_voiced_bap_hi_transfer(
                out_ctrl.bap,
                out_ctrl.log_env[v_mask],
                v_mask,
                np.asarray(src_stats["h_voc"], dtype=np.float64),
                p7_data,
                strength=s,
                bap_w=cfg["bap_hi_w"],
            )
        out_ctrl.bap = apply_measured_bap_antiguard(
            out_ctrl.bap,
            v_mask,
            p8_tgt["bap_med_hi"],
            strength=s,
        )

    if enable_unvoiced and cfg["uv_ltas_w"] > 1e-4 and len(p7_data.get("uv_env_pool", ())) >= 24:
        out_ctrl.log_env = apply_eigenvtract_unvoiced_ltas3b(
            out_ctrl.log_env,
            events,
            v_mask,
            p7_data,
            strength=s,
            uv_ltas_w=cfg["uv_ltas_w"],
        )

    return out_ctrl, {
        "p8a_spectral": True,
        "p8a_preset": preset,
        "p8a_var_w": round(eff_var_w, 3),
        "p73a_eigenvtract": True,
        "p73a_preset": preset,
    }


# ---------------------------------------------------------------------------
# Track 8B: Zero-Transcript Prosody Transfer + Zero-Pickle JSON Sidecar
# ---------------------------------------------------------------------------


def _to_24k_float64(item: Any, sr: int = SR) -> np.ndarray:
    """Coerce waveform array or audio path into a finite 24 kHz mono float64 array without `soundfile`."""
    if isinstance(item, (str, Path)):
        arr, _ = load_wav_file_to_24k_mono(item)
        return arr.astype(np.float64, copy=False)
    arr = np.asarray(item, dtype=np.float64)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1)
    arr = np.nan_to_num(arr.ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.size == 0:
        return arr
    cur_sr = int(sr)
    if cur_sr > 0 and cur_sr != SR:
        g = math.gcd(SR, cur_sr)
        arr = resample_poly(arr, SR // g, cur_sr // g)
    return arr.astype(np.float64, copy=False)


def _center_and_monotone_q10(raw_q10: Any, f0_iqr_st: float = 4.2, f0_skew: float = 0.0, *, min_step: float = 0.05) -> np.ndarray:
    """Validate, center on 50th percentile (0.0 st), and enforce strict monotonicity on 10-quantile F0 knots."""
    q = np.asarray(_safe_f0_cdf_q10(raw_q10, f0_iqr_st, f0_skew), dtype=np.float64).copy()
    q = np.nan_to_num(q, nan=0.0, posinf=14.0, neginf=-14.0)
    for i in range(1, 10):
        if q[i] < q[i - 1] + min_step:
            q[i] = q[i - 1] + min_step
    med_mid = 0.5 * (q[4] + q[5])
    q = q - med_mid
    for i in range(1, 10):
        if q[i] < q[i - 1] + min_step:
            q[i] = q[i - 1] + min_step
    return np.clip(q, -16.0, 16.0)


def _prosody_dict_from_habit(habit: SpeakingHabitProfile, *, prof: Any | None = None) -> dict[str, float | np.ndarray]:
    """Convert a `SpeakingHabitProfile` into a pure-float / `np.ndarray` Stage P8 prosody dict."""
    iqr_st = _safe_float(habit.f0_iqr_st, 4.2, 0.5, 14.0)
    skew = _safe_float(habit.f0_skewness, 0.0, -4.0, 4.0)
    q10 = _center_and_monotone_q10(habit.f0_cdf_q10_st, iqr_st, skew, min_step=0.05)

    prof_std_st = 0.0
    if prof is not None:
        raw_log_std = _safe_float(getattr(prof, "f0_log_std", 0.0), 0.0, 0.0, 2.0)
        if raw_log_std > 1e-4:
            prof_std_st = raw_log_std * 12.0 / math.log(2.0)
    q_std_st = float(np.std(q10)) * 1.04
    f0_std_st = _safe_float(prof_std_st if prof_std_st > 0.4 else max(q_std_st, iqr_st / 1.349), 3.0, 0.4, 10.0)

    f0_med_hz = _safe_float(habit.f0_median_hz, 200.0, 55.0, 480.0)
    if prof is not None:
        p_f0 = _safe_float(getattr(prof, "f0_median_hz", 0.0), 0.0, 0.0, 520.0)
        if 55.0 <= p_f0 <= 480.0 and habit.total_voiced_s < 0.05:
            f0_med_hz = p_f0

    return {
        "version": 1.0,
        "n_clips": float(max(0, int(habit.n_clips))),
        "total_voiced_s": _safe_float(habit.total_voiced_s, 0.0, 0.0, 1e6),
        "f0_median_hz": f0_med_hz,
        "f0_iqr_st": iqr_st,
        "f0_std_st": f0_std_st,
        "f0_skewness": skew,
        "f0_kurtosis": _safe_float(habit.f0_kurtosis, 0.0, -2.5, 10.0),
        "f0_cdf_q10_st": q10,
        "df0_dt_p50_st_per_s": _safe_float(habit.df0_dt_p50_st_per_s, 8.0, 0.5, 120.0),
        "df0_dt_p90_st_per_s": _safe_float(habit.df0_dt_p90_st_per_s, 26.0, 1.0, 250.0),
        "phrase_declin_st_per_s": _safe_float(habit.phrase_declin_st_per_s, -1.2, -8.0, 4.0),
        "onset_lift_st": _safe_float(habit.onset_lift_st, 0.6, -6.0, 6.0),
        "final_offset_st": _safe_float(habit.final_offset_st, -1.2, -6.0, 6.0),
        "onset_f0_slope_st_per_s": _safe_float(habit.onset_f0_slope_st_per_s, 0.0, -25.0, 25.0),
        "final_f0_slope_st_per_s": _safe_float(habit.final_f0_slope_st_per_s, -3.0, -30.0, 20.0),
        "syllables_per_sec": _safe_float(habit.syllables_per_sec, 4.3, 1.5, 9.0),
        "pause_ratio": _safe_float(habit.pause_ratio, 0.08, 0.0, 0.65),
        "pause_ms_p50": _safe_float(habit.pause_ms_p50, 180.0, 40.0, 2500.0),
        "pause_ms_p90": _safe_float(habit.pause_ms_p90, 360.0, 40.0, 4000.0),
        "voiced_run_ms_p50": _safe_float(habit.voiced_run_ms_p50, 210.0, 15.0, 4000.0),
        "unvoiced_run_ms_p50": _safe_float(habit.unvoiced_run_ms_p50, 75.0, 10.0, 800.0),
        "sonorant_obstruent_dur_ratio": _safe_float(habit.sonorant_obstruent_dur_ratio, 2.6, 0.8, 7.0),
        "phrase_final_lengthening_ratio": _safe_float(habit.phrase_final_lengthening_ratio, 1.25, 0.85, 2.20),
        "syllable_npvi": _safe_float(habit.syllable_npvi, 45.0, 10.0, 95.0),
        "syllable_loudness_range_db": _safe_float(habit.syllable_loudness_range_db, 7.5, 1.5, 22.0),
        "voiced_unvoiced_contrast_db": _safe_float(habit.voiced_unvoiced_contrast_db, 10.0, 0.0, 28.0),
        "glottal_openness_rd_proxy": _safe_float(habit.glottal_openness_rd_proxy, 1.0, 0.55, 1.85),
    }


def zh_p8_prosody_from_profile(prof: Any | None) -> dict[str, float | np.ndarray]:
    """Derive zero-ML Stage P8 prosody dictionary solely from a `VoiceCloneProfile`."""
    habit = habit_from_voice_profile(prof)
    return _prosody_dict_from_habit(habit, prof=prof)


def extract_zh_p8_prosody(
    wavs: Sequence[np.ndarray | Path | str] | None,
    prof: Any | None = None,
) -> dict[str, float | np.ndarray]:
    """Extract zero-transcript, pure-float/`np.ndarray` speaker prosody profile (`allow_pickle=False` safe)."""
    wave_list: list[np.ndarray] = []
    if wavs is not None:
        for w in wavs:
            arr = _to_24k_float64(w, sr=SR)
            if arr.size >= int(0.045 * SR):
                wave_list.append(arr)

    if wave_list:
        habit = extract_speaking_habit(wave_list, sr=SR)
        if habit.n_clips > 0 and habit.total_voiced_s >= 0.05:
            return _prosody_dict_from_habit(habit, prof=prof)

    return zh_p8_prosody_from_profile(prof)


def p8_prosody_to_json_bytes(prosody_dict: dict[str, Any] | None) -> np.ndarray:
    """Serialize a Stage P8 prosody dict into a UTF-8 `np.uint8` array (`allow_pickle=False` safe)."""
    if not isinstance(prosody_dict, dict) or not prosody_dict:
        return np.frombuffer(b"{}", dtype=np.uint8).copy()
    clean: dict[str, Any] = {}
    for k, v in prosody_dict.items():
        if isinstance(v, np.ndarray):
            clean[str(k)] = [float(x) for x in np.asarray(v, dtype=np.float64).ravel()]
        elif isinstance(v, (np.floating, float)):
            clean[str(k)] = float(v)
        elif isinstance(v, (np.integer, int)):
            clean[str(k)] = float(v)
        elif isinstance(v, list):
            clean[str(k)] = [float(x) for x in v]
    raw = json.dumps(clean, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return np.frombuffer(raw, dtype=np.uint8).copy()


def p8_prosody_from_json_bytes(
    raw_u8: Any,
    tgt_prof: Any | None = None,
) -> dict[str, Any]:
    """Deserialize a `np.uint8` JSON prosody payload back into floats/`np.ndarray`, falling back cleanly."""
    fallback = zh_p8_prosody_from_profile(tgt_prof)
    if raw_u8 is None:
        return fallback
    try:
        if isinstance(raw_u8, (bytes, bytearray)):
            txt = bytes(raw_u8).decode("utf-8")
        elif isinstance(raw_u8, str):
            txt = raw_u8
        else:
            arr = np.asarray(raw_u8, dtype=np.uint8).ravel()
            if arr.size == 0:
                return fallback
            txt = arr.tobytes().decode("utf-8")
        obj = json.loads(txt)
    except Exception:
        return fallback
    if not isinstance(obj, dict) or not obj:
        return fallback

    out = dict(fallback)
    iqr_st = _safe_float(obj.get("f0_iqr_st", out["f0_iqr_st"]), float(out["f0_iqr_st"]), 0.5, 14.0)
    skew = _safe_float(obj.get("f0_skewness", out["f0_skewness"]), float(out["f0_skewness"]), -4.0, 4.0)
    for k, v in obj.items():
        if k == "f0_cdf_q10_st":
            out[k] = _center_and_monotone_q10(v, iqr_st, skew, min_step=0.05)
        elif isinstance(v, list):
            out[k] = np.asarray([float(x) for x in v], dtype=np.float64)
        elif isinstance(v, (int, float)):
            out[k] = float(v)
    return out


def _coerce_tgt_prosody(tgt_prosody: Any) -> dict[str, float | np.ndarray] | None:
    """Normalize dict or `SpeakingHabitProfile` into a Stage P8 prosody dict."""
    if tgt_prosody is None:
        return None
    if isinstance(tgt_prosody, SpeakingHabitProfile):
        return _prosody_dict_from_habit(tgt_prosody)
    if isinstance(tgt_prosody, dict):
        if "f0_cdf_q10_st" in tgt_prosody and "phrase_declin_st_per_s" in tgt_prosody:
            return tgt_prosody
        if "p8_prosody" in tgt_prosody and isinstance(tgt_prosody["p8_prosody"], dict):
            return tgt_prosody["p8_prosody"]
        if any(str(k).startswith("p8p_") for k in tgt_prosody):
            return {str(k)[4:]: v for k, v in tgt_prosody.items() if str(k).startswith("p8p_")}
        habit = SpeakingHabitProfile.from_dict(tgt_prosody)
        return _prosody_dict_from_habit(habit)
    return None


def _build_bounded_monotone_knots(
    src_q: np.ndarray,
    tgt_q: np.ndarray,
    *,
    slope_min: float = 0.74,
    slope_max: float = 1.48,
) -> np.ndarray:
    """Rebuild target Q10 knots from `src_q` with bounded local slopes so tones cannot collapse or invert."""
    out = np.zeros(10, dtype=np.float64)
    src_mid_step = max(0.08, float(src_q[5] - src_q[4]))
    tgt_mid_step = float(tgt_q[5] - tgt_q[4])
    mid_slope = float(np.clip(tgt_mid_step / src_mid_step, slope_min, slope_max))
    half_mid = 0.5 * mid_slope * src_mid_step
    out[4] = -half_mid
    out[5] = +half_mid

    for i in range(4, 0, -1):
        dx = max(0.08, float(src_q[i] - src_q[i - 1]))
        dy = float(tgt_q[i] - tgt_q[i - 1])
        sl = float(np.clip(dy / dx, slope_min, slope_max))
        out[i - 1] = out[i] - sl * dx

    for i in range(5, 9):
        dx = max(0.08, float(src_q[i + 1] - src_q[i]))
        dy = float(tgt_q[i + 1] - tgt_q[i])
        sl = float(np.clip(dy / dx, slope_min, slope_max))
        out[i + 1] = out[i] + sl * dx

    return out


def _apply_monotonic_q10_map(orig_st: np.ndarray, src_q: np.ndarray, tgt_q_bounded: np.ndarray) -> np.ndarray:
    """Evaluate monotonic piecewise-linear quantile map with bounded tail slopes."""
    mapped = np.interp(orig_st, src_q, tgt_q_bounded)
    lo_slope = float(np.clip((tgt_q_bounded[1] - tgt_q_bounded[0]) / max(0.08, src_q[1] - src_q[0]), 0.74, 1.48))
    hi_slope = float(np.clip((tgt_q_bounded[-1] - tgt_q_bounded[-2]) / max(0.08, src_q[-1] - src_q[-2]), 0.74, 1.48))
    m_lo = orig_st < src_q[0]
    if np.any(m_lo):
        mapped[m_lo] = tgt_q_bounded[0] + lo_slope * (orig_st[m_lo] - src_q[0])
    m_hi = orig_st > src_q[-1]
    if np.any(m_hi):
        mapped[m_hi] = tgt_q_bounded[-1] + hi_slope * (orig_st[m_hi] - src_q[-1])
    return mapped


def _check_zh_tone_topology(
    orig_f0: np.ndarray,
    cand_f0: np.ndarray,
    voiced: np.ndarray,
    events: Sequence[PhoneEvent] | None,
) -> bool:
    """Verify both intra-syllable tone contours and adjacent Mandarin vowel tone height contrast."""
    if not events:
        return True
    if not _check_topology_invariants("zh", orig_f0, cand_f0, voiced, events):
        return False

    n_fr = len(orig_f0)
    vow_meds: list[tuple[int, float, float]] = []
    for ev in events:
        if ev.is_pause or not ev.is_vowel:
            continue
        a = max(0, min(n_fr, int(ev.start_fr)))
        b = max(a, min(n_fr, int(ev.end_fr)))
        vm = voiced[a:b] & (orig_f0[a:b] > 40.0) & (cand_f0[a:b] > 40.0)
        if int(np.count_nonzero(vm)) >= 2:
            m_o = float(np.median(12.0 * np.log2(orig_f0[a:b][vm] / 200.0)))
            m_n = float(np.median(12.0 * np.log2(cand_f0[a:b][vm] / 200.0)))
            ptag = int(getattr(ev, "prosody_tag", getattr(ev, "tone", 0)) or 0)
            vow_meds.append((ptag, m_o, m_n))

    for (t0, o0, n0), (t1, o1, n1) in zip(vow_meds, vow_meds[1:]):
        if t0 != t1 and abs(o0 - o1) >= 0.75:
            d_o = o0 - o1
            d_n = n0 - n1
            if d_o * d_n <= 0.0 or abs(d_n) < 0.55 * abs(d_o):
                return False
    return True


def _smooth_and_stabilize_f0_runs(
    orig_f0: np.ndarray,
    cand_f0: np.ndarray,
    voiced: np.ndarray,
    *,
    tgt_df0_p90: float,
    strength: float,
    dt_s: float,
) -> np.ndarray:
    """Apply gentle agility-matched smoothing and frame-step continuity clamping on voiced runs."""
    out_f0 = cand_f0.copy()
    v_int = voiced.astype(np.int8)
    dv = np.diff(np.pad(v_int, (1, 1)))
    starts = np.flatnonzero(dv == 1)
    ends = np.flatnonzero(dv == -1)
    k_hann = np.hanning(7)[1:-1]
    k_hann /= np.sum(k_hann)

    slopes: list[np.ndarray] = []
    for s_i, e_i in zip(starts, ends):
        if (e_i - s_i) >= 4:
            df = np.abs(np.diff(12.0 * np.log2(np.maximum(40.0, out_f0[s_i:e_i])))) / dt_s
            df = df[df <= 240.0]
            if df.size > 0:
                slopes.append(df)
    cur_p90 = float(np.percentile(np.concatenate(slopes), 90.0)) if slopes else tgt_df0_p90

    w_sm = 0.0
    if cur_p90 > 5.0 and tgt_df0_p90 < 48.0 and tgt_df0_p90 < 0.85 * cur_p90:
        w_sm = float(np.clip(strength * 0.30 * (1.0 - tgt_df0_p90 / cur_p90), 0.0, 0.24))

    for s_i, e_i in zip(starts, ends):
        rlen = int(e_i - s_i)
        if rlen < 4:
            continue
        seg_st = 12.0 * np.log2(np.maximum(40.0, out_f0[s_i:e_i]))
        orig_seg_st = 12.0 * np.log2(np.maximum(40.0, orig_f0[s_i:e_i]))

        if w_sm > 1e-4 and rlen >= 7:
            pad_seg = np.pad(seg_st, (2, 2), mode="edge")
            sm_seg = np.convolve(pad_seg, k_hann, mode="valid")
            sm_seg[0] = seg_st[0]
            sm_seg[-1] = seg_st[-1]
            seg_st = (1.0 - w_sm) * seg_st + w_sm * sm_seg

        orig_max_step = float(np.max(np.abs(np.diff(orig_seg_st)))) if rlen >= 2 else 0.6
        max_step = max(0.85, 1.15 * orig_max_step + 0.12)
        for k in range(1, rlen):
            diff_k = seg_st[k] - seg_st[k - 1]
            if abs(diff_k) > max_step:
                seg_st[k] = seg_st[k - 1] + math.copysign(max_step, diff_k)

        out_f0[s_i:e_i] = np.clip(np.exp2(seg_st / 12.0), 55.0, 520.0)

    return out_f0


def _measure_ctrl_rhythm(
    ctrl: LarynxControl,
    events: Sequence[PhoneEvent] | None,
) -> dict[str, float]:
    """Estimate current syllable rate, pause ratio, sonorant/obstruent ratio, and final lengthening."""
    n_fr = len(ctrl.f0_hz)
    dt_s = float(max(1, int(ctrl.hop))) / float(max(1, int(ctrl.sr)))
    voi = np.asarray(ctrl.voiced, dtype=bool)
    active = voi | (np.max(ctrl.log_env, axis=1) > -13.5)
    act_idx = np.flatnonzero(active)
    if act_idx.size >= 4:
        a0, a1 = int(act_idx[0]), int(act_idx[-1]) + 1
        pause_fr = int(np.count_nonzero(~active[a0:a1]))
        pause_ratio = float(np.clip(pause_fr / max(1, a1 - a0), 0.0, 0.65))
        active_s = max(0.05, float(np.count_nonzero(active[a0:a1])) * dt_s)
    else:
        pause_ratio = 0.08
        active_s = max(0.05, n_fr * dt_s)

    if not events:
        return {"syl_rate": 4.3, "pause_ratio": pause_ratio, "so_ratio": 2.6, "fl_ratio": 1.25}

    son_durs: list[int] = []
    obs_durs: list[int] = []
    fin_durs: list[int] = []
    med_durs: list[int] = []
    n_syl = 0
    seen_words: set[str] = set()

    ev_list = list(events)
    for idx_e, ev in enumerate(ev_list):
        if ev.is_pause:
            continue
        dur_fr = max(1, int(ev.end_fr) - int(ev.start_fr))
        wid = str(getattr(ev, "word_id", "") or "")
        if wid:
            if wid not in seen_words:
                seen_words.add(wid)
                n_syl += 1
        elif ev.is_vowel:
            n_syl += 1

        info = lookup_ipa_info(strip_allophone_suffix(ev.ipa))
        is_son = bool(ev.is_vowel or info.manner in ("vowel", "diphthong", "glide", "liquid", "nasal", "tap"))
        if is_son:
            son_durs.append(dur_fr)
            is_fin = bool(ev.is_phrase_final) or (idx_e + 1 < len(ev_list) and ev_list[idx_e + 1].is_pause)
            if is_fin:
                fin_durs.append(dur_fr)
            else:
                med_durs.append(dur_fr)
        else:
            obs_durs.append(dur_fr)

    syl_rate = float(np.clip(n_syl / active_s, 1.5, 9.0)) if n_syl >= 2 else 4.3
    so_ratio = (
        float(np.clip(float(np.median(son_durs)) / max(1.0, float(np.median(obs_durs))), 0.8, 7.0))
        if (son_durs and obs_durs)
        else 2.6
    )
    fl_ratio = (
        float(np.clip(float(np.median(fin_durs)) / max(1.0, float(np.median(med_durs))), 0.85, 2.20))
        if (fin_durs and med_durs)
        else 1.25
    )
    return {
        "syl_rate": syl_rate,
        "pause_ratio": pause_ratio,
        "so_ratio": so_ratio,
        "fl_ratio": fl_ratio,
    }


def _retime_control_by_prosody(
    ctrl: LarynxControl,
    events: Sequence[PhoneEvent] | None,
    tgt_prosody: dict[str, Any],
    *,
    strength: float,
    apply_global_rate: bool,
) -> tuple[LarynxControl, list[PhoneEvent] | None, dict[str, Any]]:
    """Apply Mandarin-safe rhythm/duration elasticity to `ctrl` via `synth.retime`."""
    n_fr = len(ctrl.f0_hz)
    if n_fr < 4 or not events:
        return ctrl, list(events) if events is not None else None, {"rhythm_applied": False}

    cur_r = _measure_ctrl_rhythm(ctrl, events)
    sp_lo, sp_hi = _ZH_LIMITS["speed"]  # type: ignore[misc]
    pa_lo, pa_hi = _ZH_LIMITS["pause"]  # type: ignore[misc]

    if apply_global_rate:
        tgt_sps = _safe_float(tgt_prosody.get("syllables_per_sec", cur_r["syl_rate"]), cur_r["syl_rate"], 1.5, 9.0)
        raw_sp = tgt_sps / max(1.5, cur_r["syl_rate"])
        speed_scale = float(np.clip(1.0 + strength * (raw_sp - 1.0), sp_lo, sp_hi))
        base_dur_scale = 1.0 / max(0.5, speed_scale)

        tgt_pr = _safe_float(tgt_prosody.get("pause_ratio", cur_r["pause_ratio"]), cur_r["pause_ratio"], 0.0, 0.65)
        raw_pr = (tgt_pr + 0.04) / max(0.04, cur_r["pause_ratio"] + 0.04)
        pause_scale = float(np.clip(1.0 + 0.55 * strength * (raw_pr - 1.0), pa_lo, pa_hi))
    else:
        speed_scale = 1.0
        base_dur_scale = 1.0
        pause_scale = 1.0

    tgt_so = _safe_float(tgt_prosody.get("sonorant_obstruent_dur_ratio", cur_r["so_ratio"]), cur_r["so_ratio"], 0.8, 7.0)
    so_scale = float(np.clip(1.0 + 0.40 * strength * (tgt_so / max(0.8, cur_r["so_ratio"]) - 1.0), 0.84, 1.22))

    tgt_fl = _safe_float(tgt_prosody.get("phrase_final_lengthening_ratio", cur_r["fl_ratio"]), cur_r["fl_ratio"], 0.85, 2.20)
    fl_scale = float(np.clip(1.0 + 0.55 * strength * (tgt_fl / max(0.85, cur_r["fl_ratio"]) - 1.0), 0.88, 1.32))

    tgt_npvi = _safe_float(tgt_prosody.get("syllable_npvi", 45.0), 45.0, 10.0, 95.0)
    npvi_delta = float(np.clip((tgt_npvi - 45.0) / 50.0, -0.30, 0.30))

    ev_list = list(events)
    seg_ranges: list[tuple[int, int, int, PhoneEvent | None]] = []
    prev_end = 0
    for idx_e, ev in enumerate(ev_list):
        sa = max(0, min(n_fr, int(ev.start_fr)))
        sb = max(sa, min(n_fr, int(ev.end_fr)))
        if sb <= sa:
            continue
        if sa > prev_end:
            seg_ranges.append((prev_end, sa, sa - prev_end, None))
        orig_len = sb - sa
        if ev.is_pause:
            new_len = max(2, int(round(orig_len * pause_scale))) if orig_len >= 4 else orig_len
        else:
            info = lookup_ipa_info(strip_allophone_suffix(ev.ipa))
            is_son = bool(ev.is_vowel or info.manner in ("vowel", "diphthong", "glide", "liquid", "nasal", "tap"))
            sc = base_dur_scale * ((so_scale ** 0.5) if is_son else (so_scale ** (-0.5)))
            is_fin = bool(ev.is_phrase_final) or (idx_e + 1 < len(ev_list) and ev_list[idx_e + 1].is_pause and is_son)
            if is_fin:
                sc *= fl_scale
            if ev.prosody_tag >= 2 and ev.is_vowel:
                sc *= 1.0 + 0.08 * strength * npvi_delta
            elif ev.is_func_word:
                sc *= 1.0 - 0.06 * strength * npvi_delta
            sc = float(np.clip(sc, 0.74, 1.44))
            min_len = 3 if orig_len >= 3 else orig_len
            new_len = max(min_len, int(round(orig_len * sc)))
        seg_ranges.append((sa, sb, new_len, ev))
        prev_end = sb
    if prev_end < n_fr:
        seg_ranges.append((prev_end, n_fr, n_fr - prev_end, None))

    if not seg_ranges:
        return ctrl, ev_list, {"rhythm_applied": False}

    pos_parts: list[np.ndarray] = []
    out_events: list[PhoneEvent] = []
    cursor = 0
    frame_ms = 1000.0 * float(max(1, int(ctrl.hop))) / float(max(1, int(ctrl.sr)))
    for sa, sb, new_len, ev in seg_ranges:
        if new_len <= 0:
            continue
        if new_len == 1:
            pos_parts.append(np.array([float(sa)], dtype=np.float64))
        else:
            pos_parts.append(np.linspace(float(sa), float(max(sa, sb - 1)), new_len, dtype=np.float64))
        if ev is not None:
            out_events.append(dc_replace(ev, start_fr=cursor, end_fr=cursor + new_len))
        cursor += new_len

    for idx_e, ev in enumerate(out_events):
        if ev.is_pause:
            continue
        p_prev = float(ev.pause_prev_ms)
        p_after = float(ev.pause_after_ms)
        if idx_e > 0 and out_events[idx_e - 1].is_pause:
            p_prev = float(out_events[idx_e - 1].end_fr - out_events[idx_e - 1].start_fr) * frame_ms
        if idx_e + 1 < len(out_events) and out_events[idx_e + 1].is_pause:
            p_after = float(out_events[idx_e + 1].end_fr - out_events[idx_e + 1].start_fr) * frame_ms
        out_events[idx_e] = dc_replace(ev, pause_prev_ms=p_prev, pause_after_ms=p_after)

    positions = np.clip(np.concatenate(pos_parts), 0.0, float(n_fr - 1))
    retimed = retime(ctrl, positions, sample_count=len(positions) * int(ctrl.hop))
    return retimed, out_events, {
        "rhythm_applied": True,
        "speed_scale": round(speed_scale, 4),
        "pause_scale": round(pause_scale, 4),
        "so_scale": round(so_scale, 4),
        "fl_scale": round(fl_scale, 4),
        "orig_frames": int(n_fr),
        "new_frames": int(len(retimed.f0_hz)),
    }


def apply_zh_p8_prosody_to_control(
    ctrl: LarynxControl,
    events: Sequence[PhoneEvent] | None,
    tgt_prosody: dict[str, Any] | SpeakingHabitProfile | None,
    *,
    strength: float = 0.75,
    clone_f0: bool = True,
    clone_rate: bool = False,
    apply_global_rate: bool = False,
) -> tuple[LarynxControl, dict[str, Any]]:
    """Apply tone-safe monotonic F0 quantile mapping, phrase declination & optional rhythm transfer."""
    out = ctrl.copy()
    s = float(np.clip(_safe_float(strength, 0.75, 0.0, 1.0), 0.0, 1.0))
    tgt = _coerce_tgt_prosody(tgt_prosody)
    n_fr = len(out.f0_hz)

    if s <= 1e-4 or tgt is None or n_fr == 0 or ((not clone_f0) and (not clone_rate)):
        return out, {
            "applied": False,
            "strength": round(s, 4),
            "clone_f0": bool(clone_f0),
            "clone_rate": bool(clone_rate),
            "guardrail_clamped": False,
            "events": list(events) if events is not None else None,
        }

    meta: dict[str, Any] = {
        "applied": False,
        "strength": round(s, 4),
        "clone_f0": bool(clone_f0),
        "clone_rate": bool(clone_rate),
        "guardrail_clamped": False,
        "f0_applied": False,
        "rhythm_applied": False,
        "events": list(events) if events is not None else None,
    }

    if clone_f0:
        orig_f0 = np.nan_to_num(np.asarray(out.f0_hz, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        voi = np.asarray(out.voiced, dtype=bool) & (orig_f0 > 40.0)
        n_v = int(np.count_nonzero(voi))
        if n_v >= 6:
            utt_med_hz = float(np.median(orig_f0[voi]))
            utt_orig_st = 12.0 * np.log2(orig_f0[voi] / max(45.0, utt_med_hz))

            emp_q = np.percentile(utt_orig_st, _PROBS_ARR)
            w_emp = float(n_v) / float(n_v + 32.0)
            src_q_raw = w_emp * emp_q + (1.0 - w_emp) * _DEFAULT_ZH_CDF
            src_q = _center_and_monotone_q10(src_q_raw, min_step=0.08)

            tgt_iqr = _safe_float(tgt.get("f0_iqr_st", 4.2), 4.2, 0.5, 14.0)
            tgt_skew = _safe_float(tgt.get("f0_skewness", 0.0), 0.0, -4.0, 4.0)
            tgt_q = _center_and_monotone_q10(tgt.get("f0_cdf_q10_st"), tgt_iqr, tgt_skew, min_step=0.05)
            tgt_q_bounded = _build_bounded_monotone_knots(src_q, tgt_q, slope_min=0.74, slope_max=1.48)

            src_iqr_est = float(np.interp(75.0, _PROBS_ARR, src_q) - np.interp(25.0, _PROBS_ARR, src_q))
            iqr_diff = abs(tgt_iqr - src_iqr_est)
            s_q_base = s * (0.78 if (tgt_iqr < 3.4 or iqr_diff < 1.0) else 1.0)

            dc_lo, dc_hi = _ZH_LIMITS["declin_delta"]  # type: ignore[misc]
            macro_cap = min(0.28, float(_ZH_LIMITS["macro_cap_st"]))

            tgt_declin = _safe_float(tgt.get("phrase_declin_st_per_s", -1.2), -1.2, -8.0, 4.0)
            tgt_df0_p90 = _safe_float(tgt.get("df0_dt_p90_st_per_s", 26.0), 26.0, 1.0, 250.0)

            dt_s = float(max(1, int(out.hop))) / float(max(1, int(out.sr)))
            groups = _split_breath_groups(voi, orig_f0, events)
            if not groups:
                v_all_idx = np.flatnonzero(voi)
                groups = [(int(v_all_idx[0]), int(v_all_idx[-1]) + 1)]

            new_f0 = orig_f0.copy()
            clamped = False
            d_dec_global = 0.18 * float(np.clip(tgt_declin - (-1.2), max(-0.80, dc_lo), min(0.80, dc_hi)))

            for ga, gb in groups:
                v_idx = ga + np.flatnonzero(voi[ga:gb])
                if v_idx.size < 4:
                    continue
                f0_g = orig_f0[v_idx]
                utt_g_st = 12.0 * np.log2(f0_g / max(45.0, utt_med_hz))
                mapped_utt_st = _apply_monotonic_q10_map(utt_g_st, src_q, tgt_q_bounded)

                t_rel = (v_idx - int(v_idx[0])).astype(np.float64) * dt_s
                t_dur = max(dt_s, float(t_rel[-1]))
                len_wt = float(np.clip(t_dur / 0.50, 0.0, 1.0))

                macro_raw = (d_dec_global * (t_rel - 0.5 * t_dur)) * len_wt
                macro_raw = np.clip(macro_raw - float(np.median(macro_raw)), -macro_cap, macro_cap)

                cand_f0 = new_f0.copy()
                ev_sub = (
                    [e for e in events if (not e.is_pause) and int(e.end_fr) > ga and int(e.start_fr) < gb]
                    if events is not None
                    else None
                )
                for scale_g in (1.0, 0.65, 0.35, 0.15, 0.0):
                    s_eff = s_q_base * scale_g
                    st_new = (1.0 - s_eff) * utt_g_st + s_eff * mapped_utt_st + s_eff * macro_raw
                    cand_f0[v_idx] = np.clip(utt_med_hz * np.exp2(st_new / 12.0), 55.0, 520.0)
                    if ev_sub is None or _check_zh_tone_topology(orig_f0, cand_f0, voi, ev_sub):
                        if scale_g < 1.0:
                            clamped = True
                        break
                new_f0[v_idx] = cand_f0[v_idx]

            new_f0 = _smooth_and_stabilize_f0_runs(
                orig_f0,
                new_f0,
                voi,
                tgt_df0_p90=tgt_df0_p90,
                strength=s,
                dt_s=dt_s,
            )

            if events is not None and not _check_zh_tone_topology(orig_f0, new_f0, voi, events):
                new_f0 = np.where(voi, new_f0, 0.0)
                for ga, gb in groups:
                    v_idx = ga + np.flatnonzero(voi[ga:gb])
                    if v_idx.size >= 4:
                        ev_sub = [e for e in events if (not e.is_pause) and int(e.end_fr) > ga and int(e.start_fr) < gb]
                        if ev_sub and not _check_zh_tone_topology(orig_f0, new_f0, voi, ev_sub):
                            new_f0[v_idx] = 0.5 * orig_f0[v_idx] + 0.5 * new_f0[v_idx]
                            clamped = True

            cur_med_hz = float(np.median(new_f0[voi]))
            if cur_med_hz > 40.0 and utt_med_hz > 40.0:
                med_corr = utt_med_hz / cur_med_hz
                new_f0[voi] = np.clip(new_f0[voi] * med_corr, 55.0, 520.0)

            new_f0[~voi] = 0.0
            out.f0_hz = new_f0
            meta["applied"] = True
            meta["f0_applied"] = True
            meta["guardrail_clamped"] = clamped
            meta["f0_med_hz"] = round(float(np.median(out.f0_hz[voi])), 3)
            meta["f0_iqr_out_st"] = round(
                float(np.percentile(12.0 * np.log2(out.f0_hz[voi]), 75.0) - np.percentile(12.0 * np.log2(out.f0_hz[voi]), 25.0)),
                4,
            )

    if clone_rate:
        out, retimed_events, r_meta = _retime_control_by_prosody(
            out,
            events,
            tgt,
            strength=s,
            apply_global_rate=apply_global_rate,
        )
        meta.update(r_meta)
        meta["events"] = retimed_events
        if r_meta.get("rhythm_applied"):
            meta["applied"] = True

    return out, meta


# ---------------------------------------------------------------------------
# Track 8C: Glottal Excitation, Deep-Bass Dip Cushion, & Target Phasor Blend
# ---------------------------------------------------------------------------


def refine_coherent_phasor(
    base_phasor: np.ndarray | None,
    tgt_prof: Any | None,
    *,
    strength: float = 0.90,
) -> np.ndarray | None:
    """Blend target chest-band `coherent_phasor` with `base_phasor` when phase frames >= 8."""
    s = float(np.clip(strength, 0.0, 1.0))
    if tgt_prof is None or s <= 1e-4:
        return base_phasor
    ph_frames = int(getattr(tgt_prof, "glottal_phase_frames", 0) or 0)
    if ph_frames < 8 or not hasattr(tgt_prof, "reconstruct_coherent_phasor"):
        return base_phasor
    tgt_ph = np.asarray(tgt_prof.reconstruct_coherent_phasor(n_fft=N_FFT, sr=SR), dtype=np.complex128)
    tgt_ph = tgt_ph / np.maximum(np.abs(tgt_ph), 1e-8)
    if base_phasor is None or len(base_phasor) != len(tgt_ph):
        return tgt_ph
    w_ph = s * float(ph_frames / (ph_frames + 20.0))
    b_ph = np.asarray(base_phasor, dtype=np.complex128)
    b_ph = b_ph / np.maximum(np.abs(b_ph), 1e-8)
    comb = w_ph * tgt_ph + (1.0 - w_ph) * b_ph
    return comb / np.maximum(np.abs(comb), 1e-8)


def smooth_voiced_interpulse_cushion(
    wav: np.ndarray,
    ctrl: LarynxControl,
    *,
    f0_thresh_hz: float = 110.0,
    max_drop_db: float = 15.0,
    max_boost_db: float = 6.0,
) -> np.ndarray:
    """Gently cushion deep-bass (`f0 < 110 Hz`) 5 ms hops that miss a glottal pulse inside continuous voiced runs."""
    x = np.asarray(wav, dtype=np.float64).ravel()
    hop = int(getattr(ctrl, "hop", HOP) or HOP)
    n_fr = min(len(x) // hop, len(ctrl.voiced))
    if n_fr < 4 or hop < 16:
        return x.copy()
    utt_rms = float(np.sqrt(np.mean(x * x) + 1e-18))
    if utt_rms <= 1e-9:
        return x.copy()

    hop_rms = np.sqrt(np.mean(x[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1) + 1e-18)
    hop_db = 20.0 * np.log10(hop_rms / utt_rms + 1e-12)
    gain_fr = np.ones(n_fr, dtype=np.float64)
    voiced = np.asarray(ctrl.voiced, dtype=bool)
    f0_hz = np.asarray(ctrl.f0_hz, dtype=np.float64)

    for t in range(1, n_fr - 1):
        if not (voiced[t - 1] and voiced[t] and voiced[t + 1]):
            continue
        f0_t = float(f0_hz[t])
        if not (40.0 < f0_t < float(f0_thresh_hz)):
            continue
        if hop_db[t - 1] > -10.0 and (hop_db[t - 1] - hop_db[t]) > float(max_drop_db):
            need_db = min(float(max_boost_db), (hop_db[t - 1] - float(max_drop_db)) - hop_db[t])
            if need_db > 0.2:
                gain_fr[t] = 10.0 ** (need_db / 20.0)

    if np.allclose(gain_fr, 1.0):
        return x.copy()
    t_fr = (np.arange(n_fr, dtype=np.float64) + 0.5) * float(hop)
    g_smp = np.interp(np.arange(len(x), dtype=np.float64), t_fr, gain_fr)
    return x * g_smp


def apply_zh_p8_glottal_to_control(
    ctrl: LarynxControl,
    events: Sequence[Any],
    tgt_glottal: dict[str, Any] | None,
    *,
    strength: float = 0.90,
    clone_f0: bool = True,
    max_drop_db_per_hop: float = 7.5,
    release_frames: int = 5,
    onset_frames: int = 2,
    stabilize_loudness: bool = True,
    match_rd: bool = True,
    enable_lowf0_cushion: bool = True,
    suppress_subharm: bool = True,
    deep_f0_max_hz: float = 122.0,
    tilt_trim_db_per_oct: float = -0.12,
    base_synth_kw: dict[str, Any] | None = None,
) -> tuple[LarynxControl, dict[str, float]]:
    """Apply Stage P8 Track 8C glottal, boundary-ringdown, & loudness refinement onto `ctrl`."""
    del events
    out = ctrl.copy()
    s = float(np.clip(strength, 0.0, 1.0))
    synth_kw: dict[str, float] = {k: float(v) for k, v in {**_DEFAULT_SYNTH_KW, **(base_synth_kw or {})}.items()}
    n_fr = len(out.f0_hz)
    if s <= 1e-4 or n_fr == 0 or not tgt_glottal:
        return out, synth_kw

    v_mask = np.asarray(out.voiced, dtype=bool) & (np.asarray(out.f0_hz, dtype=np.float64) > 40.0)
    if not np.any(v_mask):
        return out, synth_kw

    f0_med = float(tgt_glottal.get("f0_med_hz", 160.0) or 160.0)
    is_deep_bass = bool(f0_med < float(deep_f0_max_hz))
    rd_med = float(np.clip(tgt_glottal.get("rd_med", 1.0), 0.72, 1.85))
    bap6_med = list(tgt_glottal.get("bap6_med", []) or [])

    if match_rd and out.rd is not None:
        cur_rd = np.asarray(out.rd, dtype=np.float64)
        w_rd = 0.55 * s
        out.rd[v_mask] = np.clip((1.0 - w_rd) * cur_rd[v_mask] + w_rd * rd_med, 0.72, 2.20)

    if enable_lowf0_cushion and is_deep_bass and len(bap6_med) == N_BAP and float(bap6_med[0]) >= 0.20:
        low_m = v_mask & (np.asarray(out.f0_hz, dtype=np.float64) < 112.0)
        if np.any(low_m):
            w_f0 = np.clip((112.0 - out.f0_hz[low_m]) / 32.0, 0.0, 1.0)
            b0_floor = 0.24 + 0.05 * w_f0
            b1_floor = 0.50 + 0.10 * w_f0
            out.bap[low_m, 0] = np.clip(
                np.maximum(out.bap[low_m, 0], (1.0 - s) * out.bap[low_m, 0] + s * b0_floor),
                0.004,
                0.985,
            )
            out.bap[low_m, 1] = np.clip(
                np.maximum(out.bap[low_m, 1], (1.0 - s) * out.bap[low_m, 1] + s * b1_floor),
                0.004,
                0.985,
            )

    if clone_f0 and is_deep_bass and abs(float(tilt_trim_db_per_oct)) > 1e-6 and out.glottal_tilt_db_per_oct is not None:
        out.glottal_tilt_db_per_oct[v_mask] = np.clip(
            out.glottal_tilt_db_per_oct[v_mask] + float(tilt_trim_db_per_oct) * s,
            -3.0,
            3.0,
        )

    if stabilize_loudness:
        out = stabilize_syllable_loudness(
            out,
            deadzone_db=2.0,
            comp_ratio=0.35,
            max_dev_db=4.5,
            max_adj_jump_db=4.5,
            min_syllable_frames=4,
        )

    eff_drop = float(max_drop_db_per_hop) if is_deep_bass else max(float(max_drop_db_per_hop), 9.5)
    out = smooth_glottal_boundaries(
        out,
        max_drop_db_per_hop=eff_drop,
        release_frames=int(release_frames) if is_deep_bass else min(int(release_frames), 4),
        onset_frames=int(onset_frames),
        repair_voicing=bool(clone_f0),
    )

    if suppress_subharm:
        synth_kw["subharm_strength"] = 0.0
    if is_deep_bass:
        cur_ap = float(synth_kw.get("ap_glottal_mod", 0.55))
        tgt_ap = (1.0 - s) * cur_ap + s * min(cur_ap, 0.20)
        synth_kw["ap_glottal_mod"] = round(float(np.clip(tgt_ap, 0.0, 0.95)), 4)

    return out, synth_kw


# ---------------------------------------------------------------------------
# Unified Stage P8 Full Pipeline (`p8_full`: 8A -> 8B -> 3C/8C -> Phasor)
# ---------------------------------------------------------------------------


def apply_zh_p8_full_pipeline(
    raw_ctrl: LarynxControl,
    cloned_ctrl: LarynxControl,
    events: Sequence[Any],
    src_stats: dict[str, Any],
    p7_data: dict[str, Any],
    target_profile: Any,
    base_phasor: np.ndarray | None,
    *,
    strength: float = 0.90,
    clone_f0: bool = True,
    clone_rate: bool = False,
    base_id: str | None = None,
) -> tuple[LarynxControl, np.ndarray | None, dict[str, Any], dict[str, float]]:
    """Run unified Stage P8 (`p8_full`) Mandarin pipeline: Track 8A -> Track 8B -> Track 8C -> Phasor."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-4 or not isinstance(p7_data, dict) or not p7_data:
        return cloned_ctrl.copy(), base_phasor, {
            "p8_full": False,
            "zh_p8": False,
            "clone_preset": ZH_P8_PRESET_NAME,
            "zh_p7_preset": ZH_P8_PRESET_NAME,
        }, dict(_DEFAULT_SYNTH_KW)

    # 1. Track 8A: Dual-band decoupled spectral conversion with adaptive gender/base var_w
    ctrl_8a, spec_meta = apply_zh_p8_spectral_to_control(
        raw_ctrl,
        cloned_ctrl,
        events,
        src_stats,
        p7_data,
        strength=s,
        clone_f0=clone_f0,
        preset=P8_DEFAULT_PRESET,
        base_id=base_id,
    )

    # 2. Track 8B: Zero-transcript tone-topology-safe prosody (effective strength 0.75 at s=0.90)
    raw_pros = p7_data.get("p8_prosody")
    if isinstance(raw_pros, (np.ndarray, bytes, bytearray, str)):
        tgt_prosody = p8_prosody_from_json_bytes(raw_pros, target_profile)
    elif isinstance(raw_pros, dict):
        tgt_prosody = raw_pros
    else:
        tgt_prosody = zh_p8_prosody_from_profile(target_profile)

    s_pros = float(np.clip(s * (0.75 / 0.90), 0.0, 1.0))
    ctrl_8b, pros_meta = apply_zh_p8_prosody_to_control(
        ctrl_8a,
        events,
        tgt_prosody,
        strength=s_pros,
        clone_f0=clone_f0,
        clone_rate=clone_rate,
        apply_global_rate=False,
    )
    eff_events = pros_meta.get("events") if pros_meta.get("events") is not None else events

    # 3. Track 3C -> Track 8C: Glottal dynamics + deep-bass dip cushion (effective strength 0.85 at s=0.90)
    tgt_glottal = p7_data.get("glottal")
    if not isinstance(tgt_glottal, dict) or not tgt_glottal:
        tgt_glottal = glottal_dynamics_from_profile(target_profile) if target_profile is not None else {}

    s_glot = float(np.clip(s * (0.85 / 0.90), 0.0, 1.0))
    ctrl_3c, p7_synth_kw = apply_glottal_dynamics_to_ctrl(
        ctrl_8b,
        eff_events,
        tgt_glottal,
        strength=s,
        clone_f0=clone_f0,
        apply_f0_declin=False,
        smooth_boundaries=True,
        stabilize_loudness=True,
    )
    ctrl_8c, synth_kw = apply_zh_p8_glottal_to_control(
        ctrl_3c,
        eff_events,
        tgt_glottal,
        strength=s_glot,
        clone_f0=clone_f0,
        base_synth_kw=p7_synth_kw,
    )

    # 4. Target coherent phase blend
    eff_phasor = refine_coherent_phasor(base_phasor, target_profile, strength=s_glot)

    f0_med = float((tgt_glottal or {}).get("f0_med_hz", 160.0) or 160.0)
    meta: dict[str, Any] = {
        **spec_meta,
        "p8_full": True,
        "zh_p8": True,
        "clone_preset": ZH_P8_PRESET_NAME,
        "zh_p7_preset": ZH_P8_PRESET_NAME,
        "p8b_prosody_applied": bool(pros_meta.get("applied", False)),
        "p8b_guardrail_clamped": bool(pros_meta.get("guardrail_clamped", False)),
        "p8c_glottal": True,
        "p8c_deep_bass": bool(f0_med < 122.0),
        "p8c_schema": P8_GLOTTAL_SCHEMA,
        "events": eff_events,
    }
    return ctrl_8c, eff_phasor, meta, synth_kw


__all__ = [
    "NASAL_BACK_ID",
    "NASAL_FRONT_ID",
    "N_P8_CLASSES",
    "P8_DEFAULT_PRESET",
    "P8_GLOTTAL_SCHEMA",
    "P8_PHONE_CLASSES",
    "P8_SPECTRAL_PRESETS",
    "ZH_P8_PRESET_NAME",
    "align_events_to_p8_buckets",
    "apply_binwise_variance_restore",
    "apply_closed_loop_eq6",
    "apply_measured_bap_antiguard",
    "apply_zh_p8_full_pipeline",
    "apply_zh_p8_glottal_to_control",
    "apply_zh_p8_prosody_to_control",
    "apply_zh_p8_spectral_to_control",
    "compute_articulation_lo_mask",
    "compute_delta_cep_contiguous",
    "compute_measured_tilt_bias",
    "extract_zh_p8_prosody",
    "ipa_to_p8_class",
    "p8_prosody_from_json_bytes",
    "p8_prosody_to_json_bytes",
    "prepare_p8_target_model",
    "refine_coherent_phasor",
    "smooth_voiced_interpulse_cushion",
    "soft_limit_crest",
    "zh_p8_prosody_from_profile",
]
