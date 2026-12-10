"""Stage P8 Track 8A: Dual-Band Decoupled Vocal Tract Prior + Articulation Protection.

Strictly zero-ML, allow_pickle=False compatible spectral conversion for Mandarin:
1. Splits NASAL_ALL into front (`m/n/ɲ`) vs back (`ŋ/ɴ`) buckets (`K = 15`).
2. Tapers low-band (`80 Hz - 2.1 kHz`) LSF/residual weights across CV onsets (~25 ms),
   coda transitions (~15 ms), and plosive/fricative VOT bursts (~25 ms).
3. Replaces hardcoded `f0 < 145` biases with bounded measured target-vs-source tilt
   and high-band BAP anti-buzz guards.
4. Strictly decouples `< 2.1 kHz` F1/F2 articulation from `2.2 - 7.8 kHz` speaker
   geometry using first-order `delta_cep` dynamic Viterbi matching, smooth Monge-OT,
   Gaussian-smoothed local manifold delta, and `_AW2` A-weighted energy norm.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx import N_BINS, N_FFT, SR
from exp_20_pybot_larynx.clone.adapter import _build_3formant_knots, _viterbi_select_pool, estimate_clone_vtln
from exp_20_pybot_larynx.clone.lsf_ops import (
    enforce_lsf_spacing,
    env_to_lpc,
    lpc_to_log_env,
    lpc_to_lsf_fast,
    lsf_to_lpc_batch,
    sharpen_lsf_formant_gaps_2band,
)
from exp_20_pybot_larynx.clone.profile import log_env_to_mel_dct, normalize_env_shared_band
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
    _apply_3band_tilt_anchor,
    _get_warped_source_templates,
    _warp_with_spec,
    align_events_to_buckets,
    apply_eigenvtract_unvoiced_ltas3b,
    apply_monge_ot,
    apply_voiced_bap_hi_transfer,
    apply_voiced_cep_std_restore,
    classify_frames_acoustic,
    fit_monge_ot,
    ipa_to_eigen_class,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.multilingual.schema import strip_allophone_suffix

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
        "var_w": 0.60,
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
        "var_w": 0.65,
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
_M_B4_1 = (_FREQS >= 80.0) & (_FREQS <= 1000.0)
_M_B4_2 = (_FREQS >= 1000.0) & (_FREQS <= 2100.0)
_M_B4_3 = (_FREQS >= 2200.0) & (_FREQS <= 4500.0)
_M_B4_4 = (_FREQS >= 4500.0) & (_FREQS <= 7800.0)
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
# Strictly above-F2 (>= 2.35 kHz to 7.8 kHz) cosine ramp so vowel F1/F2 stay clean
_HI_MAN_RAMP = (
    0.5 * (1.0 - np.cos(math.pi * np.clip((_FREQS - 2350.0) / 500.0, 0.0, 1.0)))
    * np.where(_FREQS > 7800.0, np.clip(1.0 - (_FREQS - 7800.0) / 2200.0, 0.35, 1.0), 1.0)
)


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
    """Compute per-voiced-frame articulation protection taper `[min_weight, 1.0]` for `< 2.1 kHz`.

    Reduces low-band spectral distortion across CV onsets (~15 ms), plosive/fricative
    VOT bursts (~15 ms), and coda/nasal transitions (~10 ms).
    """
    vm = np.asarray(v_mask, dtype=bool)
    n_total = len(vm)
    n_v = int(np.count_nonzero(vm))
    if n_total == 0 or n_v == 0:
        return np.ones(n_v, dtype=np.float64)

    w_full = np.ones(n_total, dtype=np.float64)
    evs = list(events or ())
    floor = float(np.clip(min_weight, 0.10, 1.0))

    # 1. Voiced run-start taper protecting post-unvoiced VOT / CV transitions
    dv = np.diff(np.pad(vm.astype(np.int8), (1, 1)))
    v_starts = np.where(dv == 1)[0]
    v_ends = np.where(dv == -1)[0]
    for s_i, e_i in zip(v_starts, v_ends):
        k_on = min(int(onset_frames), int(e_i - s_i))
        if k_on > 0:
            ramp = floor + (1.0 - floor) * 0.5 * (1.0 - np.cos(math.pi * np.linspace(0.0, 1.0, k_on, endpoint=True)))
            w_full[s_i : s_i + k_on] = np.minimum(w_full[s_i : s_i + k_on], ramp)

    # 2. Event-guided CV onset, VOT burst, and coda/nasal transition tapers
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
    var_w: float = 0.60,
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
    from exp_20_pybot_larynx.clone.zh_p7_runtime import _piecewise_cosine_curve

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


def _apply_4band_ltas_anchor(
    y_re: np.ndarray,
    tgt_env_mean: np.ndarray,
    *,
    strength: float,
    hi_lo_bias_np: float = 0.0,
) -> np.ndarray:
    """Closed-form 4-band LTAS anchor over `[80-1k, 1k-2.1k, 2.2k-4.5k, 4.5k-7.8k]` Hz."""
    from exp_20_pybot_larynx.clone.zh_p7_runtime import _piecewise_cosine_curve

    s = min(1.0, float(np.clip(strength, 0.0, 1.0)) / 0.90)
    if len(y_re) == 0 or s <= 1e-4:
        return y_re
    y_mean = np.mean(normalize_env_shared_band(y_re, _FREQS), axis=0)
    d1 = float(np.mean(tgt_env_mean[_M_B4_1]) - np.mean(y_mean[_M_B4_1])) - 0.5 * float(hi_lo_bias_np)
    d2 = float(np.mean(tgt_env_mean[_M_B4_2]) - np.mean(y_mean[_M_B4_2]))
    d3 = float(np.mean(tgt_env_mean[_M_B4_3]) - np.mean(y_mean[_M_B4_3])) + 0.25 * float(hi_lo_bias_np)
    d4 = float(np.mean(tgt_env_mean[_M_B4_4]) - np.mean(y_mean[_M_B4_4])) + 0.5 * float(hi_lo_bias_np)
    knots_hz = np.array([80.0, 520.0, 1550.0, 3300.0, 6100.0, 9500.0], dtype=np.float64)
    knot_vals = np.clip(np.array([d1, d1, d2, d3, d4, d4 * 0.72], dtype=np.float64), -1.10, 1.10)
    curve = _piecewise_cosine_curve(_FREQS, knots_hz, knot_vals)
    return y_re + (s * curve)[None, :]


def apply_measured_bap_antiguard(
    bap_ctrl: np.ndarray,
    v_mask: np.ndarray,
    tgt_bap_med_hi: np.ndarray,
    *,
    strength: float,
) -> np.ndarray:
    """Apply bounded measured target-vs-source high-band BAP anti-buzz guard on `bap[:, 2:]`."""
    out = np.asarray(bap_ctrl, dtype=np.float64).copy()
    vm = np.asarray(v_mask, dtype=bool)
    s = float(np.clip(strength, 0.0, 1.0))
    if not np.any(vm) or s <= 1e-4 or out.shape[1] < 3:
        return out

    src_med = np.maximum(np.median(out[vm, 2:], axis=0), 0.02)
    tgt_med = np.asarray(tgt_bap_med_hi, dtype=np.float64)
    if len(tgt_med) != out.shape[1] - 2:
        return out

    # Scale excess high-band aperiodicity smoothly toward target median (`bap_pool_full`)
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


def _apply_p8_spectral_core(
    raw_v_env: np.ndarray,
    events: Sequence[Any],
    v_mask: np.ndarray,
    src_stats: dict[str, Any],
    p7_data: dict[str, Any],
    *,
    strength: float = 0.90,
    preset: str = P8_DEFAULT_PRESET,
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

    # Align events to K=15 buckets (splitting front n/m vs back ŋ nasals)
    vm = np.asarray(v_mask, dtype=bool)
    fb_cls14, _ = classify_frames_acoustic(s_w, src_tpl["warped_prof"], prior)
    if events and len(vm) > 0 and int(np.count_nonzero(vm)) == len(arr):
        fb_full = np.full(len(vm), 4, dtype=np.int32)
        fb_full[vm] = fb_cls14
        hard_full, soft_full = align_events_to_p8_buckets(events, len(vm), fallback_classes=fb_full)
        soft_w15 = soft_full[vm]
    elif events and len(vm) == len(arr):
        _, soft_w15 = align_events_to_p8_buckets(events, len(arr), fallback_classes=fb_cls14)
    else:
        soft_w15 = _split_nasal_posteriors(s_w, np.eye(N_EIGEN_CLASSES, dtype=np.float64)[fb_cls14])

    # Articulation taper on CV onsets, VOT bursts, and coda transitions for < 2.1 kHz
    w_art_lo = compute_articulation_lo_mask(events, vm)
    if len(w_art_lo) != len(arr):
        w_art_lo = np.ones(len(arr), dtype=np.float64)

    # Global LTAS64 + split-nasal cep64 deviation + smooth high-order Monge-OT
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

    # Dynamic Viterbi pool matching with first-order `delta_cep` + split-nasal class affinity
    a_swq, _ = env_to_lpc(s_w, order=LPC_ORDER, n_fft=N_FFT)
    lsf_swq = lpc_to_lsf_fast(a_swq, grid_n=GRID_N)
    mel_swq = log_env_to_mel_dct(s_w, n_dim=48, sr=SR)[:, 1:15]
    k_lf = int(p7_data["k_lf"])
    q_f_raw = np.hstack([lsf_swq[:, :k_lf] / p7_data["tgt_lsf_sd"][None, :], (mel_swq / p7_data["tgt_mel_sd"][None, :]) * 0.65])
    q_f_spec = apply_monge_ot(q_f_raw, *src_tpl["ot_feat_vit"], blend=min(1.0, s))

    # First-order dynamic cepstral velocity on warped source vs target pool (split on voiced runs)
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

    # Decoupled Stage 1 LSF + residual blend (art-tapered < 2.1 kHz, unlocked >= 2.2 kHz)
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

    # Decoupled Stage 2 strictly above-F2 (>= 2.35 kHz to 7.8 kHz) speaker geometry transfer
    if cfg["hi_man_w"] > 1e-4:
        delta_hi = p7_data["env"][idx_sel] - y_base
        delta_hi_sm = _smooth_contiguous_runs(delta_hi, vm, sigma=cfg["hi_sigma"])
        y_re = y_base + (s * cfg["hi_man_w"] * _HI_MAN_RAMP)[None, :] * delta_hi_sm
    else:
        y_re = y_base

    # Restore per-bin formant dynamic contrast before closed-loop 6-band EQ
    y_re = apply_binwise_variance_restore(
        y_re,
        p8_tgt.get("tgt_env_std"),
        strength=s,
        var_w=float(cfg.get("var_w", 0.60)),
    )

    # Closed-loop post-reconstruction smooth 6-band EQ + measured vocoder tilt (bounded +-5.5 dB)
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
    enable_unvoiced: bool = True,
    enable_cep_std: bool = True,
) -> tuple[LarynxControl, dict[str, Any]]:
    """Apply Stage P8 Track 8A decoupled spectral + measured BAP/tilt conversion onto `cloned_ctrl`.

    Preserves `f0_hz`, `voiced`, and `rd` identically so Track 8B (`_P8BProsodyPatch`) and
    Track 3C glottal/loudness controls compose orthogonally.
    """
    if preset not in _P8_CFG:
        raise ValueError(f"Unknown Stage P8 spectral preset {preset!r}; expected one of {P8_SPECTRAL_PRESETS}")
    out_ctrl = cloned_ctrl.copy()
    s = float(np.clip(strength, 0.0, 1.0))
    if (not clone_f0) or s <= 1e-4:
        return out_ctrl, {"p8a_spectral": False, "p8a_preset": preset}

    cfg = _P8_CFG[preset]
    p8_tgt = prepare_p8_target_model(p7_data)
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

    if enable_unvoiced and len(p7_data.get("uv_env_pool", ())) >= 24:
        out_ctrl.log_env = apply_eigenvtract_unvoiced_ltas3b(
            out_ctrl.log_env,
            events,
            v_mask,
            p7_data,
            strength=s,
            uv_ltas_w=cfg["uv_ltas_w"],
        )

    return out_ctrl, {"p8a_spectral": True, "p8a_preset": preset, "p73a_eigenvtract": True, "p73a_preset": preset}


class _P8ASpectralPatch:
    """Reusable context manager hooking `zh_p7_runtime.apply_zh_p7_spectral_to_control` with Track 8A."""

    def __init__(
        self,
        *,
        preset: str = P8_DEFAULT_PRESET,
        strength_override: float | None = None,
        enable_unvoiced: bool = True,
        enable_cep_std: bool = True,
    ) -> None:
        if preset not in _P8_CFG:
            raise ValueError(f"Unknown Stage P8 spectral preset {preset!r}; expected one of {P8_SPECTRAL_PRESETS}")
        self.preset = str(preset)
        self.strength_override = strength_override
        self.enable_unvoiced = bool(enable_unvoiced)
        self.enable_cep_std = bool(enable_cep_std)
        self._patcher: Any = None

    def __enter__(self) -> Any:
        from exp_20_pybot_larynx.clone import zh_p7_runtime as _rt

        preset = self.preset
        s_ov = self.strength_override
        en_uv = self.enable_unvoiced
        en_cep = self.enable_cep_std

        def _wrapped(
            raw_ctrl: LarynxControl,
            cloned_ctrl: LarynxControl,
            events: Sequence[Any],
            src_stats: dict[str, Any],
            p7_data: dict[str, Any],
            *,
            strength: float = 0.90,
            clone_f0: bool = True,
            preset: str = P8_DEFAULT_PRESET,
        ) -> tuple[LarynxControl, dict[str, Any]]:
            del preset  # overridden by patch configuration
            eff_s = float(s_ov if s_ov is not None else strength)
            return apply_zh_p8_spectral_to_control(
                raw_ctrl,
                cloned_ctrl,
                events,
                src_stats,
                p7_data,
                strength=eff_s,
                clone_f0=clone_f0,
                preset=self.preset,
                enable_unvoiced=en_uv,
                enable_cep_std=en_cep,
            )

        self._patcher = patch.object(_rt, "apply_zh_p7_spectral_to_control", _wrapped)
        return self._patcher.__enter__()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        patcher = self._patcher
        self._patcher = None
        return patcher.__exit__(exc_type, exc, tb) if patcher is not None else False
