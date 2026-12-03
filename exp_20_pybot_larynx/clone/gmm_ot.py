"""State-conditioned articulatory GMM-OT timbre transport (0.0 MB neural weights).

Implements language-agnostic canonical articulatory state decomposition (K=12 or K=16)
paired with band-decoupled Mel-DCT[1..42] diagonal-relative shrinkage CORAL-OT:
- Mel[1..7]: gentle state-aware shift with strict manner-dependent displacement caps
  to preserve cross-lingual vowel/consonant intelligibility (F1-F2 content band).
- Mel[8..23]: full state-conditioned CORAL-OT speaker identity core transform.
- Mel[24..42]: damped state-conditioned alignment with _LO_BP guardrail and strict
  frame-wise linear-power conservation.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
from typing import Any, Sequence

import numpy as np
from numpy.fft import rfftfreq

from exp_20_pybot_larynx import N_BINS, N_FFT, SR
from exp_20_pybot_larynx.clone.adapter import (
    _build_3formant_knots,
    _warp_log_env_3formant,
    estimate_clone_vtln,
)
from exp_20_pybot_larynx.clone.profile import (
    CANONICAL_VOICED_ANCHORS_12,
    VoiceCloneProfile,
    _dequantize_cep_int8,
    _mel600_dct_mats,
    compute_canonical_voiced_coords,
    log_env_to_mel_dct,
    mel_dct_to_log_env,
    normalize_env_shared_band,
    voiced_anchor_weights,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent, lookup_ipa_info

_FREQS = rfftfreq(N_FFT, 1.0 / SR)
_M_NORM_CB = (_FREQS >= 250.0) & (_FREQS <= 7200.0)
_HI_TAPER = np.where(_FREQS > 8500.0, np.clip(1.0 - (_FREQS - 8500.0) / 2200.0, 0.0, 1.0), 1.0)
_LO_BP = np.clip((_FREQS - 60.0) / 80.0, 0.0, 1.0) * _HI_TAPER


@lru_cache(maxsize=4)
def _mel_lo_bp_proj(n_bins: int = N_BINS, sr: int = SR) -> tuple[np.ndarray, np.ndarray]:
    """Precompute `(7, n_bins)` _LO_BP-weighted Mel[1..7] basis and `(7, 7)` inverse Gram matrix."""
    enc, dec = _mel600_dct_mats(n_dim=48, n_bins=n_bins, sr=sr)
    e_lo = enc[:, 1:8]                              # (n_bins, 7)
    b_lo = _LO_BP[:, None] * dec[1:8, :].T          # (n_bins, 7)
    g_inv = np.linalg.inv(b_lo.T @ e_lo)            # (7, 7)
    return b_lo.T.copy(), g_inv.copy()

# Extended 16-anchor universal prototypes in [sonorant_oral, F1_openness, F2_frontness, F3_brightness]:
# First 12 rows match CANONICAL_VOICED_ANCHORS_12; last 4 capture voiced obstruents & edge glides.
CANONICAL_VOICED_ANCHORS_16 = np.vstack(
    [
        CANONICAL_VOICED_ANCHORS_12,
        np.array(
            [
                [-1.0, -1.0, -0.9, -1.1],  # 12: voiced labial/velar obstruent murmur /b, g, v/
                [-0.8, -0.9, +0.8, +1.0],  # 13: voiced coronal/palatal fricative /z, ʒ, ʑ/
                [+0.2, -0.5, -1.0, -0.2],  # 14: back rounded glide/approximant /w/
                [+0.5, -0.6, +1.1, +0.3],  # 15: palatal glide/lateral /j, l/
            ],
            dtype=np.float64,
        ),
    ]
)

MANNER_CATEGORIES: tuple[str, ...] = ("vowel", "glide", "nasal", "voiced_obstruent", "unknown")


@dataclass(frozen=True)
class GMMOTConfig:
    """Configuration for state-conditioned articulatory GMM-OT in Mel-DCT[1..42]."""

    n_states: int = 12
    anchor_tau: float = 1.15
    d0: int = 1
    d1: int = 43
    band_lo_end: int = 8
    band_mid_end: int = 24
    reg_rel_lo: float = 0.45
    reg_rel_mid: float = 0.30
    reg_rel_hi: float = 0.45
    state_shrink_c: float = 48.0
    min_pool_frames: int = 24
    min_voiced_frames: int = 4
    alpha_lo_vowel: float = 0.22
    alpha_lo_glide: float = 0.16
    alpha_lo_nasal: float = 0.12
    alpha_lo_obstruent: float = 0.10
    alpha_lo_unknown: float = 0.14
    alpha_mid: float = 0.85
    alpha_hi: float = 0.38
    cap_lo_l2_vowel: float = 0.55
    cap_lo_l2_glide: float = 0.38
    cap_lo_l2_nasal: float = 0.25
    cap_lo_l2_obstruent: float = 0.20
    cap_lo_l2_unknown: float = 0.32
    corr_env_clip: float = 2.2
    vtln_warp_strength: float = 0.90
    min_strength: float = 0.0
    mean_aligned_already: bool = False
    frames_in_target_space: bool | None = None
    state_mean_alpha: float = 1.0
    lo_start: int = 1
    manner_mid_scale_glide: float = 1.0
    manner_mid_scale_nasal: float = 1.0
    manner_mid_scale_obstruent: float = 1.0

    def cache_key(self) -> tuple[Any, ...]:
        """Return deterministic hashable tuple of fitting-relevant parameters."""
        return (
            int(self.n_states),
            round(float(self.anchor_tau), 4),
            int(self.d0),
            int(self.d1),
            int(self.band_lo_end),
            int(self.band_mid_end),
            round(float(self.reg_rel_lo), 4),
            round(float(self.reg_rel_mid), 4),
            round(float(self.reg_rel_hi), 4),
            round(float(self.state_shrink_c), 4),
            int(self.min_pool_frames),
            round(float(self.vtln_warp_strength), 4),
        )


DEFAULT_GMM_OT_CONFIG = GMMOTConfig()


@dataclass(frozen=True)
class GMMOTModel:
    """Cached per-state GMM-OT parameters between a source pool and target pool."""

    n_states: int
    anchors: np.ndarray                 # (K, 4)
    src_env_mean: np.ndarray            # (N_BINS,) normalized raw source pool mean
    tgt_env_mean: np.ndarray            # (N_BINS,) normalized target pool mean
    src_c_mean: np.ndarray              # (4,)
    src_c_std: np.ndarray               # (4,)
    tgt_c_mean: np.ndarray              # (4,)
    tgt_c_std: np.ndarray               # (4,)
    ms_global: np.ndarray               # (42,) Mel[1..42] global VTLN-warped source mean
    mt_global: np.ndarray               # (42,) Mel[1..42] global target mean
    ms_states: np.ndarray               # (K, 42) shrunk per-state source means
    mt_states: np.ndarray               # (K, 42) shrunk per-state target means
    w_mid_states: np.ndarray            # (K, 16, 16) CORAL-OT mats for Mel[8..23]
    w_hi_states: np.ndarray             # (K, 19, 19) CORAL-OT mats for Mel[24..42]
    src_state_counts: np.ndarray        # (K,)
    tgt_state_counts: np.ndarray        # (K,)
    vtln_applied: bool


_GMM_OT_CACHE: OrderedDict[tuple[Any, ...], GMMOTModel] = OrderedDict()
_MAX_CACHE_SIZE = 32


def _get_anchors(n_states: int) -> np.ndarray:
    if int(n_states) == 16:
        return CANONICAL_VOICED_ANCHORS_16
    if int(n_states) == 12:
        return CANONICAL_VOICED_ANCHORS_12
    raise ValueError(f"Unsupported n_states={n_states}; expected 12 or 16.")


def _anchor_weights(z: np.ndarray, anchors: np.ndarray, tau: float = 1.15) -> np.ndarray:
    """Compute soft (N, K) assignment weights in canonical 4D articulatory space."""
    if len(z) == 0:
        return np.zeros((0, len(anchors)), dtype=np.float64)
    if len(anchors) == len(CANONICAL_VOICED_ANCHORS_12) and anchors is CANONICAL_VOICED_ANCHORS_12:
        return voiced_anchor_weights(z, tau=tau)
    diff = z[:, None, :] - anchors[None, :, :]
    d2 = np.sum(diff * diff, axis=2)
    logits = -d2 / (2.0 * max(0.25, float(tau)) ** 2)
    logits -= np.max(logits, axis=1, keepdims=True)
    ex = np.exp(logits)
    return ex / np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-12)


def _pool_hash(pool: dict[str, Any]) -> str:
    ph = str(pool.get("pool_hash", "") or "").strip()
    if ph:
        return ph
    h = hashlib.sha256()
    for k in ("mel48_mid", "mel48_half", "mel48_q"):
        h.update(np.ascontiguousarray(pool[k]).tobytes())
    return h.hexdigest()[:16]


def _extract_valid_pool_mel48(pool: Any, min_frames: int) -> tuple[np.ndarray, str] | None:
    if not isinstance(pool, dict):
        return None
    for req in ("mel48_mid", "mel48_half", "mel48_q"):
        if req not in pool:
            return None
    try:
        mid = np.asarray(pool["mel48_mid"], dtype=np.float64)
        half = np.asarray(pool["mel48_half"], dtype=np.float64)
        q = np.asarray(pool["mel48_q"], dtype=np.float64)
    except Exception:
        return None
    if mid.shape != (48,) or half.shape != (48,) or q.ndim != 2 or q.shape[1] != 48:
        return None
    if len(q) < int(min_frames):
        return None
    if not (np.all(np.isfinite(mid)) and np.all(np.isfinite(half)) and np.all(np.isfinite(q))):
        return None
    mel48 = _dequantize_cep_int8(mid, half, q)
    if not np.all(np.isfinite(mel48)):
        return None
    return mel48, _pool_hash(pool)


def _weighted_cov(x: np.ndarray, mu: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Compute weighted sample covariance with safe denominator."""
    w_sum = float(np.sum(w))
    d = x.shape[1]
    if w_sum <= 2.0:
        return np.eye(d, dtype=np.float64) * 1e-4
    diff = x - mu[None, :]
    denom = max(w_sum - 1.0, 1.0)
    cov = (diff.T * w[None, :]) @ diff / denom
    return 0.5 * (cov + cov.T)


def _coral_rel_from_covs(cs_raw: np.ndarray, ct_raw: np.ndarray, reg_rel: float) -> np.ndarray:
    """Compute diagonal-relative shrinkage CORAL-OT matrix W = Cs^{-1/2} Ct^{1/2}."""
    ds = np.maximum(np.diag(cs_raw), 1e-4)
    dt = np.maximum(np.diag(ct_raw), 1e-4)
    rr = float(np.clip(reg_rel, 1e-4, 0.99))
    cs = (1.0 - rr) * cs_raw + rr * np.diag(ds)
    ct = (1.0 - rr) * ct_raw + rr * np.diag(dt)
    cs = 0.5 * (cs + cs.T)
    ct = 0.5 * (ct + ct.T)
    es, vs = np.linalg.eigh(cs)
    et, vt = np.linalg.eigh(ct)
    w = ((vs * (np.maximum(es, 1e-4) ** -0.5)) @ vs.T) @ ((vt * (np.maximum(et, 1e-4) ** 0.5)) @ vt.T)
    return np.nan_to_num(w.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def _fit_state_stats(
    x: np.ndarray,
    w_anc: np.ndarray,
    shrink_c: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit global & smoothly shrunk per-state (means, covariances) for (N, D) data."""
    n_fr, d = x.shape
    k_states = w_anc.shape[1]
    mu_global = np.mean(x, axis=0)
    if n_fr >= 2:
        cov_global = np.cov((x - mu_global[None, :]).T)
        if cov_global.ndim == 0:
            cov_global = np.array([[float(cov_global)]], dtype=np.float64)
        cov_global = 0.5 * (cov_global + cov_global.T)
    else:
        cov_global = np.eye(d, dtype=np.float64) * 1e-4

    w_sums = np.sum(w_anc, axis=0)
    mu_states = np.empty((k_states, d), dtype=np.float64)
    cov_states = np.empty((k_states, d, d), dtype=np.float64)
    c_val = max(1.0, float(shrink_c))

    for k in range(k_states):
        wk = w_anc[:, k]
        nk = float(w_sums[k])
        lam = nk / (nk + c_val) if nk > 0.0 else 0.0
        if nk > 1e-4:
            mu_raw = (wk @ x) / nk
        else:
            mu_raw = mu_global
        if nk >= 4.0:
            cov_raw = _weighted_cov(x, mu_raw, wk)
        else:
            cov_raw = cov_global
        mu_states[k] = lam * mu_raw + (1.0 - lam) * mu_global
        cov_states[k] = lam * cov_raw + (1.0 - lam) * cov_global

    return mu_global, cov_global, mu_states, cov_states, w_sums


def _map_events_to_manners(events: Sequence[PhoneEvent] | None, n_fr: int) -> list[str]:
    """Map utterance PhoneEvent timeline onto frame-level universal manner buckets."""
    manners = ["unknown"] * n_fr
    if not events or n_fr <= 0:
        return manners
    for ev in events:
        if getattr(ev, "is_pause", False):
            continue
        ra = max(0, min(n_fr, int(getattr(ev, "start_fr", 0))))
        rb = max(ra, min(n_fr, int(getattr(ev, "end_fr", 0))))
        if rb <= ra:
            continue
        info = lookup_ipa_info(getattr(ev, "ipa", None) or getattr(ev, "allophone", None))
        if info.manner in ("vowel", "diphthong") or bool(getattr(ev, "is_vowel", False)):
            m_tag = "vowel"
        elif info.manner in ("glide", "liquid", "tap"):
            m_tag = "glide"
        elif info.manner == "nasal":
            m_tag = "nasal"
        elif info.manner in ("stop", "affricate", "fricative"):
            m_tag = "voiced_obstruent"
        else:
            m_tag = "unknown"
        for idx in range(ra, rb):
            manners[idx] = m_tag
    return manners


class ArticulatoryGMMOT:
    """State-conditioned articulatory GMM-OT timbre transform (0.0 MB ML weights)."""

    def __init__(self, cfg: GMMOTConfig | None = None) -> None:
        self.cfg = cfg or DEFAULT_GMM_OT_CONFIG

    def fit(
        self,
        src_prof: VoiceCloneProfile,
        tgt_prof: VoiceCloneProfile,
    ) -> GMMOTModel | None:
        """Fit (or return cached) state-conditioned GMM-OT parameters from voiced pools."""
        cfg = self.cfg
        src_parsed = _extract_valid_pool_mel48(getattr(src_prof, "voiced_pool", None), cfg.min_pool_frames)
        tgt_parsed = _extract_valid_pool_mel48(getattr(tgt_prof, "voiced_pool", None), cfg.min_pool_frames)
        if src_parsed is None or tgt_parsed is None:
            return None

        m_src_raw, src_hash = src_parsed
        m_tgt_raw, tgt_hash = tgt_parsed
        sf1 = float(getattr(src_prof, "f1_median_hz", 500.0))
        sf2 = float(getattr(src_prof, "f2_median_hz", 1750.0))
        sf3 = float(getattr(src_prof, "f3_median_hz", 2900.0))
        tf1 = float(getattr(tgt_prof, "f1_median_hz", 500.0))
        tf2 = float(getattr(tgt_prof, "f2_median_hz", 1750.0))
        tf3 = float(getattr(tgt_prof, "f3_median_hz", 2900.0))
        key = (
            src_hash,
            tgt_hash,
            cfg.cache_key(),
            round(sf1, 1),
            round(sf2, 1),
            round(sf3, 1),
            round(tf1, 1),
            round(tf2, 1),
            round(tf3, 1),
        )
        hit = _GMM_OT_CACHE.get(key)
        if hit is not None:
            _GMM_OT_CACHE.move_to_end(key)
            return hit

        anchors = _get_anchors(cfg.n_states)
        src_env_raw = normalize_env_shared_band(mel_dct_to_log_env(m_src_raw, n_bins=N_BINS, sr=SR), _FREQS)
        tgt_env_raw = normalize_env_shared_band(mel_dct_to_log_env(m_tgt_raw, n_bins=N_BINS, sr=SR), _FREQS)

        # Canonical 4D coordinates in each speaker's native formant space
        raw_c_s = compute_canonical_voiced_coords(src_env_raw, _FREQS, sf1, sf2, sf3)
        raw_c_t = compute_canonical_voiced_coords(tgt_env_raw, _FREQS, tf1, tf2, tf3)
        src_c_mean = np.mean(raw_c_s, axis=0)
        src_c_std = np.maximum(np.std(raw_c_s, axis=0), 0.08)
        tgt_c_mean = np.mean(raw_c_t, axis=0)
        tgt_c_std = np.maximum(np.std(raw_c_t, axis=0), 0.08)
        z_s = np.nan_to_num((raw_c_s - src_c_mean[None, :]) / src_c_std[None, :], nan=0.0, posinf=4.0, neginf=-4.0)
        z_t = np.nan_to_num((raw_c_t - tgt_c_mean[None, :]) / tgt_c_std[None, :], nan=0.0, posinf=4.0, neginf=-4.0)
        w_s = _anchor_weights(z_s, anchors, tau=cfg.anchor_tau)
        w_t = _anchor_weights(z_t, anchors, tau=cfg.anchor_tau)

        # 3-formant VTLN warp on source pool (matching _get_mel_coral_ot_mats)
        alpha_raw, _ = estimate_clone_vtln(src_prof, tgt_prof)
        knots_3f = _build_3formant_knots(src_prof, tgt_prof, alpha_raw, float(cfg.vtln_warp_strength), sr=SR)
        vtln_applied = knots_3f is not None
        if knots_3f is not None:
            src_env_warped = _warp_log_env_3formant(src_env_raw, knots_3f[0], knots_3f[1], sr=SR, n_fft=N_FFT)
            m_src_warped = log_env_to_mel_dct(src_env_warped, n_dim=48, sr=SR)
        else:
            m_src_warped = m_src_raw

        d0, d1 = int(cfg.d0), int(cfg.d1)
        x_s = m_src_warped[:, d0:d1]
        x_t = m_tgt_raw[:, d0:d1]

        ms_global, _, ms_states, cs_states, s_counts = _fit_state_stats(x_s, w_s, cfg.state_shrink_c)
        mt_global, _, mt_states, ct_states, t_counts = _fit_state_stats(x_t, w_t, cfg.state_shrink_c)

        i_mid0 = int(cfg.band_lo_end) - d0
        i_mid1 = int(cfg.band_mid_end) - d0
        i_hi1 = d1 - d0
        k_states = len(anchors)
        w_mid_states = np.empty((k_states, i_mid1 - i_mid0, i_mid1 - i_mid0), dtype=np.float64)
        w_hi_states = np.empty((k_states, i_hi1 - i_mid1, i_hi1 - i_mid1), dtype=np.float64)
        for k in range(k_states):
            w_mid_states[k] = _coral_rel_from_covs(
                cs_states[k, i_mid0:i_mid1, i_mid0:i_mid1],
                ct_states[k, i_mid0:i_mid1, i_mid0:i_mid1],
                reg_rel=cfg.reg_rel_mid,
            )
            w_hi_states[k] = _coral_rel_from_covs(
                cs_states[k, i_mid1:i_hi1, i_mid1:i_hi1],
                ct_states[k, i_mid1:i_hi1, i_mid1:i_hi1],
                reg_rel=cfg.reg_rel_hi,
            )

        model = GMMOTModel(
            n_states=k_states,
            anchors=anchors,
            src_env_mean=np.mean(src_env_raw, axis=0),
            tgt_env_mean=np.mean(tgt_env_raw, axis=0),
            src_c_mean=src_c_mean,
            src_c_std=src_c_std,
            tgt_c_mean=tgt_c_mean,
            tgt_c_std=tgt_c_std,
            ms_global=ms_global,
            mt_global=mt_global,
            ms_states=ms_states,
            mt_states=mt_states,
            w_mid_states=w_mid_states,
            w_hi_states=w_hi_states,
            src_state_counts=s_counts,
            tgt_state_counts=t_counts,
            vtln_applied=vtln_applied,
        )
        _GMM_OT_CACHE[key] = model
        while len(_GMM_OT_CACHE) > _MAX_CACHE_SIZE:
            _GMM_OT_CACHE.popitem(last=False)
        return model

    def _manner_lo_params(self, manners_v: list[str]) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        alpha_map = {
            "vowel": float(cfg.alpha_lo_vowel),
            "glide": float(cfg.alpha_lo_glide),
            "nasal": float(cfg.alpha_lo_nasal),
            "voiced_obstruent": float(cfg.alpha_lo_obstruent),
            "unknown": float(cfg.alpha_lo_unknown),
        }
        cap_map = {
            "vowel": float(cfg.cap_lo_l2_vowel),
            "glide": float(cfg.cap_lo_l2_glide),
            "nasal": float(cfg.cap_lo_l2_nasal),
            "voiced_obstruent": float(cfg.cap_lo_l2_obstruent),
            "unknown": float(cfg.cap_lo_l2_unknown),
        }
        alphas = np.array([alpha_map.get(m, cfg.alpha_lo_unknown) for m in manners_v], dtype=np.float64)
        caps = np.array([cap_map.get(m, cfg.cap_lo_l2_unknown) for m in manners_v], dtype=np.float64)
        return alphas, caps

    def apply(
        self,
        ctrl: LarynxControl,
        src_prof: VoiceCloneProfile,
        tgt_prof: VoiceCloneProfile,
        *,
        events: Sequence[PhoneEvent] | None = None,
        strength: float = 0.90,
        mean_aligned_already: bool | None = None,
        frames_in_target_space: bool | None = None,
    ) -> tuple[LarynxControl, bool]:
        """Transform voiced frames via state-conditioned articulatory GMM-OT."""
        cfg = self.cfg
        s_eff = float(np.clip(float(strength), 0.0, 1.0))
        if not math.isfinite(s_eff) or s_eff <= max(0.0, float(cfg.min_strength)):
            return ctrl, False

        vm = np.asarray(ctrl.voiced, dtype=bool) & (np.asarray(ctrl.f0_hz, dtype=np.float64) > 40.0)
        v_idx = np.flatnonzero(vm)
        if len(v_idx) < int(cfg.min_voiced_frames):
            return ctrl, False

        model = self.fit(src_prof, tgt_prof)
        if model is None:
            return ctrl, False

        mean_aligned = bool(cfg.mean_aligned_already if mean_aligned_already is None else mean_aligned_already)
        in_tgt_space = bool(
            (mean_aligned if frames_in_target_space is None else frames_in_target_space)
        )

        out = ctrl.copy()
        v_in = out.log_env[v_idx]
        if not np.all(np.isfinite(v_in)):
            return ctrl, False

        pre_pwr = np.sum(np.exp(2.0 * v_in), axis=1)
        q_norm = v_in - np.mean(v_in[:, _M_NORM_CB], axis=1, keepdims=True)
        m_q_all = log_env_to_mel_dct(q_norm, n_dim=48, sr=SR)
        d0, d1 = int(cfg.d0), int(cfg.d1)
        m_in = m_q_all[:, d0:d1]

        # Canonical soft state weights (corpus-mean stabilized so short utterances stay accurate)
        v_norm = normalize_env_shared_band(v_in, _FREQS)
        if in_tgt_space:
            f1 = float(getattr(tgt_prof, "f1_median_hz", 500.0))
            f2 = float(getattr(tgt_prof, "f2_median_hz", 1750.0))
            f3 = float(getattr(tgt_prof, "f3_median_hz", 2900.0))
            ref_env_mean = model.tgt_env_mean
            c_mean, c_std = model.tgt_c_mean, model.tgt_c_std
        else:
            f1 = float(getattr(src_prof, "f1_median_hz", 500.0))
            f2 = float(getattr(src_prof, "f2_median_hz", 1750.0))
            f3 = float(getattr(src_prof, "f3_median_hz", 2900.0))
            ref_env_mean = model.src_env_mean
            c_mean, c_std = model.src_c_mean, model.src_c_std

        beta = 0.72 if len(v_norm) < 32 else 0.55
        n_rep = max(1, int(round(beta / (1.0 - beta) * len(v_norm))))
        v_aug = np.vstack([v_norm, np.repeat(ref_env_mean[None, :], n_rep, axis=0)])
        raw_c = compute_canonical_voiced_coords(v_aug, _FREQS, f1, f2, f3)[: len(v_norm)]
        z_v = np.clip((raw_c - c_mean[None, :]) / c_std[None, :], -5.0, 5.0)
        z_v = np.nan_to_num(z_v, nan=0.0, posinf=4.0, neginf=-4.0)
        w_v = _anchor_weights(z_v, model.anchors, tau=cfg.anchor_tau)  # (N_v, K)

        if mean_aligned:
            ms_full = model.mt_global[None, :] + (model.ms_states - model.ms_global[None, :])
        else:
            ms_full = model.ms_states
        mt_eff = model.mt_states
        sm_a = float(np.clip(float(cfg.state_mean_alpha), 0.0, 1.0))
        ms_eff = sm_a * ms_full + (1.0 - sm_a) * mt_eff

        i_mid0 = int(cfg.band_lo_end) - d0
        i_mid1 = int(cfg.band_mid_end) - d0
        i_hi1 = d1 - d0
        lo_s = max(0, min(i_mid0, int(cfg.lo_start) - d0))

        # 1. Mel[1..7]: gentle state-aware shift with strict manner-dependent displacement cap
        frame_manners = _map_events_to_manners(events, len(ctrl.voiced))
        manners_v = [frame_manners[i] for i in v_idx]
        alpha_lo_v, cap_lo_v = self._manner_lo_params(manners_v)
        d_lo_state = mt_eff[:, lo_s:i_mid0] - ms_eff[:, lo_s:i_mid0]
        d_lo_raw = w_v @ d_lo_state
        d_lo = np.zeros((len(v_idx), i_mid0), dtype=np.float64)
        d_lo[:, lo_s:i_mid0] = (alpha_lo_v * s_eff)[:, None] * d_lo_raw
        lo_norms = np.linalg.norm(d_lo, axis=1)
        over = lo_norms > cap_lo_v
        if np.any(over):
            d_lo[over] *= (cap_lo_v[over] / np.maximum(lo_norms[over], 1e-12))[:, None]

        # 2. Mel[8..23]: full state-conditioned CORAL-OT speaker identity core (manner-gated for consonants)
        mid_scale_map = {
            "vowel": 1.0,
            "glide": float(cfg.manner_mid_scale_glide),
            "nasal": float(cfg.manner_mid_scale_nasal),
            "voiced_obstruent": float(cfg.manner_mid_scale_obstruent),
            "unknown": float(cfg.manner_mid_scale_glide),
        }
        m_scale_v = np.array([mid_scale_map.get(m, 1.0) for m in manners_v], dtype=np.float64)[:, None]

        m_mid = m_in[:, i_mid0:i_mid1]                              # (N_v, 16)
        centered_mid = m_mid[:, None, :] - ms_eff[None, :, i_mid0:i_mid1]  # (N_v, K, 16)
        mapped_mid_k = mt_eff[None, :, i_mid0:i_mid1] + np.einsum("nki,kij->nkj", centered_mid, model.w_mid_states)
        m_mid_ot = np.sum(w_v[:, :, None] * mapped_mid_k, axis=1)
        d_mid = (float(cfg.alpha_mid) * s_eff) * m_scale_v * (m_mid_ot - m_mid)

        # 3. Mel[24..42]: damped state-conditioned CORAL-OT alignment
        m_hi = m_in[:, i_mid1:i_hi1]                                # (N_v, 19)
        centered_hi = m_hi[:, None, :] - ms_eff[None, :, i_mid1:i_hi1]     # (N_v, K, 19)
        mapped_hi_k = mt_eff[None, :, i_mid1:i_hi1] + np.einsum("nki,kij->nkj", centered_hi, model.w_hi_states)
        m_hi_ot = np.sum(w_v[:, :, None] * mapped_hi_k, axis=1)
        d_hi = (float(cfg.alpha_hi) * s_eff) * m_scale_v * (m_hi_ot - m_hi)

        # Reconstruct envelope delta with exact Mel[1..7] vs Mel[8..42] decoupling and _LO_BP guardrail
        b_lo_t, g_lo_inv = _mel_lo_bp_proj(n_bins=N_BINS, sr=SR)
        clip_lim = float(cfg.corr_env_clip)

        d_mel_hi = np.zeros_like(m_q_all)
        d_mel_hi[:, d0 + i_mid0 : d0 + i_mid1] = d_mid
        d_mel_hi[:, d0 + i_mid1 : d1] = d_hi
        corr_hi = np.clip(mel_dct_to_log_env(d_mel_hi, n_bins=N_BINS, sr=SR), -clip_lim, clip_lim) * _LO_BP[None, :]
        # Orthogonalize Mel[8..42] correction against Mel[1..7] so _LO_BP tapering never leaks into F1-F2
        leak_lo = log_env_to_mel_dct(corr_hi, n_dim=48, sr=SR)[:, 1:8]
        corr_hi = corr_hi - (leak_lo @ g_lo_inv) @ b_lo_t

        d_mel_lo = np.zeros_like(m_q_all)
        d_mel_lo[:, d0 : d0 + i_mid0] = d_lo
        corr_lo = mel_dct_to_log_env(d_mel_lo, n_bins=N_BINS, sr=SR) * _LO_BP[None, :]
        corr_env = np.clip(corr_hi + corr_lo, -clip_lim, clip_lim)

        # Enforce strict manner-dependent Mel[1..7] displacement cap in closed form (preserving _LO_BP)
        for _ in range(2):
            realized_lo = log_env_to_mel_dct(corr_env, n_dim=48, sr=SR)[:, 1:8]
            realized_norms = np.linalg.norm(realized_lo, axis=1)
            breach = realized_norms > (cap_lo_v - 1e-6)
            if not np.any(breach):
                break
            scale_b = (cap_lo_v[breach] * 0.995) / np.maximum(realized_norms[breach], 1e-12)
            excess_lo = realized_lo[breach] * (1.0 - scale_b)[:, None]
            corr_env[breach] = corr_env[breach] - (excess_lo @ g_lo_inv) @ b_lo_t

        recon_v = v_in + corr_env
        post_pwr = np.sum(np.exp(2.0 * recon_v), axis=1)
        recon_v += (0.5 * np.log(np.maximum(pre_pwr, 1e-18) / np.maximum(post_pwr, 1e-18)))[:, None]
        recon_v = np.nan_to_num(recon_v, nan=0.0, posinf=5.0, neginf=-16.0)
        out.log_env[v_idx] = np.clip(recon_v, -16.0, 5.0)
        return out, True


def apply_articulatory_gmm_ot(
    ctrl: LarynxControl,
    src_prof: VoiceCloneProfile,
    tgt_prof: VoiceCloneProfile,
    *,
    events: Sequence[PhoneEvent] | None = None,
    strength: float = 0.90,
    cfg: GMMOTConfig | None = None,
    mean_aligned_already: bool | None = None,
    frames_in_target_space: bool | None = None,
) -> tuple[LarynxControl, bool]:
    """Convenience functional entry point for `ArticulatoryGMMOT`."""
    return ArticulatoryGMMOT(cfg).apply(
        ctrl,
        src_prof,
        tgt_prof,
        events=events,
        strength=strength,
        mean_aligned_already=mean_aligned_already,
        frames_in_target_space=frames_in_target_space,
    )
