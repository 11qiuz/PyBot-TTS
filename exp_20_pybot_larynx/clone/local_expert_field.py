"""M12 Piecewise Articulatory Local-Linear Timbre Experts with KNN Contrastive Residual (0.0 MB ML).

Pure NumPy closed-form regularized normal-equation mixture of experts for 200+ speaker
ZH+EN timbre & articulation scaling:
- K configurable (default K=24, supporting 16/24/32) articulatory x acoustic local experts:
  5 canonical voiced macro-classes (`V_FRONT_HI`, `V_BACK_LO`, `GLIDE_LIQ`, `NASAL`,
  `VOICED_OBST`) subdivided by standardized acoustic k-means sub-centers.
- Each expert solves its own weighted regularized normal equation centered on a shared
  global ridge fallback (`(F^T W_k F + (ridge + shrink) I) dB_k = F^T W_k (Y - F B_global)`),
  so sparse clusters shrink smoothly toward the global model without overfitting.
- Rich local & coarticulatory features: `z[:, :16]`, +-15/35 ms slopes & curvatures,
  relative `log_F0` and `Mel[0]`, current manner & phase, prev/next PhoneEvent manner,
  and deterministic fixed-seed Random Fourier Features (RFF).
- Same-register KNN contrastive speaker residual (`k_donors` in 12..16 with optional
  register F0 matching) unlocking joint `Mel[1..7]` (manner-dependent clarity caps)
  and `Mel[8..23]` (identity core) prediction at `< 0.02 RTF`.
- Strict `allow_pickle=False` `.npz` archive persistence with cached `load_default_timbre_expert()`.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from exp_20_pybot_larynx.clone.paired_timbre_model import (
    KEY_DIMS,
    Enrollment,
    SpeakerDescriptor,
    TrainingUtterance,
    _fit_centers,
    _mask,
    _matrix,
    _pool,
)
from exp_20_pybot_larynx.clone.scaled_timbre_field import (
    N_SHAPE_DIMS,
    ScaledTrainingUtterance,
    _relative_log_f0,
    _relative_mel0,
)
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent, lookup_ipa_info

MANNER_FRONT_VOWEL = 0
MANNER_BACK_VOWEL = 1
MANNER_GLIDE_LIQ = 2
MANNER_NASAL = 3
MANNER_VOICED_OBST = 4
N_ART_CLASSES = 5
N_CONTEXT_CLASSES = 6  # 0..4 plus 5=SIL/pause/edge
Z_LOCAL_DIMS = 16


@dataclass(frozen=True)
class LocalExpertConfig:
    """Configuration for M12 `PiecewiseTimbreExperts` fitting and inference."""

    n_experts: int = 24
    ridge: float = 0.25
    global_ridge: float = 0.22
    expert_shrink_tau: float = 0.015
    manner_gate_weight: float = 0.88
    gate_temperature: float = 0.85
    rff_dim: int = 48
    rff_sigma: float = 1.6
    rff_seed: int = 202612
    state_prior_c: float = 20.0
    k_donors: int = 12
    knn_metric: str = "cosine"
    knn_tau: float = 0.18
    register_f0_weight: float = 1.25
    donor_contrast_weight: float = 0.78
    gain_lo: float = 0.35
    gain_mid: float = 0.82
    gain_hi: float = 0.35
    cap_lo_l2_vowel: float = 0.42
    cap_lo_inf_vowel: float = 0.28
    cap_lo_l2_glide: float = 0.26
    cap_lo_inf_glide: float = 0.18
    cap_lo_l2_nasal: float = 0.20
    cap_lo_inf_nasal: float = 0.14
    cap_lo_l2_obst: float = 0.14
    cap_lo_inf_obst: float = 0.10
    cap_lo_l2_unknown: float = 0.16
    cap_lo_inf_unknown: float = 0.11
    cap_mid_inf: float = 2.60
    cap_hi_inf: float = 1.50
    apply_hi_band: bool = True
    pack_dtype: str = "float32"  # "float64", "float32", or "float16"


DEFAULT_LOCAL_EXPERT_CONFIG = LocalExpertConfig()


def _allocate_experts_per_class(n_experts: int) -> np.ndarray:
    """Allocate `n_experts` across the 5 voiced articulatory macro-classes."""
    k = max(1, int(n_experts))
    if k < N_ART_CLASSES:
        out = np.zeros(N_ART_CLASSES, dtype=np.int64)
        out[:k] = 1
        return out
    priors = np.array([0.25, 0.33, 0.17, 0.13, 0.12], dtype=np.float64)
    counts = np.ones(N_ART_CLASSES, dtype=np.int64)
    rem = k - N_ART_CLASSES
    extra = np.floor(priors * rem).astype(np.int64)
    counts += extra
    leftover = rem - int(np.sum(extra))
    if leftover > 0:
        frac = priors * rem - extra
        order = np.argsort(-frac, kind="mergesort")
        for i in order[:leftover]:
            counts[i] += 1
    return counts


def _classify_event_macro(ev: PhoneEvent) -> int:
    """Map one `PhoneEvent` to macro-manner index `0..4`, or `5` for pause/silence."""
    if getattr(ev, "is_pause", False):
        return 5
    ipa_raw = getattr(ev, "ipa", None) or getattr(ev, "allophone", None)
    info = lookup_ipa_info(ipa_raw)
    if info.art_class == 1:
        return MANNER_FRONT_VOWEL
    if info.art_class == 2:
        return MANNER_BACK_VOWEL
    if info.art_class == 3 or info.manner in ("glide", "liquid", "tap"):
        return MANNER_GLIDE_LIQ
    if info.art_class == 4 or info.manner == "nasal":
        return MANNER_NASAL
    if info.manner in ("vowel", "diphthong") or bool(getattr(ev, "is_vowel", False)):
        return MANNER_BACK_VOWEL
    return MANNER_VOICED_OBST


def _extract_context_features(
    events: Sequence[PhoneEvent] | None,
    n_fr: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(cur_class[n_fr], static_ctx[n_fr, 16], manner_kind[n_fr])`.

    `static_ctx` columns:
      0..4: current macro-manner one-hot (0..4)
      5:    centered intra-phone phase in [-0.5, +0.5]
      6..10: prev macro-manner (`0..4`; all-zero when SIL/edge, col 10 encodes SIL? No, use 5-hot cur/prev/next + phase)
    Actually packs `[cur_5(5), phase(1), prev_5_or_sil(5), next_5_or_sil(5)]` -> 16 columns.
    """
    cur_cls = np.full(n_fr, -1, dtype=np.int32)
    ctx = np.zeros((n_fr, 16), dtype=np.float64)
    if not events or n_fr <= 0:
        return cur_cls, ctx, cur_cls

    ev_classes = [_classify_event_macro(ev) for ev in events]
    n_ev = len(events)
    for idx, ev in enumerate(events):
        c = ev_classes[idx]
        if c == 5:
            continue
        ra = max(0, min(n_fr, int(getattr(ev, "start_fr", 0))))
        rb = max(ra, min(n_fr, int(getattr(ev, "end_fr", 0))))
        if rb <= ra:
            continue
        prev_c = ev_classes[idx - 1] if idx > 0 else 5
        next_c = ev_classes[idx + 1] if (idx + 1) < n_ev else 5

        cur_cls[ra:rb] = c
        ctx[ra:rb, :16] = 0.0
        ctx[ra:rb, c] = 1.0
        if rb - ra > 1:
            span = float(rb - ra - 1)
            ctx[ra:rb, 5] = (np.arange(rb - ra, dtype=np.float64) / span) - 0.5
        if 0 <= prev_c < 5:
            ctx[ra:rb, 6 + prev_c] = 1.0
        if 0 <= next_c < 5:
            ctx[ra:rb, 11 + next_c] = 1.0
    return cur_cls, ctx, cur_cls


def _cast_dtype(pack_dtype: str) -> np.dtype[Any]:
    p = str(pack_dtype or "float32").strip().lower()
    if p == "float16":
        return np.dtype(np.float16)
    if p == "float32":
        return np.dtype(np.float32)
    if p == "float64":
        return np.dtype(np.float64)
    raise ValueError(f"Unsupported pack_dtype={pack_dtype!r}; expected 'float64', 'float32', or 'float16'.")


@dataclass
class PiecewiseTimbreExperts:
    """Closed-form mixture of K articulatory/acoustic local-linear ridge experts."""

    cfg: LocalExpertConfig
    scale_floor: np.ndarray                         # (47,)
    centers: np.ndarray                             # (K, KEY_DIMS)
    expert_manner: np.ndarray                       # (K,) int32 macro-manner id
    temperature: float
    prior_states: np.ndarray                        # (K, 47)
    rff_omega: np.ndarray                           # (rff_dim, KEY_DIMS + 1)
    rff_bias: np.ndarray                            # (rff_dim,)
    global_coef: np.ndarray                         # (n_feat, 47)
    global_anchor: np.ndarray                       # (47,)
    expert_coef: np.ndarray                         # (K, n_feat, 47)  (stored as delta_B or full B)
    expert_anchor: np.ndarray                       # (K, 47)
    expert_mass: np.ndarray                         # (K,) training frame counts
    donor_ids: tuple[str, ...]
    donor_descriptors: tuple[SpeakerDescriptor, ...]
    donor_f0_meds: np.ndarray                       # (n_donors,) float64

    def _acoustic_membership(self, z: np.ndarray) -> np.ndarray:
        keys = np.clip(z[:, :KEY_DIMS], -3.5, 3.5)
        c = self.centers
        c_norm2 = getattr(self, "_c_norm2_cache", None)
        if c_norm2 is None or len(c_norm2) != len(c):
            c_norm2 = np.sum(c * c, axis=1)
            self._c_norm2_cache = c_norm2
        d = np.sum(keys * keys, axis=1, keepdims=True) + c_norm2 - 2.0 * (keys @ c.T)
        dist = np.maximum(d / float(KEY_DIMS), 0.0)
        tau = max(1e-4, float(self.temperature) * float(self.cfg.gate_temperature))
        logits = -(dist - np.min(dist, axis=1, keepdims=True)) / tau
        w = np.exp(logits)
        return w / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-12)

    def _expert_weights(
        self,
        z: np.ndarray,
        cur_cls: np.ndarray | None = None,
        *,
        precomputed_class_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute soft expert blend `(T, K)` combining articulatory manner + acoustic proximity."""
        w_ac = self._acoustic_membership(z)
        if cur_cls is None or len(self.centers) < N_ART_CLASSES:
            return w_ac
        alpha = float(np.clip(self.cfg.manner_gate_weight, 0.0, 1.0))
        if alpha <= 1e-6:
            return w_ac

        if precomputed_class_mask is not None:
            m_sub = precomputed_class_mask * w_ac
            m_sum = np.sum(m_sub, axis=1, keepdims=True)
            valid = m_sum[:, 0] > 1e-12
            if not np.any(valid):
                return w_ac
            out = w_ac.copy()
            w_same = m_sub[valid] / m_sum[valid]
            out[valid] = alpha * w_same + (1.0 - alpha) * w_ac[valid]
            return out

        known = (cur_cls >= 0) & (cur_cls < N_ART_CLASSES)
        if not np.any(known):
            return w_ac
        out = w_ac.copy()
        class_mask = (self.expert_manner[None, :] == np.arange(N_ART_CLASSES)[:, None]).astype(np.float64)
        k_idx = np.flatnonzero(known)
        m_sub = class_mask[cur_cls[k_idx]] * w_ac[k_idx]
        m_sum = np.sum(m_sub, axis=1, keepdims=True)
        valid_m = m_sum[:, 0] > 1e-12
        if np.any(valid_m):
            v_rows = k_idx[valid_m]
            w_same = m_sub[valid_m] / np.maximum(m_sum[valid_m], 1e-12)
            out[v_rows] = alpha * w_same + (1.0 - alpha) * w_ac[v_rows]
        return out

    def describe(self, enrollment: Enrollment, *, f0_med_hz: float = 0.0) -> SpeakerDescriptor:
        """Compute `SpeakerDescriptor` over `K` expert states from unlabeled voiced `Mel-DCT[*, 48]`."""
        _ = f0_med_hz
        rows = _pool(enrollment)
        mean = np.mean(rows, axis=0)
        scale = np.maximum(np.std(rows, axis=0), self.scale_floor)
        z = (rows - mean[None, :]) / scale[None, :]
        w = self._acoustic_membership(z)
        mass = np.sum(w, axis=0)[:, None]
        c_prior = float(self.cfg.state_prior_c)
        means = (w.T @ z + c_prior * self.prior_states) / (mass + c_prior)
        return SpeakerDescriptor(
            mean=np.nan_to_num(mean, nan=0.0),
            scale=np.nan_to_num(scale, nan=1.0),
            state_means=np.nan_to_num(means, nan=0.0),
        )

    def _descriptor_signature(self, desc: SpeakerDescriptor) -> np.ndarray:
        n_exp = max(1, len(self.centers))
        m_norm = desc.mean / np.maximum(self.scale_floor, 1e-5)
        s_log = np.log(np.maximum(desc.scale, 1e-4))
        st_flat = np.asarray(desc.state_means, dtype=np.float64).ravel() / math.sqrt(float(n_exp))
        return np.nan_to_num(np.concatenate([m_norm, s_log, st_flat]), nan=0.0, posinf=0.0, neginf=0.0)

    def _prepare_utterance_invariants(
        self,
        baseline: np.ndarray,
        mask: np.ndarray,
        *,
        f0_hz: np.ndarray | None = None,
        events: Sequence[PhoneEvent] | None = None,
    ) -> dict[str, Any]:
        """Precompute utterance-level features independent of target/donor descriptor (1x per call)."""
        n_fr = len(baseline)
        idx = np.arange(n_fr)
        l15 = np.maximum(idx - 3, 0)
        r15 = np.minimum(idx + 3, max(0, n_fr - 1))
        l35 = np.maximum(idx - 7, 0)
        r35 = np.minimum(idx + 7, max(0, n_fr - 1))

        rel_m0 = _relative_mel0(baseline[:, 0], mask)
        rel_f0 = _relative_log_f0(f0_hz, mask, n_fr)
        cur_cls, ctx_feats, _ = _extract_context_features(events, n_fr)
        good_idx = np.flatnonzero(mask)
        n_v = len(good_idx)
        cur_cls_g = cur_cls[good_idx]
        class_mask_g = None
        if len(self.centers) >= N_ART_CLASSES:
            known_g = (cur_cls_g >= 0) & (cur_cls_g < N_ART_CLASSES)
            if np.any(known_g):
                class_lut = (self.expert_manner[None, :] == np.arange(N_ART_CLASSES)[:, None]).astype(np.float64)
                class_mask_g = np.zeros((n_v, len(self.centers)), dtype=np.float64)
                class_mask_g[known_g] = class_lut[cur_cls_g[known_g]]

        rff_dim = len(self.rff_omega)
        n_feat = 1 + Z_LOCAL_DIMS + 4 * KEY_DIMS + 2 + 16 + rff_dim
        f_buf = np.empty((n_v, n_feat), dtype=np.float32)
        f_buf[:, 0] = 1.0
        rel_m0_g = rel_m0[good_idx]
        rel_f0_g = rel_f0[good_idx]
        f_buf[:, 49] = rel_m0_g.astype(np.float32)
        f_buf[:, 50] = rel_f0_g.astype(np.float32)
        f_buf[:, 51:67] = ctx_feats[good_idx].astype(np.float32)
        rff_bias_term = (
            (rel_f0_g[:, None] * self.rff_omega[:, -1][None, :] + self.rff_bias[None, :]).astype(np.float32)
            if rff_dim > 0
            else None
        )
        return {
            "n_fr": n_fr,
            "n_v": n_v,
            "base_sub_f32": np.ascontiguousarray(baseline[:, 1 : 1 + Z_LOCAL_DIMS], dtype=np.float32),
            "base_good_f32": np.ascontiguousarray(baseline[good_idx, 1:], dtype=np.float32),
            "base_good": np.ascontiguousarray(baseline[good_idx, 1:], dtype=np.float64),
            "good_idx": good_idx,
            "l15_g": l15[good_idx],
            "r15_g": r15[good_idx],
            "l35_g": l35[good_idx],
            "r35_g": r35[good_idx],
            "rel_m0_g": rel_m0_g,
            "rel_f0_g": rel_f0_g,
            "cur_cls": cur_cls,
            "cur_cls_g": cur_cls_g,
            "class_mask_g": class_mask_g,
            "class_mask_g_f32": np.ascontiguousarray(class_mask_g, dtype=np.float32) if class_mask_g is not None else None,
            "ctx_feats_g": ctx_feats[good_idx],
            "ones_g": np.ones(n_v, dtype=np.float64),
            "f_buf_f32": f_buf,
            "rff_bias_term": rff_bias_term,
            "rff_scale": math.sqrt(2.0 / float(rff_dim)) if rff_dim > 0 else 0.0,
        }

    def _features_from_invariants(
        self,
        baseline: np.ndarray,
        descriptor: SpeakerDescriptor,
        inv: dict[str, Any],
        mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build `(feats[good], weights[good], anchor[good])` in float64 for training."""
        good_idx = inv["good_idx"]
        z = (baseline[:, 1:] - descriptor.mean[None, :]) / np.maximum(descriptor.scale[None, :], 1e-5)
        z = np.clip(np.nan_to_num(z, nan=0.0, posinf=4.0, neginf=-4.0), -4.0, 4.0)
        z_g = z[good_idx]
        w_good = self._expert_weights(z_g, inv["cur_cls_g"], precomputed_class_mask=inv["class_mask_g"])

        zk_local = z_g[:, :Z_LOCAL_DIMS]
        zk_key = z[:, :KEY_DIMS]
        l15_v = zk_key[inv["l15_g"]]
        r15_v = zk_key[inv["r15_g"]]
        l35_v = zk_key[inv["l35_g"]]
        r35_v = zk_key[inv["r35_g"]]
        zk_g = zk_key[good_idx]

        slope_15 = 0.5 * (r15_v - l15_v)
        curv_15 = 0.5 * (r15_v + l15_v) - zk_g
        slope_35 = 0.5 * (r35_v - l35_v)
        curv_35 = 0.5 * (r35_v + l35_v) - zk_g

        rel_m0 = inv["rel_m0_g"]
        rel_f0 = inv["rel_f0_g"]
        ctx = inv["ctx_feats_g"]
        ones = inv["ones_g"]

        if len(self.rff_omega) > 0:
            rff_in = np.column_stack((zk_g, rel_f0))
            proj = rff_in @ self.rff_omega.T + self.rff_bias[None, :]
            rff = math.sqrt(2.0 / float(len(self.rff_omega))) * np.cos(proj)
            feats = np.column_stack(
                (ones, zk_local, slope_15, curv_15, slope_35, curv_35, rel_m0, rel_f0, ctx, rff)
            )
        else:
            feats = np.column_stack(
                (ones, zk_local, slope_15, curv_15, slope_35, curv_35, rel_m0, rel_f0, ctx)
            )

        anchor = w_good @ descriptor.state_means - z_g
        return np.nan_to_num(feats, nan=0.0), w_good, np.nan_to_num(anchor, nan=0.0)

    def _expert_weights_f32(
        self,
        zk_g: np.ndarray,
        class_mask_g_f32: np.ndarray | None,
    ) -> np.ndarray:
        """Pure-float32 expert weights `(N_v, K)` for fast zero-float64 inference."""
        c_f32 = getattr(self, "_centers_t_f32", None)
        c_norm2 = getattr(self, "_c_norm2_f32", None)
        if c_f32 is None or c_f32.shape[1] != len(self.centers):
            c_f32 = np.ascontiguousarray(self.centers.T, dtype=np.float32)
            c_norm2 = np.ascontiguousarray(np.sum(self.centers * self.centers, axis=1), dtype=np.float32)
            self._centers_t_f32 = c_f32
            self._c_norm2_f32 = c_norm2

        keys = np.clip(zk_g, np.float32(-3.5), np.float32(3.5))
        d = np.einsum("ij,ij->i", keys, keys)[:, None] + c_norm2 - np.float32(2.0) * (keys @ c_f32)
        np.maximum(d, np.float32(0.0), out=d)
        inv_denom = np.float32(-1.0 / (float(KEY_DIMS) * max(1e-4, float(self.temperature) * float(self.cfg.gate_temperature))))
        d *= inv_denom
        d -= np.max(d, axis=1, keepdims=True)
        w_ac = np.exp(d, out=d)
        w_ac /= np.maximum(np.sum(w_ac, axis=1, keepdims=True), np.float32(1e-12))

        if class_mask_g_f32 is None or len(self.centers) < N_ART_CLASSES:
            return w_ac
        alpha = float(np.clip(self.cfg.manner_gate_weight, 0.0, 1.0))
        if alpha <= 1e-6:
            return w_ac
        m_sub = class_mask_g_f32 * w_ac
        m_sum = np.sum(m_sub, axis=1, keepdims=True)
        valid = m_sum[:, 0] > np.float32(1e-12)
        if not np.any(valid):
            return w_ac
        out = w_ac.copy()
        w_same = m_sub[valid] / m_sum[valid]
        out[valid] = np.float32(alpha) * w_same + np.float32(1.0 - alpha) * w_ac[valid]
        return out

    def _fill_row_f32(
        self,
        descriptor: SpeakerDescriptor,
        inv: dict[str, Any],
        f_out: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fill pre-initialized `(N_v, n_feat)` slice `f_out` in-place; return `(w32, anchor_f32)`."""
        good_idx = inv["good_idx"]
        inv_scale = (1.0 / np.maximum(descriptor.scale, 1e-5)).astype(np.float32)
        mean_f32 = descriptor.mean.astype(np.float32)
        z_sub = (inv["base_sub_f32"] - mean_f32[:Z_LOCAL_DIMS]) * inv_scale[:Z_LOCAL_DIMS]
        np.clip(z_sub, np.float32(-4.0), np.float32(4.0), out=z_sub)

        z_key = z_sub[:, :KEY_DIMS]
        zk_g = z_key[good_idx]
        l15_v = z_key[inv["l15_g"]]
        r15_v = z_key[inv["r15_g"]]
        l35_v = z_key[inv["l35_g"]]
        r35_v = z_key[inv["r35_g"]]

        f_out[:, 1:17] = z_sub[good_idx]
        f_out[:, 17:25] = np.float32(0.5) * (r15_v - l15_v)
        f_out[:, 25:33] = np.float32(0.5) * (r15_v + l15_v) - zk_g
        f_out[:, 33:41] = np.float32(0.5) * (r35_v - l35_v)
        f_out[:, 41:49] = np.float32(0.5) * (r35_v + l35_v) - zk_g

        rff_bias_term = inv["rff_bias_term"]
        if rff_bias_term is not None:
            omega_k = getattr(self, "_omega_key_f32", None)
            if omega_k is None or omega_k.shape[1] != len(self.rff_omega):
                omega_k = np.ascontiguousarray(self.rff_omega[:, :KEY_DIMS].T, dtype=np.float32)
                self._omega_key_f32 = omega_k
            rff_view = f_out[:, 67:]
            np.matmul(zk_g, omega_k, out=rff_view)
            rff_view += rff_bias_term
            np.cos(rff_view, out=rff_view)
            rff_view *= np.float32(inv["rff_scale"])

        w32 = self._expert_weights_f32(zk_g, inv["class_mask_g_f32"])
        z_good = (inv["base_good_f32"] - mean_f32[None, :]) * inv_scale[None, :]
        np.clip(z_good, np.float32(-4.0), np.float32(4.0), out=z_good)
        anchor = w32 @ descriptor.state_means.astype(np.float32) - z_good
        return w32, anchor

    def _features_fast_f32(
        self,
        descriptor: SpeakerDescriptor,
        inv: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Zero-copy fill preallocated `f_buf_f32` and return pure-float32 `(f32, w32, anchor_f32)`."""
        f_buf = inv["f_buf_f32"]
        w32, anchor = self._fill_row_f32(descriptor, inv, f_buf)
        return f_buf, w32, anchor

    @classmethod
    def fit(
        cls,
        pairs: Sequence[TrainingUtterance | ScaledTrainingUtterance],
        enrollment: Mapping[str, Enrollment],
        *,
        cfg: LocalExpertConfig | None = None,
        donor_f0_meds: Mapping[str, float] | None = None,
    ) -> PiecewiseTimbreExperts:
        """Fit K closed-form weighted local ridge experts shrunk toward global ridge fallback."""
        eff_cfg = cfg or DEFAULT_LOCAL_EXPERT_CONFIG
        if (
            eff_cfg.n_experts < 1
            or not math.isfinite(eff_cfg.ridge)
            or eff_cfg.ridge <= 0.0
            or not math.isfinite(eff_cfg.global_ridge)
            or eff_cfg.global_ridge <= 0.0
        ):
            raise ValueError("n_experts >= 1 and finite positive ridges are required.")

        valid_pairs = [p for p in pairs if np.any(_mask(p.mask, len(p.baseline)))]
        counts = Counter(p.speaker for p in valid_pairs)
        if not counts:
            raise ValueError("At least one aligned donor utterance is required.")

        donor_names = sorted(counts.keys())
        pools = {spk: _pool(enrollment[spk]) for spk in donor_names}
        scale_floor = np.maximum(1e-5, 0.30 * np.median([np.std(v, axis=0) for v in pools.values()], axis=0))

        # Pool standardized frames (and optional articulatory macro-classes from pairs if available)
        all_z_sample = []
        for spk in donor_names:
            p = pools[spk]
            z = (p - np.mean(p, axis=0)) / np.maximum(np.std(p, axis=0), scale_floor)
            ix = np.linspace(0, len(z) - 1, min(2048, len(z)), dtype=int)
            all_z_sample.append(np.clip(z[ix], -3.5, 3.5))
        pooled = np.vstack(all_z_sample)

        # Also extract class-labeled z samples from training pairs when PhoneEvents are supplied
        class_z: dict[int, list[np.ndarray]] = {c: [] for c in range(N_ART_CLASSES)}
        spk_stats = {spk: (np.mean(pools[spk], axis=0), np.maximum(np.std(pools[spk], axis=0), scale_floor)) for spk in donor_names}
        for pair in valid_pairs:
            evs = getattr(pair, "events", None)
            if not evs:
                continue
            x = _matrix(pair.baseline)
            good = _mask(pair.mask, len(x))
            cur_cls, _, _ = _extract_context_features(evs, len(x))
            m_s, sd_s = spk_stats[pair.speaker]
            z_u = np.clip((x[:, 1:] - m_s[None, :]) / sd_s[None, :], -3.5, 3.5)
            for c in range(N_ART_CLASSES):
                cm = good & (cur_cls == c)
                if np.any(cm):
                    class_z[c].append(z_u[cm, :KEY_DIMS])

        n_exp = int(eff_cfg.n_experts)
        per_cls = _allocate_experts_per_class(n_exp)
        center_parts: list[np.ndarray] = []
        manner_parts: list[np.ndarray] = []
        temps: list[float] = []

        if n_exp >= N_ART_CLASSES:
            for c in range(N_ART_CLASSES):
                k_c = int(per_cls[c])
                sub_z = np.vstack(class_z[c]) if class_z[c] else pooled[:, :KEY_DIMS]
                c_sub, t_sub = _fit_centers(sub_z, k_c)
                center_parts.append(c_sub)
                manner_parts.append(np.full(k_c, c, dtype=np.int32))
                temps.append(float(t_sub))
            centers = np.vstack(center_parts)
            expert_manner = np.concatenate(manner_parts)
            temperature = float(np.median(temps))
        else:
            centers, temperature = _fit_centers(pooled[:, :KEY_DIMS], n_exp)
            expert_manner = np.arange(n_exp, dtype=np.int32)

        k_total = len(centers)
        rff_dim = max(0, int(eff_cfg.rff_dim))
        if rff_dim > 0:
            rng = np.random.default_rng(int(eff_cfg.rff_seed))
            sigma = max(0.1, float(eff_cfg.rff_sigma))
            rff_omega = rng.normal(0.0, 1.0 / sigma, size=(rff_dim, KEY_DIMS + 1))
            rff_bias = rng.uniform(0.0, 2.0 * math.pi, size=(rff_dim,))
        else:
            rff_omega = np.zeros((0, KEY_DIMS + 1), dtype=np.float64)
            rff_bias = np.zeros((0,), dtype=np.float64)

        # 1 + 16 (z_local) + 32 (4*8 traj) + 2 (mel0,f0) + 16 (cur/phase/prev/next) + rff_dim
        n_feat = 1 + Z_LOCAL_DIMS + 4 * KEY_DIMS + 2 + 16 + rff_dim
        f0_arr = np.array(
            [float((donor_f0_meds or {}).get(spk, 0.0) or 0.0) for spk in donor_names],
            dtype=np.float64,
        )

        model = cls(
            cfg=eff_cfg,
            scale_floor=scale_floor,
            centers=centers,
            expert_manner=expert_manner,
            temperature=float(temperature),
            prior_states=np.zeros((k_total, N_SHAPE_DIMS), dtype=np.float64),
            rff_omega=rff_omega,
            rff_bias=rff_bias,
            global_coef=np.zeros((n_feat, N_SHAPE_DIMS), dtype=np.float64),
            global_anchor=np.zeros(N_SHAPE_DIMS, dtype=np.float64),
            expert_coef=np.zeros((k_total, n_feat, N_SHAPE_DIMS), dtype=np.float64),
            expert_anchor=np.zeros((k_total, N_SHAPE_DIMS), dtype=np.float64),
            expert_mass=np.zeros(k_total, dtype=np.float64),
            donor_ids=tuple(donor_names),
            donor_descriptors=(),
            donor_f0_meds=f0_arr,
        )

        w_pool = model._acoustic_membership(pooled)
        model.prior_states = (w_pool.T @ pooled) / np.maximum(np.sum(w_pool, axis=0)[:, None], 1e-12)
        profiles = {spk: model.describe(enrollment[spk]) for spk in donor_names}
        model.donor_descriptors = tuple(profiles[spk] for spk in donor_names)

        # Pass 1: Fit shared global ridge fallback (gram_g, xy_g, xa_g, aa_g, ay_g)
        g_ridge = float(eff_cfg.global_ridge)
        gram_g = np.eye(n_feat, dtype=np.float64) * g_ridge
        gram_g[0, 0] = 1e-6
        xy_g = np.zeros((n_feat, N_SHAPE_DIMS), dtype=np.float64)
        xa_g = np.zeros_like(xy_g)
        aa_g = np.full(N_SHAPE_DIMS, g_ridge, dtype=np.float64)
        ay_g = np.full(N_SHAPE_DIMS, g_ridge * 0.5, dtype=np.float64)

        cached_utt: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
        n_spk_total = float(len(counts))
        for pair in valid_pairs:
            x, y = _matrix(pair.baseline), _matrix(pair.target)
            good = _mask(pair.mask, len(x))
            if y.shape != x.shape or not np.isfinite(x).all() or not np.isfinite(y[good]).all():
                raise ValueError("Training expects finite baseline and aligned finite target frames.")
            profile = profiles[pair.speaker]
            inv = model._prepare_utterance_invariants(
                x, good, f0_hz=getattr(pair, "f0_hz", None), events=getattr(pair, "events", None)
            )
            f, w_k, a = model._features_from_invariants(x, profile, inv, good)
            residual = (y[good, 1:] - x[good, 1:]) / np.maximum(profile.scale[None, :], 1e-5)
            wt = 1.0 / float(n_spk_total * counts[pair.speaker] * int(np.count_nonzero(good)))

            gram_g += wt * (f.T @ f)
            xy_g += wt * (f.T @ residual)
            xa_g += wt * (f.T @ a)
            aa_g += wt * np.sum(a * a, axis=0)
            ay_g += wt * np.sum(a * residual, axis=0)
            cached_utt.append((f, w_k, a, residual, wt))

        bx_g, ba_g = np.hsplit(np.linalg.solve(gram_g, np.column_stack((xy_g, xa_g))), 2)
        denom_g = np.maximum(aa_g - np.sum(xa_g * ba_g, axis=0), 1e-6)
        a_glob = np.nan_to_num(np.clip((ay_g - np.sum(xa_g * bx_g, axis=0)) / denom_g, 0.0, 1.25), nan=0.0)
        b_glob = np.nan_to_num(bx_g - ba_g * a_glob[None, :], nan=0.0)
        model.global_coef = b_glob
        model.global_anchor = a_glob

        # Pass 2: Fit K local expert deviations (dB_k, da_k) shrunk toward (b_glob, a_glob)
        shrink_reg = float(eff_cfg.ridge) + float(eff_cfg.expert_shrink_tau)
        gram_k = np.repeat((np.eye(n_feat, dtype=np.float64) * shrink_reg)[None, :, :], k_total, axis=0)
        gram_k[:, 0, 0] += float(eff_cfg.expert_shrink_tau)
        xy_k = np.zeros((k_total, n_feat, N_SHAPE_DIMS), dtype=np.float64)
        xa_k = np.zeros_like(xy_k)
        aa_k = np.full((k_total, N_SHAPE_DIMS), shrink_reg, dtype=np.float64)
        ay_k = np.zeros((k_total, N_SHAPE_DIMS), dtype=np.float64)
        raw_mass = np.zeros(k_total, dtype=np.float64)

        for f, w_k, a, residual, wt in cached_utt:
            local_res = residual - (f @ b_glob + a * a_glob[None, :])
            raw_mass += np.sum(w_k, axis=0)
            # Only accumulate experts with active frame mass in this utterance
            max_w = np.max(w_k, axis=0)
            for k_idx in np.flatnonzero(max_w > 1e-4):
                wk_u = wt * w_k[:, k_idx]
                fw = f * wk_u[:, None]
                gram_k[k_idx] += fw.T @ f
                xy_k[k_idx] += fw.T @ local_res
                xa_k[k_idx] += fw.T @ a
                aa_k[k_idx] += np.sum(wk_u[:, None] * (a * a), axis=0)
                ay_k[k_idx] += np.sum(wk_u[:, None] * (a * local_res), axis=0)

        exp_coef = np.zeros((k_total, n_feat, N_SHAPE_DIMS), dtype=np.float64)
        exp_anch = np.zeros((k_total, N_SHAPE_DIMS), dtype=np.float64)
        for k_idx in range(k_total):
            bx, ba = np.hsplit(np.linalg.solve(gram_k[k_idx], np.column_stack((xy_k[k_idx], xa_k[k_idx]))), 2)
            denom = np.maximum(aa_k[k_idx] - np.sum(xa_k[k_idx] * ba, axis=0), 1e-6)
            da = np.clip((ay_k[k_idx] - np.sum(xa_k[k_idx] * bx, axis=0)) / denom, -0.80, 0.80)
            db = bx - ba * da[None, :]
            exp_anch[k_idx] = np.nan_to_num(np.clip(a_glob + da, 0.0, 1.35), nan=0.0)
            exp_coef[k_idx] = np.nan_to_num(b_glob + db, nan=0.0)

        model.expert_coef = exp_coef
        model.expert_anchor = exp_anch
        model.expert_mass = raw_mass

        # Optionally align in-memory packed precision with saved NPZ dtype for bit-exact roundtrip
        dt = _cast_dtype(eff_cfg.pack_dtype)
        if dt != np.dtype(np.float64):
            model.expert_coef = model.expert_coef.astype(dt).astype(np.float64)
            model.expert_anchor = model.expert_anchor.astype(dt).astype(np.float64)
            model.global_coef = model.global_coef.astype(dt).astype(np.float64)
            model.global_anchor = model.global_anchor.astype(dt).astype(np.float64)
            model.donor_descriptors = tuple(
                SpeakerDescriptor(
                    mean=d.mean.astype(np.float32).astype(np.float64),
                    scale=d.scale.astype(np.float32).astype(np.float64),
                    state_means=d.state_means.astype(dt).astype(np.float64),
                )
                for d in model.donor_descriptors
            )
        return model

    def _expert_cache_f32(self) -> tuple[np.ndarray, np.ndarray, int, int, int]:
        k_total, n_feat, n_out = self.expert_coef.shape
        b_flat = getattr(self, "_b_flat_f32", None)
        anch_f32 = getattr(self, "_anch_f32", None)
        if b_flat is None or b_flat.shape != (n_feat, k_total * n_out):
            b_flat = np.ascontiguousarray(
                np.transpose(self.expert_coef, (1, 0, 2)).reshape(n_feat, k_total * n_out),
                dtype=np.float32,
            )
            anch_f32 = np.ascontiguousarray(self.expert_anchor, dtype=np.float32)
            self._b_flat_f32 = b_flat
            self._anch_f32 = anch_f32
        return b_flat, anch_f32, k_total, n_feat, n_out

    def _predict_good(
        self,
        baseline: np.ndarray,
        descriptor: SpeakerDescriptor,
        inv: dict[str, Any],
        good: np.ndarray,
    ) -> np.ndarray:
        """Fast vectorized float32 BLAS expert prediction for masked voiced frames only (`(N_v, 47)` delta)."""
        _ = baseline, good
        f32, w32, a = self._features_fast_f32(descriptor, inv)
        b_flat, anch_f32, k_total, _n_feat, n_out = self._expert_cache_f32()
        exp_out = (f32 @ b_flat).reshape(len(f32), k_total, n_out)
        corr = np.matmul(w32[:, None, :], exp_out)[:, 0, :]
        corr += a * (w32 @ anch_f32)
        np.clip(corr, np.float32(-3.2), np.float32(3.2), out=corr)
        delta = corr.astype(np.float64) * descriptor.scale[None, :]
        return np.nan_to_num(delta, nan=0.0)

    def _predict_good_batch(
        self,
        descriptors: Sequence[SpeakerDescriptor],
        inv: dict[str, Any],
    ) -> np.ndarray:
        """Fully vectorized single-GEMM batched prediction across `(M,)` descriptors -> `(M, N_v, 47)`."""
        m_desc = len(descriptors)
        n_v = inv["n_v"]
        n_fr = inv["n_fr"]
        good_idx = inv["good_idx"]
        b_flat, anch_f32, k_total, n_feat, n_out = self._expert_cache_f32()

        means_f32 = np.stack([d.mean for d in descriptors], axis=0).astype(np.float32)       # (M, 47)
        inv_sc_f32 = (1.0 / np.maximum(np.stack([d.scale for d in descriptors], axis=0), 1e-5)).astype(np.float32)
        states_f32 = np.stack([d.state_means for d in descriptors], axis=0).astype(np.float32)  # (M, K, 47)

        # Standardize baseline[:, 1:17] across all M descriptors simultaneously: (M, T, 16)
        z_sub = (inv["base_sub_f32"][None, :, :] - means_f32[:, None, :Z_LOCAL_DIMS]) * inv_sc_f32[:, None, :Z_LOCAL_DIMS]
        np.clip(z_sub, np.float32(-4.0), np.float32(4.0), out=z_sub)
        z_key = z_sub[:, :, :KEY_DIMS]
        zk_g = z_key[:, good_idx, :]
        l15 = z_key[:, inv["l15_g"], :]
        r15 = z_key[:, inv["r15_g"], :]
        l35 = z_key[:, inv["l35_g"], :]
        r35 = z_key[:, inv["r35_g"], :]

        f_all = np.empty((m_desc, n_v, n_feat), dtype=np.float32)
        f_all[:, :, 0] = 1.0
        f_all[:, :, 1:17] = z_sub[:, good_idx, :]
        f_all[:, :, 17:25] = np.float32(0.5) * (r15 - l15)
        f_all[:, :, 25:33] = np.float32(0.5) * (r15 + l15) - zk_g
        f_all[:, :, 33:41] = np.float32(0.5) * (r35 - l35)
        f_all[:, :, 41:49] = np.float32(0.5) * (r35 + l35) - zk_g
        f_all[:, :, 49:67] = inv["f_buf_f32"][None, :, 49:67]

        mn = m_desc * n_v
        f_flat = f_all.reshape(mn, n_feat)
        zk_flat = zk_g.reshape(mn, KEY_DIMS)
        rff_bias_term = inv["rff_bias_term"]
        if rff_bias_term is not None:
            omega_k = getattr(self, "_omega_key_f32", None)
            if omega_k is None or omega_k.shape[1] != len(self.rff_omega):
                omega_k = np.ascontiguousarray(self.rff_omega[:, :KEY_DIMS].T, dtype=np.float32)
                self._omega_key_f32 = omega_k
            rff_view = f_flat[:, 67:]
            np.matmul(zk_flat, omega_k, out=rff_view)
            rff_view.reshape(m_desc, n_v, len(self.rff_omega))[:] += rff_bias_term[None, :, :]
            np.cos(rff_view, out=rff_view)
            rff_view *= np.float32(inv["rff_scale"])

        cm_g = inv["class_mask_g_f32"]
        w_flat = self._expert_weights_f32(zk_flat, None)  # (M*N_v, K)
        if cm_g is not None and len(self.centers) >= N_ART_CLASSES:
            alpha = float(np.clip(self.cfg.manner_gate_weight, 0.0, 1.0))
            if alpha > 1e-6:
                w_3d_tmp = w_flat.reshape(m_desc, n_v, k_total)
                m_sub = cm_g[None, :, :] * w_3d_tmp
                m_sum = np.sum(m_sub, axis=2, keepdims=True)
                valid = m_sum[:, :, 0] > np.float32(1e-12)
                if np.any(valid):
                    w_same = m_sub[valid] / m_sum[valid]
                    w_3d_tmp[valid] = np.float32(alpha) * w_same + np.float32(1.0 - alpha) * w_3d_tmp[valid]

        z_good = (inv["base_good_f32"][None, :, :] - means_f32[:, None, :]) * inv_sc_f32[:, None, :]
        np.clip(z_good, np.float32(-4.0), np.float32(4.0), out=z_good)
        w_3d = w_flat.reshape(m_desc, n_v, k_total)
        a_flat = (np.matmul(w_3d, states_f32) - z_good).reshape(mn, n_out)

        exp_all = (f_flat @ b_flat).reshape(mn, k_total, n_out)
        corr = np.matmul(w_flat[:, None, :], exp_all)[:, 0, :]
        corr += a_flat * (w_flat @ anch_f32)
        np.clip(corr, np.float32(-3.2), np.float32(3.2), out=corr)
        scales64 = np.stack([d.scale for d in descriptors], axis=0)[:, None, :]
        delta = corr.reshape(m_desc, n_v, n_out).astype(np.float64) * scales64
        return np.nan_to_num(delta, nan=0.0)

    def predict(
        self,
        baseline_mel: np.ndarray,
        descriptor: SpeakerDescriptor,
        mask: np.ndarray | None = None,
        *,
        f0_hz: np.ndarray | None = None,
        events: Sequence[PhoneEvent] | None = None,
    ) -> np.ndarray:
        """Predict raw `[T, 48]` Mel-DCT using K soft-blended articulatory local experts."""
        x = _matrix(baseline_mel)
        if not np.isfinite(x).all():
            raise ValueError("A finite full-utterance baseline is required.")
        result = x.copy()
        good = _mask(mask, len(x))
        if np.any(good):
            inv = self._prepare_utterance_invariants(x, good, f0_hz=f0_hz, events=events)
            result[good, 1:] += self._predict_good(x, descriptor, inv, good)
        return result

    def knn_donor_weights(
        self,
        descriptor: SpeakerDescriptor,
        *,
        k_donors: int | None = None,
        metric: str | None = None,
        tau: float | None = None,
        target_f0_hz: float | None = None,
    ) -> tuple[list[int], np.ndarray]:
        """Return `(donor_indices, softmax_weights)` for the K nearest same-register donors."""
        m_total = len(self.donor_descriptors)
        if m_total == 0:
            return [], np.zeros(0, dtype=np.float64)
        k = min(m_total, max(1, int(self.cfg.k_donors if k_donors is None else k_donors)))
        eff_metric = str(self.cfg.knn_metric if metric is None else metric).strip().lower()
        eff_tau = max(1e-4, float(self.cfg.knn_tau if tau is None else tau))

        t_vec = self._descriptor_signature(descriptor)
        d_mat = getattr(self, "_donor_sig_mat", None)
        if d_mat is None or len(d_mat) != m_total:
            d_mat = np.stack([self._descriptor_signature(d) for d in self.donor_descriptors], axis=0)
            self._donor_sig_mat = d_mat
            d_norms = np.maximum(np.linalg.norm(d_mat, axis=1, keepdims=True), 1e-9)
            self._donor_sig_cos = d_mat / d_norms

        if eff_metric == "l2":
            scores = -np.mean((d_mat - t_vec[None, :]) ** 2, axis=1)
        elif eff_metric == "cosine":
            t_norm = t_vec / max(float(np.linalg.norm(t_vec)), 1e-9)
            scores = self._donor_sig_cos @ t_norm
        else:
            raise ValueError(f"Unsupported knn_metric={eff_metric!r}; expected 'cosine' or 'l2'.")

        # Optional pitch-register matching penalty when target and donor F0 medians are known
        if (
            target_f0_hz is not None
            and math.isfinite(float(target_f0_hz))
            and float(target_f0_hz) > 40.0
            and float(self.cfg.register_f0_weight) > 0.0
            and len(self.donor_f0_meds) == m_total
        ):
            valid_f0 = np.isfinite(self.donor_f0_meds) & (self.donor_f0_meds > 40.0)
            if np.any(valid_f0):
                oct_diff = np.zeros(m_total, dtype=np.float64)
                oct_diff[valid_f0] = np.log2(float(target_f0_hz) / self.donor_f0_meds[valid_f0])
                scores = scores - float(self.cfg.register_f0_weight) * (oct_diff * oct_diff)

        order = np.argsort(-scores, kind="mergesort")[:k]
        top_scores = scores[order]
        logits = (top_scores - np.max(top_scores)) / eff_tau
        w = np.exp(logits)
        w /= np.maximum(np.sum(w), 1e-12)
        return [int(i) for i in order], w

    def _manner_lo_caps(
        self,
        cur_cls_good: np.ndarray,
        has_events: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return per-frame `(l2_cap[N_v], inf_cap[N_v])` on Mel[1..7] by articulatory manner."""
        c = self.cfg
        n_v = len(cur_cls_good)
        if not has_events:
            return (
                np.full(n_v, float(c.cap_lo_l2_unknown), dtype=np.float64),
                np.full(n_v, float(c.cap_lo_inf_unknown), dtype=np.float64),
            )
        l2_lut = np.array(
            [c.cap_lo_l2_vowel, c.cap_lo_l2_vowel, c.cap_lo_l2_glide, c.cap_lo_l2_nasal, c.cap_lo_l2_obst],
            dtype=np.float64,
        )
        inf_lut = np.array(
            [c.cap_lo_inf_vowel, c.cap_lo_inf_vowel, c.cap_lo_inf_glide, c.cap_lo_inf_nasal, c.cap_lo_inf_obst],
            dtype=np.float64,
        )
        known = (cur_cls_good >= 0) & (cur_cls_good < N_ART_CLASSES)
        l2_cap = np.full(n_v, float(c.cap_lo_l2_unknown), dtype=np.float64)
        inf_cap = np.full(n_v, float(c.cap_lo_inf_unknown), dtype=np.float64)
        if np.any(known):
            l2_cap[known] = l2_lut[cur_cls_good[known]]
            inf_cap[known] = inf_lut[cur_cls_good[known]]
        return l2_cap, inf_cap

    def predict_contrastive(
        self,
        baseline_mel: np.ndarray,
        descriptor: SpeakerDescriptor,
        mask: np.ndarray | None = None,
        *,
        f0_hz: np.ndarray | None = None,
        events: Sequence[PhoneEvent] | None = None,
        k_donors: int | None = None,
        contrast_weight: float | None = None,
        gain_lo: float | None = None,
        gain_mid: float | None = None,
        gain_hi: float | None = None,
        target_f0_hz: float | None = None,
    ) -> np.ndarray:
        """Apply fast K-expert KNN contrastive speaker residual with manner-capped Mel[1..7] & Mel[8..23]."""
        x = _matrix(baseline_mel)
        if not np.isfinite(x).all():
            raise ValueError("A finite full-utterance baseline is required.")
        good = _mask(mask, len(x))
        if not np.any(good):
            return x.copy()

        inv = self._prepare_utterance_invariants(x, good, f0_hz=f0_hz, events=events)
        cw = float(self.cfg.donor_contrast_weight if contrast_weight is None else contrast_weight)
        idxs, weights = self.knn_donor_weights(descriptor, k_donors=k_donors, target_f0_hz=target_f0_hz)
        if idxs and cw > 0.0:
            batch_descs = [descriptor, *[self.donor_descriptors[idx_d] for idx_d in idxs]]
            deltas = self._predict_good_batch(batch_descs, inv)
            own_delta = deltas[0]
            donor_delta = np.tensordot(weights, deltas[1:], axes=(0, 0))
            resid = own_delta - cw * donor_delta
        else:
            resid = self._predict_good(x, descriptor, inv, good)

        g_lo = float(self.cfg.gain_lo if gain_lo is None else gain_lo)
        g_mid = float(self.cfg.gain_mid if gain_mid is None else gain_mid)
        g_hi = float(self.cfg.gain_hi if gain_hi is None else gain_hi) if self.cfg.apply_hi_band else 0.0

        # Band 1: Mel[1..7] with strict manner-dependent L-inf & L2 caps
        l2_cap, inf_cap = self._manner_lo_caps(inv["cur_cls_g"], bool(events))
        d_lo = np.clip(g_lo * resid[:, :7], -inf_cap[:, None], inf_cap[:, None])
        lo_norms = np.linalg.norm(d_lo, axis=1)
        over = lo_norms > l2_cap
        if np.any(over):
            d_lo[over] *= (l2_cap[over] / np.maximum(lo_norms[over], 1e-12))[:, None]

        # Band 2: Mel[8..23] identity core
        c_mid = float(self.cfg.cap_mid_inf)
        d_mid = np.clip(g_mid * resid[:, 7:23], -c_mid, c_mid)

        # Band 3: Mel[24..47] fine spectral detail
        if g_hi > 0.0:
            c_hi = float(self.cfg.cap_hi_inf)
            d_hi = np.clip(g_hi * resid[:, 23:], -c_hi, c_hi)
        else:
            d_hi = np.zeros_like(resid[:, 23:])

        out = x.copy()
        out[good, 1:] += np.nan_to_num(np.hstack((d_lo, d_mid, d_hi)), nan=0.0)
        return out

    def save_npz(self, path: Path | str) -> None:
        """Persist `PiecewiseTimbreExperts` strictly with `allow_pickle=False`."""
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        c = self.cfg
        dt = _cast_dtype(c.pack_dtype)
        cfg_floats = np.array(
            [
                c.ridge,
                c.global_ridge,
                c.expert_shrink_tau,
                c.manner_gate_weight,
                c.gate_temperature,
                c.rff_sigma,
                c.state_prior_c,
                c.knn_tau,
                c.register_f0_weight,
                c.donor_contrast_weight,
                c.gain_lo,
                c.gain_mid,
                c.gain_hi,
                c.cap_lo_l2_vowel,
                c.cap_lo_inf_vowel,
                c.cap_lo_l2_glide,
                c.cap_lo_inf_glide,
                c.cap_lo_l2_nasal,
                c.cap_lo_inf_nasal,
                c.cap_lo_l2_obst,
                c.cap_lo_inf_obst,
                c.cap_lo_l2_unknown,
                c.cap_lo_inf_unknown,
                c.cap_mid_inf,
                c.cap_hi_inf,
                self.temperature,
            ],
            dtype=np.float64,
        )
        cfg_ints = np.array(
            [c.n_experts, c.rff_dim, c.rff_seed, c.k_donors, int(c.apply_hi_band)],
            dtype=np.int64,
        )
        cfg_strs = np.array([str(c.knn_metric), str(c.pack_dtype)])
        d_ids = np.array(self.donor_ids) if self.donor_ids else np.zeros(0, dtype="U1")
        d_means = np.stack([d.mean for d in self.donor_descriptors], axis=0).astype(np.float32)
        d_scales = np.stack([d.scale for d in self.donor_descriptors], axis=0).astype(np.float32)
        d_states = np.stack([d.state_means for d in self.donor_descriptors], axis=0).astype(dt)

        tmp_p = out_p.with_suffix(".tmp.npz")
        with open(tmp_p, "wb") as f:
            np.savez_compressed(
                f,
                cfg_floats=cfg_floats,
                cfg_ints=cfg_ints,
                cfg_strs=cfg_strs,
                scale_floor=np.asarray(self.scale_floor, dtype=np.float64),
                centers=np.asarray(self.centers, dtype=np.float64),
                expert_manner=np.asarray(self.expert_manner, dtype=np.int32),
                prior_states=np.asarray(self.prior_states, dtype=np.float64),
                rff_omega=np.asarray(self.rff_omega, dtype=np.float64),
                rff_bias=np.asarray(self.rff_bias, dtype=np.float64),
                global_coef=np.asarray(self.global_coef, dtype=dt),
                global_anchor=np.asarray(self.global_anchor, dtype=dt),
                expert_coef=np.asarray(self.expert_coef, dtype=dt),
                expert_anchor=np.asarray(self.expert_anchor, dtype=dt),
                expert_mass=np.asarray(self.expert_mass, dtype=np.float64),
                donor_ids=d_ids,
                donor_means=d_means,
                donor_scales=d_scales,
                donor_state_means=d_states,
                donor_f0_meds=np.asarray(self.donor_f0_meds, dtype=np.float64),
            )
        os.replace(tmp_p, out_p)

    @classmethod
    def load_npz(cls, path: Path | str) -> PiecewiseTimbreExperts:
        """Load `PiecewiseTimbreExperts` strictly with `allow_pickle=False`."""
        with np.load(Path(path), allow_pickle=False) as d:
            cf = d["cfg_floats"].astype(np.float64)
            ci = d["cfg_ints"].astype(np.int64)
            cs = [str(x) for x in np.asarray(d["cfg_strs"]).tolist()]
            cfg = LocalExpertConfig(
                n_experts=int(ci[0]),
                ridge=float(cf[0]),
                global_ridge=float(cf[1]),
                expert_shrink_tau=float(cf[2]),
                manner_gate_weight=float(cf[3]),
                gate_temperature=float(cf[4]),
                rff_dim=int(ci[1]),
                rff_sigma=float(cf[5]),
                rff_seed=int(ci[2]),
                state_prior_c=float(cf[6]),
                k_donors=int(ci[3]),
                knn_metric=cs[0],
                knn_tau=float(cf[7]),
                register_f0_weight=float(cf[8]),
                donor_contrast_weight=float(cf[9]),
                gain_lo=float(cf[10]),
                gain_mid=float(cf[11]),
                gain_hi=float(cf[12]),
                cap_lo_l2_vowel=float(cf[13]),
                cap_lo_inf_vowel=float(cf[14]),
                cap_lo_l2_glide=float(cf[15]),
                cap_lo_inf_glide=float(cf[16]),
                cap_lo_l2_nasal=float(cf[17]),
                cap_lo_inf_nasal=float(cf[18]),
                cap_lo_l2_obst=float(cf[19]),
                cap_lo_inf_obst=float(cf[20]),
                cap_lo_l2_unknown=float(cf[21]),
                cap_lo_inf_unknown=float(cf[22]),
                cap_mid_inf=float(cf[23]),
                cap_hi_inf=float(cf[24]),
                apply_hi_band=bool(int(ci[4])),
                pack_dtype=cs[1] if len(cs) > 1 else "float32",
            )
            d_ids = tuple(str(x) for x in d["donor_ids"].tolist())
            d_means = d["donor_means"].astype(np.float64)
            d_scales = d["donor_scales"].astype(np.float64)
            d_states = d["donor_state_means"].astype(np.float64)
            donors = tuple(
                SpeakerDescriptor(
                    mean=d_means[i].copy(),
                    scale=d_scales[i].copy(),
                    state_means=d_states[i].copy(),
                )
                for i in range(len(d_ids))
            )
            return cls(
                cfg=cfg,
                scale_floor=d["scale_floor"].astype(np.float64).copy(),
                centers=d["centers"].astype(np.float64).copy(),
                expert_manner=d["expert_manner"].astype(np.int32).copy(),
                temperature=float(cf[25]),
                prior_states=d["prior_states"].astype(np.float64).copy(),
                rff_omega=d["rff_omega"].astype(np.float64).copy(),
                rff_bias=d["rff_bias"].astype(np.float64).copy(),
                global_coef=d["global_coef"].astype(np.float64).copy(),
                global_anchor=d["global_anchor"].astype(np.float64).copy(),
                expert_coef=d["expert_coef"].astype(np.float64).copy(),
                expert_anchor=d["expert_anchor"].astype(np.float64).copy(),
                expert_mass=d["expert_mass"].astype(np.float64).copy(),
                donor_ids=d_ids,
                donor_descriptors=donors,
                donor_f0_meds=d["donor_f0_meds"].astype(np.float64).copy(),
            )


_HQ_EXPERT_PATH = Path(__file__).resolve().parents[1] / "multilingual" / "hq_packs" / "local_experts_zhen_200spk.npz"


@lru_cache(maxsize=4)
def _load_expert_npz_cached(path_str: str, mtime_ns: int) -> PiecewiseTimbreExperts:
    _ = mtime_ns
    return PiecewiseTimbreExperts.load_npz(path_str)


def load_default_timbre_expert(path_override: Path | str | None = None) -> PiecewiseTimbreExperts | None:
    """Load cached M12 `PiecewiseTimbreExperts`, checking `hq_packs/local_experts_zhen_200spk.npz` first."""
    candidates = [Path(path_override)] if path_override is not None else [_HQ_EXPERT_PATH]
    for cand in candidates:
        try:
            if cand.is_file():
                st = cand.stat()
                return _load_expert_npz_cached(str(cand.resolve()), int(st.st_mtime_ns))
        except Exception:
            continue
    return None
