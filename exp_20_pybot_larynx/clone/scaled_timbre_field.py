"""M8 Scaled Non-Neural Timbre Field with RFF Capacity & KNN Contrastive Residual (0.0 MB ML).

Pure NumPy closed-form regularized normal-equation solver with:
- Configurable state capacity (`n_states` in {16, 32, 64}, deterministic k-means initialization).
- Multi-scale temporal trajectory features (+-15 ms and +-35 ms slope/curvature),
  relative log-F0, relative Mel[0] energy, optional PhoneEvent manner & phase conditioning,
  and deterministic fixed-seed Random Fourier Features (RFF).
- Local K-nearest-donor contrastive speaker residual (`pred(target) - sum w_m * pred(donor_m)`)
  with separate band gains & clarity-guard caps for Mel[1..7], Mel[8..23], and Mel[24..47].
- Strict `allow_pickle=False` `.npz` archive persistence.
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
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent, lookup_ipa_info

N_SHAPE_DIMS = 47  # Mel-DCT[1..47]


@dataclass(frozen=True)
class ScaledTimbreConfig:
    """Configuration for M8 `ScaledTimbreField` training and contrastive inference."""

    n_states: int = 32
    ridge: float = 0.28
    rff_dim: int = 48
    rff_sigma: float = 1.6
    rff_seed: int = 202608
    state_prior_c: float = 24.0
    k_donors: int = 4
    knn_metric: str = "cosine"     # "cosine" or "l2"
    knn_tau: float = 0.20
    donor_contrast_weight: float = 1.0
    gain_lo: float = 0.55          # Mel[1..7] clarity-guarded band gain
    gain_mid: float = 1.00         # Mel[8..23] speaker identity core gain
    gain_hi: float = 0.65          # Mel[24..47] fine detail band gain (0.0 disables)
    cap_lo_l2: float = 0.45        # strict L2 norm cap on Mel[1..7] contrastive residual
    cap_lo_inf: float = 0.30       # strict per-dim cap on Mel[1..7] contrastive residual
    cap_mid_inf: float = 2.50
    cap_hi_inf: float = 1.50
    apply_hi_band: bool = True


DEFAULT_SCALED_TIMBRE_CONFIG = ScaledTimbreConfig()


@dataclass(frozen=True)
class ScaledTrainingUtterance:
    """Aligned training utterance with optional F0 and PhoneEvent conditioning."""

    speaker: str
    baseline: np.ndarray
    target: np.ndarray
    mask: np.ndarray | None = None
    f0_hz: np.ndarray | None = None
    events: Sequence[PhoneEvent] | None = None


def _manner_and_phase_features(events: Sequence[PhoneEvent] | None, n_fr: int) -> np.ndarray:
    """Return `(n_fr, 5)` features `[vowel, glide, nasal, obstruent, centered_phase]`, zero if `events=None`."""
    feats = np.zeros((n_fr, 5), dtype=np.float64)
    if not events or n_fr <= 0:
        return feats
    for ev in events:
        if getattr(ev, "is_pause", False):
            continue
        ra = max(0, min(n_fr, int(getattr(ev, "start_fr", 0))))
        rb = max(ra, min(n_fr, int(getattr(ev, "end_fr", 0))))
        if rb <= ra:
            continue
        info = lookup_ipa_info(getattr(ev, "ipa", None) or getattr(ev, "allophone", None))
        col = -1
        if info.manner in ("vowel", "diphthong") or bool(getattr(ev, "is_vowel", False)):
            col = 0
        elif info.manner in ("glide", "liquid", "tap"):
            col = 1
        elif info.manner == "nasal":
            col = 2
        elif info.manner in ("stop", "affricate", "fricative"):
            col = 3
        span = max(1, rb - ra - 1)
        for idx in range(ra, rb):
            feats[idx, :4] = 0.0
            if col >= 0:
                feats[idx, col] = 1.0
            feats[idx, 4] = ((idx - ra) / float(span)) - 0.5 if rb - ra > 1 else 0.0
    return feats


def _relative_log_f0(f0_hz: np.ndarray | None, mask: np.ndarray, n_fr: int) -> np.ndarray:
    """Compute utterance-normalized relative log-F0 `(n_fr,)` with safe 0.0 fallback."""
    out = np.zeros(n_fr, dtype=np.float64)
    if f0_hz is None or n_fr <= 0:
        return out
    arr = np.asarray(f0_hz, dtype=np.float64).ravel()
    if len(arr) != n_fr:
        return out
    vm = mask & np.isfinite(arr) & (arr > 40.0)
    if np.count_nonzero(vm) < 2:
        return out
    lf0 = np.log(arr[vm])
    med = float(np.median(lf0))
    sd = max(0.08, float(np.std(lf0)))
    out[vm] = np.clip((lf0 - med) / sd, -4.0, 4.0)
    return out


def _relative_mel0(mel0: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute utterance-normalized relative Mel[0] energy `(n_fr,)`."""
    n_fr = len(mel0)
    out = np.zeros(n_fr, dtype=np.float64)
    vm = mask & np.isfinite(mel0)
    if np.count_nonzero(vm) < 2:
        return out
    vals = mel0[vm]
    med = float(np.median(vals))
    sd = max(0.25, float(np.std(vals)))
    out[vm] = np.clip((vals - med) / sd, -4.0, 4.0)
    return np.nan_to_num(out, nan=0.0, posinf=4.0, neginf=-4.0)


@dataclass
class ScaledTimbreField:
    """Scalable non-neural timbre field with RFF + KNN contrastive speaker residual."""

    cfg: ScaledTimbreConfig
    scale_floor: np.ndarray                       # (47,)
    centers: np.ndarray                           # (n_states, KEY_DIMS)
    temperature: float
    prior_states: np.ndarray                      # (n_states, 47)
    rff_omega: np.ndarray                         # (rff_dim, KEY_DIMS)
    rff_bias: np.ndarray                          # (rff_dim,)
    coefficients: np.ndarray                      # (n_features, 47)
    anchor_strength: np.ndarray                   # (47,)
    donor_ids: tuple[str, ...]
    donor_descriptors: tuple[SpeakerDescriptor, ...]

    def _membership(self, z: np.ndarray) -> np.ndarray:
        keys = np.clip(z[:, :KEY_DIMS], -3.5, 3.5)
        d = (
            np.sum(keys * keys, axis=1, keepdims=True)
            + np.sum(self.centers * self.centers, axis=1)
            - 2.0 * (keys @ self.centers.T)
        )
        dist = np.maximum(d / float(KEY_DIMS), 0.0)
        logits = -(dist - np.min(dist, axis=1, keepdims=True)) / max(1e-4, float(self.temperature))
        w = np.exp(logits)
        return w / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-12)

    def describe(self, enrollment: Enrollment) -> SpeakerDescriptor:
        """Compute standardized `SpeakerDescriptor` from unlabeled voiced `Mel-DCT[*, 48]` frames."""
        rows = _pool(enrollment)
        mean = np.mean(rows, axis=0)
        scale = np.maximum(np.std(rows, axis=0), self.scale_floor)
        z = (rows - mean[None, :]) / scale[None, :]
        membership = self._membership(z)
        mass = np.sum(membership, axis=0)[:, None]
        c_prior = float(self.cfg.state_prior_c)
        means = (membership.T @ z + c_prior * self.prior_states) / (mass + c_prior)
        return SpeakerDescriptor(
            mean=np.nan_to_num(mean, nan=0.0),
            scale=np.nan_to_num(scale, nan=1.0),
            state_means=np.nan_to_num(means, nan=0.0),
        )

    def _descriptor_signature(self, desc: SpeakerDescriptor) -> np.ndarray:
        n_st = max(1, len(self.centers))
        m_norm = desc.mean / np.maximum(self.scale_floor, 1e-5)
        s_log = np.log(np.maximum(desc.scale, 1e-4))
        st_flat = np.asarray(desc.state_means, dtype=np.float64).ravel() / math.sqrt(float(n_st))
        return np.nan_to_num(np.concatenate([m_norm, s_log, st_flat]), nan=0.0, posinf=0.0, neginf=0.0)

    def _features(
        self,
        baseline: np.ndarray,
        descriptor: SpeakerDescriptor,
        *,
        mask: np.ndarray,
        f0_hz: np.ndarray | None = None,
        events: Sequence[PhoneEvent] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        n_fr = len(baseline)
        z = (baseline[:, 1:] - descriptor.mean[None, :]) / np.maximum(descriptor.scale[None, :], 1e-5)
        z = np.nan_to_num(z, nan=0.0, posinf=4.0, neginf=-4.0)
        z_key = np.clip(z, -4.0, 4.0)
        weights = self._membership(z)

        idx = np.arange(n_fr)
        # Multi-scale temporal trajectory features on 5 ms clock: +-15 ms (3 fr) and +-35 ms (7 fr)
        zk_key = z_key[:, :KEY_DIMS]
        l15 = zk_key[np.maximum(idx - 3, 0)]
        r15 = zk_key[np.minimum(idx + 3, max(0, n_fr - 1))]
        slope_15 = 0.5 * (r15 - l15)
        curv_15 = 0.5 * (r15 + l15) - zk_key

        l35 = zk_key[np.maximum(idx - 7, 0)]
        r35 = zk_key[np.minimum(idx + 7, max(0, n_fr - 1))]
        slope_35 = 0.5 * (r35 - l35)
        curv_35 = 0.5 * (r35 + l35) - zk_key

        rel_m0 = _relative_mel0(baseline[:, 0], mask)
        rel_f0 = _relative_log_f0(f0_hz, mask, n_fr)
        mp_feats = _manner_and_phase_features(events, n_fr)

        if len(self.rff_omega) > 0:
            proj = zk_key @ self.rff_omega.T + self.rff_bias[None, :]
            rff = math.sqrt(2.0 / float(len(self.rff_omega))) * np.cos(proj)
            feats = np.column_stack(
                (np.ones(n_fr), z_key, weights, slope_15, curv_15, slope_35, curv_35, rel_m0, rel_f0, mp_feats, rff)
            )
        else:
            feats = np.column_stack(
                (np.ones(n_fr), z_key, weights, slope_15, curv_15, slope_35, curv_35, rel_m0, rel_f0, mp_feats)
            )

        anchor_delta = weights @ descriptor.state_means - z
        return np.nan_to_num(feats, nan=0.0), np.nan_to_num(anchor_delta, nan=0.0)

    @classmethod
    def fit(
        cls,
        pairs: Sequence[TrainingUtterance | ScaledTrainingUtterance],
        enrollment: Mapping[str, Enrollment],
        *,
        cfg: ScaledTimbreConfig | None = None,
    ) -> ScaledTimbreField:
        """Fit `ScaledTimbreField` on aligned multi-speaker donor data using closed-form ridge."""
        eff_cfg = cfg or DEFAULT_SCALED_TIMBRE_CONFIG
        if eff_cfg.n_states < 1 or not math.isfinite(eff_cfg.ridge) or eff_cfg.ridge <= 0.0:
            raise ValueError("n_states must be >= 1 and ridge must be finite and positive.")

        valid_pairs = [p for p in pairs if np.any(_mask(p.mask, len(p.baseline)))]
        counts = Counter(p.speaker for p in valid_pairs)
        if not counts:
            raise ValueError("At least one aligned donor utterance is required.")

        donor_names = sorted(counts.keys())
        pools = {spk: _pool(enrollment[spk]) for spk in donor_names}
        scale_floor = np.maximum(1e-5, 0.30 * np.median([np.std(v, axis=0) for v in pools.values()], axis=0))

        samples = []
        for spk in donor_names:
            pool = pools[spk]
            z = (pool - np.mean(pool, axis=0)) / np.maximum(np.std(pool, axis=0), scale_floor)
            ix = np.linspace(0, len(z) - 1, min(2048, len(z)), dtype=int)
            samples.append(z[ix])
        pooled = np.vstack(samples)
        centers, temperature = _fit_centers(np.clip(pooled[:, :KEY_DIMS], -3.5, 3.5), int(eff_cfg.n_states))

        rff_dim = max(0, int(eff_cfg.rff_dim))
        if rff_dim > 0:
            rng = np.random.default_rng(int(eff_cfg.rff_seed))
            sigma = max(0.1, float(eff_cfg.rff_sigma))
            rff_omega = rng.normal(0.0, 1.0 / sigma, size=(rff_dim, KEY_DIMS))
            rff_bias = rng.uniform(0.0, 2.0 * math.pi, size=(rff_dim,))
        else:
            rff_omega = np.zeros((0, KEY_DIMS), dtype=np.float64)
            rff_bias = np.zeros((0,), dtype=np.float64)

        n_st = len(centers)
        # 1 + 47 + n_st + 2*8 (±15ms) + 2*8 (±35ms) + 2 (mel0,f0) + 5 (manner,phase) + rff_dim
        n_feat = 1 + N_SHAPE_DIMS + n_st + 4 * KEY_DIMS + 2 + 5 + rff_dim
        model = cls(
            cfg=eff_cfg,
            scale_floor=scale_floor,
            centers=centers,
            temperature=float(temperature),
            prior_states=np.zeros((n_st, N_SHAPE_DIMS), dtype=np.float64),
            rff_omega=rff_omega,
            rff_bias=rff_bias,
            coefficients=np.zeros((n_feat, N_SHAPE_DIMS), dtype=np.float64),
            anchor_strength=np.zeros(N_SHAPE_DIMS, dtype=np.float64),
            donor_ids=tuple(donor_names),
            donor_descriptors=(),
        )

        membership = model._membership(pooled)
        model.prior_states = (membership.T @ pooled) / np.maximum(np.sum(membership, axis=0)[:, None], 1e-12)
        profiles = {spk: model.describe(enrollment[spk]) for spk in donor_names}
        model.donor_descriptors = tuple(profiles[spk] for spk in donor_names)

        ridge = float(eff_cfg.ridge)
        gram = np.eye(n_feat, dtype=np.float64) * ridge
        gram[0, 0] = 1e-6
        xy = np.zeros((n_feat, N_SHAPE_DIMS), dtype=np.float64)
        xa = np.zeros_like(xy)
        aa = np.full(N_SHAPE_DIMS, ridge, dtype=np.float64)
        ay = np.full(N_SHAPE_DIMS, ridge * 0.5, dtype=np.float64)

        for pair in valid_pairs:
            x, y = _matrix(pair.baseline), _matrix(pair.target)
            good = _mask(pair.mask, len(x))
            if y.shape != x.shape or not np.isfinite(x).all() or not np.isfinite(y[good]).all():
                raise ValueError("Training expects finite baseline and aligned finite target frames.")
            profile = profiles[pair.speaker]
            features, anchor = model._features(
                x,
                profile,
                mask=good,
                f0_hz=getattr(pair, "f0_hz", None),
                events=getattr(pair, "events", None),
            )
            f, a = features[good], anchor[good]
            residual = (y[good, 1:] - x[good, 1:]) / np.maximum(profile.scale[None, :], 1e-5)
            w = 1.0 / float(len(counts) * counts[pair.speaker] * int(np.count_nonzero(good)))
            gram += w * (f.T @ f)
            xy += w * (f.T @ residual)
            xa += w * (f.T @ a)
            aa += w * np.sum(a * a, axis=0)
            ay += w * np.sum(a * residual, axis=0)

        bx, ba = np.hsplit(np.linalg.solve(gram, np.column_stack((xy, xa))), 2)
        denom = np.maximum(aa - np.sum(xa * ba, axis=0), 1e-6)
        strength = (ay - np.sum(xa * bx, axis=0)) / denom
        model.anchor_strength = np.nan_to_num(np.clip(strength, 0.0, 1.25), nan=0.0)
        model.coefficients = np.nan_to_num(bx - ba * model.anchor_strength[None, :], nan=0.0)
        return model

    def predict(
        self,
        baseline_mel: np.ndarray,
        descriptor: SpeakerDescriptor,
        mask: np.ndarray | None = None,
        *,
        f0_hz: np.ndarray | None = None,
        events: Sequence[PhoneEvent] | None = None,
    ) -> np.ndarray:
        """Predict raw `[T, 48]` Mel-DCT for `descriptor`, keeping Mel[0] and unmasked frames exact."""
        x = _matrix(baseline_mel)
        if not np.isfinite(x).all():
            raise ValueError("A finite full-utterance baseline is required.")
        result = x.copy()
        good = _mask(mask, len(x))
        if np.any(good):
            f, a = self._features(x, descriptor, mask=good, f0_hz=f0_hz, events=events)
            corr = f[good] @ self.coefficients + a[good] * self.anchor_strength[None, :]
            delta = np.clip(corr, -3.0, 3.0) * descriptor.scale[None, :]
            result[good, 1:] += np.nan_to_num(delta, nan=0.0)
        return result

    def knn_donor_weights(
        self,
        descriptor: SpeakerDescriptor,
        *,
        k_donors: int | None = None,
        metric: str | None = None,
        tau: float | None = None,
    ) -> tuple[list[int], np.ndarray]:
        """Return `(donor_indices, softmax_weights)` for the K nearest donors in descriptor space."""
        m_total = len(self.donor_descriptors)
        if m_total == 0:
            return [], np.zeros(0, dtype=np.float64)
        k = min(m_total, max(1, int(self.cfg.k_donors if k_donors is None else k_donors)))
        eff_metric = str(self.cfg.knn_metric if metric is None else metric).strip().lower()
        eff_tau = max(1e-4, float(self.cfg.knn_tau if tau is None else tau))

        t_vec = self._descriptor_signature(descriptor)
        d_mat = np.stack([self._descriptor_signature(d) for d in self.donor_descriptors], axis=0)

        if eff_metric == "l2":
            scores = -np.mean((d_mat - t_vec[None, :]) ** 2, axis=1)
        elif eff_metric == "cosine":
            t_norm = t_vec / max(float(np.linalg.norm(t_vec)), 1e-9)
            d_norms = np.maximum(np.linalg.norm(d_mat, axis=1, keepdims=True), 1e-9)
            scores = (d_mat / d_norms) @ t_norm
        else:
            raise ValueError(f"Unsupported knn_metric={eff_metric!r}; expected 'cosine' or 'l2'.")

        order = np.argsort(-scores, kind="mergesort")[:k]
        top_scores = scores[order]
        logits = (top_scores - np.max(top_scores)) / eff_tau
        w = np.exp(logits)
        w /= np.maximum(np.sum(w), 1e-12)
        return [int(i) for i in order], w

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
    ) -> np.ndarray:
        """Apply KNN contrastive speaker residual with band-decoupled gains & Mel[1..7] clarity caps."""
        x = _matrix(baseline_mel)
        if not np.isfinite(x).all():
            raise ValueError("A finite full-utterance baseline is required.")
        good = _mask(mask, len(x))
        if not np.any(good):
            return x.copy()

        own_full = self.predict(x, descriptor, good, f0_hz=f0_hz, events=events)
        own_delta = own_full[good, 1:] - x[good, 1:]

        cw = float(self.cfg.donor_contrast_weight if contrast_weight is None else contrast_weight)
        idxs, weights = self.knn_donor_weights(descriptor, k_donors=k_donors)
        if idxs and cw > 0.0:
            donor_delta = np.zeros_like(own_delta)
            for idx_d, w_d in zip(idxs, weights):
                d_pred = self.predict(x, self.donor_descriptors[idx_d], good, f0_hz=f0_hz, events=events)
                donor_delta += float(w_d) * (d_pred[good, 1:] - x[good, 1:])
            resid = own_delta - cw * donor_delta
        else:
            resid = own_delta

        g_lo = float(self.cfg.gain_lo if gain_lo is None else gain_lo)
        g_mid = float(self.cfg.gain_mid if gain_mid is None else gain_mid)
        g_hi = float(self.cfg.gain_hi if gain_hi is None else gain_hi) if self.cfg.apply_hi_band else 0.0

        # Band 1: Mel[1..7] (indices 0:7 in 47-dim non-DC slice) with strict L2 & L-inf caps
        d_lo = g_lo * resid[:, :7]
        d_lo = np.clip(d_lo, -float(self.cfg.cap_lo_inf), float(self.cfg.cap_lo_inf))
        lo_norms = np.linalg.norm(d_lo, axis=1)
        cap_l2 = float(self.cfg.cap_lo_l2)
        over = lo_norms > cap_l2
        if np.any(over):
            d_lo[over] *= (cap_l2 / np.maximum(lo_norms[over], 1e-12))[:, None]

        # Band 2: Mel[8..23] (indices 7:23) speaker identity core
        d_mid = np.clip(g_mid * resid[:, 7:23], -float(self.cfg.cap_mid_inf), float(self.cfg.cap_mid_inf))

        # Band 3: Mel[24..47] (indices 23:47) fine spectral detail
        d_hi = np.clip(g_hi * resid[:, 23:47], -float(self.cfg.cap_hi_inf), float(self.cfg.cap_hi_inf))

        out = x.copy()
        out[good, 1:8] += np.nan_to_num(d_lo, nan=0.0)
        out[good, 8:24] += np.nan_to_num(d_mid, nan=0.0)
        out[good, 24:48] += np.nan_to_num(d_hi, nan=0.0)
        return out

    def save_npz(self, path: Path | str) -> None:
        """Persist `ScaledTimbreField` atomically using `allow_pickle=False`-compatible arrays."""
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_name(f"{out_p.name}.tmp")

        n_donors = len(self.donor_descriptors)
        n_st = len(self.centers)
        if n_donors > 0:
            d_ids = np.array(list(self.donor_ids), dtype=str)
            d_means = np.stack([d.mean for d in self.donor_descriptors], axis=0)
            d_scales = np.stack([d.scale for d in self.donor_descriptors], axis=0)
            d_states = np.stack([d.state_means for d in self.donor_descriptors], axis=0)
        else:
            d_ids = np.zeros(0, dtype="<U1")
            d_means = np.zeros((0, N_SHAPE_DIMS), dtype=np.float64)
            d_scales = np.zeros((0, N_SHAPE_DIMS), dtype=np.float64)
            d_states = np.zeros((0, n_st, N_SHAPE_DIMS), dtype=np.float64)

        cfg = self.cfg
        cfg_floats = np.array(
            [
                cfg.ridge,
                cfg.rff_sigma,
                cfg.state_prior_c,
                cfg.knn_tau,
                cfg.donor_contrast_weight,
                cfg.gain_lo,
                cfg.gain_mid,
                cfg.gain_hi,
                cfg.cap_lo_l2,
                cfg.cap_lo_inf,
                cfg.cap_mid_inf,
                cfg.cap_hi_inf,
                float(self.temperature),
            ],
            dtype=np.float64,
        )
        cfg_ints = np.array(
            [
                cfg.n_states,
                cfg.rff_dim,
                cfg.rff_seed,
                cfg.k_donors,
                1 if cfg.apply_hi_band else 0,
            ],
            dtype=np.int64,
        )
        cfg_metric = np.array([str(cfg.knn_metric)], dtype=str)

        with open(tmp_p, "wb") as f:
            np.savez_compressed(
                f,
                schema=np.array([1], dtype=np.int32),
                cfg_floats=cfg_floats,
                cfg_ints=cfg_ints,
                cfg_metric=cfg_metric,
                scale_floor=np.asarray(self.scale_floor, dtype=np.float64),
                centers=np.asarray(self.centers, dtype=np.float64),
                prior_states=np.asarray(self.prior_states, dtype=np.float64),
                rff_omega=np.asarray(self.rff_omega, dtype=np.float64),
                rff_bias=np.asarray(self.rff_bias, dtype=np.float64),
                coefficients=np.asarray(self.coefficients, dtype=np.float64),
                anchor_strength=np.asarray(self.anchor_strength, dtype=np.float64),
                donor_ids=d_ids,
                donor_means=d_means,
                donor_scales=d_scales,
                donor_state_means=d_states,
            )
        os.replace(tmp_p, out_p)

    @classmethod
    def load_npz(cls, path: Path | str) -> ScaledTimbreField:
        """Load `ScaledTimbreField` strictly with `allow_pickle=False`."""
        with np.load(Path(path), allow_pickle=False) as d:
            cf = d["cfg_floats"].astype(np.float64)
            ci = d["cfg_ints"].astype(np.int64)
            metric = str(np.asarray(d["cfg_metric"]).ravel()[0])
            cfg = ScaledTimbreConfig(
                n_states=int(ci[0]),
                ridge=float(cf[0]),
                rff_dim=int(ci[1]),
                rff_sigma=float(cf[1]),
                rff_seed=int(ci[2]),
                state_prior_c=float(cf[2]),
                k_donors=int(ci[3]),
                knn_metric=metric,
                knn_tau=float(cf[3]),
                donor_contrast_weight=float(cf[4]),
                gain_lo=float(cf[5]),
                gain_mid=float(cf[6]),
                gain_hi=float(cf[7]),
                cap_lo_l2=float(cf[8]),
                cap_lo_inf=float(cf[9]),
                cap_mid_inf=float(cf[10]),
                cap_hi_inf=float(cf[11]),
                apply_hi_band=bool(int(ci[4])),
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
                temperature=float(cf[12]),
                prior_states=d["prior_states"].astype(np.float64).copy(),
                rff_omega=d["rff_omega"].astype(np.float64).copy(),
                rff_bias=d["rff_bias"].astype(np.float64).copy(),
                coefficients=d["coefficients"].astype(np.float64).copy(),
                anchor_strength=d["anchor_strength"].astype(np.float64).copy(),
                donor_ids=d_ids,
                donor_descriptors=donors,
            )


_HQ_PACK_FIELD_PATH = Path(__file__).resolve().parents[1] / "multilingual" / "hq_packs" / "scaled_timbre_field_hq.npz"
_M8_N30_FIELD_PATH = Path(__file__).resolve().with_name("scaled_timbre_field_m8_n30.npz")


@lru_cache(maxsize=4)
def _load_npz_cached(path_str: str, mtime_ns: int) -> ScaledTimbreField:
    _ = mtime_ns
    return ScaledTimbreField.load_npz(path_str)


def load_default_scaled_timbre_field(path_override: Path | str | None = None) -> ScaledTimbreField | None:
    """Load cached default M8/M9 `ScaledTimbreField` (`hq_packs/` first, else M8 30-spk default)."""
    candidates: list[Path]
    if path_override is not None:
        candidates = [Path(path_override)]
    else:
        candidates = [_HQ_PACK_FIELD_PATH, _M8_N30_FIELD_PATH]
    for cand in candidates:
        try:
            if cand.is_file():
                st = cand.stat()
                return _load_npz_cached(str(cand.resolve()), int(st.st_mtime_ns))
        except Exception:
            continue
    return None
