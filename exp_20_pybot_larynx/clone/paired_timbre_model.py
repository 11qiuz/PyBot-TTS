"""Supervised DSP correction of P3c envelopes with unlabeled speaker enrollment.

Spectra are 48-dimensional Mel-DCT log envelopes. The caller supplies complete
utterance timelines so a missing alignment never joins unrelated voiced runs.
Only non-DC shape coefficients are fitted.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


Enrollment = np.ndarray | Sequence[np.ndarray]
KEY_DIMS = 8


def _matrix(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 2 or value.shape[1] != 48:
        raise ValueError("Expected a [frames, 48] Mel-DCT matrix.")
    return value


def _pool(enrollment: Enrollment) -> np.ndarray:
    if isinstance(enrollment, np.ndarray):
        pool = _matrix(enrollment)
    else:
        pool = np.vstack([_matrix(utterance) for utterance in enrollment])
    if not len(pool) or not np.isfinite(pool).all():
        raise ValueError("Enrollment needs finite voiced spectra.")
    return pool[:, 1:]


def _mask(mask: np.ndarray | None, count: int) -> np.ndarray:
    if mask is None:
        return np.ones(count, dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (count,):
        raise ValueError("Expected exactly one mask value per time step.")
    return mask


def _distances(keys: np.ndarray, centers: np.ndarray) -> np.ndarray:
    # The small key matrix avoids allocating [frames, states, frequencies].
    d = (np.sum(keys**2, axis=1, keepdims=True) + np.sum(centers**2, axis=1)
         - 2.0 * keys @ centers.T)
    return np.maximum(d / KEY_DIMS, 0.0)


def _fit_centers(keys: np.ndarray, count: int) -> tuple[np.ndarray, float]:
    # Deterministic farthest-point initialization, without duplicating a state
    # when donors contain only a few distinct frames.
    first = int(np.argmin(np.sum((keys - keys.mean(axis=0)) ** 2, axis=1)))
    centers = keys[[first]]
    for _ in range(1, count):
        nearest = _distances(keys, centers).min(axis=1)
        if nearest.max() < 1e-9:
            break
        centers = np.vstack([centers, keys[np.argmax(nearest)]])
    for _ in range(16):
        labels = _distances(keys, centers).argmin(axis=1)
        updated = np.stack([keys[labels == k].mean(axis=0) if np.any(labels == k) else old
                            for k, old in enumerate(centers)])
        if np.allclose(centers, updated, atol=1e-4, rtol=0):
            break
        centers = updated
    dispersion = np.median(_distances(keys, centers).min(axis=1))
    return centers, max(0.10, 0.70 * float(dispersion))


@dataclass(frozen=True)
class TrainingUtterance:
    speaker: str
    baseline: np.ndarray
    target: np.ndarray
    mask: np.ndarray | None = None


@dataclass(frozen=True)
class SpeakerDescriptor:
    """Global shape statistics and eight soft acoustic-state means from enrollment."""

    mean: np.ndarray
    scale: np.ndarray
    state_means: np.ndarray


@dataclass
class SharedTimbreModel:
    scale_floor: np.ndarray
    centers: np.ndarray
    temperature: float
    prior_states: np.ndarray
    coefficients: np.ndarray
    anchor_strength: np.ndarray

    def _membership(self, z: np.ndarray) -> np.ndarray:
        distance = _distances(np.clip(z[:, :KEY_DIMS], -3.5, 3.5), self.centers)
        weights = np.exp(-(distance - distance.min(axis=1, keepdims=True)) / self.temperature)
        return weights / weights.sum(axis=1, keepdims=True)

    def describe(self, enrollment: Enrollment) -> SpeakerDescriptor:
        """Convert a fixed pool of unlabeled real voiced frames to one identity."""
        rows = _pool(enrollment)
        mean = rows.mean(axis=0)
        scale = np.maximum(rows.std(axis=0), self.scale_floor)
        z = (rows - mean) / scale
        membership = self._membership(z)
        # Sparse enrollment states shrink to the donor-group shape, expressed
        # in this target's own standardized coordinates.
        mass = membership.sum(axis=0)[:, None]
        means = (membership.T @ z + 24.0 * self.prior_states) / (mass + 24.0)
        return SpeakerDescriptor(mean, scale, means)

    def _features(self, baseline: np.ndarray, profile: SpeakerDescriptor) -> tuple[np.ndarray, np.ndarray]:
        z = (baseline[:, 1:] - profile.mean) / profile.scale
        z_key = np.clip(z, -4.0, 4.0)
        weights = self._membership(z)
        index = np.arange(len(z))
        # About 30 ms from left to right on the repository's 5 ms clock.
        left = z_key[np.maximum(index - 3, 0), :KEY_DIMS]
        right = z_key[np.minimum(index + 3, len(z) - 1), :KEY_DIMS]
        slope = 0.5 * (right - left)
        curvature = 0.5 * (right + left) - z_key[:, :KEY_DIMS]
        features = np.column_stack((np.ones(len(z)), z_key, weights, slope, curvature))
        anchor_delta = weights @ profile.state_means - z
        return features, anchor_delta

    @classmethod
    def fit(
        cls,
        pairs: Sequence[TrainingUtterance],
        enrollment: Mapping[str, Enrollment],
        *,
        states: int = 8,
        ridge: float = 0.22,
    ) -> SharedTimbreModel:
        """Fit group-shared corrections to aligned donor data, balancing speakers and utterances."""
        if states < 1 or not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("states must be positive and ridge must be finite and positive.")
        pairs = [p for p in pairs if np.any(_mask(p.mask, len(p.baseline)))]
        counts = Counter(p.speaker for p in pairs)
        if not counts:
            raise ValueError("At least one aligned donor utterance is required.")
        pools = {speaker: _pool(enrollment[speaker]) for speaker in sorted(counts)}
        scale_floor = np.maximum(1e-5, 0.30 * np.median([v.std(axis=0) for v in pools.values()], axis=0))
        samples = []
        for pool in pools.values():
            z = (pool - pool.mean(axis=0)) / np.maximum(pool.std(axis=0), scale_floor)
            ix = np.linspace(0, len(z)-1, min(2048, len(z)), dtype=int)
            samples.append(z[ix])
        pooled = np.vstack(samples)
        centers, temperature = _fit_centers(np.clip(pooled[:, :KEY_DIMS], -3.5, 3.5), states)
        size = 1 + 47 + len(centers) + 2 * KEY_DIMS
        model = cls(scale_floor, centers, temperature, np.zeros((len(centers), 47)),
                    np.zeros((size, 47)), np.zeros(47))
        membership = model._membership(pooled)
        model.prior_states = (membership.T @ pooled) / np.maximum(membership.sum(axis=0)[:, None], 1e-12)
        profiles = {speaker: model.describe(enrollment[speaker]) for speaker in counts}

        # Common context features plus a coefficient-specific predictor pulling
        # toward this speaker's own soft-state envelope. Solve each coefficient's
        # single extra normal equation with a shared Schur complement.
        gram = np.eye(size) * ridge
        gram[0, 0] = 1e-6
        xy = np.zeros((size, 47))
        xa = np.zeros_like(xy)
        aa = np.full(47, ridge)
        ay = np.full(47, ridge * 0.5)
        for pair in pairs:
            x, y = _matrix(pair.baseline), _matrix(pair.target)
            good = _mask(pair.mask, len(x))
            if y.shape != x.shape or not np.isfinite(x).all() or not np.isfinite(y[good]).all():
                raise ValueError("Training expects a finite baseline and aligned finite target frames.")
            profile = profiles[pair.speaker]
            features, anchor = model._features(x, profile)
            f, a = features[good], anchor[good]
            residual = (y[good, 1:] - x[good, 1:]) / profile.scale
            w = 1.0 / (len(counts) * counts[pair.speaker] * good.sum())
            gram += w * (f.T @ f)
            xy += w * (f.T @ residual)
            xa += w * (f.T @ a)
            aa += w * np.sum(a * a, axis=0)
            ay += w * np.sum(a * residual, axis=0)
        bx, ba = np.hsplit(np.linalg.solve(gram, np.column_stack((xy, xa))), 2)
        strength = (ay - np.sum(xa * bx, axis=0)) / (aa - np.sum(xa * ba, axis=0))
        model.anchor_strength = np.clip(strength, 0.0, 1.25)
        model.coefficients = bx - ba * model.anchor_strength
        return model

    def predict(
        self, baseline_mel: np.ndarray, descriptor: SpeakerDescriptor, mask: np.ndarray | None = None
    ) -> np.ndarray:
        """Return corrected [T,48] Mel-DCT. The DC and every unselected row stay exact."""
        x = _matrix(baseline_mel)
        if not np.isfinite(x).all():
            raise ValueError("A finite full-utterance baseline is required.")
        result = x.copy()
        good = _mask(mask, len(x))
        if np.any(good):
            f, a = self._features(x, descriptor)
            correction = f[good] @ self.coefficients + a[good] * self.anchor_strength
            result[good, 1:] += np.clip(correction, -3.0, 3.0) * descriptor.scale
        return result
