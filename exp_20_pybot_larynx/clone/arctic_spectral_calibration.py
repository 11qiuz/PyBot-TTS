"""Speaker-specific rule for predicting envelope residuals from generated acoustic controls."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist

from exp_20_pybot_larynx import SR


def log_level(env):
    """Log RMS of each real filter envelope, including its conjugate bins."""
    power = np.exp(2 * env)
    return .5 * np.log(power[:, :1] + power[:, -1:] + 2 * power[:, 1:-1].sum(axis=1, keepdims=True))


def centered(env):
    return env - np.mean(env[:, 3:300], axis=1, keepdims=True)


def acoustic_features(control):
    env = control.log_env
    freqs = np.fft.rfftfreq(control.n_fft, 1 / SR)
    edges = 700 * (np.exp(np.linspace(np.log1p(80/700), np.log1p(7400/700), 25)) - 1)
    bands = np.column_stack([env[:, (freqs >= lo) & (freqs < hi)].mean(axis=1)
                             for lo, hi in zip(edges, edges[1:])])
    shape = bands - bands.mean(axis=1, keepdims=True)
    slow = gaussian_filter1d(shape, sigma=3, axis=0, mode="nearest")
    level = log_level(env).ravel()
    slope = np.gradient(slow, axis=0) if len(shape) > 1 else np.zeros_like(slow)
    return np.column_stack([shape, slow, slope,
                            level - np.percentile(level, 85), np.log(np.maximum(control.f0_hz, 50))])


@dataclass
class StateRegression:
    mean: np.ndarray
    scale: np.ndarray
    centers: np.ndarray
    weights: np.ndarray
    mean_delta: np.ndarray

    @staticmethod
    def design(z, centers):
        distance = cdist(z[:, :24], centers, metric="sqeuclidean") / 24
        radial = np.exp(-distance / .65)
        return np.column_stack([np.ones(len(z)), z, radial])

    @classmethod
    def fit(cls, x, delta):
        mean, scale = x.mean(0), np.maximum(x.std(0), .09)
        z = np.clip((x - mean) / scale, -4, 4)
        rng = np.random.default_rng(20261129)
        centers = z[rng.choice(len(z), size=min(100, len(z)), replace=False), :24].copy()
        for _ in range(5):
            sample = z[rng.choice(len(z), size=min(8000, len(z)), replace=False), :24]
            nearest = cdist(sample, centers, metric="sqeuclidean").argmin(1)
            for i in np.unique(nearest):
                centers[i] = sample[nearest == i].mean(0)
        a = cls.design(z, centers)
        penalty = np.full(a.shape[1], .001 * len(z))
        penalty[0] = .00001 * len(z)
        weights = np.linalg.solve(a.T @ a + np.diag(penalty), a.T @ delta)
        return cls(mean, scale, centers, weights, delta.mean(0))

    def predict(self, x):
        z = np.clip((x - self.mean) / self.scale, -4, 4)
        return self.design(z, self.centers) @ self.weights


@dataclass
class BroadRegression:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    mean_delta: np.ndarray

    @staticmethod
    def features(x):
        return x[:, :24].reshape(len(x), 6, 4).mean(axis=2)

    @classmethod
    def fit(cls, x, delta):
        bands = cls.features(x)
        mean = bands.mean(0)
        scale = np.maximum(.25, bands.std(0))
        mean_delta = delta.mean(0)
        z = (bands - mean) / scale
        weights = np.linalg.solve(z.T @ z + .20 * len(z) * np.eye(6), z.T @ (delta - mean_delta))
        return cls(mean, scale, weights, mean_delta)

    def predict(self, x):
        z = np.clip((self.features(x) - self.mean) / self.scale, -3, 3)
        return self.mean_delta + z @ self.weights


class ArcticCalibration:
    def __init__(self, models):
        self.models = models

    @classmethod
    def fit(cls, examples, regression=StateRegression):
        x, delta, voiced = [np.concatenate(t, axis=0) for t in zip(*examples)]
        return cls([regression.fit(x[voiced == flag], delta[voiced == flag]) for flag in (False, True)])

    def apply(self, control, mode="dynamic", strength=1.0):
        if not len(control.voiced):
            return control.copy()
        if mode not in ("dynamic", "static", "bandwidth") or not np.isfinite(strength):
            raise ValueError("Expected a supported calibration mode and finite strength")
        x = acoustic_features(control)
        correction = np.zeros_like(control.log_env)
        level = log_level(control.log_env).ravel()
        active = level > np.percentile(level, 90) - 4
        for flag, model in enumerate(self.models):
            use = (control.voiced == bool(flag)) & active
            if use.any():
                correction[use] = model.mean_delta if mode == "static" else model.predict(x[use])
        if mode == "bandwidth":
            hz = np.fft.rfftfreq(control.n_fft, 1 / SR)
            correction *= np.clip((hz-7100) / 500, 0., 1.)
        # Smooth the correction at activity/voicing transitions, leaving quiet frames intact.
        correction = gaussian_filter1d(correction, .8, axis=0, mode="nearest")
        env = control.log_env[active]
        changed = env + strength * np.clip(correction[active], -6, 6)
        result = control.copy()
        result.log_env[active] = changed + log_level(env) - log_level(changed)
        return result

    def save(self, path, *, profile_json=None):
        arrays = {f"{name}_{i}": value for i, model in enumerate(self.models)
                  for name, value in vars(model).items()}
        if profile_json is not None:
            arrays.update(profile=profile_json, format_version=1)
        np.savez_compressed(path, regression=type(self.models[0]).__name__, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            kind = str(archive["regression"]) if "regression" in archive else "StateRegression"
            regression = {"StateRegression": StateRegression, "BroadRegression": BroadRegression}[kind]
            return cls([regression(**{key: archive[f"{key}_{i}"] for key in regression.__annotations__})
                        for i in range(2)])
