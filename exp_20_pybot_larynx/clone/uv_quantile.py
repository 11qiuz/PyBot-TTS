"""Zero-ML unvoiced high-band distribution calibration (UVQ).

The English frication diagnosis measured 3.5-7 kHz unvoiced energy that was
6-22 dB above the target speaker's own recordings, while a single fixed
attenuation did not generalise to new sentences. This module fits, per target
speaker, the distribution of the unvoiced high-band ratio from the enrolment
recordings and maps the synthesis distribution onto it by quantile position.

Only `log_env` frames marked unvoiced are touched; F0, timing, voicing and
per-frame low-band energy stay exactly as the clone produced them.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from exp_20_pybot_larynx.larynx.synth import LarynxControl

LOW_HZ = (120.0, 1500.0)
HIGH_HZ = (3500.0, 7000.0)
TAPER_HZ = (2600.0, 3600.0, 6800.0, 7600.0)
ACTIVE_FRACTION = 1.0e-3
DEFAULT_CLIP_DB = 12.0
SMOOTH_FRAMES = 5
N_KNOTS = 17


def _band_power(env: np.ndarray, hz: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    power = np.exp(2.0 * env)
    return power[:, (hz >= band[0]) & (hz < band[1])].sum(axis=1)


def frame_ratio_db(env: np.ndarray, hz: np.ndarray) -> np.ndarray:
    """High-band to low-band energy ratio of every frame, in dB."""
    low = np.maximum(_band_power(env, hz, LOW_HZ), 1e-20)
    high = np.maximum(_band_power(env, hz, HIGH_HZ), 1e-20)
    return 10.0 * np.log10(high / low)


def active_mask(env: np.ndarray, hz: np.ndarray) -> np.ndarray:
    total = _band_power(env, hz, (0.0, hz[-1] + 1.0))
    return total > ACTIVE_FRACTION * float(np.max(total)) if total.size else np.zeros(len(env), bool)


def unvoiced_ratios(env: np.ndarray, voiced: np.ndarray, hz: np.ndarray) -> np.ndarray:
    selected = ~voiced & active_mask(env, hz)
    return frame_ratio_db(env, hz)[selected]


def _monotone(values: np.ndarray) -> np.ndarray:
    """Enforce strictly increasing knots so interpolation stays invertible."""
    values = np.asarray(values, dtype=np.float64)
    if values.size < 2:
        raise ValueError("Need at least two quantile knots")
    out = values.copy()
    for i in range(1, out.size):
        if out[i] <= out[i - 1]:
            out[i] = out[i - 1] + 1e-6
    return out


@dataclass(frozen=True)
class UnvoicedQuantiles:
    """Quantile map from the synthesis ratio distribution to the target's own."""

    positions: np.ndarray
    synth: np.ndarray
    target: np.ndarray
    n_synth_frames: int
    n_real_frames: int

    @classmethod
    def fit(cls, synth_ratios: np.ndarray, real_ratios: np.ndarray, *, n_knots: int = N_KNOTS) -> "UnvoicedQuantiles":
        synth = np.asarray(synth_ratios, dtype=np.float64)
        real = np.asarray(real_ratios, dtype=np.float64)
        if synth.size < 16 or real.size < 16:
            raise ValueError("Too few unvoiced frames to calibrate")
        positions = np.linspace(0.0, 1.0, max(3, int(n_knots)))
        return cls(
            positions=positions,
            synth=_monotone(np.quantile(synth, positions)),
            target=_monotone(np.quantile(real, positions)),
            n_synth_frames=int(synth.size),
            n_real_frames=int(real.size),
        )

    def delta_db(self, ratio_db: np.ndarray) -> np.ndarray:
        """Change needed so each frame lands at the matching target quantile."""
        values = np.asarray(ratio_db, dtype=np.float64)
        position = np.interp(values, self.synth, self.positions, left=0.0, right=1.0)
        return np.interp(position, self.positions, self.target, left=self.target[0], right=self.target[-1]) - values

    def to_dict(self) -> dict[str, Any]:
        return {
            "positions": self.positions.tolist(),
            "synth_db": self.synth.tolist(),
            "target_db": self.target.tolist(),
            "n_synth_frames": self.n_synth_frames,
            "n_real_frames": self.n_real_frames,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "UnvoicedQuantiles":
        return cls(
            positions=np.asarray(payload["positions"], dtype=np.float64),
            synth=np.asarray(payload["synth_db"], dtype=np.float64),
            target=np.asarray(payload["target_db"], dtype=np.float64),
            n_synth_frames=int(payload["n_synth_frames"]),
            n_real_frames=int(payload["n_real_frames"]),
        )


def _band_taper(hz: np.ndarray) -> np.ndarray:
    up = 0.5 - 0.5 * np.cos(np.pi * np.clip((hz - TAPER_HZ[0]) / (TAPER_HZ[1] - TAPER_HZ[0]), 0.0, 1.0))
    down = 0.5 + 0.5 * np.cos(np.pi * np.clip((hz - TAPER_HZ[2]) / (TAPER_HZ[3] - TAPER_HZ[2]), 0.0, 1.0))
    return up * down


def _smooth_runs(delta: np.ndarray, runs: list[slice], window: int) -> np.ndarray:
    """Moving average inside each unvoiced run so a nap does not leak across stops."""
    out = delta.copy()
    if window < 3:
        return out
    for run in runs:
        segment = delta[run]
        if segment.size < window:
            continue
        pad = np.pad(segment, (window // 2, window // 2), mode="edge")
        out[run] = np.convolve(pad, np.ones(window) / window, mode="valid")
    return out


def _runs(mask: np.ndarray) -> list[slice]:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return [slice(a, b) for a, b in zip(edges[::2], edges[1::2])]


def calibrate(
    ctrl: LarynxControl,
    quantiles: UnvoicedQuantiles,
    *,
    strength: float = 1.0,
    clip_db: float = DEFAULT_CLIP_DB,
    smooth_frames: int = SMOOTH_FRAMES,
    gate_db: float = 0.0,
) -> tuple[LarynxControl, dict[str, Any]]:
    """Apply the quantile map to unvoiced frames only. Returns a copy and diagnostics.

    `gate_db` keeps the calibration one-sided and selective: only frames that are
    more than `gate_db` above their target quantile are touched, so ordinary
    sibilants are left alone.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    out = ctrl.copy()
    if s <= 1e-4 or len(out.f0_hz) == 0:
        return out, {"strength": 0.0, "changed_frames": 0, "median_delta_db": 0.0}

    hz = np.fft.rfftfreq(int(out.n_fft), 1.0 / float(out.sr))
    uv = ~out.voiced
    if not np.any(uv):
        return out, {"strength": s, "changed_frames": 0, "median_delta_db": 0.0}

    ratio = frame_ratio_db(out.log_env, hz)
    delta = np.zeros(len(ratio), dtype=np.float64)
    raw = quantiles.delta_db(ratio[uv])
    if gate_db > 0.0:
        raw = np.where(raw < -float(gate_db), raw, 0.0)
    delta[uv] = np.clip(raw, -clip_db, clip_db) * s
    delta = _smooth_runs(delta, _runs(uv), smooth_frames)
    # Smoothing may bleed a little into the run edges; re-clip there.
    delta[uv] = np.clip(delta[uv], -clip_db * s, clip_db * s)
    delta[~uv] = 0.0

    # delta_db is the change needed to reach the target level, so add it in log-amplitude.
    out.log_env += (np.log(10.0) / 20.0) * delta[:, None] * _band_taper(hz)[None, :]
    changed = int(np.count_nonzero(np.abs(delta) > 1e-4))
    return out, {
        "strength": s,
        "changed_frames": changed,
        "median_delta_db": float(np.median(delta[uv])) if changed else 0.0,
        "max_delta_db": float(np.max(np.abs(delta))) if changed else 0.0,
    }


def save(quantiles: UnvoicedQuantiles, path: Path) -> None:
    path.write_text(json.dumps(quantiles.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load(path: Path) -> UnvoicedQuantiles:
    return UnvoicedQuantiles.from_dict(json.loads(path.read_text(encoding="utf-8")))
