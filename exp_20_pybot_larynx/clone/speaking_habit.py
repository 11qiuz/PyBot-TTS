"""Zero-ML zero-shot speaking habit extraction and language-safe imitation (`0.0 MB` ML weights).

Extracts speaker-specific speaking habits directly from raw 24 kHz audio clips without any
transcript or forced alignment:
  - Rhythm & rate (band-limited syllable rate, voiced/unvoiced run quantiles, pauses, breath groups)
  - F0 dynamics (median, IQR, frame |dF0/dt| p50/p90, declination, onset lift, final offset, moments)
  - Energy & dynamic voice quality (syllable loudness range, V/UV contrast, onset attack slope,
    F0-conditioned BAP6 & glottal tilt slopes, phrase-final creak/subharmonics, fricative centroid)

Transfers speaking habits onto planned utterance F0/timing and `LarynxControl` trajectories with
strict language elasticity guardrails so Mandarin (`zh`) tones, Japanese (`ja`) pitch-accent drops,
and Korean (`ko`) K-ToBI onset H/L distinctions are never inverted.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace as dc_replace
import base64
import json
import math
import struct
from typing import Any, Sequence

import numpy as np
from scipy.fft import rfftfreq
from scipy.signal import butter, resample_poly, sosfiltfilt

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.arbiter import NEPER_TO_DB
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_20_pybot_larynx.multilingual.schema import (
    PhoneEvent,
    lookup_ipa_info,
    strip_allophone_suffix,
)

_DB_TO_NEPER = 1.0 / NEPER_TO_DB
_FRAME_SEC = HOP / float(SR)
_FRAME_MS = 1000.0 * _FRAME_SEC
_FREQS = rfftfreq(N_FFT, 1.0 / SR)
_M_ACT_BAND = (_FREQS >= 150.0) & (_FREQS <= 7500.0)
_M_LVL_BAND = (_FREQS >= 250.0) & (_FREQS <= 7200.0)
_M_TILT_BAND = (_FREQS >= 120.0) & (_FREQS <= 8000.0)
_X_TILT_OCT = np.log2(_FREQS[_M_TILT_BAND] / 1000.0)
_X_TILT_C = _X_TILT_OCT - float(np.mean(_X_TILT_OCT))
_X_TILT_SS = float(np.sum(_X_TILT_C * _X_TILT_C))
_SYL_SOS_CACHE: dict[int, np.ndarray] = {}

# Language-specific elasticity bounds to protect phonemic tone / pitch-accent / K-ToBI topology.
_LANG_ELASTICITY: dict[str, dict[str, tuple[float, float] | float]] = {
    "zh": {
        "speed": (0.82, 1.20),
        "pause": (0.65, 1.45),
        "f0_range": (0.72, 1.38),
        "declin_delta": (-1.50, 1.50),
        "onset_delta": (-1.00, 1.00),
        "final_delta": (-1.20, 1.20),
        "macro_cap_st": 1.80,
    },
    "ja": {
        "speed": (0.84, 1.18),
        "pause": (0.65, 1.45),
        "f0_range": (0.72, 1.40),
        "declin_delta": (-1.50, 1.50),
        "onset_delta": (-0.90, 0.90),
        "final_delta": (-1.20, 1.20),
        "macro_cap_st": 1.70,
    },
    "ko": {
        "speed": (0.84, 1.18),
        "pause": (0.65, 1.45),
        "f0_range": (0.72, 1.40),
        "declin_delta": (-1.50, 1.50),
        "onset_delta": (-0.80, 0.80),
        "final_delta": (-1.20, 1.20),
        "macro_cap_st": 1.60,
    },
    "en": {
        "speed": (0.75, 1.30),
        "pause": (0.55, 1.65),
        "f0_range": (0.65, 1.55),
        "declin_delta": (-2.40, 2.40),
        "onset_delta": (-1.80, 1.80),
        "final_delta": (-2.00, 2.00),
        "macro_cap_st": 2.50,
    },
}


def _syl_band_sos(sr: int = SR) -> np.ndarray:
    sr_i = int(sr)
    if sr_i not in _SYL_SOS_CACHE:
        _SYL_SOS_CACHE[sr_i] = butter(4, [300.0, min(3000.0, sr_i * 0.45)], btype="band", fs=float(sr_i), output="sos")
    return _SYL_SOS_CACHE[sr_i]


def _safe_float(val: Any, default: float, lo: float = -1e9, hi: float = 1e9) -> float:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(v):
        return float(default)
    return float(max(lo, min(hi, v)))


def _safe_int(val: Any, default: int, lo: int = 0, hi: int = 10_000_000) -> int:
    try:
        v = int(val)
    except (TypeError, ValueError):
        return int(default)
    return int(max(lo, min(hi, v)))


def _safe_bap_slopes(raw: Any) -> list[float]:
    out = [0.0] * N_BAP
    if isinstance(raw, (list, tuple, np.ndarray)):
        for i in range(min(N_BAP, len(raw))):
            out[i] = _safe_float(raw[i], 0.0, -0.8, 0.8)
    return out


_COMPACT_SCALAR_KEYS: tuple[str, ...] = (
    "n_clips",
    "total_voiced_s",
    "total_active_s",
    "syllables_per_sec",
    "voiced_run_ms_p25",
    "voiced_run_ms_p50",
    "voiced_run_ms_p75",
    "unvoiced_run_ms_p25",
    "unvoiced_run_ms_p50",
    "unvoiced_run_ms_p75",
    "pause_ms_p50",
    "pause_ms_p90",
    "pause_ratio",
    "breath_group_spacing_s",
    "f0_median_hz",
    "f0_iqr_st",
    "df0_dt_p50_st_per_s",
    "df0_dt_p90_st_per_s",
    "phrase_declin_st_per_s",
    "onset_lift_st",
    "final_offset_st",
    "f0_skewness",
    "f0_kurtosis",
    "syllable_loudness_range_db",
    "voiced_unvoiced_contrast_db",
    "onset_attack_slope_db_per_s",
    "glottal_tilt_f0_slope_db_per_oct",
    "phrase_final_creak_incidence",
    "phrase_final_subharm_strength",
    "unvoiced_fricative_centroid_hz",
)

_DEFAULT_F0_CDF_Q10: tuple[float, ...] = (-3.2, -2.2, -1.4, -0.7, -0.1, 0.4, 1.0, 1.7, 2.5, 3.6)
_CDF_PROBS: tuple[float, ...] = (5.0, 15.0, 25.0, 35.0, 45.0, 55.0, 65.0, 75.0, 85.0, 95.0)

_QUANT_SCALAR_BOUNDS_V2: tuple[tuple[str, float, float], ...] = (
    ("syllables_per_sec", 1.5, 9.0),
    ("voiced_run_ms_p25", 10.0, 2000.0),
    ("voiced_run_ms_p50", 15.0, 4000.0),
    ("voiced_run_ms_p75", 20.0, 6000.0),
    ("unvoiced_run_ms_p25", 10.0, 500.0),
    ("unvoiced_run_ms_p50", 10.0, 800.0),
    ("unvoiced_run_ms_p75", 15.0, 1200.0),
    ("pause_ms_p50", 40.0, 2500.0),
    ("pause_ms_p90", 40.0, 4000.0),
    ("pause_ratio", 0.0, 0.65),
    ("breath_group_spacing_s", 0.3, 12.0),
    ("f0_median_hz", 55.0, 480.0),
    ("f0_iqr_st", 0.5, 14.0),
    ("df0_dt_p50_st_per_s", 0.5, 120.0),
    ("df0_dt_p90_st_per_s", 1.0, 250.0),
    ("phrase_declin_st_per_s", -8.0, 4.0),
    ("onset_lift_st", -6.0, 6.0),
    ("final_offset_st", -6.0, 6.0),
    ("f0_skewness", -4.0, 4.0),
    ("f0_kurtosis", -2.5, 10.0),
    ("syllable_loudness_range_db", 1.5, 22.0),
    ("voiced_unvoiced_contrast_db", 0.0, 28.0),
    ("onset_attack_slope_db_per_s", 10.0, 800.0),
    ("glottal_tilt_f0_slope_db_per_oct", -12.0, 12.0),
    ("phrase_final_creak_incidence", 0.0, 1.0),
    ("phrase_final_subharm_strength", 0.0, 0.16),
    ("unvoiced_fricative_centroid_hz", 800.0, 9500.0),
    ("sonorant_obstruent_dur_ratio", 0.8, 7.0),
    ("phrase_final_lengthening_ratio", 0.85, 2.20),
    ("syllable_npvi", 10.0, 95.0),
    ("onset_f0_slope_st_per_s", -25.0, 25.0),
    ("final_f0_slope_st_per_s", -30.0, 20.0),
    ("glottal_openness_rd_proxy", 0.55, 1.85),
    ("unvoiced_aspiration_rel_db", -28.0, 0.0),
)


def _pack_u16(val: float, lo: float, hi: float) -> int:
    u = float(np.clip((float(val) - lo) / max(1e-9, hi - lo), 0.0, 1.0))
    return int(round(u * 65535.0))


def _unpack_u16(code: int, lo: float, hi: float) -> float:
    return float(lo + (max(0, min(65535, int(code))) / 65535.0) * (hi - lo))


def _safe_bap_energy_slopes(raw: Any) -> list[float]:
    out = [0.0] * N_BAP
    if isinstance(raw, (list, tuple, np.ndarray)):
        for i in range(min(N_BAP, len(raw))):
            out[i] = _safe_float(raw[i], 0.0, -0.4, 0.4)
    return out


def _safe_f0_cdf_q10(raw: Any, f0_iqr_st: float = 4.2, f0_skew: float = 0.0) -> list[float]:
    if isinstance(raw, (list, tuple, np.ndarray)) and len(raw) == 10:
        vals = [_safe_float(raw[i], _DEFAULT_F0_CDF_Q10[i], -14.0, 14.0) for i in range(10)]
    else:
        scale = float(np.clip(float(f0_iqr_st) / 3.1, 0.35, 3.0))
        sk = float(np.clip(float(f0_skew), -2.0, 2.0))
        vals = [
            float(np.clip(scale * base + 0.25 * sk * ((i - 4.5) / 4.5) ** 2, -14.0, 14.0))
            for i, base in enumerate(_DEFAULT_F0_CDF_Q10)
        ]
    for i in range(1, 10):
        if vals[i] < vals[i - 1] + 0.02:
            vals[i] = min(14.0, vals[i - 1] + 0.02)
    return vals


@dataclass
class SpeakingHabitProfile:
    """Zero-ML transcript-free speaking habit profile (`0.0 MB` ML weights)."""

    version: int = 2
    n_clips: int = 0
    total_voiced_s: float = 0.0
    total_active_s: float = 0.0

    # Rhythm & rate
    syllables_per_sec: float = 4.3
    voiced_run_ms_p25: float = 110.0
    voiced_run_ms_p50: float = 210.0
    voiced_run_ms_p75: float = 360.0
    unvoiced_run_ms_p25: float = 45.0
    unvoiced_run_ms_p50: float = 75.0
    unvoiced_run_ms_p75: float = 120.0
    pause_ms_p50: float = 180.0
    pause_ms_p90: float = 360.0
    pause_ratio: float = 0.08
    breath_group_spacing_s: float = 2.0

    # F0 dynamics
    f0_median_hz: float = 200.0
    f0_iqr_st: float = 4.2
    df0_dt_p50_st_per_s: float = 8.0
    df0_dt_p90_st_per_s: float = 26.0
    phrase_declin_st_per_s: float = -1.2
    onset_lift_st: float = 0.6
    final_offset_st: float = -1.2
    f0_skewness: float = 0.0
    f0_kurtosis: float = 0.0

    # Energy & dynamic voice quality
    syllable_loudness_range_db: float = 7.5
    voiced_unvoiced_contrast_db: float = 10.0
    onset_attack_slope_db_per_s: float = 180.0
    bap6_f0_slope: list[float] = field(default_factory=lambda: [0.0] * N_BAP)
    glottal_tilt_f0_slope_db_per_oct: float = 0.0
    phrase_final_creak_incidence: float = 0.0
    phrase_final_subharm_strength: float = 0.0
    unvoiced_fricative_centroid_hz: float = 4200.0

    # M13 deep ZH+EN prosody, rhythm elasticity, 10-quantile F0 CDF & dynamic glottal fields
    sonorant_obstruent_dur_ratio: float = 2.6
    phrase_final_lengthening_ratio: float = 1.25
    syllable_npvi: float = 45.0
    f0_cdf_q10_st: list[float] = field(default_factory=lambda: list(_DEFAULT_F0_CDF_Q10))
    onset_f0_slope_st_per_s: float = 0.0
    final_f0_slope_st_per_s: float = -3.0
    bap6_energy_slope: list[float] = field(default_factory=lambda: [0.0] * N_BAP)
    glottal_openness_rd_proxy: float = 1.0
    unvoiced_aspiration_rel_db: float = -10.0

    ml_weights_mb: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize speaking habit statistics to a JSON-compatible dictionary."""
        f0_iqr = _safe_float(self.f0_iqr_st, 4.2, 0.5, 14.0)
        f0_sk = _safe_float(self.f0_skewness, 0.0, -4.0, 4.0)
        return {
            "version": int(self.version),
            "n_clips": int(self.n_clips),
            "total_voiced_s": round(_safe_float(self.total_voiced_s, 0.0, 0.0, 1e6), 4),
            "total_active_s": round(_safe_float(self.total_active_s, 0.0, 0.0, 1e6), 4),
            "syllables_per_sec": round(_safe_float(self.syllables_per_sec, 4.3, 1.5, 9.0), 4),
            "voiced_run_ms_p25": round(_safe_float(self.voiced_run_ms_p25, 110.0, 10.0, 2000.0), 2),
            "voiced_run_ms_p50": round(_safe_float(self.voiced_run_ms_p50, 210.0, 15.0, 4000.0), 2),
            "voiced_run_ms_p75": round(_safe_float(self.voiced_run_ms_p75, 360.0, 20.0, 6000.0), 2),
            "unvoiced_run_ms_p25": round(_safe_float(self.unvoiced_run_ms_p25, 45.0, 10.0, 500.0), 2),
            "unvoiced_run_ms_p50": round(_safe_float(self.unvoiced_run_ms_p50, 75.0, 10.0, 800.0), 2),
            "unvoiced_run_ms_p75": round(_safe_float(self.unvoiced_run_ms_p75, 120.0, 15.0, 1200.0), 2),
            "pause_ms_p50": round(_safe_float(self.pause_ms_p50, 180.0, 40.0, 2500.0), 2),
            "pause_ms_p90": round(_safe_float(self.pause_ms_p90, 360.0, 40.0, 4000.0), 2),
            "pause_ratio": round(_safe_float(self.pause_ratio, 0.08, 0.0, 0.65), 4),
            "breath_group_spacing_s": round(_safe_float(self.breath_group_spacing_s, 2.0, 0.3, 12.0), 4),
            "f0_median_hz": round(_safe_float(self.f0_median_hz, 200.0, 55.0, 480.0), 3),
            "f0_iqr_st": round(f0_iqr, 4),
            "df0_dt_p50_st_per_s": round(_safe_float(self.df0_dt_p50_st_per_s, 8.0, 0.5, 120.0), 3),
            "df0_dt_p90_st_per_s": round(_safe_float(self.df0_dt_p90_st_per_s, 26.0, 1.0, 250.0), 3),
            "phrase_declin_st_per_s": round(_safe_float(self.phrase_declin_st_per_s, -1.2, -8.0, 4.0), 4),
            "onset_lift_st": round(_safe_float(self.onset_lift_st, 0.6, -6.0, 6.0), 4),
            "final_offset_st": round(_safe_float(self.final_offset_st, -1.2, -6.0, 6.0), 4),
            "f0_skewness": round(f0_sk, 4),
            "f0_kurtosis": round(_safe_float(self.f0_kurtosis, 0.0, -2.5, 10.0), 4),
            "syllable_loudness_range_db": round(_safe_float(self.syllable_loudness_range_db, 7.5, 1.5, 22.0), 4),
            "voiced_unvoiced_contrast_db": round(_safe_float(self.voiced_unvoiced_contrast_db, 10.0, 0.0, 28.0), 4),
            "onset_attack_slope_db_per_s": round(_safe_float(self.onset_attack_slope_db_per_s, 180.0, 10.0, 800.0), 2),
            "bap6_f0_slope": [round(float(x), 5) for x in _safe_bap_slopes(self.bap6_f0_slope)],
            "glottal_tilt_f0_slope_db_per_oct": round(_safe_float(self.glottal_tilt_f0_slope_db_per_oct, 0.0, -12.0, 12.0), 4),
            "phrase_final_creak_incidence": round(_safe_float(self.phrase_final_creak_incidence, 0.0, 0.0, 1.0), 4),
            "phrase_final_subharm_strength": round(_safe_float(self.phrase_final_subharm_strength, 0.0, 0.0, 0.16), 4),
            "unvoiced_fricative_centroid_hz": round(_safe_float(self.unvoiced_fricative_centroid_hz, 4200.0, 800.0, 9500.0), 1),
            "sonorant_obstruent_dur_ratio": round(_safe_float(self.sonorant_obstruent_dur_ratio, 2.6, 0.8, 7.0), 4),
            "phrase_final_lengthening_ratio": round(_safe_float(self.phrase_final_lengthening_ratio, 1.25, 0.85, 2.20), 4),
            "syllable_npvi": round(_safe_float(self.syllable_npvi, 45.0, 10.0, 95.0), 3),
            "f0_cdf_q10_st": [round(float(x), 4) for x in _safe_f0_cdf_q10(self.f0_cdf_q10_st, f0_iqr, f0_sk)],
            "onset_f0_slope_st_per_s": round(_safe_float(self.onset_f0_slope_st_per_s, 0.0, -25.0, 25.0), 3),
            "final_f0_slope_st_per_s": round(_safe_float(self.final_f0_slope_st_per_s, -3.0, -30.0, 20.0), 3),
            "bap6_energy_slope": [round(float(x), 5) for x in _safe_bap_energy_slopes(self.bap6_energy_slope)],
            "glottal_openness_rd_proxy": round(_safe_float(self.glottal_openness_rd_proxy, 1.0, 0.55, 1.85), 4),
            "unvoiced_aspiration_rel_db": round(_safe_float(self.unvoiced_aspiration_rel_db, -10.0, -28.0, 0.0), 4),
            "ml_weights_mb": 0.0,
        }

    def to_compact_dict(self) -> dict[str, Any]:
        """Serialize speaking habit statistics in a compact v2 JSON dict (< 250 bytes)."""
        full = self.to_dict()
        q_vals: list[int] = [_pack_u16(full[k], lo, hi) for k, lo, hi in _QUANT_SCALAR_BOUNDS_V2]
        q_vals.extend(_pack_u16(x, -14.0, 14.0) for x in full["f0_cdf_q10_st"])
        q_vals.extend(_pack_u16(x, -0.4, 0.4) for x in full["bap6_energy_slope"])
        raw = struct.pack(
            "<3f50H",
            float(full["n_clips"]),
            float(full["total_voiced_s"]),
            float(full["total_active_s"]),
            *q_vals,
        )
        return {
            "v": int(max(2, full["version"])),
            "s": base64.b64encode(raw).decode("ascii"),
            "b": [round(float(x), 4) for x in full["bap6_f0_slope"]],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> SpeakingHabitProfile:
        """Reconstruct `SpeakingHabitProfile` with safe defaults for verbose, compact v1/v2, or empty/partial legacy dicts."""
        if isinstance(d, dict):
            doc: dict[str, Any] = {}
            s_val = d.get("s")
            if isinstance(s_val, str) and s_val:
                try:
                    raw = base64.b64decode(s_val.encode("ascii"))
                    if len(raw) == struct.calcsize("<3f50H"):
                        unpacked = struct.unpack("<3f50H", raw)
                        doc["n_clips"] = int(round(unpacked[0]))
                        doc["total_voiced_s"] = float(unpacked[1])
                        doc["total_active_s"] = float(unpacked[2])
                        q_idx = 3
                        for k, lo, hi in _QUANT_SCALAR_BOUNDS_V2:
                            doc[k] = _unpack_u16(unpacked[q_idx], lo, hi)
                            q_idx += 1
                        doc["f0_cdf_q10_st"] = [_unpack_u16(unpacked[q_idx + i], -14.0, 14.0) for i in range(10)]
                        q_idx += 10
                        doc["bap6_energy_slope"] = [_unpack_u16(unpacked[q_idx + i], -0.4, 0.4) for i in range(N_BAP)]
                except Exception:
                    pass
            elif isinstance(s_val, (list, tuple)):
                for idx, key in enumerate(_COMPACT_SCALAR_KEYS):
                    if idx < len(s_val):
                        doc[key] = s_val[idx]
            if "v" in d and "version" not in d:
                doc["version"] = d["v"]
            if isinstance(d.get("b"), (list, tuple)) and "bap6_f0_slope" not in d:
                doc["bap6_f0_slope"] = d["b"]
            # Verbose keys override compact fields when both are present.
            doc.update({k: v for k, v in d.items() if k not in ("v", "s", "b")})
        else:
            doc = {}

        f0_iqr_v = _safe_float(doc.get("f0_iqr_st"), 4.2, 0.5, 14.0)
        f0_sk_v = _safe_float(doc.get("f0_skewness"), 0.0, -4.0, 4.0)
        vr50 = _safe_float(doc.get("voiced_run_ms_p50"), 210.0, 15.0, 4000.0)
        ur50 = _safe_float(doc.get("unvoiced_run_ms_p50"), 75.0, 10.0, 800.0)
        vu_db = _safe_float(doc.get("voiced_unvoiced_contrast_db"), 10.0, 0.0, 28.0)
        default_so_ratio = float(np.clip(vr50 / max(20.0, ur50), 0.8, 7.0))

        return cls(
            version=_safe_int(doc.get("version"), 2, 1, 100),
            n_clips=_safe_int(doc.get("n_clips"), 0, 0, 1_000_000),
            total_voiced_s=_safe_float(doc.get("total_voiced_s"), 0.0, 0.0, 1e6),
            total_active_s=_safe_float(doc.get("total_active_s"), 0.0, 0.0, 1e6),
            syllables_per_sec=_safe_float(doc.get("syllables_per_sec"), 4.3, 1.5, 9.0),
            voiced_run_ms_p25=_safe_float(doc.get("voiced_run_ms_p25"), 110.0, 10.0, 2000.0),
            voiced_run_ms_p50=vr50,
            voiced_run_ms_p75=_safe_float(doc.get("voiced_run_ms_p75"), 360.0, 20.0, 6000.0),
            unvoiced_run_ms_p25=_safe_float(doc.get("unvoiced_run_ms_p25"), 45.0, 10.0, 500.0),
            unvoiced_run_ms_p50=ur50,
            unvoiced_run_ms_p75=_safe_float(doc.get("unvoiced_run_ms_p75"), 120.0, 15.0, 1200.0),
            pause_ms_p50=_safe_float(doc.get("pause_ms_p50"), 180.0, 40.0, 2500.0),
            pause_ms_p90=_safe_float(doc.get("pause_ms_p90"), 360.0, 40.0, 4000.0),
            pause_ratio=_safe_float(doc.get("pause_ratio"), 0.08, 0.0, 0.65),
            breath_group_spacing_s=_safe_float(doc.get("breath_group_spacing_s"), 2.0, 0.3, 12.0),
            f0_median_hz=_safe_float(doc.get("f0_median_hz"), 200.0, 55.0, 480.0),
            f0_iqr_st=f0_iqr_v,
            df0_dt_p50_st_per_s=_safe_float(doc.get("df0_dt_p50_st_per_s"), 8.0, 0.5, 120.0),
            df0_dt_p90_st_per_s=_safe_float(doc.get("df0_dt_p90_st_per_s"), 26.0, 1.0, 250.0),
            phrase_declin_st_per_s=_safe_float(doc.get("phrase_declin_st_per_s"), -1.2, -8.0, 4.0),
            onset_lift_st=_safe_float(doc.get("onset_lift_st"), 0.6, -6.0, 6.0),
            final_offset_st=_safe_float(doc.get("final_offset_st"), -1.2, -6.0, 6.0),
            f0_skewness=f0_sk_v,
            f0_kurtosis=_safe_float(doc.get("f0_kurtosis"), 0.0, -2.5, 10.0),
            syllable_loudness_range_db=_safe_float(doc.get("syllable_loudness_range_db"), 7.5, 1.5, 22.0),
            voiced_unvoiced_contrast_db=vu_db,
            onset_attack_slope_db_per_s=_safe_float(doc.get("onset_attack_slope_db_per_s"), 180.0, 10.0, 800.0),
            bap6_f0_slope=_safe_bap_slopes(doc.get("bap6_f0_slope")),
            glottal_tilt_f0_slope_db_per_oct=_safe_float(doc.get("glottal_tilt_f0_slope_db_per_oct"), 0.0, -12.0, 12.0),
            phrase_final_creak_incidence=_safe_float(doc.get("phrase_final_creak_incidence"), 0.0, 0.0, 1.0),
            phrase_final_subharm_strength=_safe_float(doc.get("phrase_final_subharm_strength"), 0.0, 0.0, 0.16),
            unvoiced_fricative_centroid_hz=_safe_float(doc.get("unvoiced_fricative_centroid_hz"), 4200.0, 800.0, 9500.0),
            sonorant_obstruent_dur_ratio=_safe_float(doc.get("sonorant_obstruent_dur_ratio"), default_so_ratio, 0.8, 7.0),
            phrase_final_lengthening_ratio=_safe_float(doc.get("phrase_final_lengthening_ratio"), 1.25, 0.85, 2.20),
            syllable_npvi=_safe_float(doc.get("syllable_npvi"), 45.0, 10.0, 95.0),
            f0_cdf_q10_st=_safe_f0_cdf_q10(doc.get("f0_cdf_q10_st"), f0_iqr_v, f0_sk_v),
            onset_f0_slope_st_per_s=_safe_float(doc.get("onset_f0_slope_st_per_s"), 0.0, -25.0, 25.0),
            final_f0_slope_st_per_s=_safe_float(doc.get("final_f0_slope_st_per_s"), -3.0, -30.0, 20.0),
            bap6_energy_slope=_safe_bap_energy_slopes(doc.get("bap6_energy_slope")),
            glottal_openness_rd_proxy=_safe_float(doc.get("glottal_openness_rd_proxy"), 1.0, 0.55, 1.85),
            unvoiced_aspiration_rel_db=_safe_float(doc.get("unvoiced_aspiration_rel_db"), -vu_db, -28.0, 0.0),
            ml_weights_mb=0.0,
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str) -> SpeakingHabitProfile:
        return cls.from_dict(json.loads(raw))


def _to_24k_mono(clip: Any, sr: int) -> np.ndarray:
    arr = np.asarray(clip, dtype=np.float64)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1 if arr.shape[-1] <= 8 else 0)
    arr = np.nan_to_num(arr.ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    sr_i = int(sr) if sr and sr > 0 else SR
    if sr_i != SR and len(arr) >= 8:
        g = math.gcd(SR, sr_i)
        arr = resample_poly(arr, SR // g, sr_i // g)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def _frame_energy_db(log_env: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    sub = log_env if mask is None else log_env[:, mask]
    pwr = np.mean(np.exp(2.0 * np.clip(sub, -16.0, 6.0)), axis=1)
    return 0.5 * NEPER_TO_DB * np.log(np.maximum(pwr, 1e-18))


def _frame_tilt_db_per_oct(log_env_v: np.ndarray) -> np.ndarray:
    if len(log_env_v) == 0 or _X_TILT_SS <= 1e-12:
        return np.zeros(len(log_env_v), dtype=np.float64)
    y = log_env_v[:, _M_TILT_BAND]
    yc = y - np.mean(y, axis=1, keepdims=True)
    slope_np = (yc @ _X_TILT_C) / _X_TILT_SS
    return np.clip(slope_np * NEPER_TO_DB, -16.0, 12.0)


def _run_bounds(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(mask) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    d = np.diff(np.pad(mask.astype(np.int8), (1, 1)))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _uv_centroids_hz(log_env_uv: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Compute [400, 10000] Hz spectral centroids over [400, 9500] Hz normalized unvoiced spectra."""
    if len(log_env_uv) == 0:
        return np.zeros(0, dtype=np.float64)
    m_lvl = (freqs >= 400.0) & (freqs <= 9500.0)
    u_norm = log_env_uv - np.mean(log_env_uv[:, m_lvl], axis=1, keepdims=True)
    m_c = (freqs >= 400.0) & (freqs <= 10000.0)
    mag = np.exp(np.clip(u_norm[:, m_c], -6.0, 4.0))
    return (mag @ freqs[m_c]) / np.maximum(np.sum(mag, axis=1), 1e-12)


def _quantiles_25_50_75(vals: Sequence[float], defaults: tuple[float, float, float]) -> tuple[float, float, float]:
    if len(vals) < 3:
        return defaults
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 3:
        return defaults
    p25, p50, p75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return float(p25), float(p50), float(p75)


def extract_speaking_habit(
    clips_24k: Sequence[np.ndarray],
    sr: int = SR,
    *,
    precomputed_frames: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None] | None = None,
) -> SpeakingHabitProfile:
    """Extract zero-ML `SpeakingHabitProfile` directly from raw speech clips (no transcript needed)."""
    if clips_24k is None:
        return SpeakingHabitProfile()

    waves_norm: list[np.ndarray] = []
    pre_list: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None] = []
    n_input_clips = 0
    for idx_c, c in enumerate(clips_24k):
        arr = _to_24k_mono(c, sr)
        if arr.size == 0:
            continue
        n_input_clips += 1
        rms = float(np.sqrt(np.mean(arr * arr) + 1e-18))
        if rms < 1e-6:
            continue
        # Normalize non-silent clip energy to -20 dBFS so syllable peak levels are comparable across clips.
        scale = (10.0 ** (-20.0 / 20.0)) / rms
        waves_norm.append(np.clip(arr * scale, -0.99, 0.99))
        pre_c = precomputed_frames[idx_c] if (precomputed_frames is not None and idx_c < len(precomputed_frames)) else None
        pre_list.append(pre_c)

    if not waves_norm:
        return SpeakingHabitProfile(n_clips=n_input_clips)

    sos = _syl_band_sos(SR)
    step_10ms = max(1, int(round(0.010 * SR)))
    win_25ms = max(step_10ms, int(round(0.025 * SR)))
    k_sm = np.hanning(10)
    k_sm /= np.sum(k_sm)

    tot_syl_peaks = 0
    tot_syl_active_s = 0.0
    syl_peak_dbs: list[float] = []

    voiced_run_ms: list[float] = []
    unvoiced_run_ms: list[float] = []
    pause_ms_list: list[float] = []
    pause_frames_tot = 0
    active_span_tot = 0
    breath_group_s_list: list[float] = []

    f0_voiced_chunks: list[np.ndarray] = []
    bap6_voiced_chunks: list[np.ndarray] = []
    tilt_voiced_chunks: list[np.ndarray] = []
    df0_dt_chunks: list[np.ndarray] = []
    declin_slopes: list[float] = []
    onset_lifts: list[float] = []
    final_offsets: list[float] = []

    v_lvl_dbs: list[np.ndarray] = []
    u_lvl_dbs: list[np.ndarray] = []
    attack_slopes: list[float] = []
    uv_centroids: list[np.ndarray] = []
    phrase_tail_creak_flags: list[np.ndarray] = []
    phrase_tail_bap0: list[np.ndarray] = []

    npvi_values: list[float] = []
    final_lengthening_ratios: list[float] = []
    onset_f0_slopes: list[float] = []
    final_f0_slopes: list[float] = []

    for wav_idx, wav in enumerate(waves_norm):
        # 1. Syllable envelope peaks & peak loudness dynamic range
        if len(wav) >= max(win_25ms * 6, 48):
            bp = sosfiltfilt(sos, wav)
            n_e_fr = 1 + (len(bp) - win_25ms) // step_10ms
            if n_e_fr >= 15:
                idx = np.arange(n_e_fr)[:, None] * step_10ms + np.arange(win_25ms)[None, :]
                rms_e = np.sqrt(np.mean(bp[idx] ** 2, axis=1) + 1e-18)
                sm = np.convolve(rms_e, k_sm, mode="same")
                p95 = float(np.percentile(sm, 95))
                if p95 > 1e-6:
                    tot_syl_active_s += float(np.sum(sm > 0.12 * p95)) * (step_10ms / float(SR))
                    min_val = 0.24 * p95
                    min_prom = 0.08 * p95
                    last_pk = -100
                    clip_pks: list[float] = []
                    clip_pk_idx: list[int] = []
                    for j in range(1, len(sm) - 1):
                        if sm[j] >= min_val and sm[j] > sm[j - 1] and sm[j] >= sm[j + 1]:
                            loc_min = float(np.min(sm[max(0, j - 6) : min(len(sm), j + 7)]))
                            if (sm[j] - loc_min) >= min_prom and (j - last_pk >= 13):
                                tot_syl_peaks += 1
                                last_pk = j
                                clip_pks.append(20.0 * math.log10(float(sm[j]) + 1e-12))
                                clip_pk_idx.append(j)
                    if len(clip_pks) >= 2:
                        clip_pk_med = float(np.median(clip_pks))
                        syl_peak_dbs.extend([p - clip_pk_med for p in clip_pks])
                    if len(clip_pk_idx) >= 3:
                        iois = np.diff(np.asarray(clip_pk_idx, dtype=np.float64)) * 10.0
                        iois = iois[(iois >= 80.0) & (iois <= 750.0)]
                        if len(iois) >= 2:
                            diffs = np.abs(np.diff(iois))
                            means = 0.5 * (iois[:-1] + iois[1:])
                            npvi_values.extend((100.0 * diffs / np.maximum(means, 1.0)).tolist())

        # 2. Frame-level HNM acoustic analysis (requires >= 45 ms so short-time STFT has >= 9 frames)
        if len(wav) < int(0.045 * SR):
            continue
        pre_tup = pre_list[wav_idx]
        if pre_tup is not None:
            log_env, f0_hz, voiced, bap6 = pre_tup
        else:
            try:
                log_env, f0_hz, voiced, bap6 = analyze_true_harmonic_env(
                    wav, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=1.0
                )
            except Exception:
                continue
        if len(f0_hz) < 4:
            continue

        log_env = np.nan_to_num(log_env, nan=-16.0, posinf=4.0, neginf=-16.0)
        f0_hz = np.nan_to_num(f0_hz, nan=0.0, posinf=0.0, neginf=0.0)
        bap6 = np.clip(np.nan_to_num(bap6, nan=0.5, posinf=0.985, neginf=0.004), 0.004, 0.985)

        v_mask = np.asarray(voiced, dtype=bool) & (f0_hz > 40.0) & (f0_hz < 520.0)
        e_act = np.mean(log_env[:, _M_ACT_BAND], axis=1)
        e_lvl_db = _frame_energy_db(log_env, _M_LVL_BAND)
        noise_lvl = float(np.percentile(e_act, 10))

        if np.any(v_mask):
            v_ref_lvl = float(np.median(e_act[v_mask]))
            active_m = v_mask | (e_act > max(v_ref_lvl - 4.8, noise_lvl + 1.0))
        else:
            p90_e = float(np.percentile(e_act, 90))
            if p90_e - noise_lvl < 0.8:
                continue
            active_m = e_act > (noise_lvl + 0.8)

        act_idx = np.flatnonzero(active_m)
        if act_idx.size < 6:
            continue
        a0, a1 = int(act_idx[0]), int(act_idx[-1]) + 1
        active_span_tot += a1 - a0

        # Active internal voiced/unvoiced runs and pauses
        v_sub = v_mask[a0:a1]
        vs_sub, ve_sub = _run_bounds(v_sub)
        for s_i, e_i in zip(vs_sub, ve_sub):
            if (e_i - s_i) >= 2:
                voiced_run_ms.append(float(e_i - s_i) * _FRAME_MS)

        u_act_sub = (~v_sub) & active_m[a0:a1]
        us_sub, ue_sub = _run_bounds(u_act_sub)
        for s_i, e_i in zip(us_sub, ue_sub):
            if 2 <= (e_i - s_i) <= 60:
                unvoiced_run_ms.append(float(e_i - s_i) * _FRAME_MS)

        sil_sub = ~active_m[a0:a1]
        ps_sub, pe_sub = _run_bounds(sil_sub)
        for s_i, e_i in zip(ps_sub, pe_sub):
            plen = int(e_i - s_i)
            if 12 <= plen <= 400:
                pause_frames_tot += plen
                pause_ms_list.append(float(plen) * _FRAME_MS)

        # Breath groups separated by pauses >= 150 ms (30 frames)
        bg_mask = active_m[a0:a1].copy()
        for s_i, e_i in zip(ps_sub, pe_sub):
            if (e_i - s_i) < 30:
                bg_mask[s_i:e_i] = True
        bs_sub, be_sub = _run_bounds(bg_mask)
        for s_i, e_i in zip(bs_sub, be_sub):
            dur_s = float(e_i - s_i) * _FRAME_SEC
            if dur_s >= 0.25:
                breath_group_s_list.append(dur_s)

        # Active unvoiced centroids & V/UV level contrast
        u_act = (~v_mask) & active_m
        if np.any(v_mask):
            v_lvl_dbs.append(e_lvl_db[v_mask])
        if np.any(u_act):
            u_lvl_dbs.append(e_lvl_db[u_act])
            cents = _uv_centroids_hz(log_env[u_act], _FREQS)
            if cents.size > 0:
                uv_centroids.append(cents[np.isfinite(cents)])

        if not np.any(v_mask):
            continue

        f0_v = f0_hz[v_mask]
        f0_voiced_chunks.append(f0_v)
        bap6_voiced_chunks.append(bap6[v_mask])
        tilt_voiced_chunks.append(_frame_tilt_db_per_oct(log_env[v_mask]))

        # Onset attack slope & |dF0/dt| over contiguous voiced runs
        vs_full, ve_full = _run_bounds(v_mask)
        for s_i, e_i in zip(vs_full, ve_full):
            run_len = int(e_i - s_i)
            if run_len >= 4:
                df0 = np.diff(12.0 * np.log2(f0_hz[s_i:e_i]))
                df0 = df0[np.abs(df0) <= 3.5]
                if df0.size > 0:
                    df0_dt_chunks.append(np.abs(df0) / _FRAME_SEC)
            # Onset attack after >= 3 unvoiced/silent frames
            if run_len >= 6 and s_i >= 3 and not np.any(v_mask[s_i - 3 : s_i]):
                w0 = max(0, s_i - 2)
                w1 = min(len(e_lvl_db), s_i + 6)
                seg_e = e_lvl_db[w0:w1]
                if len(seg_e) >= 4:
                    i_min = int(np.argmin(seg_e[: max(2, len(seg_e) // 2)]))
                    i_max = i_min + int(np.argmax(seg_e[i_min:]))
                    if i_max > i_min:
                        rise_db = float(seg_e[i_max] - seg_e[i_min])
                        if rise_db > 1.0:
                            attack_slopes.append(rise_db / ((i_max - i_min) * _FRAME_SEC))

        # Breath-group F0 declination, onset lift, final offset, and phrase-final creak
        bridged = v_mask.copy()
        for s_g, e_g in zip(ve_full[:-1], vs_full[1:]):
            if (e_g - s_g) <= 36:  # <= 180 ms gap
                bridged[s_g:e_g] = True
        clip_med_f0 = float(np.median(f0_v))
        clip_p25_f0 = float(np.percentile(f0_v, 25))
        bs_v, be_v = _run_bounds(bridged)
        for bs, be in zip(bs_v, be_v):
            if (be - bs) * _FRAME_SEC < 0.35:
                continue
            sub_idx = np.flatnonzero(v_mask[bs:be]) + bs
            if sub_idx.size < 16:
                continue
            t_s = sub_idx * _FRAME_SEC
            y_st = 12.0 * np.log2(f0_hz[sub_idx] / max(50.0, clip_med_f0))
            bg_med_st = float(np.median(y_st))
            t_c = t_s - float(np.mean(t_s))
            denom = float(np.sum(t_c * t_c))
            if denom > 1e-4:
                slope_st_s = float(np.sum(t_c * (y_st - float(np.mean(y_st)))) / denom)
                if math.isfinite(slope_st_s):
                    declin_slopes.append(slope_st_s)
            k_edge = max(3, min(24, sub_idx.size // 5))
            onset_lifts.append(float(np.median(y_st[:k_edge]) - bg_med_st))
            final_offsets.append(float(np.median(y_st[-k_edge:]) - bg_med_st))

            # M13: local onset (<= 180 ms) & phrase-final (<= 220 ms) F0 slopes + phrase-final lengthening
            on_fr = min(len(sub_idx), max(4, min(36, sub_idx.size // 3)))
            t_on = (sub_idx[:on_fr] - sub_idx[0]).astype(np.float64) * _FRAME_SEC
            t_on_c = t_on - float(np.mean(t_on))
            denom_on = float(np.sum(t_on_c * t_on_c))
            if denom_on > 1e-5:
                sl_on = float(np.sum(t_on_c * (y_st[:on_fr] - float(np.mean(y_st[:on_fr])))) / denom_on)
                if math.isfinite(sl_on):
                    onset_f0_slopes.append(sl_on)

            fn_fr = min(len(sub_idx), max(4, min(44, sub_idx.size // 3)))
            t_fn = (sub_idx[-fn_fr:] - sub_idx[-fn_fr]).astype(np.float64) * _FRAME_SEC
            t_fn_c = t_fn - float(np.mean(t_fn))
            denom_fn = float(np.sum(t_fn_c * t_fn_c))
            if denom_fn > 1e-5:
                sl_fn = float(np.sum(t_fn_c * (y_st[-fn_fr:] - float(np.mean(y_st[-fn_fr:])))) / denom_fn)
                if math.isfinite(sl_fn):
                    final_f0_slopes.append(sl_fn)

            bg_vs, bg_ve = _run_bounds(v_mask[bs:be])
            bg_durs = [float(e_r - s_r) * _FRAME_MS for s_r, e_r in zip(bg_vs, bg_ve) if (e_r - s_r) >= 4]
            if len(bg_durs) >= 3:
                med_medial = float(np.median(bg_durs[:-1]))
                if med_medial >= 25.0:
                    final_lengthening_ratios.append(bg_durs[-1] / med_medial)

            tail_idx = sub_idx[-max(4, min(30, sub_idx.size // 4)) :]
            tail_f0 = f0_hz[tail_idx]
            tail_b0 = bap6[tail_idx, 0]
            tail_df0 = np.abs(np.pad(np.diff(12.0 * np.log2(np.maximum(40.0, tail_f0))), (1, 0), mode="edge"))
            low_thresh = min(170.0, max(clip_p25_f0, clip_med_f0 * (2.0 ** (-1.5 / 12.0))))
            creak_f = (tail_f0 <= low_thresh) & ((tail_b0 >= 0.08) | (tail_df0 >= 0.75))
            phrase_tail_creak_flags.append(creak_f)
            phrase_tail_bap0.append(tail_b0)

    # Aggregate rhythm & rate
    syl_rate = (
        float(np.clip(tot_syl_peaks / tot_syl_active_s, 1.5, 9.0))
        if (tot_syl_active_s >= 0.5 and tot_syl_peaks >= 2)
        else 4.3
    )
    vr_25, vr_50, vr_75 = _quantiles_25_50_75(voiced_run_ms, (110.0, 210.0, 360.0))
    ur_25, ur_50, ur_75 = _quantiles_25_50_75(unvoiced_run_ms, (45.0, 75.0, 120.0))
    if pause_ms_list:
        p_arr = np.asarray(pause_ms_list, dtype=np.float64)
        pause_p50 = float(np.percentile(p_arr, 50.0))
        pause_p90 = float(np.percentile(p_arr, 90.0))
    else:
        pause_p50, pause_p90 = 180.0, 360.0
    pause_ratio = (
        float(np.clip(pause_frames_tot / float(active_span_tot), 0.0, 0.65))
        if active_span_tot > 0
        else 0.08
    )
    bg_spacing = float(np.median(breath_group_s_list)) if breath_group_s_list else 2.0

    # Aggregate F0 dynamics
    if f0_voiced_chunks:
        f0_all = np.concatenate(f0_voiced_chunks)
        f0_med = float(np.median(f0_all))
        f0_st = 12.0 * np.log2(f0_all / max(50.0, f0_med))
        f0_iqr_st = (
            float(np.percentile(f0_st, 75.0) - np.percentile(f0_st, 25.0))
            if f0_st.size >= 4
            else 4.2
        )
        std_st = float(np.std(f0_st))
        if f0_st.size >= 16 and std_st >= 0.15:
            z = (f0_st - float(np.mean(f0_st))) / std_st
            f0_skew = float(np.mean(z ** 3))
            f0_kurt = float(np.mean(z ** 4) - 3.0)
        else:
            f0_skew, f0_kurt = 0.0, 0.0
    else:
        f0_all = np.zeros(0, dtype=np.float64)
        f0_med = 200.0
        f0_iqr_st = 4.2
        f0_skew, f0_kurt = 0.0, 0.0

    if df0_dt_chunks:
        df0_all = np.concatenate(df0_dt_chunks)
        df0_p50 = float(np.percentile(df0_all, 50.0))
        df0_p90 = float(np.percentile(df0_all, 90.0))
    else:
        df0_p50, df0_p90 = 8.0, 26.0

    declin_med = float(np.median(declin_slopes)) if declin_slopes else -1.2
    onset_med = float(np.median(onset_lifts)) if onset_lifts else 0.6
    final_med = float(np.median(final_offsets)) if final_offsets else -1.2

    # Aggregate energy & dynamic voice quality
    if len(syl_peak_dbs) >= 4:
        pk_arr = np.asarray(syl_peak_dbs, dtype=np.float64)
        loud_rng_db = float(np.percentile(pk_arr, 90.0) - np.percentile(pk_arr, 10.0))
    elif v_lvl_dbs:
        v_cat = np.concatenate(v_lvl_dbs)
        loud_rng_db = float(np.percentile(v_cat, 90.0) - np.percentile(v_cat, 10.0)) if v_cat.size >= 8 else 7.5
    else:
        loud_rng_db = 7.5

    if v_lvl_dbs and u_lvl_dbs:
        vu_contrast = float(np.median(np.concatenate(v_lvl_dbs)) - np.median(np.concatenate(u_lvl_dbs)))
    else:
        vu_contrast = 10.0

    attack_med = float(np.median(attack_slopes)) if attack_slopes else 180.0

    bap6_slope = [0.0] * N_BAP
    bap6_e_slope = [0.0] * N_BAP
    tilt_slope = 0.0
    tilt_med = -3.6
    if tilt_voiced_chunks:
        tilt_all = np.concatenate(tilt_voiced_chunks)
        if tilt_all.size > 0:
            tilt_med = float(np.median(tilt_all))
    if f0_all.size >= 16:
        f0_oct = np.log2(f0_all / max(50.0, f0_med))
        f0_oct_c = f0_oct - float(np.mean(f0_oct))
        var_oct = float(np.var(f0_oct))
        bap_all = np.concatenate(bap6_voiced_chunks, axis=0)
        bap_c = bap_all - np.mean(bap_all, axis=0, keepdims=True)
        if var_oct >= 0.0016:  # >= ~0.5 st std
            denom_oct = float(np.sum(f0_oct_c * f0_oct_c)) + 0.01 * float(len(f0_oct_c))
            slopes_b = (f0_oct_c @ bap_c) / denom_oct
            bap6_slope = [_safe_float(x, 0.0, -0.8, 0.8) for x in slopes_b]

            if tilt_voiced_chunks:
                tilt_c = tilt_all - float(np.mean(tilt_all))
                tilt_slope = _safe_float(float(np.dot(f0_oct_c, tilt_c)) / denom_oct, 0.0, -12.0, 12.0)

        if v_lvl_dbs:
            ev_all = np.concatenate(v_lvl_dbs)
            if len(ev_all) == len(f0_all):
                ev_c = ev_all - float(np.median(ev_all))
                if var_oct >= 0.0016:
                    sl_e = float(np.dot(f0_oct_c, ev_c)) / (float(np.sum(f0_oct_c * f0_oct_c)) + 1e-6)
                    ev_c = ev_c - sl_e * f0_oct_c
                ev_norm = np.clip(ev_c / 6.0, -1.5, 1.5)
                ev_norm_c = ev_norm - float(np.mean(ev_norm))
                denom_e = float(np.sum(ev_norm_c * ev_norm_c)) + 0.02 * float(len(ev_norm_c))
                if float(np.var(ev_norm_c)) >= 0.005:
                    slopes_be = (ev_norm_c @ bap_c) / denom_e
                    bap6_e_slope = [_safe_float(x, 0.0, -0.4, 0.4) for x in slopes_be]

    if phrase_tail_creak_flags:
        creak_flags = np.concatenate(phrase_tail_creak_flags)
        creak_inc = float(np.mean(creak_flags))
        tail_b0_all = np.concatenate(phrase_tail_bap0)
        b0_creak = float(np.median(tail_b0_all[creak_flags])) if np.any(creak_flags) else float(np.median(tail_b0_all))
        pitch_wt = float(np.clip((185.0 - f0_med) / 75.0, 0.25, 1.0))
        bap_wt = float(np.clip((b0_creak - 0.04) / 0.26, 0.25, 1.0))
        subharm_str = float(np.clip(0.15 * creak_inc * pitch_wt * (0.5 + 0.5 * bap_wt), 0.0, 0.16))
    else:
        creak_inc = 0.0
        subharm_str = 0.0

    if uv_centroids:
        c_cat = np.concatenate(uv_centroids)
        uv_cent_hz = float(np.median(c_cat)) if c_cat.size > 0 else 4200.0
    else:
        uv_cent_hz = 4200.0

    so_dur_ratio = float(np.clip(vr_50 / max(20.0, ur_50), 0.8, 7.0))
    fl_ratio = float(np.clip(float(np.median(final_lengthening_ratios)), 0.85, 2.20)) if final_lengthening_ratios else 1.25
    npvi_val = float(np.clip(float(np.mean(npvi_values)), 10.0, 95.0)) if len(npvi_values) >= 2 else 45.0
    if f0_all.size >= 10:
        q10_raw = np.percentile(f0_st, list(_CDF_PROBS))
        f0_cdf_q10 = _safe_f0_cdf_q10(q10_raw.tolist(), f0_iqr_st, f0_skew)
    else:
        f0_cdf_q10 = _safe_f0_cdf_q10(None, f0_iqr_st, f0_skew)
    onset_slope_med = float(np.clip(float(np.median(onset_f0_slopes)), -25.0, 25.0)) if onset_f0_slopes else 0.0
    final_slope_med = float(np.clip(float(np.median(final_f0_slopes)), -30.0, 20.0)) if final_f0_slopes else -3.0
    rd_proxy = float(np.clip(1.0 - 0.14 * (tilt_med - (-3.6)), 0.55, 1.85))
    uv_asp_db = float(np.clip(-vu_contrast, -28.0, 0.0))

    return SpeakingHabitProfile.from_dict(
        {
            "version": 2,
            "n_clips": n_input_clips,
            "total_voiced_s": float(f0_all.size) * _FRAME_SEC,
            "total_active_s": float(active_span_tot) * _FRAME_SEC,
            "syllables_per_sec": syl_rate,
            "voiced_run_ms_p25": vr_25,
            "voiced_run_ms_p50": vr_50,
            "voiced_run_ms_p75": vr_75,
            "unvoiced_run_ms_p25": ur_25,
            "unvoiced_run_ms_p50": ur_50,
            "unvoiced_run_ms_p75": ur_75,
            "pause_ms_p50": pause_p50,
            "pause_ms_p90": pause_p90,
            "pause_ratio": pause_ratio,
            "breath_group_spacing_s": bg_spacing,
            "f0_median_hz": f0_med,
            "f0_iqr_st": f0_iqr_st,
            "df0_dt_p50_st_per_s": df0_p50,
            "df0_dt_p90_st_per_s": df0_p90,
            "phrase_declin_st_per_s": declin_med,
            "onset_lift_st": onset_med,
            "final_offset_st": final_med,
            "f0_skewness": f0_skew,
            "f0_kurtosis": f0_kurt,
            "syllable_loudness_range_db": loud_rng_db,
            "voiced_unvoiced_contrast_db": vu_contrast,
            "onset_attack_slope_db_per_s": attack_med,
            "bap6_f0_slope": bap6_slope,
            "glottal_tilt_f0_slope_db_per_oct": tilt_slope,
            "phrase_final_creak_incidence": creak_inc,
            "phrase_final_subharm_strength": subharm_str,
            "unvoiced_fricative_centroid_hz": uv_cent_hz,
            "sonorant_obstruent_dur_ratio": so_dur_ratio,
            "phrase_final_lengthening_ratio": fl_ratio,
            "syllable_npvi": npvi_val,
            "f0_cdf_q10_st": f0_cdf_q10,
            "onset_f0_slope_st_per_s": onset_slope_med,
            "final_f0_slope_st_per_s": final_slope_med,
            "bap6_energy_slope": bap6_e_slope,
            "glottal_openness_rd_proxy": rd_proxy,
            "unvoiced_aspiration_rel_db": uv_asp_db,
            "ml_weights_mb": 0.0,
        }
    )


def _voiced_event_medians(
    f0_hz: np.ndarray,
    voiced: np.ndarray,
    events: Sequence[PhoneEvent],
) -> list[tuple[PhoneEvent, float]]:
    n_fr = len(f0_hz)
    out: list[tuple[PhoneEvent, float]] = []
    for ev in events:
        if ev.is_pause:
            continue
        a = max(0, min(n_fr, int(ev.start_fr)))
        b = max(a, min(n_fr, int(ev.end_fr)))
        vm = voiced[a:b] & (f0_hz[a:b] > 40.0)
        if int(np.sum(vm)) >= 2:
            out.append((ev, float(np.median(12.0 * np.log2(f0_hz[a:b][vm] / 200.0)))))
    return out


def _check_topology_invariants(
    lang: str,
    orig_f0: np.ndarray,
    new_f0: np.ndarray,
    voiced: np.ndarray,
    events: Sequence[PhoneEvent] | None,
) -> bool:
    """Verify zh tones, en lexical stress prominence, ja pitch-accent drops, and ko K-ToBI H/L."""
    if not events or lang not in ("zh", "en", "ja", "ko"):
        return True
    n_fr = len(orig_f0)
    if lang == "zh":
        for ev in events:
            if ev.is_pause or not ev.is_vowel:
                continue
            a = max(0, min(n_fr, int(ev.start_fr)))
            b = max(a, min(n_fr, int(ev.end_fr)))
            idx = a + np.flatnonzero(voiced[a:b] & (orig_f0[a:b] > 40.0) & (new_f0[a:b] > 40.0))
            if idx.size < 4:
                continue
            k = max(2, idx.size // 3)
            d_orig = float(np.median(12.0 * np.log2(orig_f0[idx[-k:]] / orig_f0[idx[:k]].mean())))
            if abs(d_orig) < 0.45:
                continue
            d_new = float(np.median(12.0 * np.log2(new_f0[idx[-k:]] / new_f0[idx[:k]].mean())))
            if d_orig * d_new <= 0.0 or abs(d_new) < 0.55 * abs(d_orig):
                return False
        return True

    orig_meds = _voiced_event_medians(orig_f0, voiced, events)
    new_meds = _voiced_event_medians(new_f0, voiced, events)
    if len(orig_meds) != len(new_meds) or len(orig_meds) < 2:
        return True

    if lang == "en":
        vow_pairs = [
            ((e0, m0), (e1, m1), (en0, mn0), (en1, mn1))
            for ((e0, m0), (en0, mn0)), ((e1, m1), (en1, mn1)) in zip(
                zip(orig_meds, new_meds), list(zip(orig_meds, new_meds))[1:]
            )
            if e0.is_vowel and e1.is_vowel
        ]
        for (e0, m0), (e1, m1), (_, mn0), (_, mn1) in vow_pairs:
            diff_orig = m0 - m1
            if (e0.prosody_tag != e1.prosody_tag or abs(diff_orig) >= 1.2) and abs(diff_orig) >= 0.50:
                diff_new = mn0 - mn1
                if diff_orig * diff_new <= 0.0 or abs(diff_new) < 0.55 * abs(diff_orig):
                    return False
        return True

    if lang == "ja":
        vow_pairs = [
            ((e0, m0), (e1, m1), (en0, mn0), (en1, mn1))
            for ((e0, m0), (en0, mn0)), ((e1, m1), (en1, mn1)) in zip(
                zip(orig_meds, new_meds), list(zip(orig_meds, new_meds))[1:]
            )
        ]
        for (e0, m0), (e1, m1), (_, mn0), (_, mn1) in vow_pairs:
            # Protect H/nucleus -> L/post-drop pitch-accent drops
            drop_orig = m0 - m1
            if (e0.prosody_tag >= 1 and e1.prosody_tag == 0 and drop_orig >= 0.45) or drop_orig >= 1.2:
                drop_new = mn0 - mn1
                if drop_new <= 0.0 or drop_new < 0.55 * drop_orig:
                    return False
        return True

    if lang == "ko":
        vow_orig = [(e, m) for e, m in orig_meds if e.is_vowel]
        vow_new = [(e, m) for e, m in new_meds if e.is_vowel]
        if len(vow_orig) != len(vow_new):
            return True
        for i in range(len(vow_orig) - 1):
            e0, m0 = vow_orig[i]
            e1, m1 = vow_orig[i + 1]
            diff_orig = m0 - m1
            if abs(diff_orig) >= 0.55:
                diff_new = vow_new[i][1] - vow_new[i + 1][1]
                if diff_orig * diff_new <= 0.0 or abs(diff_new) < 0.55 * abs(diff_orig):
                    return False
        return True

    return True


def _split_breath_groups(
    voiced: np.ndarray,
    f0_hz: np.ndarray,
    events: Sequence[PhoneEvent] | None,
) -> list[tuple[int, int]]:
    n_fr = len(f0_hz)
    if n_fr == 0:
        return []
    vm = voiced & (f0_hz > 40.0)
    if not np.any(vm):
        return []

    if events:
        splits: list[int] = [0]
        for ev in events:
            if ev.is_pause and (int(ev.end_fr) - int(ev.start_fr)) >= 16:
                splits.append(max(0, min(n_fr, int(ev.end_fr))))
        splits.append(n_fr)
        splits = sorted(set(splits))
        groups = [(a, b) for a, b in zip(splits[:-1], splits[1:]) if b > a and np.any(vm[a:b])]
        if groups:
            return groups

    # Fallback: bridge voiced runs across <= 180 ms (36 frames) gaps
    vs, ve = _run_bounds(vm)
    bridged = vm.copy()
    for sg, eg in zip(ve[:-1], vs[1:]):
        if (eg - sg) <= 36:
            bridged[sg:eg] = True
    bs, be = _run_bounds(bridged)
    return [(int(a), int(b)) for a, b in zip(bs, be) if b > a]


def apply_habit_to_plan(
    src_habit: SpeakingHabitProfile | None,
    tgt_habit: SpeakingHabitProfile | None,
    *,
    lang: str = "zh",
    strength: float = 0.65,
    f0_hz: np.ndarray | None = None,
    voiced: np.ndarray | None = None,
    events: Sequence[PhoneEvent] | None = None,
    apply_range_and_declin: bool = True,
    sr: int = SR,
    hop: int = HOP,
) -> dict[str, Any]:
    """Compute language-safe timing & phrase-level F0 shaping with elasticity guardrails."""
    lang_norm = str(lang or "zh").strip().lower()
    limits = _LANG_ELASTICITY.get(lang_norm, _LANG_ELASTICITY["zh"])
    s = float(np.clip(_safe_float(strength, 0.65, 0.0, 1.0), 0.0, 1.0))

    if src_habit is None or tgt_habit is None or s <= 1e-4:
        f0_copy = np.asarray(f0_hz, dtype=np.float64).copy() if f0_hz is not None else None
        return {
            "lang": lang_norm,
            "strength": s,
            "speed_scale": 1.0,
            "pause_scale": 1.0,
            "f0_range_ratio": 1.0,
            "declin_delta_st_per_s": 0.0,
            "onset_lift_delta_st": 0.0,
            "final_offset_delta_st": 0.0,
            "guardrail_clamped": False,
            "f0_hz": f0_copy,
        }

    sp_lo, sp_hi = limits["speed"]  # type: ignore[misc]
    pa_lo, pa_hi = limits["pause"]  # type: ignore[misc]
    rg_lo, rg_hi = limits["f0_range"]  # type: ignore[misc]
    dc_lo, dc_hi = limits["declin_delta"]  # type: ignore[misc]
    on_lo, on_hi = limits["onset_delta"]  # type: ignore[misc]
    fn_lo, fn_hi = limits["final_delta"]  # type: ignore[misc]
    macro_cap = float(limits["macro_cap_st"])

    raw_speed = float(tgt_habit.syllables_per_sec) / max(1.5, float(src_habit.syllables_per_sec))
    raw_pause_dur = float(tgt_habit.pause_ms_p50) / max(40.0, float(src_habit.pause_ms_p50))
    raw_pause_rat = (float(tgt_habit.pause_ratio) + 0.04) / max(0.04, float(src_habit.pause_ratio) + 0.04)
    raw_pause = 0.70 * raw_pause_dur + 0.30 * raw_pause_rat

    speed_unc = 1.0 + s * (raw_speed - 1.0)
    pause_unc = 1.0 + s * (raw_pause - 1.0)
    speed_scale = float(np.clip(speed_unc, sp_lo, sp_hi))
    pause_scale = float(np.clip(pause_unc, pa_lo, pa_hi))

    raw_rng = float(tgt_habit.f0_iqr_st) / max(0.8, float(src_habit.f0_iqr_st))
    range_unc = 1.0 + s * (raw_rng - 1.0)
    f0_range_ratio = float(np.clip(range_unc, rg_lo, rg_hi)) if apply_range_and_declin else 1.0

    declin_unc = s * (float(tgt_habit.phrase_declin_st_per_s) - float(src_habit.phrase_declin_st_per_s))
    onset_unc = s * (float(tgt_habit.onset_lift_st) - float(src_habit.onset_lift_st))
    final_unc = s * (float(tgt_habit.final_offset_st) - float(src_habit.final_offset_st))

    declin_delta = float(np.clip(declin_unc, dc_lo, dc_hi)) if apply_range_and_declin else 0.0
    onset_delta = float(np.clip(onset_unc, on_lo, on_hi))
    final_delta = float(np.clip(final_unc, fn_lo, fn_hi))

    clamped = bool(
        abs(speed_scale - speed_unc) > 1e-6
        or abs(pause_scale - pause_unc) > 1e-6
        or (apply_range_and_declin and abs(f0_range_ratio - range_unc) > 1e-6)
        or (apply_range_and_declin and abs(declin_delta - declin_unc) > 1e-6)
        or abs(onset_delta - onset_unc) > 1e-6
        or abs(final_delta - final_unc) > 1e-6
    )

    shaped_f0: np.ndarray | None = None
    if f0_hz is not None:
        orig_f0 = np.nan_to_num(np.asarray(f0_hz, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        voi_arr = (
            np.asarray(voiced, dtype=bool)
            if voiced is not None and len(voiced) == len(orig_f0)
            else (orig_f0 > 40.0)
        )
        shaped_f0 = orig_f0.copy()
        groups = _split_breath_groups(voi_arr, orig_f0, events)
        dt_s = float(hop) / float(max(1, int(sr)))

        for ga, gb in groups:
            vm_g = voi_arr[ga:gb] & (orig_f0[ga:gb] > 40.0)
            v_idx = ga + np.flatnonzero(vm_g)
            if v_idx.size < 4:
                continue
            f0_v = orig_f0[v_idx]
            mu_hz = float(np.median(f0_v))
            orig_st = 12.0 * np.log2(f0_v / max(45.0, mu_hz))
            t_rel = (v_idx - int(v_idx[0])).astype(np.float64) * dt_s
            t_dur = max(dt_s, float(t_rel[-1]))
            len_wt = float(np.clip(t_dur / 0.35, 0.0, 1.0))

            macro_raw = (
                declin_delta * (t_rel - 0.5 * t_dur)
                + onset_delta * np.exp(-t_rel / 0.14)
                + final_delta * np.exp(-(t_dur - t_rel) / 0.14)
            ) * len_wt
            macro_raw = np.clip(macro_raw - float(np.mean(macro_raw)), -macro_cap, macro_cap)

            # Guarantee topological invariance under the language's prosodic constraints
            cand_f0 = shaped_f0.copy()
            for scale_g in (1.0, 0.65, 0.35, 0.15, 0.0):
                r_eff = 1.0 + scale_g * (f0_range_ratio - 1.0)
                new_st = r_eff * orig_st + scale_g * macro_raw
                cand_f0[v_idx] = np.clip(mu_hz * np.exp2(new_st / 12.0), 55.0, 480.0)
                if events is None:
                    break
                ev_sub = [e for e in events if (not e.is_pause) and e.end_fr > ga and e.start_fr < gb]
                if _check_topology_invariants(lang_norm, orig_f0, cand_f0, voi_arr, ev_sub):
                    if scale_g < 1.0:
                        clamped = True
                    break
            shaped_f0[v_idx] = cand_f0[v_idx]

        shaped_f0[~voi_arr] = 0.0

    return {
        "lang": lang_norm,
        "strength": s,
        "speed_scale": round(speed_scale, 4),
        "pause_scale": round(pause_scale, 4),
        "f0_range_ratio": round(f0_range_ratio, 4),
        "declin_delta_st_per_s": round(declin_delta, 4),
        "onset_lift_delta_st": round(onset_delta, 4),
        "final_offset_delta_st": round(final_delta, 4),
        "guardrail_clamped": clamped,
        "f0_hz": shaped_f0,
    }


def _find_phrase_final_voiced_mask(
    voiced: np.ndarray,
    f0_hz: np.ndarray,
    events: Sequence[PhoneEvent] | None,
    tail_frames: int = 28,
) -> np.ndarray:
    n_fr = len(f0_hz)
    v_mask = voiced & (f0_hz > 40.0)
    tail_mask = np.zeros(n_fr, dtype=bool)
    if not np.any(v_mask):
        return tail_mask

    if events:
        for ev in events:
            if (not ev.is_pause) and ev.is_phrase_final:
                a = max(0, min(n_fr, int(ev.start_fr)))
                b = max(a, min(n_fr, int(ev.end_fr)))
                tail_mask[a:b] = True
                pre = max(0, a - 12)
                tail_mask[pre:a] = True

    groups = _split_breath_groups(voiced, f0_hz, events)
    for ga, gb in groups:
        v_idx = ga + np.flatnonzero(v_mask[ga:gb])
        if v_idx.size >= 4:
            k = min(tail_frames, max(4, v_idx.size // 4))
            tail_mask[v_idx[-k:]] = True

    return tail_mask & v_mask


def apply_deep_habit_to_durations(
    events: Sequence[PhoneEvent],
    src_habit: SpeakingHabitProfile | None,
    tgt_habit: SpeakingHabitProfile | None,
    *,
    lang: str = "zh",
    strength: float = 0.65,
    apply_global_rate: bool = True,
    sr: int = SR,
    hop: int = HOP,
) -> tuple[list[PhoneEvent], dict[str, Any]]:
    """Warp ZH+EN `PhoneEvent` durations using rhythm elasticity, phrase-final lengthening & nPVI."""
    ev_list = list(events or [])
    s = float(np.clip(_safe_float(strength, 0.65, 0.0, 1.0), 0.0, 1.0))
    if not ev_list or src_habit is None or tgt_habit is None or s <= 1e-4:
        return [dc_replace(e) for e in ev_list], {
            "applied": False,
            "strength": s,
            "sonorant_obstruent_scale": 1.0,
            "phrase_final_lengthening_scale": 1.0,
            "npvi_contrast_delta": 0.0,
            "total_frames": int(max((int(e.end_fr) for e in ev_list), default=0)),
        }

    lang_norm = str(lang or "zh").strip().lower()
    limits = _LANG_ELASTICITY.get(lang_norm, _LANG_ELASTICITY["zh"])
    sp_lo, sp_hi = limits["speed"]  # type: ignore[misc]
    pa_lo, pa_hi = limits["pause"]  # type: ignore[misc]
    frame_ms = 1000.0 * float(max(1, int(hop))) / float(max(1, int(sr)))

    if apply_global_rate:
        raw_speed = float(tgt_habit.syllables_per_sec) / max(1.5, float(src_habit.syllables_per_sec))
        speed_scale = float(np.clip(1.0 + s * (raw_speed - 1.0), sp_lo, sp_hi))
        base_dur_scale = 1.0 / max(0.5, speed_scale)

        raw_pause_dur = float(tgt_habit.pause_ms_p50) / max(40.0, float(src_habit.pause_ms_p50))
        raw_pause_rat = (float(tgt_habit.pause_ratio) + 0.04) / max(0.04, float(src_habit.pause_ratio) + 0.04)
        pause_scale = float(np.clip(1.0 + s * ((0.70 * raw_pause_dur + 0.30 * raw_pause_rat) - 1.0), pa_lo, pa_hi))
    else:
        speed_scale = 1.0
        base_dur_scale = 1.0
        pause_scale = 1.0

    raw_so = float(tgt_habit.sonorant_obstruent_dur_ratio) / max(0.8, float(src_habit.sonorant_obstruent_dur_ratio))
    so_scale = float(np.clip(1.0 + 0.45 * s * (raw_so - 1.0), 0.80, 1.28))

    raw_fl = float(tgt_habit.phrase_final_lengthening_ratio) / max(0.85, float(src_habit.phrase_final_lengthening_ratio))
    fl_scale = float(np.clip(1.0 + 0.65 * s * (raw_fl - 1.0), 0.85, 1.42))

    npvi_delta = float(np.clip((float(tgt_habit.syllable_npvi) - float(src_habit.syllable_npvi)) / 50.0, -0.35, 0.35))
    npvi_lang_gain = 1.0 if lang_norm == "en" else 0.35

    out_events: list[PhoneEvent] = []
    cursor_fr = 0
    for idx_e, ev in enumerate(ev_list):
        orig_fr = max(1, int(ev.end_fr) - int(ev.start_fr))
        orig_ms = float(orig_fr) * frame_ms
        if ev.is_pause:
            new_fr = max(2, int(round((orig_ms * pause_scale) / frame_ms))) if orig_fr >= 4 else orig_fr
            out_events.append(
                dc_replace(ev, start_fr=cursor_fr, end_fr=cursor_fr + new_fr)
            )
            cursor_fr += new_fr
            continue

        info = lookup_ipa_info(strip_allophone_suffix(ev.ipa))
        is_sonorant = bool(ev.is_vowel or info.manner in ("vowel", "diphthong", "glide", "liquid", "nasal", "tap"))
        seg_scale = base_dur_scale * ((so_scale ** 0.5) if is_sonorant else (so_scale ** (-0.5)))

        is_final = bool(ev.is_phrase_final) or (
            idx_e + 1 < len(ev_list) and ev_list[idx_e + 1].is_pause and is_sonorant
        )
        if is_final:
            seg_scale *= fl_scale

        ev_lang = str(ev.lang or lang_norm).strip().lower()
        l_gain = 1.0 if ev_lang == "en" else npvi_lang_gain
        if ev.prosody_tag >= 2 or (ev_lang == "en" and not ev.is_func_word and ev.is_vowel):
            seg_scale *= 1.0 + 0.25 * s * npvi_delta * l_gain
        elif ev.is_func_word or ev.prosody_tag == 0:
            seg_scale *= 1.0 - 0.18 * s * npvi_delta * l_gain

        seg_scale = float(np.clip(seg_scale, 0.72, 1.48))
        min_fr = 3 if orig_fr >= 3 else orig_fr
        new_fr = max(min_fr, int(round((orig_ms * seg_scale) / frame_ms)))
        out_events.append(
            dc_replace(ev, start_fr=cursor_fr, end_fr=cursor_fr + new_fr)
        )
        cursor_fr += new_fr

    # Recompute pause_prev_ms and pause_after_ms cleanly from adjusted frames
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

    return out_events, {
        "applied": True,
        "strength": round(s, 4),
        "speed_scale": round(speed_scale, 4),
        "pause_scale": round(pause_scale, 4),
        "sonorant_obstruent_scale": round(so_scale, 4),
        "phrase_final_lengthening_scale": round(fl_scale, 4),
        "npvi_contrast_delta": round(npvi_delta, 4),
        "total_frames": int(cursor_fr),
    }


def apply_quantile_f0_cdf(
    f0_hz: np.ndarray,
    voiced: np.ndarray,
    src_habit: SpeakingHabitProfile | None,
    tgt_habit: SpeakingHabitProfile | None,
    *,
    lang: str = "zh",
    strength: float = 0.65,
    events: Sequence[PhoneEvent] | None = None,
    preserve_median: bool = True,
    sr: int = SR,
    hop: int = HOP,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Transport log-F0 distribution shape via monotonic 10-quantile CDF mapping + tone/stress safety."""
    orig_f0 = np.nan_to_num(np.asarray(f0_hz, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    voi_arr = (
        np.asarray(voiced, dtype=bool)
        if voiced is not None and len(voiced) == len(orig_f0)
        else (orig_f0 > 40.0)
    )
    s = float(np.clip(_safe_float(strength, 0.65, 0.0, 1.0), 0.0, 1.0))
    out_f0 = orig_f0.copy()
    out_f0[~voi_arr] = 0.0

    if len(orig_f0) == 0 or src_habit is None or tgt_habit is None or s <= 1e-4:
        return out_f0, {"applied": False, "strength": s, "guardrail_clamped": False}

    lang_norm = str(lang or "zh").strip().lower()
    limits = _LANG_ELASTICITY.get(lang_norm, _LANG_ELASTICITY["zh"])
    macro_cap = float(limits["macro_cap_st"])

    src_q = np.asarray(_safe_f0_cdf_q10(src_habit.f0_cdf_q10_st, src_habit.f0_iqr_st, src_habit.f0_skewness), dtype=np.float64)
    tgt_q = np.asarray(_safe_f0_cdf_q10(tgt_habit.f0_cdf_q10_st, tgt_habit.f0_iqr_st, tgt_habit.f0_skewness), dtype=np.float64)
    # Ensure strictly increasing knots for strictly monotonic piecewise-linear transport
    for i in range(1, 10):
        if src_q[i] <= src_q[i - 1] + 0.05:
            src_q[i] = src_q[i - 1] + 0.05
        if tgt_q[i] <= tgt_q[i - 1] + 0.05:
            tgt_q[i] = tgt_q[i - 1] + 0.05

    lo_slope = float(np.clip((tgt_q[1] - tgt_q[0]) / max(0.05, src_q[1] - src_q[0]), 0.65, 1.50))
    hi_slope = float(np.clip((tgt_q[-1] - tgt_q[-2]) / max(0.05, src_q[-1] - src_q[-2]), 0.65, 1.50))

    d_on_sl = float(np.clip(float(tgt_habit.onset_f0_slope_st_per_s) - float(src_habit.onset_f0_slope_st_per_s), -10.0, 10.0))
    d_fn_sl = float(np.clip(float(tgt_habit.final_f0_slope_st_per_s) - float(src_habit.final_f0_slope_st_per_s), -12.0, 12.0))

    groups = _split_breath_groups(voi_arr, orig_f0, events)
    dt_s = float(max(1, int(hop))) / float(max(1, int(sr)))
    clamped = False

    for ga, gb in groups:
        vm_g = voi_arr[ga:gb] & (orig_f0[ga:gb] > 40.0)
        v_idx = ga + np.flatnonzero(vm_g)
        if v_idx.size < 4:
            continue
        f0_v = orig_f0[v_idx]
        mu_hz = float(np.median(f0_v))
        orig_st = 12.0 * np.log2(f0_v / max(45.0, mu_hz))

        # Monotonic piecewise-linear quantile CDF transport with bounded tail extrapolation
        mapped_cdf = np.interp(orig_st, src_q, tgt_q)
        m_lo = orig_st < src_q[0]
        if np.any(m_lo):
            mapped_cdf[m_lo] = tgt_q[0] + lo_slope * (orig_st[m_lo] - src_q[0])
        m_hi = orig_st > src_q[-1]
        if np.any(m_hi):
            mapped_cdf[m_hi] = tgt_q[-1] + hi_slope * (orig_st[m_hi] - src_q[-1])

        t_rel = (v_idx - int(v_idx[0])).astype(np.float64) * dt_s
        t_dur = max(dt_s, float(t_rel[-1]))
        edge_len_wt = float(np.clip(t_dur / 0.35, 0.0, 1.0))
        edge_st = (
            d_on_sl * (0.14 * np.exp(-t_rel / 0.14)) * (-1.0)
            + d_fn_sl * (0.16 * np.exp(-(t_dur - t_rel) / 0.16))
        ) * edge_len_wt
        edge_st = np.clip(edge_st - float(np.mean(edge_st)), -0.65 * macro_cap, 0.65 * macro_cap)

        cand_f0 = out_f0.copy()
        for scale_g in (1.0, 0.65, 0.35, 0.15, 0.0):
            s_eff = s * scale_g
            st_new = (1.0 - s_eff) * orig_st + s_eff * mapped_cdf + s_eff * edge_st
            if preserve_median:
                st_new = st_new - float(np.median(st_new))
            cand_f0[v_idx] = np.clip(mu_hz * np.exp2(st_new / 12.0), 55.0, 480.0)
            if events is None:
                break
            ev_sub = [e for e in events if (not e.is_pause) and e.end_fr > ga and e.start_fr < gb]
            if _check_topology_invariants(lang_norm, orig_f0, cand_f0, voi_arr, ev_sub):
                if scale_g < 1.0:
                    clamped = True
                break
        out_f0[v_idx] = cand_f0[v_idx]

    out_f0[~voi_arr] = 0.0
    return out_f0, {
        "applied": True,
        "lang": lang_norm,
        "strength": round(s, 4),
        "guardrail_clamped": clamped,
        "tgt_iqr_q10_st": round(float(tgt_q[7] - tgt_q[2]), 4),
    }


def apply_habit_to_control(
    ctrl: LarynxControl,
    events: Sequence[PhoneEvent] | None,
    src_habit: SpeakingHabitProfile | None,
    tgt_habit: SpeakingHabitProfile | None,
    strength: float = 0.65,
    *,
    apply_uv_shift: bool = True,
    deep_mode: bool = False,
    lang: str = "zh",
) -> tuple[LarynxControl, dict[str, Any]]:
    """Transfer dynamic F0-quality coupling, loudness dynamics, phrase-final creak, UV centroid, and optional M13 deep shaping."""
    out = ctrl.copy()
    s = float(np.clip(_safe_float(strength, 0.65, 0.0, 1.0), 0.0, 1.0))
    n_fr = len(out.f0_hz)

    if s <= 1e-4 or n_fr == 0 or src_habit is None or tgt_habit is None:
        return out, {
            "applied": False,
            "strength": s,
            "recommended_subharm_strength": 0.0,
            "loudness_range_scale": 1.0,
            "uv_centroid_warp": 1.0,
            "creak_frames": 0,
        }

    out.log_env = np.clip(np.nan_to_num(out.log_env, nan=-16.0, posinf=5.0, neginf=-16.0), -16.0, 6.0)
    out.bap = np.clip(np.nan_to_num(out.bap, nan=0.5, posinf=0.985, neginf=0.004), 0.004, 0.985)
    out.f0_hz = np.nan_to_num(out.f0_hz, nan=0.0, posinf=0.0, neginf=0.0)
    if out.glottal_tilt_db_per_oct is not None:
        out.glottal_tilt_db_per_oct = np.nan_to_num(out.glottal_tilt_db_per_oct, nan=0.0, posinf=8.0, neginf=-8.0)

    n_bins = out.log_env.shape[1]
    freqs_c = _FREQS if (n_bins == N_BINS and int(out.sr) == SR and int(out.n_fft) == N_FFT) else rfftfreq(int(out.n_fft), 1.0 / max(1, int(out.sr)))
    m_lvl = (freqs_c >= 250.0) & (freqs_c <= 7200.0)
    if not np.any(m_lvl):
        m_lvl = np.ones(n_bins, dtype=bool)

    v_mask = out.voiced & (out.f0_hz > 40.0)
    n_voiced = int(np.count_nonzero(v_mask))

    # 1. Dynamic F0-conditioned BAP6 & glottal-tilt coupling
    bap_coupled = False
    tilt_coupled = False
    if n_voiced >= 4:
        f0_med = float(np.median(out.f0_hz[v_mask]))
        f0_oct = np.clip(np.log2(out.f0_hz[v_mask] / max(50.0, f0_med)), -0.8, 0.8)

        d_bap_slope = np.clip(
            np.asarray(_safe_bap_slopes(tgt_habit.bap6_f0_slope), dtype=np.float64)
            - np.asarray(_safe_bap_slopes(src_habit.bap6_f0_slope), dtype=np.float64),
            -0.45,
            0.45,
        )
        if float(np.max(np.abs(d_bap_slope))) > 1e-4:
            band_damp = np.array([0.45, 0.85, 0.85, 0.85, 0.85, 0.85], dtype=np.float64)
            bap_delta = np.clip((s * f0_oct[:, None]) * d_bap_slope[None, :] * band_damp[None, :], -0.18, 0.18)
            out.bap[v_mask] = np.clip(out.bap[v_mask] + bap_delta, 0.004, 0.985)
            bap_coupled = True

        d_tilt_slope = float(
            np.clip(
                float(tgt_habit.glottal_tilt_f0_slope_db_per_oct) - float(src_habit.glottal_tilt_f0_slope_db_per_oct),
                -6.0,
                6.0,
            )
        )
        if abs(d_tilt_slope) > 1e-4 and out.glottal_tilt_db_per_oct is not None:
            tilt_delta = np.clip(s * d_tilt_slope * f0_oct, -2.5, 2.5)
            out.glottal_tilt_db_per_oct[v_mask] = np.clip(out.glottal_tilt_db_per_oct[v_mask] + tilt_delta, -8.0, 8.0)
            tilt_coupled = True

    # 2. Damped loudness dynamic-range matching & V/UV contrast
    raw_rng_ratio = float(tgt_habit.syllable_loudness_range_db) / max(2.0, float(src_habit.syllable_loudness_range_db))
    eff_rng_scale = 1.0 + 0.25 * s * float(np.clip(raw_rng_ratio - 1.0, -0.30, 0.40))

    active = np.max(out.log_env, axis=1) > -13.5
    if n_voiced >= 4 and np.any(active) and abs(eff_rng_scale - 1.0) > 1e-3:
        e_db = _frame_energy_db(out.log_env, m_lvl)
        e_ref_db = float(np.percentile(e_db[v_mask], 65.0 if eff_rng_scale > 1.0 else 50.0))
        if n_fr >= 21:
            win = np.hanning(21)
            win /= np.sum(win)
            e_macro = np.convolve(np.pad(e_db, (10, 10), mode="edge"), win, mode="valid")
        else:
            e_macro = e_db
        d_db = (eff_rng_scale - 1.0) * (e_macro - e_ref_db)
        # Preserve peak headroom & avoid energy-balance drift against calibrated V/UV contrast.
        d_db = np.clip(d_db, -1.4, 0.35 if eff_rng_scale > 1.0 else 1.2)
        out.log_env[active] = np.clip(out.log_env[active] + (d_db[active] * _DB_TO_NEPER)[:, None], -16.0, 5.0)

    d_vu_db = float(
        np.clip(
            float(tgt_habit.voiced_unvoiced_contrast_db) - float(src_habit.voiced_unvoiced_contrast_db),
            -4.0,
            4.0,
        )
    )
    u_act = (~v_mask) & (np.max(out.log_env, axis=1) > -12.5)
    if apply_uv_shift and np.any(u_act) and n_voiced >= 4 and abs(d_vu_db) > 0.25:
        uv_shift_db = float(np.clip(-0.18 * s * d_vu_db, -0.8, 0.8))
        out.log_env[u_act] = np.clip(out.log_env[u_act] + uv_shift_db * _DB_TO_NEPER, -16.0, 5.0)

    # 3. Phrase-final creak & subharmonic modulation
    d_creak_inc = max(0.0, float(tgt_habit.phrase_final_creak_incidence) - float(src_habit.phrase_final_creak_incidence))
    d_subh = max(0.0, float(tgt_habit.phrase_final_subharm_strength) - float(src_habit.phrase_final_subharm_strength))
    rec_subharm = float(np.clip(s * max(d_subh, 0.12 * d_creak_inc), 0.0, 0.16))
    creak_mask = _find_phrase_final_voiced_mask(out.voiced, out.f0_hz, events)
    creak_frames = int(np.count_nonzero(creak_mask))
    if rec_subharm > 0.004 and creak_frames > 0:
        creak_w = float(np.clip(rec_subharm / 0.12, 0.0, 1.0))
        c_idx = np.flatnonzero(creak_mask)
        ramp = np.linspace(0.25, 1.0, len(c_idx), dtype=np.float64) * creak_w
        if out.jitter_frac is not None:
            out.jitter_frac[c_idx] = np.clip(out.jitter_frac[c_idx] + 0.0045 * ramp, 0.001, 0.03)
        if out.shimmer_frac is not None:
            out.shimmer_frac[c_idx] = np.clip(out.shimmer_frac[c_idx] + 0.018 * ramp, 0.006, 0.12)
        if out.rd is not None:
            out.rd[c_idx] = np.clip(out.rd[c_idx] + 0.22 * ramp, 0.55, 2.05)
        out.bap[c_idx, 0] = np.clip(out.bap[c_idx, 0] + 0.06 * ramp, 0.004, 0.35)

    # 4. Unvoiced fricative spectral centroid shift (damped & power-preserving)
    src_cent = max(1200.0, float(src_habit.unvoiced_fricative_centroid_hz))
    tgt_cent = max(1200.0, float(tgt_habit.unvoiced_fricative_centroid_hz))
    raw_cent_rat = float(np.clip(tgt_cent / src_cent, 0.72, 1.38))
    uv_warp = float(np.clip(1.0 + 0.50 * s * (raw_cent_rat - 1.0), 0.82, 1.22)) if apply_uv_shift else 1.0
    if apply_uv_shift and np.any(u_act) and abs(uv_warp - 1.0) > 1e-3:
        sr_c = int(out.sr)
        n_bins = out.log_env.shape[1]
        freqs = rfftfreq(int(out.n_fft), 1.0 / sr_c) if n_bins == (int(out.n_fft) // 2 + 1) else np.linspace(0.0, sr_c * 0.5, n_bins)
        src_grid = np.clip(freqs / uv_warp, 0.0, freqs[-1])
        m_uv_bp = (freqs >= 500.0) & (freqs <= 10500.0)
        w_bp = np.clip((freqs - 400.0) / 350.0, 0.0, 1.0) * np.where(
            freqs > 9500.0, np.clip(1.0 - (freqs - 9500.0) / 1500.0, 0.0, 1.0), 1.0
        )
        u_env_in = out.log_env[u_act]
        pre_pwr = np.sum(np.exp(2.0 * u_env_in), axis=1)
        warped = np.empty_like(u_env_in)
        for r_i in range(len(u_env_in)):
            warped[r_i] = np.interp(src_grid, freqs, u_env_in[r_i])
        u_env_new = (1.0 - w_bp[None, :]) * u_env_in + w_bp[None, :] * warped
        if np.any(m_uv_bp):
            post_pwr = np.sum(np.exp(2.0 * u_env_new), axis=1)
            u_env_new += (0.5 * np.log(np.maximum(pre_pwr, 1e-18) / np.maximum(post_pwr, 1e-18)))[:, None]
        out.log_env[u_act] = np.clip(u_env_new, -16.0, 5.0)

    out_meta: dict[str, Any] = {
        "applied": True,
        "strength": round(s, 4),
        "bap6_f0_coupled": bap_coupled,
        "tilt_f0_coupled": tilt_coupled,
        "loudness_range_scale": round(eff_rng_scale, 4),
        "recommended_subharm_strength": round(rec_subharm, 4),
        "creak_frames": creak_frames,
        "uv_centroid_warp": round(uv_warp, 4),
    }

    if deep_mode:
        # M13 deep mode (opt-in): 10-quantile F0 CDF + energy-conditioned BAP6 + Rd openness + UV aspiration level
        eff_lang = lang
        if events:
            for ev in events:
                if not ev.is_pause and ev.lang in ("zh", "en", "ja", "ko"):
                    eff_lang = ev.lang
                    break
        if n_voiced >= 4:
            shaped_f0, cdf_meta = apply_quantile_f0_cdf(
                out.f0_hz,
                out.voiced,
                src_habit,
                tgt_habit,
                lang=eff_lang,
                strength=s,
                events=events,
                preserve_median=True,
                sr=int(out.sr),
                hop=int(out.hop),
            )
            out.f0_hz = shaped_f0
        else:
            cdf_meta = {"applied": False}

        bap_e_coupled = False
        if n_voiced >= 4:
            e_v_db = _frame_energy_db(out.log_env[v_mask], m_lvl)
            e_norm = np.clip((e_v_db - float(np.median(e_v_db))) / 6.0, -1.5, 1.5)
            d_be_slope = np.clip(
                np.asarray(_safe_bap_energy_slopes(tgt_habit.bap6_energy_slope), dtype=np.float64)
                - np.asarray(_safe_bap_energy_slopes(src_habit.bap6_energy_slope), dtype=np.float64),
                -0.30,
                0.30,
            )
            if float(np.max(np.abs(d_be_slope))) > 1e-4:
                be_damp = np.array([0.45, 0.85, 0.85, 0.85, 0.85, 0.85], dtype=np.float64)
                be_delta = np.clip((s * e_norm[:, None]) * d_be_slope[None, :] * be_damp[None, :], -0.14, 0.14)
                out.bap[v_mask] = np.clip(out.bap[v_mask] + be_delta, 0.004, 0.985)
                bap_e_coupled = True

        d_rd = float(
            np.clip(
                0.65 * s * (float(tgt_habit.glottal_openness_rd_proxy) - float(src_habit.glottal_openness_rd_proxy)),
                -0.35,
                0.35,
            )
        )
        if n_voiced >= 4 and out.rd is not None and abs(d_rd) > 1e-3:
            out.rd[v_mask] = np.clip(out.rd[v_mask] + d_rd, 0.55, 2.05)

        uv_asp_shift = 0.0
        if apply_uv_shift and np.any(u_act) and n_voiced >= 4:
            d_asp = float(tgt_habit.unvoiced_aspiration_rel_db) - float(src_habit.unvoiced_aspiration_rel_db)
            uv_asp_shift = float(np.clip(0.22 * s * d_asp, -1.2, 1.2))
            if abs(uv_asp_shift) > 0.05:
                out.log_env[u_act] = np.clip(out.log_env[u_act] + uv_asp_shift * _DB_TO_NEPER, -16.0, 5.0)

        out_meta.update(
            {
                "deep_mode": True,
                "f0_cdf_applied": bool(cdf_meta.get("applied")),
                "f0_cdf_guardrail_clamped": bool(cdf_meta.get("guardrail_clamped", False)),
                "bap6_energy_coupled": bap_e_coupled,
                "rd_delta": round(d_rd, 4),
                "uv_aspiration_shift_db": round(uv_asp_shift, 4),
            }
        )

    return out, out_meta


def habit_from_voice_profile(prof: Any | None) -> SpeakingHabitProfile:
    """Resolve `SpeakingHabitProfile` from `VoiceCloneProfile`, falling back cleanly for legacy profiles."""
    if prof is None:
        return SpeakingHabitProfile()
    if isinstance(prof, SpeakingHabitProfile):
        return prof
    raw_habit = getattr(prof, "speaking_habit", None)
    if isinstance(raw_habit, dict) and raw_habit:
        return SpeakingHabitProfile.from_dict(raw_habit)

    # Backward-compatible synthesis from classical fields on legacy / base VoiceCloneProfile objects
    uv_cents = getattr(prof, "uv_strata_centroids_hz", None) or []
    uv_cent_hz = float(np.median([float(x) for x in uv_cents])) if len(uv_cents) > 0 else 4200.0
    mean_p = _safe_float(getattr(prof, "mean_pause_ms", 0.0), 0.0, 0.0, 2500.0)
    creak = _safe_float(getattr(prof, "creak_subharm_score", 0.0), 0.0, 0.0, 0.16)
    tilt_v = _safe_float(getattr(prof, "tilt_db_per_oct", -3.6), -3.6, -12.0, 4.0)
    rd_p = float(np.clip(1.0 - 0.14 * (tilt_v - (-3.6)), 0.55, 1.85))
    return SpeakingHabitProfile.from_dict(
        {
            "n_clips": getattr(prof, "n_clips", 0),
            "total_voiced_s": getattr(prof, "total_voiced_s", 0.0),
            "syllables_per_sec": getattr(prof, "syllable_rate_hz", 4.3),
            "pause_ms_p50": mean_p if mean_p >= 40.0 else 180.0,
            "pause_ratio": getattr(prof, "pause_ratio", 0.08),
            "f0_median_hz": getattr(prof, "f0_median_hz", 200.0),
            "f0_iqr_st": getattr(prof, "f0_iqr_st", 4.2),
            "phrase_declin_st_per_s": getattr(prof, "phrase_declin_st_per_s", -1.2),
            "phrase_final_creak_incidence": min(1.0, creak / 0.14) if creak > 0.0 else 0.0,
            "phrase_final_subharm_strength": creak,
            "unvoiced_fricative_centroid_hz": uv_cent_hz,
            "glottal_openness_rd_proxy": rd_p,
        }
    )


__all__ = [
    "SpeakingHabitProfile",
    "apply_deep_habit_to_durations",
    "apply_habit_to_control",
    "apply_habit_to_plan",
    "apply_quantile_f0_cdf",
    "extract_speaking_habit",
    "habit_from_voice_profile",
]
