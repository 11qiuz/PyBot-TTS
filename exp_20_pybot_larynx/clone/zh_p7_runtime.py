"""Pure-DSP runtime engine for Stage P7 Zero-ML Mandarin Voice Cloning (Track 3A + 3B + 3C).

Strictly 0.0 MB neural network weights and zero `tools.*` / ML runtime dependencies.
Provides:
  - Production asset probing & cached loaders (`exp_20_pybot_larynx/multilingual/zh_p7/`).
  - Track 3B multi-prototype Mandarin base router (`studio_zh_male_500`, `f5_zh_male_v2_500`, `f5_zh_female_500`).
  - Zero-pickle (`allow_pickle=False`) target speaker enrollment & `<profile_id>_p7.npz` sidecar I/O.
  - Track 3A cross-phoneme linear Eigen-Vocal-Tract prior + LPC-48/cep64/Monge-OT conversion
    (`clean_traj`, `natural_smooth_aw`, `manifold_traj` presets).
  - Track 3C phrase-position glottal dynamics, A-weighted syllable loudness stabilization,
    glottal ringdown smoothing, and soft-knee crest limiting.
"""

from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx import EXP_DIR, HOP, N_BAP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.clone.adapter import (
    _build_3formant_knots,
    _viterbi_select_pool,
    _warp_log_env_3formant,
    _warp_log_env_pivot,
    estimate_clone_vtln,
)
from exp_20_pybot_larynx.clone.lsf_ops import (
    compute_lsf_formant_gap_med_2band,
    enforce_lsf_spacing,
    env_to_lpc,
    lpc_to_log_env,
    lpc_to_lsf_fast,
    lsf_to_lpc_batch,
    sharpen_lsf_formant_gaps_2band,
)
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    compute_canonical_voiced_coords,
    load_voiced_pool,
    log_env_to_mel_dct,
    normalize_env_shared_band,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import (
    MultilingualIPAKnowledge,
    get_sf_native_multilingual_kb,
)
from exp_20_pybot_larynx.multilingual.schema import strip_allophone_suffix

ZH_P7_DIR = EXP_DIR / "multilingual" / "zh_p7"
ZH_P7_PRIOR_PATH = ZH_P7_DIR / "p7_eigenvtract_prior.npz"
CLONE_PRESET_CHOICES: tuple[str, ...] = ("clean_traj", "p8_full", "natural_smooth_aw", "manifold_traj", "off")
CLONE_DEFAULT_PRESET = "clean_traj"
ZH_P7_PRESET_CHOICES: tuple[str, ...] = CLONE_PRESET_CHOICES
ZH_P7_DEFAULT_PRESET = CLONE_DEFAULT_PRESET

ZH_P7_BANKS: dict[str, dict[str, Any]] = {
    "studio_zh_male_500": {
        "bank_name": "studio_zh_male_500",
        "canon_base": "male",
        "base_policy": "male_s16",
        "register": "low_male",
        "default_f0_hz": 90.04,
        "default_formants_hz": (369.5, 1748.6, 2850.2),
        "default_syl_rate_hz": 4.983,
        "default_bri_db": 4.69,
    },
    "f5_zh_male_v2_500": {
        "bank_name": "f5_zh_male_v2_500",
        "canon_base": "male",
        "base_policy": "male_s16",
        "register": "mid_male",
        "default_f0_hz": 139.10,
        "default_formants_hz": (434.7, 1658.1, 2797.1),
        "default_syl_rate_hz": 5.664,
        "default_bri_db": 5.32,
    },
    "f5_zh_female_500": {
        "bank_name": "f5_zh_female_500",
        "canon_base": "sf",
        "base_policy": "female_sf",
        "register": "female",
        "default_f0_hz": 266.09,
        "default_formants_hz": (472.1, 2049.5, 3417.2),
        "default_syl_rate_hz": 5.360,
        "default_bri_db": 5.07,
    },
}

_REF_BROADCAST_SYL_RATE_HZ = 5.66
_REF_TARGET_BRI_DB = 5.20
_DEFAULT_ROUTER_WEIGHTS: dict[str, float] = {
    "f0_st_scale": 3.0,
    "f0_w": 1.00,
    "formant_scale": 0.12,
    "formant_w": 0.60,
    "ltas_scale": 0.08,
    "ltas_w": 0.35,
}

EIGEN_PHONE_CLASSES: tuple[str, ...] = (
    "V_OPEN_A",
    "V_OPEN_BACK",
    "V_MID_BACK_RND",
    "V_MID_BACK_UNR",
    "V_MID_SCHWA",
    "V_MID_FRONT",
    "V_CLOSE_FRONT",
    "V_CLOSE_ROUND_FRONT",
    "V_CLOSE_BACK",
    "V_APICAL_RETRO",
    "GLIDE_FRONT",
    "GLIDE_LAB_LIQ",
    "NASAL_ALL",
    "VOICED_OBST",
)
N_EIGEN_CLASSES = len(EIGEN_PHONE_CLASSES)
N_ACOUSTIC_DIMS = 14
LPC_ORDER = 48
N_CEP_EIGEN = 64
CEP_DIM = N_CEP_EIGEN - 1
LSF_DIM = LPC_ORDER
FEAT_DIM = CEP_DIM + LSF_DIM
GRID_N = 384

_FREQS = np.fft.rfftfreq(N_FFT, 1.0 / SR)
_LTAS_MASK = (_FREQS >= 80.0) & (_FREQS <= 8000.0)
_UV_CENT_MASK = (_FREQS >= 800.0) & (_FREQS <= 10500.0)
_UV_CENT_FREQS = _FREQS[_UV_CENT_MASK]
_HI_TAPER = np.where(_FREQS > 9000.0, np.clip(1.0 - (_FREQS - 9000.0) / 2500.0, 0.0, 1.0), 1.0)
_ANAT_HI_TAPER = (
    np.clip((_FREQS - 2000.0) / 600.0, 0.0, 1.0)
    * np.where(_FREQS > 8200.0, np.clip(1.0 - (_FREQS - 8200.0) / 1600.0, 0.0, 1.0), 1.0)
)
_DB_PER_NP = 20.0 / math.log(10.0)
_HF_RELEASE_ATTEN_NP = np.where(
    _FREQS > 2400.0, np.clip((_FREQS - 2400.0) / 3600.0, 0.0, 1.0) * 1.4, 0.0
)

_STFT_WIN_LEN = 2048
_STFT_HALF = _STFT_WIN_LEN // 2
_STFT_HANN = np.hanning(_STFT_WIN_LEN)
_STFT_FREQS = rfftfreq(_STFT_WIN_LEN, 1.0 / SR)

_DEFAULT_SYNTH_KW: dict[str, float] = {
    "subharm_strength": 0.0,
    "ap_glottal_mod": 0.55,
    "coh_mix": 0.55,
}

_SIBILANT_IPAS: frozenset[str] = frozenset({"s", "ʂ", "ɕ", "ts", "tʂ", "tɕ", "tsʰ", "tʂʰ", "tɕʰ"})

_IPA_TO_CLASS: dict[str, int] = {
    "a": 0, "æ": 0, "aɪ": 0, "aʊ": 1,
    "ɑ": 1,
    "o": 2, "ɔ": 2, "oʊ": 2, "ɔɪ": 2,
    "ɤ": 3,
    "ə": 4, "ʌ": 4,
    "e": 5, "ɛ": 5, "eɪ": 5,
    "i": 6, "ɪ": 6, "ɨ": 6,
    "y": 7,
    "u": 8, "ʊ": 8, "ɯ": 8,
    "ɚ": 9, "ɻ̩": 9, "ɹ̩": 9, "ɝ": 9,
    "j": 10, "ɥ": 10,
    "w": 11, "l": 11, "ɹ": 11, "ɾ": 11,
    "m": 12, "n": 12, "ŋ": 12, "ɲ": 12, "ɴ": 12,
    "ɻ": 13, "b": 13, "d": 13, "ɡ": 13, "g": 13, "v": 13, "z": 13, "ʒ": 13,
    "ʑ": 13, "dʒ": 13, "dʑ": 13, "dz": 13, "ð": 13, "ɦ": 13,
}

_FALLBACK_CLASS_PROTOS_4D = np.array(
    [
        [+0.70, +1.25, +0.05, +0.25],
        [+0.55, +1.15, -0.85, -0.25],
        [+0.35, -0.10, -1.10, -0.55],
        [+0.30, +0.05, -0.60, +0.10],
        [+0.15, +0.00, +0.00, +0.00],
        [+0.60, +0.15, +1.00, +0.40],
        [+0.60, -1.15, +1.40, +0.85],
        [+0.25, -1.10, +0.85, -0.65],
        [+0.15, -1.20, -1.30, -1.00],
        [+0.40, +0.20, -0.15, +1.20],
        [-0.35, -0.85, +1.15, +0.45],
        [-0.45, -0.60, -0.75, -0.45],
        [-1.45, -0.65, -0.15, -0.55],
        [-1.10, -0.20, +0.10, +1.10],
    ],
    dtype=np.float64,
)

_BANDSPLIT_CFG: dict[str, dict[str, float]] = {
    "natural_smooth_aw": {
        "w_lsf_lo": 0.50,
        "w_lsf_hi": 0.58,
        "w_res_lo": 0.45,
        "w_res_hi": 0.52,
        "gap_sh": 0.22,
        "anat_hi_w": 0.0,
        "cep_contrast_w": 0.0,
        "cep_contrast_cap": 1.0,
        "jump_smooth_lo": 1.0,
        "tilt_anchor_3b": 1.0,
        "aw_energy_norm": 1.0,
        "env_w_lo": 0.0,
        "env_w_hi": 0.0,
        "env_f_lo": 1050.0,
        "env_f_hi": 1800.0,
        "uv_alpha": 0.0,
        "uv_ltas_3b": 0.75,
        "bap_w": 0.0,
        "delta_sigma": 0.0,
    },
    "clean_traj": {
        "w_lsf_lo": 0.50,
        "w_lsf_hi": 0.58,
        "w_res_lo": 0.45,
        "w_res_hi": 0.52,
        "gap_sh": 0.22,
        "anat_hi_w": 0.0,
        "cep_contrast_w": 0.0,
        "cep_contrast_cap": 1.0,
        "jump_smooth_lo": 1.0,
        "tilt_anchor_3b": 1.0,
        "aw_energy_norm": 1.0,
        "env_w_lo": 0.0,
        "env_w_hi": 0.0,
        "env_f_lo": 1050.0,
        "env_f_hi": 1800.0,
        "uv_alpha": 0.0,
        "uv_ltas_3b": 0.80,
        "bap_w": 0.0,
        "delta_sigma": 0.0,
        "uv_traj_alpha": 0.0,
        "cep_std_w": 0.0,
        "bap_hi_w": 0.0,
        "f0_std_w": 0.55,
        "devoice_tail": 0.0,
    },
    "manifold_traj": {
        "w_lsf_lo": 0.50,
        "w_lsf_hi": 0.58,
        "w_res_lo": 0.45,
        "w_res_hi": 0.52,
        "gap_sh": 0.22,
        "anat_hi_w": 0.0,
        "cep_contrast_w": 0.0,
        "cep_contrast_cap": 1.0,
        "jump_smooth_lo": 1.0,
        "tilt_anchor_3b": 1.0,
        "aw_energy_norm": 1.0,
        "env_w_lo": 0.0,
        "env_w_hi": 0.92,
        "env_f_lo": 1100.0,
        "env_f_hi": 1750.0,
        "uv_alpha": 0.0,
        "uv_ltas_3b": 0.85,
        "bap_w": 0.0,
        "delta_sigma": 1.5,
        "uv_traj_alpha": 0.28,
        "cep_std_w": 0.0,
        "bap_hi_w": 0.0,
        "f0_std_w": 0.60,
        "devoice_tail": 0.0,
    },
}


def _a_weight_sq(freqs: np.ndarray) -> np.ndarray:
    """Compute IEC 61672-1 A-weighting squared gain normalized to 1.0 at 1000 Hz."""
    f2 = np.square(np.asarray(freqs, dtype=np.float64))

    def _ra(x2: np.ndarray) -> np.ndarray:
        num = (12194.0 ** 2) * (x2 * x2)
        den = (x2 + 20.6 ** 2) * np.sqrt((x2 + 107.7 ** 2) * (x2 + 737.9 ** 2)) * (x2 + 12194.0 ** 2)
        return np.where(x2 > 0.0, num / np.maximum(den, 1e-30), 0.0)

    ra_1k = float(_ra(np.array([1000.0 ** 2], dtype=np.float64))[0])
    return np.square(_ra(f2) / max(ra_1k, 1e-30))


_AW2 = _a_weight_sq(_FREQS)


def _uv_centroid_hz(log_env: np.ndarray) -> np.ndarray:
    arr = np.asarray(log_env, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    pw = np.exp(2.0 * np.clip(arr[:, _UV_CENT_MASK], -16.0, 5.0))
    return (pw @ _UV_CENT_FREQS) / np.maximum(np.sum(pw, axis=1), 1e-18)


def _bank_files_ready(d: Path, bank_name: str) -> bool:
    return (
        (d / f"knowledge_{bank_name}.npz").is_file()
        and (d / f"{bank_name}_zh_profile.json").is_file()
        and (d / f"{bank_name}_zh_pool.npz").is_file()
        and (d / f"{bank_name}_dry_profile.json").is_file()
        and (d / f"src_samedom_{bank_name}.npz").is_file()
    )


def is_zh_p7_ready(zh_p7_dir: Path | str | None = None) -> bool:
    """Return True when the Stage P7 prior and >= 1 Mandarin prototype bank are materialized."""
    d = Path(zh_p7_dir) if zh_p7_dir is not None else ZH_P7_DIR
    if not (d / "p7_eigenvtract_prior.npz").is_file():
        return False
    return any(_bank_files_ready(d, bank) for bank in ZH_P7_BANKS)


@lru_cache(maxsize=4)
def load_zh_p7_prior(path: Path | str | None = None) -> dict[str, Any]:
    """Load Eigen-Vocal-Tract prior `.npz` strictly with `allow_pickle=False`."""
    p = Path(path) if path is not None else ZH_P7_PRIOR_PATH
    if not p.is_file():
        raise FileNotFoundError(f"Missing Stage P7 prior: {p}")
    with np.load(p, allow_pickle=False) as d:
        mu_0 = np.asarray(d["mu_0"], dtype=np.float64)
        u_basis = np.asarray(d["u_basis"], dtype=np.float64)
        eig_var = np.asarray(d["eig_var"], dtype=np.float64)
        cep_scale = float(np.asarray(d["cep_scale"]).ravel()[0])
        lsf_scale = float(np.asarray(d["lsf_scale"]).ravel()[0])
        class_feat_mu = np.asarray(d["class_feat_mu"], dtype=np.float64)
        class_feat_var = np.asarray(d["class_feat_var"], dtype=np.float64)
        class_log_prior = np.asarray(d["class_log_prior"], dtype=np.float64)
        class_names = tuple(str(x) for x in d["class_names"].tolist())
        speaker_ids = tuple(str(x) for x in d["speaker_ids"].tolist())
        schema = str(np.asarray(d["schema"]).ravel()[0])
        prior_hash = str(np.asarray(d["prior_hash"]).ravel()[0])

    for arr in (mu_0, u_basis, eig_var, class_feat_mu, class_feat_var, class_log_prior):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in Stage P7 prior {p}")

    return {
        "schema": schema,
        "prior_hash": prior_hash,
        "path": str(p),
        "runtime_neural_weights_mb": 0.0,
        "n_speakers": len(speaker_ids),
        "n_classes": len(class_names),
        "n_components": int(u_basis.shape[0]),
        "cep_dim": CEP_DIM,
        "lsf_dim": LSF_DIM,
        "class_names": class_names,
        "speaker_ids": speaker_ids,
        "mu_0": mu_0,
        "u_basis": u_basis,
        "eig_var": eig_var,
        "cep_scale": cep_scale,
        "lsf_scale": lsf_scale,
        "class_feat_mu": class_feat_mu,
        "class_feat_var": np.maximum(class_feat_var, 0.05),
        "class_log_prior": class_log_prior,
    }


@lru_cache(maxsize=8)
def _load_bank_zh_profile(zh_p7_dir_str: str, bank_name: str) -> VoiceCloneProfile | None:
    prof_p = Path(zh_p7_dir_str) / f"{bank_name}_zh_profile.json"
    if not prof_p.is_file():
        return None
    return VoiceCloneProfile.from_json(prof_p.read_text(encoding="utf-8"))


@lru_cache(maxsize=6)
def _load_zh_p7_base_assets_cached(zh_p7_dir_str: str, bank_name: str) -> dict[str, Any]:
    d = Path(zh_p7_dir_str)
    kb_p = d / f"knowledge_{bank_name}.npz"
    prof_p = d / f"{bank_name}_zh_profile.json"
    pool_p = d / f"{bank_name}_zh_pool.npz"
    dry_p = d / f"{bank_name}_dry_profile.json"
    sd_p = d / f"src_samedom_{bank_name}.npz"

    kb: MultilingualIPAKnowledge | None = get_sf_native_multilingual_kb(kb_p)
    if kb is None:
        kb = MultilingualIPAKnowledge.load(kb_p)

    src_prof = VoiceCloneProfile.from_json(prof_p.read_text(encoding="utf-8"))
    if pool_p.is_file():
        src_prof.voiced_pool = load_voiced_pool(pool_p)

    dry_prof = VoiceCloneProfile.from_json(dry_p.read_text(encoding="utf-8"))
    base_phasor = dry_prof.reconstruct_coherent_phasor()

    with np.load(sd_p, allow_pickle=False) as sd:
        re_an_env = np.asarray(sd["re_an_env"], dtype=np.float64)
        h_voc = np.asarray(sd["h_voc"], dtype=np.float64)

    src_stats = {
        "bank_name": bank_name,
        "env": re_an_env,
        "h_voc": h_voc,
        "prof": src_prof,
        "f0_med_hz": float(src_prof.f0_median_hz),
        "f1_med_hz": float(src_prof.f1_median_hz),
        "f2_med_hz": float(src_prof.f2_median_hz),
        "f3_med_hz": float(src_prof.f3_median_hz),
    }
    return {
        "bank_name": bank_name,
        "spec": dict(ZH_P7_BANKS[bank_name]),
        "kb": kb,
        "src_prof": src_prof,
        "dry_prof": dry_prof,
        "base_phasor": base_phasor,
        "src_stats": src_stats,
    }


def load_zh_p7_base_assets(
    bank_name: str,
    zh_p7_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Load cached KB, source profile, phasor, and `src_stats` for a Stage P7 base bank."""
    if bank_name not in ZH_P7_BANKS:
        raise KeyError(f"Unknown Stage P7 base bank {bank_name!r}")
    d = Path(zh_p7_dir) if zh_p7_dir is not None else ZH_P7_DIR
    return _load_zh_p7_base_assets_cached(str(d.resolve()), bank_name)


def _voiced_env_from_profile(prof: Any) -> np.ndarray | None:
    ceps = getattr(prof, "voiced_ceps_q32", None)
    if not ceps:
        return None
    arr = np.asarray(ceps, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    env = cep_to_log_env(arr[None, :], n_bins=len(_FREQS))[0]
    return normalize_env_shared_band(env[None, :], _FREQS)[0]


def _extract_formants(
    prof: Any,
    fallback: tuple[float, float, float] | None = None,
) -> tuple[float, float, float] | None:
    f1 = float(getattr(prof, "f1_median_hz", 0.0) or 0.0)
    f2 = float(getattr(prof, "f2_median_hz", 0.0) or 0.0)
    f3 = float(getattr(prof, "f3_median_hz", 0.0) or 0.0)
    if all(math.isfinite(x) and x > 50.0 for x in (f1, f2, f3)):
        return (f1, f2, f3)
    return fallback


def _compute_base_rate_and_clarity(
    syl_rate_hz: float,
    bri_db: float,
    *,
    same_domain_voiced: bool = True,
) -> tuple[float, float, float]:
    sr = float(syl_rate_hz) if math.isfinite(syl_rate_hz) and syl_rate_hz > 1.0 else _REF_BROADCAST_SYL_RATE_HZ
    raw_ratio = _REF_BROADCAST_SYL_RATE_HZ / sr
    rate_comp = round(float(np.clip(raw_ratio, 1.0, 1.14)), 4) if raw_ratio > 1.07 else 1.0

    bri = float(bri_db) if math.isfinite(bri_db) else _REF_TARGET_BRI_DB
    if bri < 4.85:
        if same_domain_voiced:
            presence_np = 0.0
            uv_crisp_np = round(float(np.clip(0.16 * (_REF_TARGET_BRI_DB - bri), 0.0, 0.08)), 4)
        else:
            presence_np = round(float(np.clip(0.35 * (_REF_TARGET_BRI_DB - bri), 0.0, 0.22)), 4)
            uv_crisp_np = 0.0
    else:
        presence_np = 0.0
        uv_crisp_np = 0.0
    return rate_comp, presence_np, uv_crisp_np


def select_zh_p7_base(
    tgt_prof: VoiceCloneProfile,
    *,
    base_policy: str = "auto",
    zh_p7_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Deterministically route `tgt_prof` to the nearest `0.0 MB` Mandarin prototype by F0 + F1-F3 + LTAS."""
    d = Path(zh_p7_dir) if zh_p7_dir is not None else ZH_P7_DIR
    d_str = str(d.resolve())
    pol_low = str(base_policy or "auto").strip().lower()

    avail = [b for b in ZH_P7_BANKS if _bank_files_ready(d, b)]
    pool_keys = avail if avail else list(ZH_P7_BANKS.keys())

    if pol_low in ("male", "male_s16"):
        filtered = [b for b in pool_keys if ZH_P7_BANKS[b]["canon_base"] == "male"]
    elif pol_low in ("sf", "female", "female_sf", "sf_female", "sf_female_s15"):
        filtered = [b for b in pool_keys if ZH_P7_BANKS[b]["canon_base"] == "sf"]
    else:
        filtered = pool_keys
    candidates = filtered if filtered else pool_keys

    w = _DEFAULT_ROUTER_WEIGHTS
    tgt_f0 = float(getattr(tgt_prof, "f0_median_hz", 0.0) or 0.0)
    tgt_forms = _extract_formants(tgt_prof)
    tgt_env = _voiced_env_from_profile(tgt_prof)

    distances: dict[str, dict[str, float]] = {}
    ranked: list[tuple[float, str, float, float, float]] = []
    for bank_name in sorted(candidates):
        spec = ZH_P7_BANKS[bank_name]
        bp = _load_bank_zh_profile(d_str, bank_name) if bank_name in avail else None
        base_f0 = float(bp.f0_median_hz) if bp is not None else float(spec["default_f0_hz"])
        base_forms = _extract_formants(bp, spec["default_formants_hz"]) if bp is not None else spec["default_formants_hz"]
        base_syl = float(bp.syllable_rate_hz) if bp is not None else float(spec["default_syl_rate_hz"])
        base_bri = float(bp.bri_formant_sharp_db) if bp is not None else float(spec["default_bri_db"])
        base_env = _voiced_env_from_profile(bp) if bp is not None else None

        if math.isfinite(tgt_f0) and tgt_f0 > 20.0 and math.isfinite(base_f0) and base_f0 > 20.0:
            f0_st = abs(12.0 * math.log2(tgt_f0 / base_f0))
        else:
            f0_st = 0.0

        if tgt_forms is not None and base_forms is not None:
            form_rmse = float(
                np.sqrt(
                    np.mean(
                        (np.log(np.asarray(tgt_forms, dtype=np.float64)) - np.log(np.asarray(base_forms, dtype=np.float64))) ** 2
                    )
                )
            )
        else:
            form_rmse = 0.0

        if tgt_env is not None and base_env is not None:
            tv = tgt_env[_LTAS_MASK]
            bv = base_env[_LTAS_MASK]
            denom = float(np.linalg.norm(tv) * np.linalg.norm(bv))
            ltas_cos = float(np.clip(np.dot(tv, bv) / max(denom, 1e-12), -1.0, 1.0))
            ltas_dist = 1.0 - ltas_cos
        else:
            ltas_cos = 1.0
            ltas_dist = 0.0

        total = (
            float(w["f0_w"]) * (f0_st / float(w["f0_st_scale"]))
            + float(w["formant_w"]) * (form_rmse / float(w["formant_scale"]))
            + float(w["ltas_w"]) * (ltas_dist / float(w["ltas_scale"]))
        )
        rate_comp, presence_np, uv_crisp_np = _compute_base_rate_and_clarity(
            base_syl, base_bri, same_domain_voiced=True
        )
        distances[bank_name] = {
            "total": round(float(total), 6),
            "f0_st": round(float(f0_st), 4),
            "formant_log_rmse": round(float(form_rmse), 6),
            "ltas_cos": round(float(ltas_cos), 6),
            "ltas_cos_dist": round(float(ltas_dist), 6),
            "base_f0_hz": round(float(base_f0), 2),
            "base_syl_rate_hz": round(float(base_syl), 3),
        }
        ranked.append((float(total), bank_name, rate_comp, presence_np, uv_crisp_np))

    ranked.sort(key=lambda item: (item[0], item[1]))
    best_total, best_bank, rate_comp, presence_np, uv_crisp_np = ranked[0]
    best_spec = ZH_P7_BANKS[best_bank]
    return {
        "bank_name": best_bank,
        "canon_base": best_spec["canon_base"],
        "base_policy": best_spec["base_policy"],
        "rate_comp": float(rate_comp),
        "presence_np": float(presence_np),
        "uv_crisp_np": float(uv_crisp_np),
        "score": round(float(best_total), 6),
        "distances": distances,
        "policy_applied": pol_low,
    }


def apply_zh_p7_uv_crisp(ctrl: LarynxControl, uv_crisp_np: float) -> LarynxControl:
    """Apply gentle 2.0-8.2 kHz active-unvoiced consonant crispness boost without affecting pauses."""
    if abs(float(uv_crisp_np)) <= 1e-4 or len(ctrl.log_env) == 0:
        return ctrl
    voiced = np.asarray(ctrl.voiced, dtype=bool)
    log_env = np.asarray(ctrl.log_env, dtype=np.float64)
    uv_active = (~voiced) & (np.max(log_env[:, 8:], axis=1) > -11.5)
    if not np.any(uv_active):
        return ctrl
    uv_curve = (
        float(uv_crisp_np)
        * np.clip((_FREQS - 1600.0) / 3200.0, 0.0, 1.0)
        * np.where(_FREQS > 8400.0, np.clip(1.0 - (_FREQS - 8400.0) / 2000.0, 0.0, 1.0), 1.0)
    )
    out = ctrl.copy()
    out.log_env[uv_active] = np.clip(out.log_env[uv_active] + uv_curve[None, :], -16.0, 5.0)
    return out


# ---------------------------------------------------------------------------
# Track 3A: Acoustic Bucketing, Eigen-Vocal-Tract Ridge Solve, Monge-OT, Traj
# ---------------------------------------------------------------------------


def ipa_to_eigen_class(ipa: str | None) -> int:
    base = strip_allophone_suffix(ipa)
    if base in _IPA_TO_CLASS:
        return _IPA_TO_CLASS[base]
    clean = base.replace("ː", "").replace("ʰ", "").replace("̩", "")
    if base in ("ɻ̩", "ɹ̩") or "ɚ" in base:
        return 9
    if clean in _IPA_TO_CLASS:
        return _IPA_TO_CLASS[clean]
    if any(ch in base for ch in ("m", "n", "ŋ", "ɲ", "ɴ")):
        return 12
    if any(ch in base for ch in ("i", "ɪ")):
        return 6
    if any(ch in base for ch in ("y", "ü")):
        return 7
    if any(ch in base for ch in ("u", "ʊ")):
        return 8
    if any(ch in base for ch in ("e", "ɛ")):
        return 5
    if any(ch in base for ch in ("a", "æ")):
        return 0
    if "ɑ" in base:
        return 1
    if any(ch in base for ch in ("o", "ɔ")):
        return 2
    if "ɤ" in base:
        return 3
    if any(ch in base for ch in ("j", "ɥ")):
        return 10
    if any(ch in base for ch in ("w", "l", "ɹ", "ɾ")):
        return 11
    if any(ch in base for ch in ("ɻ", "z", "ʒ", "ʑ", "v", "b", "d", "ɡ", "g")):
        return 13
    return 4


def align_events_to_buckets(
    events: Sequence[Any] | None,
    n_frames: int,
    *,
    fallback_classes: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    n_fr = max(0, int(n_frames))
    if n_fr == 0:
        return np.zeros(0, dtype=np.int32), np.zeros((0, N_EIGEN_CLASSES), dtype=np.float64)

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
        cls_id = ipa_to_eigen_class(ipa)
        hard[sa:sb] = cls_id
        is_non_pause[sa:sb] = True

    miss = hard < 0
    if np.any(miss):
        if fallback_classes is not None and len(fallback_classes) == n_fr:
            hard[miss] = np.clip(np.asarray(fallback_classes, dtype=np.int32)[miss], 0, N_EIGEN_CLASSES - 1)
        else:
            hard[miss] = 4

    soft = np.zeros((n_fr, N_EIGEN_CLASSES), dtype=np.float64)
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


def _band_mean(rel: np.ndarray, lo: float, hi: float) -> np.ndarray:
    m = (_FREQS >= lo) & (_FREQS <= max(lo + 40.0, hi))
    if not np.any(m):
        idx = int(np.argmin(np.abs(_FREQS - 0.5 * (lo + hi))))
        return rel[:, idx]
    return np.mean(rel[:, m], axis=1)


def extract_acoustic_bucket_features(
    env_norm: np.ndarray,
    f1_med_hz: float,
    f2_med_hz: float,
    f3_med_hz: float,
) -> np.ndarray:
    arr = np.asarray(env_norm, dtype=np.float64)
    n_fr = len(arr)
    if n_fr == 0:
        return np.zeros((0, N_ACOUSTIC_DIMS), dtype=np.float64)

    f1 = float(np.clip(f1_med_hz if math.isfinite(f1_med_hz) else 480.0, 240.0, 860.0))
    f2 = float(np.clip(f2_med_hz if math.isfinite(f2_med_hz) else 1700.0, 950.0, 2650.0))
    f3 = float(np.clip(f3_med_hz if math.isfinite(f3_med_hz) else 2800.0, 2000.0, 4400.0))

    art4 = compute_canonical_voiced_coords(arr, _FREQS, f1, f2, f3)
    rel = arr - np.mean(arr, axis=0, keepdims=True)

    nasal_murmur = _band_mean(rel, 100.0, 420.0) - _band_mean(rel, 550.0, 2000.0)
    f2_f1_slope = _band_mean(rel, 1.05 * f2, min(4200.0, 1.60 * f2)) - _band_mean(rel, max(120.0, 0.45 * f1), 1.25 * f1)
    f3_dip_retro = _band_mean(rel, 0.65 * f3, 0.95 * f3) - _band_mean(rel, 0.98 * f3, min(5200.0, 1.35 * f3))
    hf_fric = _band_mean(rel, 3600.0, 7800.0) - _band_mean(rel, 400.0, 2000.0)
    low_mid = _band_mean(rel, 250.0, 650.0) - _band_mean(rel, 650.0, 1400.0)
    mel5 = log_env_to_mel_dct(arr, n_dim=48, sr=SR)[:, 1:6]
    mel5 = mel5 - np.mean(mel5, axis=0, keepdims=True)

    raw = np.column_stack([art4, nasal_murmur, f2_f1_slope, f3_dip_retro, hf_fric, low_mid, mel5])
    if n_fr >= 4:
        mu = np.mean(raw, axis=0, keepdims=True)
        sd = np.maximum(np.std(raw, axis=0, keepdims=True), 0.08)
        z = np.clip((raw - mu) / sd, -4.5, 4.5)
    else:
        z = np.clip(raw / np.maximum(np.std(raw, axis=0, keepdims=True) if n_fr > 1 else 1.0, 0.2), -4.5, 4.5)
    return z


def _prof_formants(prof: VoiceCloneProfile | dict[str, Any] | None) -> tuple[float, float, float]:
    if isinstance(prof, dict):
        f1 = float(prof.get("f1_med_hz", prof.get("f1_median_hz", 480.0)) or 480.0)
        f2 = float(prof.get("f2_med_hz", prof.get("f2_median_hz", 1700.0)) or 1700.0)
        f3 = float(prof.get("f3_med_hz", prof.get("f3_median_hz", 2800.0)) or 2800.0)
        return f1, f2, f3
    f1 = float(getattr(prof, "f1_median_hz", 480.0) or 480.0)
    f2 = float(getattr(prof, "f2_median_hz", 1700.0) or 1700.0)
    f3 = float(getattr(prof, "f3_median_hz", 2800.0) or 2800.0)
    return f1, f2, f3


def classify_frames_acoustic(
    env_norm: np.ndarray,
    prof: VoiceCloneProfile | dict[str, Any] | None,
    prior: dict[str, Any] | None = None,
    *,
    temp: float = 2.2,
) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(env_norm, dtype=np.float64)
    n_fr = len(arr)
    if n_fr == 0:
        return np.zeros(0, dtype=np.int32), np.zeros((0, N_EIGEN_CLASSES), dtype=np.float64)

    f1, f2, f3 = _prof_formants(prof)
    feats = extract_acoustic_bucket_features(arr, f1, f2, f3)

    if prior is not None and "class_feat_mu" in prior and "class_feat_var" in prior:
        mu = np.asarray(prior["class_feat_mu"], dtype=np.float64)
        var = np.maximum(np.asarray(prior["class_feat_var"], dtype=np.float64), 0.08)
        log_p = np.asarray(prior.get("class_log_prior", np.zeros(N_EIGEN_CLASSES)), dtype=np.float64)
        log_p_bal = 0.25 * (log_p - np.mean(log_p))
        diff2 = ((feats[:, None, :] - mu[None, :, :]) ** 2) / var[None, :, :]
        log_lik = -0.5 * np.sum(diff2 + np.log(var[None, :, :]), axis=2) + log_p_bal[None, :]
    else:
        z4 = feats[:, :4]
        diff = z4[:, None, :] - _FALLBACK_CLASS_PROTOS_4D[None, :, :]
        log_lik = -0.5 * np.sum(diff * diff, axis=2)

    scaled = log_lik / max(0.35, float(temp))
    scaled -= np.max(scaled, axis=1, keepdims=True)
    ex = np.exp(scaled)
    post = ex / np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-12)
    hard = np.argmax(log_lik, axis=1).astype(np.int32)
    return hard, post


def _solve_eigenvtract_templates(
    obs_cep: np.ndarray,
    obs_lsf: np.ndarray,
    obs_counts: np.ndarray,
    prior: dict[str, Any],
    *,
    ridge_lam: float = 0.65,
    obs_tau: float = 12.0,
    shrink_tau: float = 26.0,
) -> dict[str, Any]:
    mu_0 = np.asarray(prior["mu_0"], dtype=np.float64)
    u_basis = np.asarray(prior["u_basis"], dtype=np.float64)
    eig_var = np.asarray(prior["eig_var"], dtype=np.float64)
    cep_sc = max(float(prior["cep_scale"]), 1e-3)
    lsf_sc = max(float(prior["lsf_scale"]), 1e-3)

    r_dim, k_cls, _ = u_basis.shape
    obs_full = np.concatenate([obs_cep, obs_lsf], axis=1)
    w_cls = np.where(obs_counts > 1e-6, obs_counts / (obs_counts + float(obs_tau)), 0.0)
    scale_vec = np.concatenate([np.full(CEP_DIM, 1.0 / cep_sc), np.full(LSF_DIM, 1.0 / lsf_sc)])

    ata = np.diag(float(ridge_lam) / np.maximum(eig_var, 1e-6))
    atb = np.zeros(r_dim, dtype=np.float64)
    for k in range(k_cls):
        wk = float(w_cls[k])
        if wk <= 1e-8:
            continue
        uk = u_basis[:, k, :] * scale_vec[None, :]
        rk = (obs_full[k] - mu_0[k]) * scale_vec
        ata += wk * (uk @ uk.T)
        atb += wk * (uk @ rk)

    z_star = np.linalg.solve(ata, atb)
    prior_pred = mu_0 + np.einsum("r,rkd->kd", z_star, u_basis)

    alpha = np.where(obs_counts > 1e-6, obs_counts / (obs_counts + float(shrink_tau)), 0.0)
    blended = alpha[:, None] * obs_full + (1.0 - alpha[:, None]) * prior_pred

    class_cep64 = blended[:, :CEP_DIM]
    class_lsf48 = enforce_lsf_spacing(np.sort(blended[:, CEP_DIM:], axis=1), min_sep=0.007)
    prior_lsf48 = enforce_lsf_spacing(np.sort(prior_pred[:, CEP_DIM:], axis=1), min_sep=0.007)

    return {
        "z_coords": z_star,
        "class_cep64": class_cep64,
        "class_lsf48": class_lsf48,
        "class_cep64_prior": prior_pred[:, :CEP_DIM],
        "class_lsf48_prior": prior_lsf48,
        "class_cep64_obs": obs_cep,
        "class_lsf48_obs": obs_lsf,
        "alpha_shrink": alpha,
    }


def _mat_sqrt_sym(C: np.ndarray, *, inv: bool = False) -> np.ndarray:
    vals, vecs = np.linalg.eigh(0.5 * (C + C.T))
    vals = np.maximum(vals, 1e-6)
    diag = (vals ** -0.5) if inv else np.sqrt(vals)
    return (vecs * diag[None, :]) @ vecs.T


def fit_monge_ot(
    X_src: np.ndarray,
    X_tgt: np.ndarray,
    *,
    reg: float = 0.10,
    max_eig_ratio: float = 2.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Xs = np.asarray(X_src, dtype=np.float64)
    Xt = np.asarray(X_tgt, dtype=np.float64)
    if Xs.ndim != 2 or Xt.ndim != 2 or Xs.shape[1] != Xt.shape[1]:
        raise ValueError(f"Mismatched OT shapes: src={Xs.shape}, tgt={Xt.shape}")
    dim = int(Xs.shape[1])
    mu_s = np.mean(Xs, axis=0) if len(Xs) > 0 else np.zeros(dim, dtype=np.float64)
    mu_t = np.mean(Xt, axis=0) if len(Xt) > 0 else np.zeros(dim, dtype=np.float64)
    if len(Xs) < 2 or len(Xt) < 2:
        return mu_s, mu_t, np.eye(dim, dtype=np.float64)

    cs = np.cov(Xs, rowvar=False, ddof=1)
    ct = np.cov(Xt, rowvar=False, ddof=1)
    if dim == 1:
        cs = np.atleast_2d(cs)
        ct = np.atleast_2d(ct)
    lam_s = float(reg) * max(float(np.mean(np.diag(cs))), 1e-4) + 1e-5
    lam_t = float(reg) * max(float(np.mean(np.diag(ct))), 1e-4) + 1e-5
    cs_r = 0.5 * (cs + cs.T) + lam_s * np.eye(dim, dtype=np.float64)
    ct_r = 0.5 * (ct + ct.T) + lam_t * np.eye(dim, dtype=np.float64)

    cs_half = _mat_sqrt_sym(cs_r, inv=False)
    cs_invhalf = _mat_sqrt_sym(cs_r, inv=True)
    m_mat = 0.5 * (cs_half @ ct_r @ cs_half)
    m_mat = m_mat + m_mat.T
    m_half = _mat_sqrt_sym(m_mat, inv=False)
    a_ot = cs_invhalf @ m_half @ cs_invhalf
    a_ot = 0.5 * (a_ot + a_ot.T)

    vals, vecs = np.linalg.eigh(a_ot)
    lo = 1.0 / max(1.05, float(max_eig_ratio))
    hi = max(1.05, float(max_eig_ratio))
    vals = np.clip(vals, lo, hi)
    a_clamped = (vecs * vals[None, :]) @ vecs.T
    a_clamped = 0.5 * (a_clamped + a_clamped.T)
    return mu_s, mu_t, a_clamped


def apply_monge_ot(
    X: np.ndarray,
    mu_s: np.ndarray,
    mu_t: np.ndarray,
    A_ot: np.ndarray,
    *,
    blend: float = 1.0,
) -> np.ndarray:
    b = float(np.clip(blend, 0.0, 1.0))
    arr = np.asarray(X, dtype=np.float64)
    if len(arr) == 0 or b <= 1e-6:
        return arr.copy()
    mapped = mu_t[None, :] + (arr - mu_s[None, :]) @ A_ot
    return (1.0 - b) * arr + b * mapped if b < 1.0 else mapped


def _warp_with_spec(
    env: np.ndarray,
    *,
    knots_3f: tuple[np.ndarray, np.ndarray] | None,
    alpha_raw: float,
    strength: float,
) -> np.ndarray:
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-4 or len(env) == 0:
        return env.copy()
    if knots_3f is not None:
        raw_out_k, src_k = knots_3f
        eff_out_k = src_k + s * (raw_out_k - src_k)
        return _warp_log_env_3formant(env, eff_out_k, src_k, sr=SR, n_fft=N_FFT)
    if abs(float(alpha_raw) - 1.0) > 1e-4:
        a_eff = 1.0 + s * (float(alpha_raw) - 1.0)
        return _warp_log_env_pivot(env, a_eff, sr=SR, n_fft=N_FFT)
    return env.copy()


def _desc3(m_sub: np.ndarray) -> np.ndarray:
    arr = np.asarray(m_sub, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.concatenate([arr[0], arr[0], arr[0]])
    if n == 2:
        return np.concatenate([arr[0], 0.5 * (arr[0] + arr[1]), arr[1]])
    t1 = max(1, n // 3)
    t2 = min(n - 1, max(t1 + 1, (2 * n) // 3))
    return np.concatenate([np.mean(arr[:t1], axis=0), np.mean(arr[t1:t2], axis=0), np.mean(arr[t2:], axis=0)])


def _resample_seg(arr: np.ndarray, target_len: int) -> np.ndarray:
    src = np.asarray(arr, dtype=np.float64)
    n = len(src)
    t_len = max(1, int(target_len))
    if n == t_len:
        return src.copy()
    if n == 1:
        return np.repeat(src, t_len, axis=0)
    xp = np.linspace(0.0, 1.0, n)
    xq = np.linspace(0.0, 1.0, t_len)
    if src.ndim == 1:
        return np.interp(xq, xp, src)
    out = np.empty((t_len, src.shape[1]), dtype=np.float64)
    for c in range(src.shape[1]):
        out[:, c] = np.interp(xq, xp, src[:, c])
    return out


def _extract_target_pools_full(
    wavs: Sequence[np.ndarray],
    *,
    max_frames: int = 3500,
    max_uv_frames: int = 2500,
) -> dict[str, Any]:
    envs_runs: list[np.ndarray] = []
    baps_runs: list[np.ndarray] = []
    baps_full_runs: list[np.ndarray] = []
    uv_runs: list[np.ndarray] = []
    uv_traj_segs: list[dict[str, np.ndarray]] = []
    edge_uv_envs: list[np.ndarray] = []
    f0_voiced_list: list[np.ndarray] = []
    v_ratios: list[float] = []
    total_v = 0
    total_uv = 0
    for w in wavs:
        le, f0, v, bap_raw = analyze_true_harmonic_env(np.asarray(w, dtype=np.float64), sr=SR, bap_scale=1.0)
        vm = np.asarray(v, dtype=bool) & (np.asarray(f0, dtype=np.float64) > 40.0)
        if len(vm) > 0:
            v_ratios.append(float(np.mean(vm)))
        if np.any(vm):
            f0_voiced_list.append(np.asarray(f0, dtype=np.float64)[vm])
        if total_v < int(max_frames):
            dv = np.diff(np.pad(vm.astype(np.int8), (1, 1)))
            for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
                if int(e_i - s_i) < 3:
                    continue
                bap_full_seg = np.clip(bap_raw[s_i:e_i], 0.004, 0.985)
                bap_half_seg = np.clip(0.50 * bap_full_seg, 0.004, 0.985)
                envs_runs.append(normalize_env_shared_band(le[s_i:e_i], _FREQS))
                baps_full_runs.append(bap_full_seg)
                baps_runs.append(bap_half_seg)
                total_v += int(e_i - s_i)
                if total_v >= int(max_frames):
                    break
        if len(le) > 0:
            peak_le = np.max(le, axis=1)
            uv_thr = max(-11.5, float(np.percentile(peak_le, 30)))
            uvm = (~vm) & (peak_le > uv_thr)
            if total_uv < int(max_uv_frames) and np.any(uvm):
                take_uv = min(int(np.count_nonzero(uvm)), int(max_uv_frames) - total_uv)
                uv_runs.append(normalize_env_shared_band(le[uvm][:take_uv], _FREQS))
                total_uv += take_uv
            uv_thr_traj = max(-11.0, float(np.percentile(peak_le, 25)))
            uvm_traj = (~vm) & (peak_le > uv_thr_traj)
            duv = np.diff(np.pad(uvm_traj.astype(np.int8), (1, 1)))
            for s_i, e_i in zip(np.where(duv == 1)[0], np.where(duv == -1)[0]):
                if int(e_i - s_i) >= 3:
                    es = normalize_env_shared_band(le[s_i:e_i], _FREQS)
                    uv_traj_segs.append(
                        {
                            "env": es,
                            "mel12": log_env_to_mel_dct(es, n_dim=48, sr=SR)[:, 1:13],
                            "cent": _uv_centroid_hz(es),
                        }
                    )
                    if s_i > 0 and vm[s_i - 1]:
                        edge_uv_envs.append(es[: min(4, len(es))])

    if not envs_runs:
        raise ValueError("Reference audio has no contiguous voiced runs >= 3 frames for Stage P7 enrollment")
    env = np.vstack(envs_runs)[:max_frames]
    bap_pool = np.vstack(baps_runs)[:max_frames]
    bap_pool_full = np.vstack(baps_full_runs)[:max_frames]
    n_pool = len(env)
    next_idx = np.full(n_pool, -1, dtype=np.int32)
    pos = 0
    for run in envs_runs:
        take = min(len(run), n_pool - pos)
        if take <= 0:
            break
        if take > 1:
            next_idx[pos : pos + take - 1] = np.arange(pos + 1, pos + take, dtype=np.int32)
        pos += take
    uv_env_pool = np.vstack(uv_runs)[:max_uv_frames] if uv_runs else np.zeros((0, N_BINS), dtype=np.float64)

    f0_cat = np.concatenate(f0_voiced_list) if f0_voiced_list else np.zeros(0, dtype=np.float64)
    f0_std_st = float(np.clip(np.std(12.0 * np.log2(f0_cat)), 0.8, 9.0)) if len(f0_cat) >= 8 else 3.0
    v_ratio = float(np.mean(v_ratios)) if v_ratios else 0.55

    if uv_traj_segs:
        uv_envs = np.vstack([s["env"] for s in uv_traj_segs])
        uv_mels = np.vstack([s["mel12"] for s in uv_traj_segs])
        uv_mu = np.mean(uv_mels, axis=0)
        uv_sd = np.maximum(np.std(uv_mels, axis=0), 0.05)
        uv_mz = (uv_mels - uv_mu[None, :]) / uv_sd[None, :]
        seg_id = np.concatenate([np.full(len(s["env"]), i, dtype=np.int32) for i, s in enumerate(uv_traj_segs)])
        cent_all = np.concatenate([s["cent"] for s in uv_traj_segs])
        wins: list[tuple[int, int, np.ndarray]] = []
        for i, s in enumerate(uv_traj_segs):
            l_seg = len(s["env"])
            off = int(np.where(seg_id == i)[0][0])
            for wl in (4, 8, 14):
                step = max(1, wl // 3)
                for a in range(0, max(0, l_seg - wl + 1), step):
                    wins.append((off + a, off + a + wl, _desc3(uv_mz[off + a : off + a + wl])))
        if wins:
            uv_traj_bank: dict[str, Any] = {
                "envs": uv_envs,
                "mu": uv_mu,
                "sd": uv_sd,
                "win_starts": np.array([w[0] for w in wins], dtype=np.int32),
                "win_ends": np.array([w[1] for w in wins], dtype=np.int32),
                "win_descs": np.vstack([w[2] for w in wins]),
                "win_cent": np.array([float(np.median(cent_all[a:b])) for a, b, _ in wins], dtype=np.float64),
                "n_uv_frames": int(len(uv_envs)),
                "n_uv_runs": int(len(uv_traj_segs)),
            }
            uv_traj_bank["win_n2"] = np.sum(uv_traj_bank["win_descs"] ** 2, axis=1)
        else:
            uv_traj_bank = {
                "envs": np.zeros((0, N_BINS), dtype=np.float64),
                "mu": np.zeros(12, dtype=np.float64),
                "sd": np.ones(12, dtype=np.float64),
                "win_starts": np.zeros(0, dtype=np.int32),
                "win_ends": np.zeros(0, dtype=np.int32),
                "win_descs": np.zeros((0, 36), dtype=np.float64),
                "win_n2": np.zeros(0, dtype=np.float64),
                "win_cent": np.zeros(0, dtype=np.float64),
                "n_uv_frames": 0,
                "n_uv_runs": 0,
            }
        edge_uv_mean = np.mean(np.vstack(edge_uv_envs), axis=0) if edge_uv_envs else np.mean(uv_envs, axis=0)
    else:
        uv_traj_bank = {
            "envs": np.zeros((0, N_BINS), dtype=np.float64),
            "mu": np.zeros(12, dtype=np.float64),
            "sd": np.ones(12, dtype=np.float64),
            "win_starts": np.zeros(0, dtype=np.int32),
            "win_ends": np.zeros(0, dtype=np.int32),
            "win_descs": np.zeros((0, 36), dtype=np.float64),
            "win_n2": np.zeros(0, dtype=np.float64),
            "win_cent": np.zeros(0, dtype=np.float64),
            "n_uv_frames": 0,
            "n_uv_runs": 0,
        }
        edge_uv_mean = np.mean(uv_env_pool, axis=0) if len(uv_env_pool) > 0 else np.mean(env, axis=0)

    return {
        "env": env,
        "bap_pool": bap_pool,
        "bap_pool_full": bap_pool_full,
        "next_idx": next_idx,
        "uv_env_pool": uv_env_pool,
        "uv_traj_bank": uv_traj_bank,
        "edge_uv_mean": edge_uv_mean,
        "v_ratio": v_ratio,
        "f0_std_st": f0_std_st,
    }


def _get_warped_source_templates(
    src_stats: dict[str, Any],
    tgt_model: dict[str, Any],
    prior: dict[str, Any],
    knots_3f: tuple[np.ndarray, np.ndarray] | None,
    alpha_raw: float,
    strength: float,
) -> dict[str, Any]:
    tgt_prof = tgt_model["prof"]
    cache = src_stats.setdefault("_eigenvtract_src_cache", {})
    key = (
        str(src_stats.get("bank_name", "")),
        str(prior.get("prior_hash", "")),
        str(getattr(tgt_prof, "profile_id", "")),
        int(len(tgt_model["env"])),
        round(float(strength), 2),
    )
    if key in cache:
        return cache[key]

    src_w = normalize_env_shared_band(
        _warp_with_spec(src_stats["env"], knots_3f=knots_3f, alpha_raw=alpha_raw, strength=strength),
        _FREQS,
    )
    wf1 = float(knots_3f[0][1]) if knots_3f is not None else float(src_stats.get("f1_med_hz", 480.0))
    wf2 = float(knots_3f[0][2]) if knots_3f is not None else float(src_stats.get("f2_med_hz", 1700.0))
    wf3 = float(knots_3f[0][3]) if knots_3f is not None else float(src_stats.get("f3_med_hz", 2800.0))
    warped_prof = {"f1_med_hz": wf1, "f2_med_hz": wf2, "f3_med_hz": wf3}

    _, post_w = classify_frames_acoustic(src_w, warped_prof, prior)
    cep64_full = log_env_to_cep(src_w, n_cep=N_CEP_EIGEN)
    cep64 = cep64_full[:, 1:N_CEP_EIGEN]
    a_s, g_s = env_to_lpc(src_w, order=LPC_ORDER, n_fft=N_FFT)
    lsf48 = lpc_to_lsf_fast(a_s, grid_n=GRID_N)
    res_s = src_w - lpc_to_log_env(a_s, g_s, n_fft=N_FFT)
    mel_s_all = log_env_to_mel_dct(src_w, n_dim=48, sr=SR)
    mel14_s = mel_s_all[:, 1:15]
    mel24_s = mel_s_all[:, 1:25]
    src_mel24_mu = np.mean(mel24_s, axis=0)
    src_mel24_sd = np.maximum(np.std(mel24_s, axis=0), 0.04)
    src_f_mel24 = (mel24_s - src_mel24_mu[None, :]) / src_mel24_sd[None, :]

    obs_cnt = np.sum(post_w, axis=0)
    eff_cnt = np.where(obs_cnt >= 2.0, obs_cnt, 0.0)
    w_norm = post_w / np.maximum(obs_cnt[None, :], 1e-9)
    solved = _solve_eigenvtract_templates(
        w_norm.T @ cep64, w_norm.T @ lsf48, eff_cnt, prior, ridge_lam=0.35, shrink_tau=12.0
    )

    glob_res = np.mean(res_s, axis=0)
    ra = np.where(eff_cnt > 0.0, eff_cnt / (eff_cnt + 14.0), 0.0)
    class_res = ra[:, None] * (w_norm.T @ res_s) + (1.0 - ra[:, None]) * glob_res[None, :]

    ot_cep_lo = fit_monge_ot(cep64_full[:, 1:25], tgt_model["cep64"][:, 1:25], reg=0.14, max_eig_ratio=2.1)
    ot_cep_hi = fit_monge_ot(cep64_full[:, 25:N_CEP_EIGEN], tgt_model["cep64"][:, 25:N_CEP_EIGEN], reg=0.10, max_eig_ratio=2.5)
    ot_lsf = fit_monge_ot(lsf48, tgt_model["lsf_pool"], reg=0.12, max_eig_ratio=2.2)

    k_lf = int(tgt_model["k_lf"])
    src_f_spec = np.hstack([lsf48[:, :k_lf] / tgt_model["tgt_lsf_sd"][None, :], (mel14_s / tgt_model["tgt_mel_sd"][None, :]) * 0.65])
    ot_feat_vit = fit_monge_ot(src_f_spec, tgt_model["pool_f_spec"], reg=0.12, max_eig_ratio=2.3)

    tgt_pool_mel24 = tgt_model.get("pool_f_mel24")
    if tgt_pool_mel24 is None:
        tm24 = log_env_to_mel_dct(tgt_model["env"], n_dim=48, sr=SR)[:, 1:25]
        tgt_pool_mel24 = (tm24 - np.mean(tm24, axis=0)[None, :]) / np.maximum(np.std(tm24, axis=0), 0.04)[None, :]
    ot_mel24 = fit_monge_ot(src_f_mel24, tgt_pool_mel24, reg=0.12, max_eig_ratio=2.3)

    out = {
        "src_w": src_w,
        "src_w_mean": np.mean(src_w, axis=0),
        "src_w_cep64": cep64_full,
        "src_mel24_mu": src_mel24_mu,
        "src_mel24_sd": src_mel24_sd,
        "global_cep64_mean": np.mean(cep64, axis=0),
        "global_lsf48_mean": np.mean(lsf48, axis=0),
        "warped_prof": warped_prof,
        "class_cep64": solved["class_cep64"],
        "class_lsf48": solved["class_lsf48"],
        "class_res_mean": class_res,
        "ot_cep_lo": ot_cep_lo,
        "ot_cep_hi": ot_cep_hi,
        "ot_lsf": ot_lsf,
        "ot_feat_vit": ot_feat_vit,
        "ot_mel24": ot_mel24,
    }
    cache[key] = out
    return out


def _piecewise_cosine_curve(freqs: np.ndarray, knots_hz: np.ndarray, knot_vals: np.ndarray) -> np.ndarray:
    f = np.asarray(freqs, dtype=np.float64)
    out = np.empty_like(f)
    out[f <= knots_hz[0]] = knot_vals[0]
    out[f >= knots_hz[-1]] = knot_vals[-1]
    for i in range(len(knots_hz) - 1):
        k0, k1 = float(knots_hz[i]), float(knots_hz[i + 1])
        v0, v1 = float(knot_vals[i]), float(knot_vals[i + 1])
        mask = (f > k0) & (f <= k1)
        if np.any(mask):
            u = (f[mask] - k0) / max(1e-6, k1 - k0)
            w = 0.5 * (1.0 - np.cos(math.pi * u))
            out[mask] = v0 + (v1 - v0) * w
    return out


def _apply_3band_tilt_anchor(
    y_re: np.ndarray,
    tgt_env_mean: np.ndarray,
    *,
    strength: float,
    freqs: np.ndarray = _FREQS,
    hi_lo_bias_np: float = 0.0,
    max_np: float = 0.9,
) -> np.ndarray:
    s = min(1.0, float(np.clip(strength, 0.0, 1.0)) / 0.90)
    if len(y_re) == 0 or s <= 1e-4:
        return y_re
    m_lo = (freqs >= 100.0) & (freqs <= 1200.0)
    m_mid = (freqs >= 1200.0) & (freqs <= 2800.0)
    m_hi = (freqs >= 2800.0) & (freqs <= 7500.0)
    y_mean = np.mean(normalize_env_shared_band(y_re, freqs), axis=0)
    d_lo = float(np.mean(tgt_env_mean[m_lo]) - np.mean(y_mean[m_lo])) - 0.5 * float(hi_lo_bias_np)
    d_mid = float(np.mean(tgt_env_mean[m_mid]) - np.mean(y_mean[m_mid]))
    d_hi = float(np.mean(tgt_env_mean[m_hi]) - np.mean(y_mean[m_hi])) + 0.5 * float(hi_lo_bias_np)
    knots_hz = np.array([100.0, 650.0, 1900.0, 4800.0, 9500.0], dtype=np.float64)
    lim = float(max(0.1, max_np))
    knot_vals = np.clip(np.array([d_lo, d_lo, d_mid, d_hi, d_hi * 0.70], dtype=np.float64), -lim, lim)
    curve = _piecewise_cosine_curve(freqs, knots_hz, knot_vals)
    return y_re + (s * curve)[None, :]


def _compute_bandsplit_weights(
    preset: str,
    strength: float,
    *,
    n_lsf: int = LSF_DIM,
    freqs: np.ndarray = _FREQS,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    if preset not in _BANDSPLIT_CFG:
        raise ValueError(f"Unknown Stage P7 preset {preset!r}; expected one of {tuple(_BANDSPLIT_CFG)}")
    cfg = _BANDSPLIT_CFG[preset]
    s = float(np.clip(strength, 0.0, 1.0))

    idx = np.arange(int(n_lsf), dtype=np.float64)
    u_lsf = np.clip((idx - 9.0) / 5.0, 0.0, 1.0)
    ramp_lsf = 0.5 * (1.0 - np.cos(math.pi * u_lsf))
    w_lsf = s * (cfg["w_lsf_lo"] + (cfg["w_lsf_hi"] - cfg["w_lsf_lo"]) * ramp_lsf)

    u_res = np.clip((np.asarray(freqs, dtype=np.float64) - 1400.0) / 800.0, 0.0, 1.0)
    ramp_res = 0.5 * (1.0 - np.cos(math.pi * u_res))
    w_res = s * (cfg["w_res_lo"] + (cfg["w_res_hi"] - cfg["w_res_lo"]) * ramp_res)
    return w_lsf, w_res, cfg


def _apply_eigenvtract_spectral_core(
    raw_v_env: np.ndarray,
    events: Sequence[Any],
    v_mask: np.ndarray,
    src_stats: dict[str, Any],
    tgt_model: dict[str, Any],
    *,
    strength: float = 0.90,
    preset: str = ZH_P7_DEFAULT_PRESET,
) -> tuple[np.ndarray, np.ndarray]:
    if preset not in _BANDSPLIT_CFG:
        raise ValueError(f"Unknown Stage P7 preset {preset!r}")
    arr = np.asarray(raw_v_env, dtype=np.float64)
    s = float(np.clip(strength, 0.0, 1.0))
    if len(arr) == 0 or s <= 1e-4:
        return arr.copy(), np.zeros(len(arr), dtype=np.int32)

    w_lsf_vec, w_res_vec, bcfg = _compute_bandsplit_weights(preset, s, n_lsf=LSF_DIM, freqs=_FREQS)
    aw_norm = bcfg.get("aw_energy_norm", 0.0) > 0.0
    is_manifold = preset.startswith("manifold_")

    pre_pwr = (
        np.sum(np.exp(2.0 * arr) * _AW2[None, :], axis=1)
        if aw_norm
        else np.sum(np.exp(2.0 * arr), axis=1)
    )
    h_voc = np.asarray(src_stats["h_voc"], dtype=np.float64)
    src_prof = src_stats["prof"]
    tgt_prof = tgt_model["prof"]
    prior = tgt_model["prior"]

    alpha_raw, _ = estimate_clone_vtln(src_prof, tgt_prof)
    knots_3f = _build_3formant_knots(src_prof, tgt_prof, alpha_raw, strength=1.0, sr=SR)

    x_re = normalize_env_shared_band(arr, _FREQS) - h_voc[None, :]
    s_w = normalize_env_shared_band(_warp_with_spec(x_re, knots_3f=knots_3f, alpha_raw=alpha_raw, strength=s), _FREQS)

    src_tpl = _get_warped_source_templates(src_stats, tgt_model, prior, knots_3f, alpha_raw, s)

    vm = np.asarray(v_mask, dtype=bool)
    fb_cls, fb_post = classify_frames_acoustic(s_w, src_tpl["warped_prof"], prior)
    if events and len(vm) > 0 and int(np.count_nonzero(vm)) == len(arr):
        fb_full = np.full(len(vm), 4, dtype=np.int32)
        fb_full[vm] = fb_cls
        hard_full, soft_full = align_events_to_buckets(events, len(vm), fallback_classes=fb_full)
        _, soft_w = hard_full[vm], soft_full[vm]
    elif events and len(vm) == len(arr):
        _, soft_w = align_events_to_buckets(events, len(arr), fallback_classes=fb_cls)
    else:
        soft_w = fb_post

    raw_ltas = np.clip(tgt_model["env_mean"] - src_tpl["src_w_mean"], -1.6, 1.6)
    ltas64 = cep_to_log_env(log_env_to_cep(raw_ltas[None, :], n_cep=N_CEP_EIGEN), n_bins=N_BINS)[0] * _HI_TAPER
    s_ltas = normalize_env_shared_band(s_w + (0.90 * s * ltas64)[None, :], _FREQS)

    tgt_rel_cep = tgt_model["class_cep64"] - tgt_model["global_cep64_mean"][None, :]
    src_rel_cep = src_tpl["class_cep64"] - src_tpl["global_cep64_mean"][None, :]
    delta_rel_cep = np.clip(tgt_rel_cep - src_rel_cep, -0.85, 0.85)

    c_base = log_env_to_cep(s_ltas, n_cep=N_CEP_EIGEN)
    c_base[:, 1:N_CEP_EIGEN] += s * (soft_w @ delta_rel_cep)
    c_base[:, 25:N_CEP_EIGEN] = apply_monge_ot(c_base[:, 25:N_CEP_EIGEN], *src_tpl["ot_cep_hi"], blend=min(1.0, 0.85 * s))
    s_cond = normalize_env_shared_band(cep_to_log_env(c_base, n_bins=N_BINS), _FREQS)

    a_q, g_q = env_to_lpc(s_cond, order=LPC_ORDER, n_fft=N_FFT)
    lsf_q = lpc_to_lsf_fast(a_q, grid_n=GRID_N)
    res_q = s_cond - lpc_to_log_env(a_q, g_q, n_fft=N_FFT)

    lsf_ot = enforce_lsf_spacing(np.sort(apply_monge_ot(lsf_q, *src_tpl["ot_lsf"], blend=0.72 * s), axis=1), min_sep=0.007)
    tgt_rel_lsf = tgt_model["class_lsf48"] - tgt_model["global_lsf48_mean"][None, :]
    src_rel_lsf = src_tpl["class_lsf48"] - src_tpl["global_lsf48_mean"][None, :]
    delta_rel_lsf = np.clip(tgt_rel_lsf - src_rel_lsf, -0.14, 0.14)
    lsf_prior = enforce_lsf_spacing(np.sort(lsf_ot + (0.60 * s) * (soft_w @ delta_rel_lsf), axis=1), min_sep=0.007)

    a_swq, _ = env_to_lpc(s_w, order=LPC_ORDER, n_fft=N_FFT)
    lsf_swq = lpc_to_lsf_fast(a_swq, grid_n=GRID_N)
    mel_swq = log_env_to_mel_dct(s_w, n_dim=48, sr=SR)[:, 1:15]
    k_lf = int(tgt_model["k_lf"])
    q_f_raw = np.hstack([lsf_swq[:, :k_lf] / tgt_model["tgt_lsf_sd"][None, :], (mel_swq / tgt_model["tgt_mel_sd"][None, :]) * 0.65])
    q_f_spec = apply_monge_ot(q_f_raw, *src_tpl["ot_feat_vit"], blend=min(1.0, s))
    pool_f = tgt_model["pool_f_spec"]

    pool_fn2 = np.sum(pool_f * pool_f, axis=1)
    d2_spec = np.maximum(np.sum(q_f_spec * q_f_spec, axis=1, keepdims=True) + pool_fn2[None, :] - 2.0 * (q_f_spec @ pool_f.T), 0.0)
    cls_aff = soft_w @ tgt_model["post_w"].T
    cls_aff_norm = cls_aff / np.maximum(np.max(cls_aff, axis=1, keepdims=True), 1e-6)
    d2 = d2_spec + 90.0 * (1.0 - cls_aff_norm)

    pool_next = tgt_model["next_idx"]
    idx_sel = np.zeros(len(arr), dtype=np.int32)
    if len(vm) > 0 and int(np.count_nonzero(vm)) == len(arr):
        dv = np.diff(np.pad(vm.astype(np.int8), (1, 1)))
        pos = 0
        for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
            sl = int(e_i - s_i)
            if sl > 0:
                idx_sel[pos : pos + sl] = _viterbi_select_pool(
                    d2[pos : pos + sl], pool_f, q_f_spec[pos : pos + sl], pool_next, k_cand=12, lam_slope=0.35, beta_contig=1.5
                )
            pos += sl
    else:
        idx_sel = _viterbi_select_pool(d2, pool_f, q_f_spec, pool_next, k_cand=12, lam_slope=0.35, beta_contig=1.5)

    obs_conf = np.clip((soft_w @ tgt_model["alpha_shrink"]), 0.0, 1.0)
    lsf_pool_hit = tgt_model["lsf_pool"][idx_sel]
    lsf_tgt_guided = obs_conf[:, None] * lsf_pool_hit + (1.0 - obs_conf[:, None]) * lsf_prior
    lsf_mix = (1.0 - w_lsf_vec[None, :]) * lsf_prior + w_lsf_vec[None, :] * lsf_tgt_guided

    if bcfg["jump_smooth_lo"] > 0.0 and len(lsf_mix) >= 3 and len(vm) > 0 and int(np.count_nonzero(vm)) == len(arr):
        dv = np.diff(np.pad(vm.astype(np.int8), (1, 1)))
        pos = 0
        for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
            sl = int(e_i - s_i)
            if sl >= 3:
                seg_idx = idx_sel[pos : pos + sl]
                seg_raw = lsf_mix[pos : pos + sl, :12].copy()
                for j in range(1, sl - 1):
                    if pool_next[seg_idx[j - 1]] != seg_idx[j] or pool_next[seg_idx[j]] != seg_idx[j + 1]:
                        lsf_mix[pos + j, :12] = 0.08 * seg_raw[j - 1] + 0.84 * seg_raw[j] + 0.08 * seg_raw[j + 1]
            pos += sl

    lsf_mix = enforce_lsf_spacing(np.sort(lsf_mix, axis=1), min_sep=0.007)
    lsf_sharp = (
        sharpen_lsf_formant_gaps_2band(
            lsf_mix,
            tgt_model["lsf_pool"],
            sr=SR,
            strength=bcfg["gap_sh"] * s,
            min_sep=0.007,
            ref_gap_meds=tgt_model["gap_med_2b"],
        )
        if bcfg["gap_sh"] > 0.0
        else lsf_mix
    )

    res_xfer = obs_conf[:, None] * w_res_vec[None, :]
    res_out = (1.0 - res_xfer) * res_q + res_xfer * tgt_model["res_pool"][idx_sel]
    y_base = lpc_to_log_env(lsf_to_lpc_batch(lsf_sharp), g_q, n_fft=N_FFT) + res_out

    if is_manifold:
        y_base_norm = normalize_env_shared_band(y_base, _FREQS)
        q_m24 = log_env_to_mel_dct(y_base_norm, n_dim=48, sr=SR)[:, 1:25]
        q_mu = np.asarray(tgt_model["tgt_mel24_mu"], dtype=np.float64)
        q_sd = np.maximum(np.asarray(tgt_model["tgt_mel24_sd"], dtype=np.float64), 0.04)
        q_m24_z = (q_m24 - q_mu[None, :]) / q_sd[None, :]
        pool_m24 = tgt_model.get("pool_f_mel24")
        if pool_m24 is None:
            tm24 = log_env_to_mel_dct(tgt_model["env"], n_dim=48, sr=SR)[:, 1:25]
            pool_m24 = (tm24 - np.mean(tm24, axis=0)[None, :]) / np.maximum(np.std(tm24, axis=0), 0.04)[None, :]
        pool_m24_n2 = np.sum(pool_m24 * pool_m24, axis=1)
        d2_m24 = np.maximum(
            np.sum(q_m24_z * q_m24_z, axis=1, keepdims=True) + pool_m24_n2[None, :] - 2.0 * (q_m24_z @ pool_m24.T),
            0.0,
        )
        idx_m = np.argmin(d2_m24 + 8.0 * (1.0 - cls_aff_norm), axis=1).astype(np.int32)
        delta_v = tgt_model["env"][idx_m] - y_base_norm
        delta_v_sm = delta_v.copy()
        sigma_v = float(bcfg.get("delta_sigma", 2.0))
        if sigma_v > 0.0 and len(delta_v_sm) >= 3:
            if len(vm) > 0 and int(np.count_nonzero(vm)) == len(arr):
                dv = np.diff(np.pad(vm.astype(np.int8), (1, 1)))
                pos = 0
                for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
                    sl = int(e_i - s_i)
                    if sl >= 3:
                        delta_v_sm[pos : pos + sl] = gaussian_filter1d(
                            delta_v[pos : pos + sl], sigma=sigma_v, axis=0, mode="nearest"
                        )
                    pos += sl
            else:
                delta_v_sm = gaussian_filter1d(delta_v, sigma=sigma_v, axis=0, mode="nearest")
        f_lo = float(bcfg.get("env_f_lo", 1050.0))
        f_hi = float(bcfg.get("env_f_hi", 1800.0))
        u_env = np.clip((_FREQS - f_lo) / max(1.0, f_hi - f_lo), 0.0, 1.0)
        ramp_env = 0.5 * (1.0 - np.cos(math.pi * u_env))
        w_env = bcfg["env_w_lo"] + (bcfg["env_w_hi"] - bcfg["env_w_lo"]) * ramp_env
        y_re = y_base_norm + (s * w_env)[None, :] * delta_v_sm
        idx_sel = idx_m
    else:
        y_re = y_base

    if bcfg["anat_hi_w"] > 0.0 and len(y_re) >= 12:
        y_re_norm = normalize_env_shared_band(y_re, _FREQS)
        raw_anat = np.clip(tgt_model["env_mean"] - np.mean(y_re_norm, axis=0), -1.4, 1.4)
        anat_corr = cep_to_log_env(log_env_to_cep(raw_anat[None, :], n_cep=N_CEP_EIGEN), n_bins=N_BINS)[0] * _ANAT_HI_TAPER
        y_re = y_re + (bcfg["anat_hi_w"] * s * anat_corr)[None, :]

    if bcfg["cep_contrast_w"] > 0.0 and len(y_re) >= 16:
        c_rec = log_env_to_cep(y_re, n_cep=32)
        tgt_sd = np.maximum(np.std(tgt_model["cep64"][:, 6:28], axis=0), 0.015)
        rec_sd = np.maximum(np.std(c_rec[:, 6:28], axis=0), 0.015)
        mu_rec = np.mean(c_rec[:, 6:28], axis=0)
        g_raw = np.clip(tgt_sd / rec_sd, 1.0, bcfg["cep_contrast_cap"])
        g_eff = 1.0 + bcfg["cep_contrast_w"] * s * (g_raw - 1.0)
        dc = np.zeros_like(c_rec)
        dc[:, 6:28] = (c_rec[:, 6:28] - mu_rec[None, :]) * (g_eff - 1.0)[None, :]
        y_re = y_re + cep_to_log_env(dc, n_bins=N_BINS) * _HI_TAPER[None, :]

    tilt_w = float(bcfg.get("tilt_anchor_3b", 0.0))
    if tilt_w > 0.0:
        tgt_f0_med = float(getattr(tgt_prof, "f0_median_hz", 200.0) or 200.0)
        voc_bias = -0.22 if tgt_f0_med < 145.0 else 0.0
        y_anc = _apply_3band_tilt_anchor(y_re, tgt_model["env_mean"], strength=s, freqs=_FREQS, hi_lo_bias_np=voc_bias)
        y_re = y_anc if tilt_w >= 0.999 else ((1.0 - tilt_w) * y_re + tilt_w * y_anc)

    ctrl_out = y_re + h_voc[None, :]
    post_pwr = (
        np.sum(np.exp(2.0 * ctrl_out) * _AW2[None, :], axis=1)
        if aw_norm
        else np.sum(np.exp(2.0 * ctrl_out), axis=1)
    )
    ctrl_out = ctrl_out + (0.5 * np.log(np.maximum(pre_pwr, 1e-18) / np.maximum(post_pwr, 1e-18)))[:, None]
    return np.clip(np.nan_to_num(ctrl_out, nan=0.0, posinf=5.0, neginf=-16.0), -16.0, 5.0), idx_sel


def _select_active_unvoiced_mask(arr: np.ndarray, events: Sequence[Any], v_mask: np.ndarray) -> np.ndarray:
    pause_mask = np.zeros(len(arr), dtype=bool)
    for ev in events or ():
        if not bool(getattr(ev, "is_pause", False)):
            continue
        sa = max(0, min(len(arr), int(getattr(ev, "start_fr", 0))))
        sb = max(sa, min(len(arr), int(getattr(ev, "end_fr", 0))))
        if sb > sa:
            pause_mask[sa:sb] = True

    vm = np.asarray(v_mask, dtype=bool)
    if len(vm) != len(arr):
        vm = np.zeros(len(arr), dtype=bool)
    peak_env = np.max(arr, axis=1)
    thr = max(-11.0, float(np.percentile(peak_env, 25)))
    return (~vm) & (~pause_mask) & (peak_env > thr)


def apply_eigenvtract_unvoiced_ltas3b(
    raw_ctrl_env: np.ndarray,
    events: Sequence[Any],
    v_mask: np.ndarray,
    tgt_model: dict[str, Any],
    *,
    strength: float = 0.90,
    uv_ltas_w: float = 0.75,
) -> np.ndarray:
    arr = np.asarray(raw_ctrl_env, dtype=np.float64).copy()
    s = float(np.clip(strength, 0.0, 1.0))
    eff_w = float(np.clip(float(uv_ltas_w) * s, 0.0, 1.0))
    uv_pool_raw = tgt_model.get("uv_env_pool")
    if len(arr) == 0 or eff_w <= 1e-4 or uv_pool_raw is None or len(uv_pool_raw) == 0:
        return arr

    active_uv = _select_active_unvoiced_mask(arr, events, v_mask)
    if not np.any(active_uv):
        return arr

    q_raw = arr[active_uv]
    pre_pwr = np.sum(np.exp(2.0 * q_raw) * _AW2[None, :], axis=1)
    q_norm = normalize_env_shared_band(q_raw, _FREQS)
    q_cent = _uv_centroid_hz(q_norm)

    uv_pool = np.asarray(uv_pool_raw, dtype=np.float64)
    t_cent = np.asarray(tgt_model["uv_centroid_hz"], dtype=np.float64)
    uv_env_mean = np.asarray(tgt_model.get("uv_env_mean", np.mean(uv_pool, axis=0)), dtype=np.float64)

    q_shifted = q_norm.copy()
    for lo, hi in ((0.0, 3200.0), (3200.0, 5200.0), (5200.0, 12000.0)):
        mq = (q_cent >= lo) & (q_cent < hi)
        if not np.any(mq):
            continue
        mt = (t_cent >= lo) & (t_cent < hi)
        if int(np.count_nonzero(mt)) >= 12:
            sh = np.clip(np.mean(uv_pool[mt], axis=0) - np.mean(q_norm[mq], axis=0), -1.2, 1.2)
            q_shifted[mq] = q_norm[mq] + eff_w * sh[None, :]
        else:
            sh = np.clip(uv_env_mean - np.mean(q_norm[mq], axis=0), -1.2, 1.2)
            q_shifted[mq] = q_norm[mq] + (0.75 * eff_w) * sh[None, :]

    post_pwr = np.sum(np.exp(2.0 * q_shifted) * _AW2[None, :], axis=1)
    uv_out = q_shifted + (0.5 * np.log(np.maximum(pre_pwr, 1e-18) / np.maximum(post_pwr, 1e-18)))[:, None]
    arr[active_uv] = np.clip(np.nan_to_num(uv_out, nan=0.0, posinf=5.0, neginf=-16.0), -16.0, 5.0)
    return arr


def apply_eigenvtract_unvoiced_traj(
    raw_ctrl_env: np.ndarray,
    events: Sequence[Any],
    v_mask: np.ndarray,
    tgt_model: dict[str, Any],
    *,
    strength: float = 0.90,
    uv_alpha: float = 0.90,
) -> np.ndarray:
    arr = np.asarray(raw_ctrl_env, dtype=np.float64).copy()
    s = float(np.clip(strength, 0.0, 1.0))
    uv_a = float(np.clip(uv_alpha, 0.0, 1.0))
    n_fr = len(arr)
    if n_fr == 0 or s <= 1e-4:
        return arr

    if len(tgt_model.get("uv_env_pool", ())) >= 24:
        arr = apply_eigenvtract_unvoiced_ltas3b(arr, events, v_mask, tgt_model, strength=s, uv_ltas_w=0.80)

    uv_bank = tgt_model.get("uv_traj_bank")
    if uv_a <= 1e-4 or not uv_bank or len(uv_bank.get("win_starts", ())) == 0:
        return arr

    n_uv_frames = int(uv_bank.get("n_uv_frames", len(uv_bank.get("envs", ()))))
    pool_rich = float(np.clip((float(n_uv_frames) - 450.0) / 1350.0, 0.0, 1.0))
    if pool_rich <= 1e-4:
        return arr

    vm = np.asarray(v_mask, dtype=bool)
    if len(vm) != n_fr:
        vm = np.zeros(n_fr, dtype=bool)

    pause_mask = np.zeros(n_fr, dtype=bool)
    for ev in events or ():
        if bool(getattr(ev, "is_pause", False)):
            sa = max(0, min(n_fr, int(getattr(ev, "start_fr", 0))))
            sb = max(sa, min(n_fr, int(getattr(ev, "end_fr", 0))))
            pause_mask[sa:sb] = True

    pre_aw = np.sum(np.exp(2.0 * arr) * _AW2[None, :], axis=1)
    x_uv_norm = normalize_env_shared_band(arr, _FREQS)
    new_uv = x_uv_norm.copy()
    uv_touched = np.zeros(n_fr, dtype=bool)

    win_starts = np.asarray(uv_bank["win_starts"], dtype=np.int32)
    win_ends = np.asarray(uv_bank["win_ends"], dtype=np.int32)
    win_descs = np.asarray(uv_bank["win_descs"], dtype=np.float64)
    win_n2 = np.asarray(uv_bank["win_n2"], dtype=np.float64)
    win_cent = np.asarray(uv_bank["win_cent"], dtype=np.float64)
    uv_mu = np.asarray(uv_bank["mu"], dtype=np.float64)
    uv_sd = np.maximum(np.asarray(uv_bank["sd"], dtype=np.float64), 0.05)
    uv_envs = np.asarray(uv_bank["envs"], dtype=np.float64)

    for ev in events or ():
        if bool(getattr(ev, "is_pause", False)):
            continue
        ipa = strip_allophone_suffix(getattr(ev, "ipa", None) or getattr(ev, "allophone", None) or "")
        if ipa in _SIBILANT_IPAS:
            continue
        sa = max(0, min(n_fr, int(getattr(ev, "start_fr", 0))))
        sb = max(sa, min(n_fr, int(getattr(ev, "end_fr", 0))))
        cur = sa
        while cur < sb:
            if vm[cur] or pause_mask[cur]:
                cur += 1
                continue
            nxt = cur + 1
            while nxt < sb and (not vm[nxt]) and (not pause_mask[nxt]):
                nxt += 1
            span_l = nxt - cur
            if span_l >= 2 and float(np.max(arr[cur:nxt])) > -10.5:
                sub_e = x_uv_norm[cur:nxt]
                sub_m = log_env_to_mel_dct(sub_e, n_dim=48, sr=SR)[:, 1:13]
                sub_mz = (sub_m - uv_mu[None, :]) / uv_sd[None, :]
                q_desc = _desc3(sub_mz)
                d2 = np.maximum(
                    float(np.sum(q_desc * q_desc)) + win_n2 - 2.0 * (win_descs @ q_desc),
                    0.0,
                ) / max(1, len(q_desc))
                q_cent = float(np.median(_uv_centroid_hz(sub_e)))
                c_pen = ((q_cent - win_cent) / 650.0) ** 2 * 4.5
                best = int(np.argmin(d2 + c_pen))
                cent_diff = abs(q_cent - float(win_cent[best]))
                if cent_diff <= 650.0:
                    conf_span = math.exp(-float(d2[best]) / 3.5)
                    cent_gate = float(np.clip(1.0 - max(0.0, cent_diff - 350.0) / 300.0, 0.0, 1.0))
                    eff_alpha = float(np.clip(uv_a * s * pool_rich * conf_span * cent_gate, 0.0, 1.0))
                    if eff_alpha > 1e-4:
                        ta, tb = int(win_starts[best]), int(win_ends[best])
                        t_env = _resample_seg(uv_envs[ta:tb], span_l)
                        new_uv[cur:nxt] = (1.0 - eff_alpha) * sub_e + eff_alpha * t_env
                        uv_touched[cur:nxt] = True
            cur = nxt

    if np.any(uv_touched):
        cu = new_uv[uv_touched]
        post_aw = np.sum(np.exp(2.0 * cu) * _AW2[None, :], axis=1)
        cu = cu + (0.5 * np.log(np.maximum(pre_aw[uv_touched], 1e-18) / np.maximum(post_aw, 1e-18)))[:, None]
        arr[uv_touched] = np.clip(np.nan_to_num(cu, nan=0.0, posinf=5.0, neginf=-16.0), -16.0, 5.0)
    return arr


def apply_voiced_cep_std_restore(
    v_env_ctrl: np.ndarray,
    h_voc: np.ndarray,
    tgt_model: dict[str, Any],
    *,
    strength: float = 0.90,
    cep_std_w: float = 0.65,
) -> np.ndarray:
    arr = np.asarray(v_env_ctrl, dtype=np.float64).copy()
    s = float(np.clip(strength, 0.0, 1.0))
    w = float(np.clip(cep_std_w, 0.0, 1.5))
    sd_ref_raw = tgt_model.get("v_cep32_sd")
    if len(arr) < 16 or s <= 1e-4 or w <= 1e-4 or sd_ref_raw is None:
        return arr

    sd_ref = np.maximum(np.asarray(sd_ref_raw, dtype=np.float64), 0.05)
    hv = np.asarray(h_voc, dtype=np.float64)
    pre_aw = np.sum(np.exp(2.0 * arr) * _AW2[None, :], axis=1)
    x_vn = normalize_env_shared_band(normalize_env_shared_band(arr, _FREQS) - hv[None, :], _FREQS)
    c_v = log_env_to_cep(x_vn, n_cep=32)
    sd_cur = np.maximum(np.std(c_v[:, 1:24], axis=0), 0.05)
    ratio = sd_ref / sd_cur
    deficit = float(np.clip((float(np.mean(ratio)) - 1.05) / 0.18, 0.0, 1.0))
    if deficit <= 1e-4:
        return arr

    g = np.clip(ratio, 1.0, 1.38)
    g_eff = 1.0 + w * s * deficit * (g - 1.0)
    mu_cur = np.mean(c_v[:, 1:24], axis=0)
    dc = np.zeros_like(c_v)
    dc[:, 1:24] = (c_v[:, 1:24] - mu_cur[None, :]) * (g_eff - 1.0)[None, :]
    x_vn = x_vn + cep_to_log_env(dc, n_bins=N_BINS)
    cv = x_vn + hv[None, :]
    post_aw = np.sum(np.exp(2.0 * cv) * _AW2[None, :], axis=1)
    cv = cv + (0.5 * np.log(np.maximum(pre_aw, 1e-18) / np.maximum(post_aw, 1e-18)))[:, None]
    return np.clip(np.nan_to_num(cv, nan=0.0, posinf=5.0, neginf=-16.0), -16.0, 5.0)


def apply_voiced_bap_hi_transfer(
    bap_ctrl: np.ndarray,
    v_env_ctrl: np.ndarray,
    v_mask: np.ndarray,
    h_voc: np.ndarray,
    tgt_model: dict[str, Any],
    *,
    strength: float = 0.90,
    bap_w: float = 0.60,
) -> np.ndarray:
    bap_out = np.asarray(bap_ctrl, dtype=np.float64).copy()
    vm = np.asarray(v_mask, dtype=bool)
    s = float(np.clip(strength, 0.0, 1.0))
    wb = float(np.clip(bap_w * s, 0.0, 0.85))
    v_bap_pool = tgt_model.get("v_bap_pool")
    v_m16_z = tgt_model.get("v_mel16_z")
    if (
        wb <= 1e-4
        or not np.any(vm)
        or len(v_env_ctrl) == 0
        or v_bap_pool is None
        or v_m16_z is None
        or len(v_bap_pool) == 0
    ):
        return bap_out

    hv = np.asarray(h_voc, dtype=np.float64)
    x_vn = normalize_env_shared_band(normalize_env_shared_band(np.asarray(v_env_ctrl, dtype=np.float64), _FREQS) - hv[None, :], _FREQS)
    mu = np.asarray(tgt_model["v_mel16_mu"], dtype=np.float64)
    sd = np.maximum(np.asarray(tgt_model["v_mel16_sd"], dtype=np.float64), 0.05)
    n2 = np.asarray(tgt_model["v_mel16_n2"], dtype=np.float64)
    qm = (log_env_to_mel_dct(x_vn, n_dim=48, sr=SR)[:, 1:17] - mu[None, :]) / sd[None, :]
    d2 = np.maximum(np.sum(qm * qm, axis=1, keepdims=True) + n2[None, :] - 2.0 * (qm @ np.asarray(v_m16_z, dtype=np.float64).T), 0.0)
    idx = np.argmin(d2, axis=1)
    tgt_bap = np.asarray(v_bap_pool, dtype=np.float64)[idx, 1:]
    bap_out[vm, 1:] = np.clip((1.0 - wb) * bap_out[vm, 1:] + wb * tgt_bap, 0.004, 0.985)
    return bap_out


def apply_micro_prosody_and_breathy_tail(
    ctrl: LarynxControl,
    tgt_model: dict[str, Any],
    *,
    strength: float = 0.90,
    f0_std_w: float = 0.70,
    devoice_tail: float = 0.22,
) -> None:
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-4 or len(ctrl.f0_hz) == 0:
        return

    voiced = np.asarray(ctrl.voiced, dtype=bool).copy()
    f0 = np.asarray(ctrl.f0_hz, dtype=np.float64).copy()
    env = np.asarray(ctrl.log_env, dtype=np.float64).copy()
    vm = voiced & (f0 > 40.0)
    n_v = int(np.count_nonzero(vm))

    tgt_f0_std = float(tgt_model.get("f0_std_st", 0.0) or 0.0)
    fw = float(np.clip(f0_std_w, 0.0, 1.0))
    if n_v >= 12 and tgt_f0_std > 0.5 and fw > 1e-4:
        lf0 = 12.0 * np.log2(f0[vm])
        cur_std = float(np.std(lf0))
        if cur_std > 0.4:
            ratio = float(np.clip(tgt_f0_std / cur_std, 0.88, 1.42))
            eff = 1.0 + fw * s * (ratio - 1.0)
            med = float(np.median(lf0))
            f0[vm] = np.clip(2.0 ** ((med + eff * (lf0 - med)) / 12.0), 55.0, 480.0)

    dt = float(np.clip(devoice_tail, 0.0, 0.5))
    edge_uv = tgt_model.get("edge_uv_mean")
    tgt_vr = float(tgt_model.get("v_ratio", 0.55) or 0.55)
    if dt > 1e-4 and n_v >= 14 and edge_uv is not None:
        cur_vr = float(np.mean(vm))
        if cur_vr > tgt_vr + 0.08:
            edge_u = np.asarray(edge_uv, dtype=np.float64)
            pre_aw = np.sum(np.exp(2.0 * env) * _AW2[None, :], axis=1)
            aw_db = 10.0 * np.log10(np.maximum(pre_aw, 1e-18))
            dv = np.diff(np.pad(vm.astype(np.int8), (1, 1)))
            for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
                run_len = int(e_i - s_i)
                if run_len >= 14:
                    pk_db = float(np.percentile(aw_db[s_i:e_i], 85))
                    max_k = min(int(round(dt * s * float(run_len))), 6)
                    for j in range(e_i - 1, max(s_i + 8, e_i - 1 - max_k), -1):
                        if aw_db[j] <= pk_db - 4.5:
                            voiced[j] = False
                            f0[j] = 0.0
                            e_u = normalize_env_shared_band(env[j : j + 1], _FREQS)[0]
                            e_b = 0.35 * e_u + 0.65 * edge_u
                            p_b = float(np.sum(np.exp(2.0 * e_b) * _AW2))
                            env[j] = np.clip(
                                e_b + 0.5 * math.log(max(float(pre_aw[j]), 1e-18) / max(p_b, 1e-18)),
                                -16.0,
                                5.0,
                            )
                        else:
                            break

    ctrl.voiced = voiced
    ctrl.f0_hz = f0
    ctrl.log_env = env


def apply_zh_p7_spectral_to_control(
    raw_ctrl: LarynxControl,
    cloned_ctrl: LarynxControl,
    events: Sequence[Any],
    src_stats: dict[str, Any],
    p7_data: dict[str, Any],
    *,
    strength: float = 0.90,
    clone_f0: bool = True,
    preset: str = ZH_P7_DEFAULT_PRESET,
) -> tuple[LarynxControl, dict[str, Any]]:
    """Apply Stage P7 Track 3A Eigen-Vocal-Tract + trajectory + micro-prosody conversion onto `cloned_ctrl`."""
    if preset not in _BANDSPLIT_CFG:
        raise ValueError(f"Unknown Stage P7 preset {preset!r}; expected one of {tuple(_BANDSPLIT_CFG)}")
    out_ctrl = cloned_ctrl.copy()
    s = float(np.clip(strength, 0.0, 1.0))
    if (not clone_f0) or s <= 1e-4:
        return out_ctrl, {"p73a_eigenvtract": False, "p73a_preset": preset}

    raw_env = np.asarray(raw_ctrl.log_env, dtype=np.float64)
    raw_tilt = (
        None
        if getattr(raw_ctrl, "glottal_tilt_db_per_oct", None) is None
        else np.asarray(raw_ctrl.glottal_tilt_db_per_oct, dtype=np.float64).copy()
    )
    v_mask = np.asarray(raw_ctrl.voiced, dtype=bool) & (np.asarray(raw_ctrl.f0_hz, dtype=np.float64) > 40.0)

    is_traj = preset in ("clean_traj", "manifold_traj")
    is_manifold = preset in ("manifold_balanced", "manifold_hi", "manifold_traj")
    is_smooth_family = preset in (
        "natural_smooth",
        "natural_smooth_aw",
        "manifold_balanced",
        "manifold_hi",
        "clean_traj",
        "manifold_traj",
    )
    bcfg_p = _BANDSPLIT_CFG[preset]
    bap_w_cfg = float(bcfg_p.get("bap_w", 0.0))

    if np.any(v_mask):
        new_v_env, idx_sel = _apply_eigenvtract_spectral_core(
            raw_env[v_mask],
            events,
            v_mask,
            src_stats,
            p7_data,
            strength=s,
            preset=preset,
        )
        if is_traj and float(bcfg_p.get("cep_std_w", 0.0)) > 1e-4:
            new_v_env = apply_voiced_cep_std_restore(
                new_v_env,
                np.asarray(src_stats["h_voc"], dtype=np.float64),
                p7_data,
                strength=s,
                cep_std_w=float(bcfg_p["cep_std_w"]),
            )
        out_ctrl.log_env[v_mask] = new_v_env
        if raw_tilt is not None:
            if is_smooth_family:
                centered_tilt = raw_tilt[v_mask] - float(np.mean(raw_tilt[v_mask]))
                adj_tilt = raw_tilt.copy()
                adj_tilt[v_mask] = (1.0 - s) * raw_tilt[v_mask] + s * centered_tilt
                out_ctrl.glottal_tilt_db_per_oct = adj_tilt
            else:
                out_ctrl.glottal_tilt_db_per_oct = raw_tilt

        if is_traj and float(bcfg_p.get("bap_hi_w", 0.0)) > 1e-4:
            out_ctrl.bap = apply_voiced_bap_hi_transfer(
                out_ctrl.bap,
                out_ctrl.log_env[v_mask],
                v_mask,
                np.asarray(src_stats["h_voc"], dtype=np.float64),
                p7_data,
                strength=s,
                bap_w=float(bcfg_p["bap_hi_w"]),
            )
        elif is_manifold and bap_w_cfg > 0.0 and "bap_pool_full" in p7_data:
            wb = float(np.clip(bap_w_cfg * s, 0.0, 0.85))
            out_ctrl.bap[v_mask, 1:] = np.clip(
                (1.0 - wb) * out_ctrl.bap[v_mask, 1:] + wb * p7_data["bap_pool_full"][idx_sel, 1:],
                0.004,
                0.985,
            )
        elif "class_bap_med" in p7_data:
            hard_e, _ = align_events_to_buckets(events, len(v_mask))
            bap_hi = p7_data["class_bap_med"][hard_e[v_mask], 1:]
            wb = float(np.clip(0.55 * s, 0.0, 0.85))
            out_ctrl.bap[v_mask, 1:] = np.clip(
                (1.0 - wb) * out_ctrl.bap[v_mask, 1:] + wb * bap_hi,
                0.005,
                0.99,
            )

        if is_smooth_family and float(bcfg_p.get("bap_hi_w", 0.0)) <= 1e-4:
            tgt_f0_med = float(getattr(p7_data["prof"], "f0_median_hz", 200.0) or 200.0)
            if tgt_f0_med < 145.0:
                bap_hi_scale = 1.0 - 0.18 * s
                out_ctrl.bap[v_mask, 2:] = np.clip(out_ctrl.bap[v_mask, 2:] * bap_hi_scale, 0.005, 0.99)

    if is_traj:
        apply_micro_prosody_and_breathy_tail(
            out_ctrl,
            p7_data,
            strength=s,
            f0_std_w=float(bcfg_p.get("f0_std_w", 0.0)),
            devoice_tail=float(bcfg_p.get("devoice_tail", 0.0)),
        )
        v_mask_eff = np.asarray(out_ctrl.voiced, dtype=bool) & (np.asarray(out_ctrl.f0_hz, dtype=np.float64) > 40.0)
        if float(bcfg_p.get("uv_traj_alpha", 0.0)) > 1e-4:
            out_ctrl.log_env = apply_eigenvtract_unvoiced_traj(
                out_ctrl.log_env,
                events,
                v_mask_eff,
                p7_data,
                strength=s,
                uv_alpha=float(bcfg_p["uv_traj_alpha"]),
            )
        elif float(bcfg_p.get("uv_ltas_3b", 0.0)) > 1e-4 and len(p7_data.get("uv_env_pool", ())) >= 24:
            out_ctrl.log_env = apply_eigenvtract_unvoiced_ltas3b(
                out_ctrl.log_env,
                events,
                v_mask_eff,
                p7_data,
                strength=s,
                uv_ltas_w=float(bcfg_p["uv_ltas_3b"]),
            )
    elif preset == "natural_smooth_aw" and len(p7_data.get("uv_env_pool", ())) >= 24:
        out_ctrl.log_env = apply_eigenvtract_unvoiced_ltas3b(
            out_ctrl.log_env,
            events,
            v_mask,
            p7_data,
            strength=s,
            uv_ltas_w=float(_BANDSPLIT_CFG[preset]["uv_ltas_3b"]),
        )

    return out_ctrl, {"p73a_eigenvtract": True, "p73a_preset": preset}


# ---------------------------------------------------------------------------
# Track 3C: Physics-Driven Dynamic Glottal Rules & Loudness / Crest Control
# ---------------------------------------------------------------------------


def _h1_h2_to_rd(h1_h2_db: float) -> float:
    return float(np.clip(1.0 + 0.065 * float(h1_h2_db), 0.62, 1.85))


def _measure_frame_h1h2_and_shr(
    wav: np.ndarray,
    f0_hz: np.ndarray,
    indices: np.ndarray,
    *,
    sr: int = SR,
    hop: int = HOP,
) -> tuple[list[float], list[float]]:
    h12_vals: list[float] = []
    shr_vals: list[float] = []
    arr = np.asarray(wav, dtype=np.float64).ravel()
    n_smp = len(arr)
    if n_smp < _STFT_WIN_LEN or len(indices) == 0:
        return h12_vals, shr_vals

    freqs = _STFT_FREQS if sr == SR else rfftfreq(_STFT_WIN_LEN, 1.0 / sr)
    df = float(sr) / float(_STFT_WIN_LEN)
    for fi in indices:
        f0 = float(f0_hz[int(fi)])
        if not (65.0 <= f0 <= 380.0):
            continue
        if 0.85 * f0 < df:
            continue
        c = int(fi) * int(hop)
        lo = c - _STFT_HALF
        hi = c + _STFT_HALF
        if lo < 0 or hi > n_smp:
            continue
        seg = arr[lo:hi]
        seg = (seg - float(np.mean(seg))) * _STFT_HANN
        mag = np.abs(rfft(seg)) + 1e-9

        m1 = (freqs >= 0.85 * f0) & (freqs <= 1.15 * f0)
        m2 = (freqs >= 1.80 * f0) & (freqs <= 2.20 * f0)
        if not np.any(m1) or not np.any(m2):
            continue
        h1 = float(np.max(mag[m1]))
        h2 = float(np.max(mag[m2]))
        h12_vals.append(float(np.clip(20.0 * math.log10(h1 / max(h2, 1e-9)), -12.0, 22.0)))

        ms_lo = (freqs >= max(1.5 * df, 0.42 * f0)) & (freqs <= 0.62 * f0)
        ms_hi = (freqs >= 1.38 * f0) & (freqs <= 1.62 * f0)
        if np.any(ms_lo) and np.any(ms_hi):
            sub_e = 0.5 * (float(np.max(mag[ms_lo])) + float(np.max(mag[ms_hi])))
            shr_vals.append(float(np.clip(sub_e / max(h1, 1e-9), 0.0, 1.5)))
    return h12_vals, shr_vals


def glottal_dynamics_from_profile(tgt_prof: VoiceCloneProfile) -> dict[str, Any]:
    h12_med = float(np.clip(getattr(tgt_prof, "ope_h1_h2_db", 2.0) or 2.0, -12.0, 22.0))
    f0_med = float(np.clip(getattr(tgt_prof, "f0_median_hz", 160.0) or 160.0, 60.0, 420.0))
    f0_p10 = float(getattr(tgt_prof, "f0_p10_hz", 0.0) or 0.0)
    f0_p90 = float(getattr(tgt_prof, "f0_p90_hz", 0.0) or 0.0)
    if f0_p10 > 40.0 and f0_p90 > f0_p10:
        f0_range_st = float(np.clip(12.0 * math.log2(f0_p90 / f0_p10), 1.5, 16.0))
    else:
        f0_range_st = float(np.clip(getattr(tgt_prof, "f0_iqr_st", 4.0) or 4.0, 1.5, 14.0)) * 1.45
    declin = float(np.clip(getattr(tgt_prof, "phrase_declin_st_per_s", -1.2) or -1.2, -8.0, 4.0))
    hnr_med = float(np.clip(getattr(tgt_prof, "hnr_median_db", 13.0) or 13.0, 2.0, 30.0))
    raw_bap = list(getattr(tgt_prof, "bap6_voiced_median", []) or [])
    if len(raw_bap) == N_BAP and all(math.isfinite(float(x)) for x in raw_bap):
        bap6_med = [round(float(np.clip(x, 0.004, 0.985)), 4) for x in raw_bap]
    else:
        bap6_med = [0.05, 0.25, 0.45, 0.65, 0.80, 0.88]

    creak_base = float(np.clip(getattr(tgt_prof, "creak_subharm_score", 0.0) or 0.0, 0.0, 0.25))
    pitch_wt = float(np.clip((195.0 - f0_med) / 85.0, 0.0, 1.0))
    subharm = float(np.clip(creak_base * (0.75 + 0.35 * pitch_wt), 0.0, 0.25))
    creak_prob = float(np.clip(subharm / 0.18, 0.0, 1.0))

    rd_med = _h1_h2_to_rd(h12_med)
    if h12_med > 2.5:
        h12_init = float(np.clip(h12_med + 0.4, -12.0, 22.0))
        h12_fin = float(np.clip(h12_med + 0.8, -12.0, 22.0))
        bap_fin_d = [0.04, 0.06, 0.05, 0.02, 0.005, 0.0]
        rel_style = "airy"
    elif creak_prob > 0.25:
        h12_init = float(np.clip(h12_med + 0.4, -12.0, 22.0))
        h12_fin = float(np.clip(h12_med - 0.3, -12.0, 22.0))
        bap_fin_d = [0.10, 0.04, 0.02, 0.0, 0.0, 0.0]
        rel_style = "pressed"
    else:
        h12_init = h12_med
        h12_fin = float(np.clip(h12_med + 0.3, -12.0, 22.0))
        bap_fin_d = [0.03, 0.02, 0.01, 0.0, 0.0, 0.0]
        rel_style = "modal"

    rd_init = _h1_h2_to_rd(h12_init)
    rd_final = _h1_h2_to_rd(h12_fin)
    ap_mod = float(np.clip(0.55 + 0.30 * (rd_med - 1.0) + 0.008 * (hnr_med - 12.0), 0.44, 0.82))
    ph_frames = int(getattr(tgt_prof, "glottal_phase_frames", 0) or 0)
    if ph_frames < 8:
        coh_mix = 0.35
    elif f0_med < 145.0:
        coh_mix = float(np.clip(0.36 - 0.12 * (rd_med - 1.0) + 0.006 * (hnr_med - 11.0), 0.24, 0.42))
    else:
        coh_mix = float(np.clip(0.50 - 0.16 * (rd_med - 1.0) + 0.008 * (hnr_med - 11.0), 0.32, 0.54))

    return {
        "schema": "p7-3c-glottal-v1",
        "n_clips": int(getattr(tgt_prof, "n_clips", 0) or 0),
        "n_phrases": 0,
        "h1_h2_init_db": round(h12_init, 3),
        "h1_h2_med_db": round(h12_med, 3),
        "h1_h2_final_db": round(h12_fin, 3),
        "rd_init": round(rd_init, 4),
        "rd_med": round(rd_med, 4),
        "rd_final": round(rd_final, 4),
        "creak_prob": round(creak_prob, 4),
        "shr_med_p50": 0.0,
        "shr_final_p50": 0.0,
        "shr_final_p80": 0.0,
        "subharm_strength": round(subharm, 4),
        "bap6_med": bap6_med,
        "bap6_init_delta": [0.0] * N_BAP,
        "bap6_final_delta": bap_fin_d,
        "release_style": rel_style,
        "f0_med_hz": round(f0_med, 2),
        "f0_range_st": round(f0_range_st, 3),
        "f0_range_ratio": round(float(np.clip(f0_range_st / 5.5, 0.55, 1.85)), 4),
        "phrase_declin_st_per_s": round(declin, 3),
        "ap_glottal_mod": round(ap_mod, 4),
        "coh_mix": round(coh_mix, 4),
    }


def extract_glottal_dynamics(
    wavs: Sequence[np.ndarray],
    tgt_prof: VoiceCloneProfile,
) -> dict[str, Any]:
    fallback = glottal_dynamics_from_profile(tgt_prof)
    wave_list = [np.asarray(w, dtype=np.float64).ravel() for w in wavs if np.asarray(w).size >= _STFT_WIN_LEN]
    if not wave_list:
        return fallback

    init_h12: list[float] = []
    med_h12: list[float] = []
    fin_h12: list[float] = []
    med_shr: list[float] = []
    fin_shr: list[float] = []
    init_bap: list[np.ndarray] = []
    med_bap: list[np.ndarray] = []
    fin_bap: list[np.ndarray] = []
    declins: list[float] = []
    f0_voiced_all: list[np.ndarray] = []
    fin_f0_all: list[np.ndarray] = []
    n_phrases = 0

    for w in wave_list:
        _, f0, v, bap = analyze_true_harmonic_env(w, sr=SR, hop=HOP, bap_scale=1.0)
        vm = np.asarray(v, dtype=bool) & (np.asarray(f0, dtype=np.float64) > 50.0)
        if int(np.count_nonzero(vm)) < 8:
            continue
        f0_voiced_all.append(f0[vm])

        vi = vm.astype(np.int8)
        dv = np.diff(np.pad(vi, (1, 1)))
        vs = np.where(dv == 1)[0]
        ve = np.where(dv == -1)[0]
        bridged = vm.copy()
        for sg, eg in zip(ve[:-1], vs[1:]):
            if int(eg - sg) <= 36:
                bridged[sg:eg] = True
        bi = np.diff(np.pad(bridged.astype(np.int8), (1, 1)))
        phrase_spans = list(zip(np.where(bi == 1)[0], np.where(bi == -1)[0]))

        valid_spans = [
            np.where(vm[bs:be])[0] + bs
            for bs, be in phrase_spans
            if int(np.count_nonzero(vm[bs:be])) >= 16
        ]
        if not valid_spans:
            valid_spans = [np.flatnonzero(vm)]

        for sub_idx in valid_spans:
            n = len(sub_idx)
            if n < 8:
                continue
            n_phrases += 1
            if n >= 16:
                t_s = sub_idx.astype(np.float64) * (HOP / float(SR))
                y_st = 12.0 * np.log2(f0[sub_idx])
                sl, _ = np.polyfit(t_s - float(np.mean(t_s)), y_st, 1)
                if math.isfinite(float(sl)):
                    declins.append(float(sl))

            k1 = max(2, n // 5)
            k3 = max(2, n // 4)
            i_idx = sub_idx[:k1]
            m_idx = sub_idx[k1 : max(k1 + 2, n - k3)]
            f_idx = sub_idx[n - k3 :]

            hi, _ = _measure_frame_h1h2_and_shr(w, f0, i_idx)
            hm, sm = _measure_frame_h1h2_and_shr(w, f0, m_idx)
            hf, sf = _measure_frame_h1h2_and_shr(w, f0, f_idx)
            init_h12.extend(hi)
            med_h12.extend(hm)
            fin_h12.extend(hf)
            med_shr.extend(sm)
            fin_shr.extend(sf)
            fin_f0_all.append(f0[f_idx])

            init_bap.append(np.median(bap[i_idx], axis=0))
            med_bap.append(np.median(bap[m_idx], axis=0))
            fin_bap.append(np.median(bap[f_idx], axis=0))

    if not f0_voiced_all or n_phrases == 0:
        return fallback

    f0_cat = np.concatenate(f0_voiced_all)
    f0_med = float(np.median(f0_cat))
    if len(f0_cat) >= 8:
        f0_range_st = float(np.clip(12.0 * math.log2(np.percentile(f0_cat, 90) / max(40.0, np.percentile(f0_cat, 10))), 1.5, 16.0))
    else:
        f0_range_st = fallback["f0_range_st"]
    f0_range_ratio = float(np.clip(f0_range_st / 5.5, 0.55, 1.85))
    declin = float(np.clip(np.median(declins), -8.0, 4.0)) if declins else fallback["phrase_declin_st_per_s"]

    h12_m = float(np.median(med_h12)) if med_h12 else fallback["h1_h2_med_db"]
    h12_i = float(np.median(init_h12)) if init_h12 else h12_m
    h12_f = float(np.median(fin_h12)) if fin_h12 else h12_m

    rd_init = _h1_h2_to_rd(h12_i)
    rd_med = _h1_h2_to_rd(h12_m)
    rd_final = _h1_h2_to_rd(h12_f)

    shr_m50 = float(np.median(med_shr)) if med_shr else 0.0
    shr_f50 = float(np.median(fin_shr)) if fin_shr else 0.0
    shr_f80 = float(np.percentile(fin_shr, 80)) if len(fin_shr) >= 5 else shr_f50

    fin_f0_cat = np.concatenate(fin_f0_all) if fin_f0_all else f0_cat
    fin_low_frac = float(np.mean(fin_f0_cat < 0.85 * f0_med)) if len(fin_f0_cat) > 0 else 0.0
    hnr_med = float(np.clip(getattr(tgt_prof, "hnr_median_db", 13.0) or 13.0, 2.0, 30.0))

    pitch_wt = float(np.clip((195.0 - f0_med) / 85.0, 0.0, 1.0))
    shr_score = (
        0.60 * float(np.clip((shr_f50 - 0.02) / 0.08, 0.0, 1.0))
        + 0.40 * float(np.clip((shr_f80 - 0.07) / 0.16, 0.0, 1.0))
    )
    hnr_wt = float(np.clip((13.5 - hnr_med) / 7.5, 0.0, 1.0))
    creak_prob = float(np.clip(pitch_wt * (0.45 * shr_score + 0.30 * hnr_wt + 0.25 * min(1.0, fin_low_frac * 2.0)), 0.0, 1.0))
    prof_creak = float(np.clip(getattr(tgt_prof, "creak_subharm_score", 0.0) or 0.0, 0.0, 0.16))
    subharm = float(np.clip(0.16 * creak_prob + 0.04 * (prof_creak / 0.16), 0.0, 0.25))

    if med_bap:
        b_med_arr = np.clip(np.median(np.stack(med_bap, axis=0), axis=0), 0.004, 0.985)
        b_ini_arr = np.clip(np.median(np.stack(init_bap, axis=0), axis=0), 0.004, 0.985)
        b_fin_arr = np.clip(np.median(np.stack(fin_bap, axis=0), axis=0), 0.004, 0.985)
        b_ini_d = np.clip(b_ini_arr - b_med_arr, -0.35, 0.35)
        b_fin_d = np.clip(b_fin_arr - b_med_arr, -0.35, 0.35)
    else:
        b_med_arr = np.asarray(fallback["bap6_med"], dtype=np.float64)
        b_ini_d = np.zeros(N_BAP, dtype=np.float64)
        b_fin_d = np.zeros(N_BAP, dtype=np.float64)

    if float(np.mean(b_fin_d[1:4])) > 0.03 or (h12_f - h12_m) > 0.6:
        rel_style = "airy"
    elif h12_f < -1.0 and creak_prob > 0.25:
        rel_style = "pressed"
    else:
        rel_style = "modal"

    ap_mod = float(np.clip(0.55 + 0.30 * (rd_med - 1.0) + 0.008 * (hnr_med - 12.0), 0.44, 0.82))
    ph_frames = int(getattr(tgt_prof, "glottal_phase_frames", 0) or 0)
    if ph_frames < 8:
        coh_mix = 0.35
    elif f0_med < 145.0:
        coh_mix = float(np.clip(0.36 - 0.12 * (rd_med - 1.0) + 0.006 * (hnr_med - 11.0), 0.24, 0.42))
    else:
        coh_mix = float(np.clip(0.50 - 0.16 * (rd_med - 1.0) + 0.008 * (hnr_med - 11.0), 0.32, 0.54))

    return {
        "schema": "p7-3c-glottal-v1",
        "n_clips": len(wave_list),
        "n_phrases": int(n_phrases),
        "h1_h2_init_db": round(h12_i, 3),
        "h1_h2_med_db": round(h12_m, 3),
        "h1_h2_final_db": round(h12_f, 3),
        "rd_init": round(rd_init, 4),
        "rd_med": round(rd_med, 4),
        "rd_final": round(rd_final, 4),
        "creak_prob": round(creak_prob, 4),
        "shr_med_p50": round(shr_m50, 4),
        "shr_final_p50": round(shr_f50, 4),
        "shr_final_p80": round(shr_f80, 4),
        "subharm_strength": round(subharm, 4),
        "bap6_med": [round(float(x), 4) for x in b_med_arr],
        "bap6_init_delta": [round(float(x), 4) for x in b_ini_d],
        "bap6_final_delta": [round(float(x), 4) for x in b_fin_d],
        "release_style": rel_style,
        "f0_med_hz": round(f0_med, 2),
        "f0_range_st": round(f0_range_st, 3),
        "f0_range_ratio": round(f0_range_ratio, 4),
        "phrase_declin_st_per_s": round(declin, 3),
        "ap_glottal_mod": round(ap_mod, 4),
        "coh_mix": round(coh_mix, 4),
    }


def _extract_phrase_spans(voiced: np.ndarray, events: Sequence[Any] | None) -> list[tuple[int, int]]:
    n_fr = len(voiced)
    if n_fr == 0:
        return []

    if events:
        spans: list[tuple[int, int]] = []
        cur_s: int | None = None
        cur_e = 0
        for ev in events:
            is_pause = bool(getattr(ev, "is_pause", False))
            s_fr = max(0, min(n_fr, int(getattr(ev, "start_fr", 0))))
            e_fr = max(s_fr, min(n_fr, int(getattr(ev, "end_fr", s_fr))))
            if is_pause:
                if (e_fr - s_fr) >= 12 and cur_s is not None and cur_e > cur_s:
                    spans.append((cur_s, cur_e))
                    cur_s = None
                continue
            if cur_s is None:
                cur_s = s_fr
            cur_e = max(cur_e, e_fr)
            p_after = float(getattr(ev, "pause_after_ms", 0.0) or 0.0)
            is_pf = bool(getattr(ev, "is_phrase_final", False))
            if is_pf or p_after >= 60.0:
                if cur_e > cur_s:
                    spans.append((cur_s, cur_e))
                cur_s = None
        if cur_s is not None and cur_e > cur_s:
            spans.append((cur_s, cur_e))
        if spans:
            return [(s, e) for s, e in spans if np.any(voiced[s:e])]

    vi = np.asarray(voiced, dtype=bool)
    dv = np.diff(np.pad(vi.astype(np.int8), (1, 1)))
    vs = np.where(dv == 1)[0]
    ve = np.where(dv == -1)[0]
    bridged = vi.copy()
    for sg, eg in zip(ve[:-1], vs[1:]):
        if int(eg - sg) <= 36:
            bridged[sg:eg] = True
    bi = np.diff(np.pad(bridged.astype(np.int8), (1, 1)))
    return [(int(bs), int(be)) for bs, be in zip(np.where(bi == 1)[0], np.where(bi == -1)[0]) if np.any(vi[bs:be])]


def _frame_rms_db(log_env: np.ndarray) -> np.ndarray:
    pwr = np.mean(np.exp(2.0 * np.clip(log_env, -16.0, 5.0)), axis=1)
    return 10.0 * np.log10(np.maximum(pwr, 1e-16))


def smooth_glottal_boundaries(
    ctrl: LarynxControl,
    *,
    max_drop_db_per_hop: float = 10.5,
    release_frames: int = 4,
    onset_frames: int = 2,
    repair_voicing: bool = True,
) -> LarynxControl:
    out = ctrl.copy()
    n_fr = len(out.f0_hz)
    if n_fr < 3:
        return out

    if repair_voicing:
        e_np_mean = np.mean(out.log_env[:, 1:], axis=1) if out.log_env.shape[1] > 1 else np.mean(out.log_env, axis=1)
        i = 1
        while i < n_fr - 1:
            if (not out.voiced[i]) and out.voiced[i - 1] and out.f0_hz[i - 1] > 40.0:
                k = 0
                if out.voiced[i + 1] and out.f0_hz[i + 1] > 40.0:
                    k = 1
                elif (i + 2 < n_fr) and (not out.voiced[i + 1]) and out.voiced[i + 2] and out.f0_hz[i + 2] > 40.0:
                    k = 2
                if k > 0:
                    f0_l = float(out.f0_hz[i - 1])
                    f0_r = float(out.f0_hz[i + k])
                    if abs(12.0 * math.log2(f0_r / f0_l)) < 3.5 and max(float(e_np_mean[i - 1]), float(e_np_mean[i + k])) > -10.0:
                        for j in range(k):
                            idx = i + j
                            alpha = float(j + 1) / float(k + 1)
                            out.voiced[idx] = True
                            out.f0_hz[idx] = (1.0 - alpha) * f0_l + alpha * f0_r
                            out.log_env[idx] = np.clip((1.0 - alpha) * out.log_env[i - 1] + alpha * out.log_env[i + k], -16.0, 5.0)
                            out.bap[idx] = np.clip((1.0 - alpha) * out.bap[i - 1] + alpha * out.bap[i + k], 0.004, 0.985)
                            if out.rd is not None:
                                out.rd[idx] = float(np.clip((1.0 - alpha) * out.rd[i - 1] + alpha * out.rd[i + k], 0.50, 2.20))
                            if out.glottal_tilt_db_per_oct is not None:
                                out.glottal_tilt_db_per_oct[idx] = float((1.0 - alpha) * out.glottal_tilt_db_per_oct[i - 1] + alpha * out.glottal_tilt_db_per_oct[i + k])
                        i += k
                        continue
            i += 1

    e_db = _frame_rms_db(out.log_env)
    hf_atten = _HF_RELEASE_ATTEN_NP if out.log_env.shape[1] == len(_HF_RELEASE_ATTEN_NP) else 0.0
    n_rel = max(0, int(release_frames))
    n_ons = max(0, int(onset_frames))

    if n_rel > 0:
        for t in range(1, n_fr):
            if out.voiced[t - 1] and (not out.voiced[t]) and (e_db[t] < e_db[t - 1] - 6.0):
                base_env = out.log_env[t - 1] - hf_atten
                e_base = float(e_db[t - 1])
                for j in range(n_rel):
                    idx = t + j
                    if idx >= n_fr or out.voiced[idx]:
                        break
                    w = 0.5 * (1.0 + math.cos(math.pi * float(j + 1) / float(n_rel + 1)))
                    tgt_db = float(e_db[idx]) + w * (e_base - float(e_db[idx]))
                    cur_db = float(e_db[idx])
                    if tgt_db > cur_db + 0.5:
                        cand_env = np.clip(base_env + (tgt_db - e_base) / _DB_PER_NP, -16.0, 5.0)
                        out.log_env[idx] = np.maximum(out.log_env[idx], cand_env)
                        e_db[idx] = float(_frame_rms_db(out.log_env[idx : idx + 1])[0])

    if n_ons > 0:
        for t in range(1, n_fr):
            if (not out.voiced[t - 1]) and out.voiced[t] and (e_db[t - 1] < e_db[t] - 12.0):
                base_env = out.log_env[t] - hf_atten
                e_base = float(e_db[t])
                for j in range(n_ons):
                    idx = t - 1 - j
                    if idx < 0 or out.voiced[idx]:
                        break
                    w = 0.5 * (1.0 + math.cos(math.pi * float(j + 1) / float(n_ons + 1))) * 0.65
                    tgt_db = float(e_db[idx]) + w * (e_base - float(e_db[idx]))
                    cur_db = float(e_db[idx])
                    if tgt_db > cur_db + 0.5:
                        cand_env = np.clip(base_env + (tgt_db - e_base) / _DB_PER_NP, -16.0, 5.0)
                        out.log_env[idx] = np.maximum(out.log_env[idx], cand_env)
                        e_db[idx] = float(_frame_rms_db(out.log_env[idx : idx + 1])[0])

    max_drop = max(2.0, float(max_drop_db_per_hop))
    for t in range(n_fr - 1):
        if e_db[t] > -55.0 and (e_db[t] - e_db[t + 1]) > max_drop:
            target_db = float(e_db[t]) - max_drop
            boost_np = (target_db - float(e_db[t + 1])) / _DB_PER_NP
            if out.voiced[t + 1]:
                out.log_env[t + 1] = np.clip(out.log_env[t + 1] + boost_np, -16.0, 5.0)
            else:
                shaped = out.log_env[t] - hf_atten
                s_db = float(_frame_rms_db(shaped[None, :])[0])
                shaped_scaled = shaped + (target_db - s_db) / _DB_PER_NP
                out.log_env[t + 1] = np.clip(np.maximum(out.log_env[t + 1] + 0.5 * boost_np, shaped_scaled), -16.0, 5.0)
            e_db[t + 1] = float(_frame_rms_db(out.log_env[t + 1 : t + 2])[0])

    return out


def stabilize_syllable_loudness(
    ctrl: LarynxControl,
    *,
    deadzone_db: float = 2.0,
    comp_ratio: float = 0.35,
    max_dev_db: float = 4.5,
    max_adj_jump_db: float = 4.5,
    min_syllable_frames: int = 4,
) -> LarynxControl:
    out = ctrl.copy()
    n_fr = len(out.f0_hz)
    if n_fr < max(2, int(min_syllable_frames)):
        return out

    v_mask = np.asarray(out.voiced, dtype=bool) & (np.asarray(out.f0_hz, dtype=np.float64) > 40.0)
    if not np.any(v_mask):
        return out

    aw2 = (
        _AW2
        if out.log_env.shape[1] == len(_AW2) and int(out.sr) == SR
        else _a_weight_sq(rfftfreq((out.log_env.shape[1] - 1) * 2, 1.0 / max(8000, int(out.sr))))
    )
    l_aw = 10.0 * np.log10(
        np.sum(np.exp(2.0 * np.clip(out.log_env, -16.0, 5.0)) * aw2[None, :], axis=1) + 1e-18
    )
    act_thresh = max(float(np.max(l_aw[v_mask])) - 28.0, -90.0)

    dv = np.diff(np.pad(v_mask.astype(np.int8), (1, 1)))
    starts = np.where(dv == 1)[0]
    ends = np.where(dv == -1)[0]

    syl_spans: list[tuple[int, int]] = []
    syl_dbs: list[float] = []
    for s_i, e_i in zip(starts, ends):
        if int(e_i - s_i) < int(min_syllable_frames):
            continue
        med_db = float(np.median(l_aw[s_i:e_i]))
        if med_db > act_thresh:
            syl_spans.append((int(s_i), int(e_i)))
            syl_dbs.append(med_db)

    n_syl = len(syl_spans)
    if n_syl < 2:
        return out

    m_db = float(np.median(syl_dbs))
    dz = max(0.0, float(deadzone_db))
    cr = float(np.clip(comp_ratio, 0.0, 1.0))
    m_dev = max(0.5, float(max_dev_db))
    m_jump = max(0.5, float(max_adj_jump_db))

    tgt = np.empty(n_syl, dtype=np.float64)
    for k, lv in enumerate(syl_dbs):
        dev = lv - m_db
        if abs(dev) <= dz:
            tgt[k] = lv
        else:
            new_dev = math.copysign(dz + cr * (abs(dev) - dz), dev)
            tgt[k] = m_db + float(np.clip(new_dev, -m_dev, m_dev))

    for _ in range(48):
        changed = False
        for k in range(n_syl - 1):
            if (syl_spans[k + 1][0] - syl_spans[k][1]) > 35:
                continue
            diff = tgt[k + 1] - tgt[k]
            if abs(diff) > m_jump + 1e-6:
                half_exc = 0.5 * (abs(diff) - m_jump) * (1.0 if diff > 0.0 else -1.0)
                tgt[k] = float(np.clip(tgt[k] + half_exc, m_db - m_dev, m_db + m_dev))
                tgt[k + 1] = float(np.clip(tgt[k + 1] - half_exc, m_db - m_dev, m_db + m_dev))
                changed = True
        for k in range(n_syl - 2, -1, -1):
            if (syl_spans[k + 1][0] - syl_spans[k][1]) > 35:
                continue
            diff = tgt[k + 1] - tgt[k]
            if abs(diff) > m_jump + 1e-6:
                half_exc = 0.5 * (abs(diff) - m_jump) * (1.0 if diff > 0.0 else -1.0)
                tgt[k] = float(np.clip(tgt[k] + half_exc, m_db - m_dev, m_db + m_dev))
                tgt[k + 1] = float(np.clip(tgt[k + 1] - half_exc, m_db - m_dev, m_db + m_dev))
                changed = True
        if not changed:
            break

    for (s_i, e_i), src_db, dst_db in zip(syl_spans, syl_dbs, tgt):
        delta_np = (dst_db - src_db) / _DB_PER_NP
        if abs(delta_np) <= 1e-4:
            continue
        slen = e_i - s_i
        w = np.ones(slen, dtype=np.float64)
        if slen >= 14:
            edge = np.array([0.70, 0.90, 0.98], dtype=np.float64)
            w[:3] = edge
            w[-3:] = edge[::-1]
        elif slen >= 6:
            edge2 = np.array([0.76, 0.92], dtype=np.float64)
            w[:2] = edge2
            w[-2:] = edge2[::-1]
        elif slen >= 4:
            w[0] = 0.80
            w[-1] = 0.80
        out.log_env[s_i:e_i] = np.clip(out.log_env[s_i:e_i] + (delta_np * w)[:, None], -16.0, 5.0)

    return out


def soft_limit_crest(
    wav: np.ndarray,
    *,
    max_crest_db: float = 14.5,
    knee_ratio: float = 0.72,
) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float64).ravel()
    if len(x) < 16:
        return x.copy()
    peak = float(np.max(np.abs(x)))
    if peak <= 1e-9:
        return x.copy()

    global_rms = float(np.sqrt(np.mean(x * x) + 1e-18))
    win = min(len(x), int(round(0.020 * SR)))
    hop = max(1, win // 4)
    act_mask = np.zeros(len(x), dtype=bool)
    if win >= 16 and len(x) >= win:
        n_fr = 1 + (len(x) - win) // hop
        idx = np.arange(n_fr)[:, None] * hop + np.arange(win)[None, :]
        win_rms = np.sqrt(np.mean(x[idx] ** 2, axis=1) + 1e-18)
        thr = global_rms * (10.0 ** (-18.0 / 20.0))
        for fi in np.flatnonzero(win_rms > thr):
            s0 = int(fi * hop)
            act_mask[s0 : min(len(x), s0 + win)] = True
    if not np.any(act_mask):
        act_mask = np.abs(x) > (0.02 * peak)
    rms = float(np.sqrt(np.mean(x[act_mask] ** 2) + 1e-18)) if np.any(act_mask) else global_rms
    if rms <= 1e-12:
        return x.copy()

    def _soft_clip(sig: np.ndarray, target_crest_db: float) -> np.ndarray:
        ceil = rms * (10.0 ** (float(target_crest_db) / 20.0))
        knee = float(np.clip(knee_ratio, 0.10, 0.99)) * ceil
        ax = np.abs(sig)
        if float(np.max(ax)) <= knee:
            return sig.copy()
        over = ax > knee
        out_s = sig.copy()
        head = max(1e-12, ceil - knee)
        out_s[over] = np.sign(sig[over]) * (knee + head * np.tanh((ax[over] - knee) / head))
        new_rms = float(np.sqrt(np.mean(out_s[act_mask] ** 2) + 1e-18))
        if new_rms > 1e-12:
            out_s *= rms / new_rms
        return out_s

    y = _soft_clip(x, max_crest_db)
    final_crest_db = 20.0 * math.log10(max(float(np.max(np.abs(y))), 1e-12) / rms)
    if final_crest_db > max(float(max_crest_db) + 0.4, 15.0):
        y = _soft_clip(y, min(float(max_crest_db), 14.2))
    return y


def apply_glottal_dynamics_to_ctrl(
    ctrl: LarynxControl,
    events: Sequence[Any],
    tgt_glottal: dict[str, Any],
    *,
    strength: float = 0.90,
    clone_f0: bool = True,
    apply_f0_declin: bool = False,
    smooth_boundaries: bool = True,
    stabilize_loudness: bool = True,
) -> tuple[LarynxControl, dict[str, Any]]:
    out = ctrl.copy()
    s = float(np.clip(strength, 0.0, 1.0))
    n_fr = len(out.f0_hz)
    if s <= 1e-6 or n_fr == 0 or not tgt_glottal:
        return out, dict(_DEFAULT_SYNTH_KW)

    v_mask = np.asarray(out.voiced, dtype=bool) & (np.asarray(out.f0_hz, dtype=np.float64) > 40.0)
    if not np.any(v_mask):
        return out, dict(_DEFAULT_SYNTH_KW)

    rd_init = float(np.clip(tgt_glottal.get("rd_init", 1.0), 0.55, 1.95))
    rd_med = float(np.clip(tgt_glottal.get("rd_med", 1.0), 0.55, 1.95))
    rd_final = float(np.clip(tgt_glottal.get("rd_final", 1.0), 0.55, 1.95))
    tgt_subharm = float(np.clip(tgt_glottal.get("subharm_strength", 0.0), 0.0, 0.25))
    tgt_ap_mod = float(np.clip(tgt_glottal.get("ap_glottal_mod", 0.55), 0.0, 0.95))
    tgt_coh_mix = float(np.clip(tgt_glottal.get("coh_mix", 0.55), 0.0, 1.0))
    bap_ini_d = np.clip(np.asarray(tgt_glottal.get("bap6_init_delta", [0.0] * N_BAP), dtype=np.float64), -0.35, 0.35)
    bap_fin_d = np.clip(np.asarray(tgt_glottal.get("bap6_final_delta", [0.0] * N_BAP), dtype=np.float64), -0.35, 0.35)
    if bap_ini_d.shape != (N_BAP,):
        bap_ini_d = np.zeros(N_BAP, dtype=np.float64)
    if bap_fin_d.shape != (N_BAP,):
        bap_fin_d = np.zeros(N_BAP, dtype=np.float64)
    bap6_med = np.asarray(tgt_glottal.get("bap6_med", [0.05] * N_BAP), dtype=np.float64)
    clean_b0 = bool(len(bap6_med) == N_BAP and float(bap6_med[0]) <= 0.05 and tgt_subharm < 0.03)

    spans = _extract_phrase_spans(v_mask, events)
    if not spans:
        v_idx_all = np.flatnonzero(v_mask)
        spans = [(int(v_idx_all[0]), int(v_idx_all[-1]) + 1)]

    w_init = np.zeros(n_fr, dtype=np.float64)
    w_fin = np.zeros(n_fr, dtype=np.float64)
    u_phrase = np.full(n_fr, 0.5, dtype=np.float64)

    for p_s, p_e in spans:
        v_sub = np.flatnonzero(v_mask[p_s:p_e]) + p_s
        if v_sub.size < 2:
            continue
        a, b = int(v_sub[0]), int(v_sub[-1])
        denom = float(max(1, b - a))
        u = np.clip((v_sub.astype(np.float64) - float(a)) / denom, 0.0, 1.0)
        u_phrase[v_sub] = u

        wi = np.where(u < 0.22, np.cos(0.5 * math.pi * (u / 0.22)) ** 2, 0.0)
        wf = np.where(u > 0.70, np.sin(0.5 * math.pi * ((u - 0.70) / 0.30)) ** 2, 0.0)
        w_init[v_sub] = np.maximum(w_init[v_sub], wi)
        w_fin[v_sub] = np.maximum(w_fin[v_sub], wf)

    w_med = np.clip(1.0 - w_init - w_fin, 0.0, 1.0)
    rd_traj = w_init * rd_init + w_med * rd_med + w_fin * rd_final

    if tgt_subharm > 0.02:
        creak_w = float(np.clip(tgt_subharm / 0.12, 0.0, 1.0))
        creak_ramp = np.clip((u_phrase - 0.78) / 0.22, 0.0, 1.0) ** 1.15
        gate_creak = creak_ramp * creak_w
        creak_target_rd = 1.46 + 0.16 * creak_w
        rd_traj = np.maximum(rd_traj, (1.0 - gate_creak) * rd_traj + gate_creak * creak_target_rd)
    else:
        gate_creak = np.zeros(n_fr, dtype=np.float64)

    cur_rd = np.asarray(out.rd, dtype=np.float64) if out.rd is not None else np.ones(n_fr, dtype=np.float64)
    cur_rd_med = float(np.median(cur_rd[v_mask]))
    cur_rd_dev = cur_rd[v_mask] - cur_rd_med
    w_rd_pos = (0.28 * w_med[v_mask] + 0.68 * w_init[v_mask] + 0.88 * w_fin[v_mask]) * s
    w_rd_pos = np.maximum(w_rd_pos, 0.90 * s * gate_creak[v_mask])
    rd_target_blend = (1.0 - w_rd_pos) * cur_rd[v_mask] + w_rd_pos * (rd_traj[v_mask] + 0.50 * cur_rd_dev)
    tgt_f0_med = float(tgt_glottal.get("f0_med_hz", 160.0) or 160.0)
    rd_min_dark = 0.96 if tgt_f0_med < 145.0 else 0.50
    out.rd[v_mask] = np.clip(rd_target_blend, rd_min_dark, 2.20)

    bap_delta = w_init[v_mask, None] * bap_ini_d[None, :] + w_fin[v_mask, None] * bap_fin_d[None, :]
    bap_new = out.bap[v_mask] + (0.45 * s) * bap_delta
    if clean_b0:
        tgt_b0_scaled = float(np.clip(0.50 * float(bap6_med[0]), 0.008, 0.08))
        b0_med_cur = float(np.median(out.bap[v_mask, 0]))
        if b0_med_cur > tgt_b0_scaled:
            bap_new[:, 0] = np.minimum(
                bap_new[:, 0],
                (1.0 - 0.55 * s) * out.bap[v_mask, 0] + (0.55 * s) * tgt_b0_scaled + 0.015 * s,
            )
        else:
            bap_new[:, 0] = np.minimum(bap_new[:, 0], out.bap[v_mask, 0] + 0.015 * s)
    elif tgt_f0_med < 135.0 and len(bap6_med) == N_BAP and float(bap6_med[0]) >= 0.20:
        tgt_b0_husky = float(np.clip(0.80 * float(bap6_med[0]), 0.18, 0.25))
        w_b0 = float(np.clip(1.20 * s, 0.0, 1.0))
        bap_new[:, 0] = np.maximum(bap_new[:, 0], (1.0 - w_b0) * out.bap[v_mask, 0] + w_b0 * tgt_b0_husky)
    out.bap[v_mask] = np.clip(bap_new, 0.004, 0.985)

    if clone_f0 and apply_f0_declin:
        declin = float(np.clip(tgt_glottal.get("phrase_declin_st_per_s", 0.0), -6.0, 3.0))
        if abs(declin) > 0.25:
            for p_s, p_e in spans:
                v_sub = np.flatnonzero(v_mask[p_s:p_e]) + p_s
                if v_sub.size < 16:
                    continue
                dur_s = float(v_sub[-1] - v_sub[0]) * (HOP / float(SR))
                if dur_s < 0.25:
                    continue
                u = u_phrase[v_sub] - 0.5
                shift_st = np.clip(0.18 * s * declin * dur_s * u, -0.65, 0.65)
                shift_st -= float(np.median(shift_st))
                out.f0_hz[v_sub] = np.clip(out.f0_hz[v_sub] * (2.0 ** (shift_st / 12.0)), 55.0, 520.0)

    if stabilize_loudness:
        out = stabilize_syllable_loudness(out)

    if smooth_boundaries:
        out = smooth_glottal_boundaries(out, repair_voicing=bool(clone_f0))

    sub_cap = 0.08 if tgt_f0_med < 145.0 else 0.25
    synth_kwargs = {
        "subharm_strength": round(float(np.clip(s * tgt_subharm, 0.0, sub_cap)), 4),
        "ap_glottal_mod": round(float(np.clip(0.55 + s * (tgt_ap_mod - 0.55), 0.0, 0.95)), 4),
        "coh_mix": round(float(np.clip(0.55 + s * (tgt_coh_mix - 0.55), 0.0, 1.0)), 4),
    }
    return out, synth_kwargs


# ---------------------------------------------------------------------------
# Enrollment & Zero-Pickle Sidecar Persistence (`<profile_id>_p7.npz`)
# ---------------------------------------------------------------------------


def p7_sidecar_path_for(profile_json_path: Path | str) -> Path:
    """Return `<profile_id>_p7.npz` sidecar path for a persisted `VoiceCloneProfile` JSON."""
    p = Path(profile_json_path)
    return p.with_name(f"{p.stem}_p7.npz")


def enroll_zh_p7_speaker(
    wavs: Sequence[np.ndarray],
    tgt_prof: VoiceCloneProfile,
    *,
    prior: dict[str, Any] | None = None,
    max_frames: int = 3500,
    max_uv_frames: int = 2500,
    ridge_lam: float = 0.35,
    shrink_tau: float = 12.0,
) -> dict[str, Any]:
    """Enroll target speaker into full Stage P7 state (`p7_data`) with 0.0 MB ML weights."""
    eff_prior = prior if prior is not None else load_zh_p7_prior()
    pools = _extract_target_pools_full(wavs, max_frames=max_frames, max_uv_frames=max_uv_frames)
    env = pools["env"]
    bap_pool = pools["bap_pool"]
    bap_pool_full = pools["bap_pool_full"]
    next_idx = pools["next_idx"]
    uv_env_pool = pools["uv_env_pool"]
    hard_cls, post_w = classify_frames_acoustic(env, tgt_prof, eff_prior)

    cep64_full = log_env_to_cep(env, n_cep=N_CEP_EIGEN)
    cep64 = cep64_full[:, 1:N_CEP_EIGEN]
    a_t, g_t = env_to_lpc(env, order=LPC_ORDER, n_fft=N_FFT)
    lsf48 = lpc_to_lsf_fast(a_t, grid_n=GRID_N)
    res = env - lpc_to_log_env(a_t, g_t, n_fft=N_FFT)
    mel_all = log_env_to_mel_dct(env, n_dim=48, sr=SR)
    mel14 = mel_all[:, 1:15]
    mel16 = mel_all[:, 1:17]
    mel24 = mel_all[:, 1:25]
    gap_med_2b = compute_lsf_formant_gap_med_2band(lsf48, sr=SR)

    v_cep32_sd = np.maximum(np.std(log_env_to_cep(env, n_cep=32)[:, 1:24], axis=0), 0.05)
    v_bap_pool = np.clip(0.55 * bap_pool_full, 0.004, 0.985)
    v_mel16_mu = np.mean(mel16, axis=0)
    v_mel16_sd = np.maximum(np.std(mel16, axis=0), 0.05)
    v_mel16_z = (mel16 - v_mel16_mu[None, :]) / v_mel16_sd[None, :]
    v_mel16_n2 = np.sum(v_mel16_z * v_mel16_z, axis=1)

    k_lf = min(24, LSF_DIM)
    tgt_lsf_sd = np.maximum(np.std(lsf48[:, :k_lf], axis=0), 0.015)
    tgt_mel_sd = np.maximum(np.std(mel14, axis=0), 0.04)
    pool_f_spec = np.hstack([lsf48[:, :k_lf] / tgt_lsf_sd[None, :], (mel14 / tgt_mel_sd[None, :]) * 0.65])
    tgt_mel24_mu = np.mean(mel24, axis=0)
    tgt_mel24_sd = np.maximum(np.std(mel24, axis=0), 0.04)
    pool_f_mel24 = (mel24 - tgt_mel24_mu[None, :]) / tgt_mel24_sd[None, :]

    if len(uv_env_pool) > 0:
        uv_mel16 = log_env_to_mel_dct(uv_env_pool, n_dim=48, sr=SR)[:, 1:17]
        uv_mel16_mu = np.mean(uv_mel16, axis=0)
        uv_mel16_sd = np.maximum(np.std(uv_mel16, axis=0), 0.05)
        uv_centroid_hz = _uv_centroid_hz(uv_env_pool)
        uv_env_mean = np.mean(uv_env_pool, axis=0)
    else:
        uv_mel16 = np.zeros((0, 16), dtype=np.float64)
        uv_mel16_mu = np.zeros(16, dtype=np.float64)
        uv_mel16_sd = np.ones(16, dtype=np.float64)
        uv_centroid_hz = np.zeros(0, dtype=np.float64)
        uv_env_mean = np.zeros(N_BINS, dtype=np.float64)

    obs_counts = np.sum(post_w, axis=0)
    eff_counts = np.where(obs_counts >= 2.0, obs_counts, 0.0)
    w_norm = post_w / np.maximum(obs_counts[None, :], 1e-9)
    obs_cep = w_norm.T @ cep64
    obs_lsf = w_norm.T @ lsf48
    obs_res = w_norm.T @ res
    obs_bap = w_norm.T @ bap_pool

    global_res_mean = np.mean(res, axis=0)
    global_bap_med = np.median(bap_pool, axis=0)
    res_alpha = np.where(eff_counts > 0.0, eff_counts / (eff_counts + 14.0), 0.0)
    class_res_mean = res_alpha[:, None] * obs_res + (1.0 - res_alpha[:, None]) * global_res_mean[None, :]
    class_bap_med = res_alpha[:, None] * obs_bap + (1.0 - res_alpha[:, None]) * global_bap_med[None, :]

    solved = _solve_eigenvtract_templates(
        obs_cep,
        obs_lsf,
        eff_counts,
        eff_prior,
        ridge_lam=ridge_lam,
        shrink_tau=shrink_tau,
    )
    from exp_20_pybot_larynx.clone.zh_p8_runtime import extract_zh_p8_prosody

    glottal = extract_glottal_dynamics(wavs, tgt_prof)
    p8_prosody = extract_zh_p8_prosody(wavs, tgt_prof)

    return {
        "prof": tgt_prof,
        "prior": eff_prior,
        "prior_hash": eff_prior.get("prior_hash", ""),
        "env": env,
        "env_mean": np.mean(env, axis=0),
        "cep64": cep64_full,
        "lsf_pool": lsf48,
        "res_pool": res,
        "bap_pool": bap_pool,
        "bap_pool_full": bap_pool_full,
        "bap_med": global_bap_med,
        "next_idx": next_idx,
        "k_lf": k_lf,
        "tgt_lsf_sd": tgt_lsf_sd,
        "tgt_mel_sd": tgt_mel_sd,
        "pool_f_spec": pool_f_spec,
        "tgt_mel24_mu": tgt_mel24_mu,
        "tgt_mel24_sd": tgt_mel24_sd,
        "pool_f_mel24": pool_f_mel24,
        "uv_env_pool": uv_env_pool,
        "uv_mel16": uv_mel16,
        "uv_mel16_mu": uv_mel16_mu,
        "uv_mel16_sd": uv_mel16_sd,
        "uv_centroid_hz": uv_centroid_hz,
        "uv_env_mean": uv_env_mean,
        "uv_traj_bank": pools["uv_traj_bank"],
        "edge_uv_mean": pools["edge_uv_mean"],
        "v_ratio": pools["v_ratio"],
        "f0_std_st": pools["f0_std_st"],
        "v_cep32_sd": v_cep32_sd,
        "v_bap_pool": v_bap_pool,
        "v_mel16_mu": v_mel16_mu,
        "v_mel16_sd": v_mel16_sd,
        "v_mel16_z": v_mel16_z,
        "v_mel16_n2": v_mel16_n2,
        "gap_med_2b": gap_med_2b,
        "hard_cls": hard_cls,
        "post_w": post_w,
        "class_obs_counts": eff_counts,
        "class_res_mean": class_res_mean,
        "class_bap_med": class_bap_med,
        "global_cep64_mean": np.mean(cep64, axis=0),
        "global_lsf48_mean": np.mean(lsf48, axis=0),
        "glottal": glottal,
        "p8_prosody": p8_prosody,
        **solved,
    }


def save_zh_p7_sidecar(path: Path | str, p7_data: dict[str, Any]) -> None:
    """Persist Stage P7 enrolled speaker state to `.npz` strictly with `allow_pickle=False`."""
    from exp_20_pybot_larynx.clone.zh_p8_runtime import p8_prosody_to_json_bytes

    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    uvb = p7_data.get("uv_traj_bank") or {}
    prior_hash_u8 = np.frombuffer(str(p7_data.get("prior_hash", "")).encode("utf-8"), dtype=np.uint8)
    glottal_u8 = np.frombuffer(
        json.dumps(p7_data.get("glottal") or {}, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
        dtype=np.uint8,
    )
    p8_prosody_u8 = p8_prosody_to_json_bytes(p7_data.get("p8_prosody"))
    np.savez_compressed(
        out_p,
        prior_hash_utf8=prior_hash_u8,
        glottal_json_utf8=glottal_u8,
        p8_prosody_json_utf8=p8_prosody_u8,
        env=np.asarray(p7_data["env"], dtype=np.float32),
        env_mean=np.asarray(p7_data["env_mean"], dtype=np.float32),
        cep64=np.asarray(p7_data["cep64"], dtype=np.float32),
        lsf_pool=np.asarray(p7_data["lsf_pool"], dtype=np.float32),
        res_pool=np.asarray(p7_data["res_pool"], dtype=np.float32),
        bap_pool=np.asarray(p7_data["bap_pool"], dtype=np.float32),
        bap_pool_full=np.asarray(p7_data["bap_pool_full"], dtype=np.float32),
        bap_med=np.asarray(p7_data["bap_med"], dtype=np.float32),
        next_idx=np.asarray(p7_data["next_idx"], dtype=np.int32),
        k_lf=np.asarray([int(p7_data["k_lf"])], dtype=np.int32),
        tgt_lsf_sd=np.asarray(p7_data["tgt_lsf_sd"], dtype=np.float32),
        tgt_mel_sd=np.asarray(p7_data["tgt_mel_sd"], dtype=np.float32),
        pool_f_spec=np.asarray(p7_data["pool_f_spec"], dtype=np.float32),
        tgt_mel24_mu=np.asarray(p7_data["tgt_mel24_mu"], dtype=np.float32),
        tgt_mel24_sd=np.asarray(p7_data["tgt_mel24_sd"], dtype=np.float32),
        pool_f_mel24=np.asarray(p7_data["pool_f_mel24"], dtype=np.float32),
        uv_env_pool=np.asarray(p7_data["uv_env_pool"], dtype=np.float32),
        uv_mel16=np.asarray(p7_data["uv_mel16"], dtype=np.float32),
        uv_mel16_mu=np.asarray(p7_data["uv_mel16_mu"], dtype=np.float32),
        uv_mel16_sd=np.asarray(p7_data["uv_mel16_sd"], dtype=np.float32),
        uv_centroid_hz=np.asarray(p7_data["uv_centroid_hz"], dtype=np.float32),
        uv_env_mean=np.asarray(p7_data["uv_env_mean"], dtype=np.float32),
        uvb_envs=np.asarray(uvb.get("envs", np.zeros((0, N_BINS))), dtype=np.float32),
        uvb_mu=np.asarray(uvb.get("mu", np.zeros(12)), dtype=np.float32),
        uvb_sd=np.asarray(uvb.get("sd", np.ones(12)), dtype=np.float32),
        uvb_win_starts=np.asarray(uvb.get("win_starts", np.zeros(0)), dtype=np.int32),
        uvb_win_ends=np.asarray(uvb.get("win_ends", np.zeros(0)), dtype=np.int32),
        uvb_win_descs=np.asarray(uvb.get("win_descs", np.zeros((0, 36))), dtype=np.float32),
        uvb_win_n2=np.asarray(uvb.get("win_n2", np.zeros(0)), dtype=np.float32),
        uvb_win_cent=np.asarray(uvb.get("win_cent", np.zeros(0)), dtype=np.float32),
        uvb_counts=np.asarray([int(uvb.get("n_uv_frames", 0)), int(uvb.get("n_uv_runs", 0))], dtype=np.int32),
        edge_uv_mean=np.asarray(p7_data["edge_uv_mean"], dtype=np.float32),
        scalars_f64=np.asarray([float(p7_data["v_ratio"]), float(p7_data["f0_std_st"])], dtype=np.float64),
        v_cep32_sd=np.asarray(p7_data["v_cep32_sd"], dtype=np.float32),
        v_bap_pool=np.asarray(p7_data["v_bap_pool"], dtype=np.float32),
        v_mel16_mu=np.asarray(p7_data["v_mel16_mu"], dtype=np.float32),
        v_mel16_sd=np.asarray(p7_data["v_mel16_sd"], dtype=np.float32),
        v_mel16_z=np.asarray(p7_data["v_mel16_z"], dtype=np.float32),
        v_mel16_n2=np.asarray(p7_data["v_mel16_n2"], dtype=np.float32),
        gap_med_2b=np.asarray(p7_data["gap_med_2b"], dtype=np.float64),
        hard_cls=np.asarray(p7_data["hard_cls"], dtype=np.int32),
        post_w=np.asarray(p7_data["post_w"], dtype=np.float32),
        class_obs_counts=np.asarray(p7_data["class_obs_counts"], dtype=np.float32),
        class_res_mean=np.asarray(p7_data["class_res_mean"], dtype=np.float32),
        class_bap_med=np.asarray(p7_data["class_bap_med"], dtype=np.float32),
        global_cep64_mean=np.asarray(p7_data["global_cep64_mean"], dtype=np.float32),
        global_lsf48_mean=np.asarray(p7_data["global_lsf48_mean"], dtype=np.float32),
        z_coords=np.asarray(p7_data["z_coords"], dtype=np.float32),
        class_cep64=np.asarray(p7_data["class_cep64"], dtype=np.float32),
        class_lsf48=np.asarray(p7_data["class_lsf48"], dtype=np.float32),
        class_cep64_prior=np.asarray(p7_data["class_cep64_prior"], dtype=np.float32),
        class_lsf48_prior=np.asarray(p7_data["class_lsf48_prior"], dtype=np.float32),
        class_cep64_obs=np.asarray(p7_data["class_cep64_obs"], dtype=np.float32),
        class_lsf48_obs=np.asarray(p7_data["class_lsf48_obs"], dtype=np.float32),
        alpha_shrink=np.asarray(p7_data["alpha_shrink"], dtype=np.float32),
    )


def load_zh_p7_sidecar(
    path: Path | str,
    tgt_prof: VoiceCloneProfile,
    *,
    prior: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Load `<profile_id>_p7.npz` sidecar with `allow_pickle=False`, returning `None` if absent/corrupt."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        from exp_20_pybot_larynx.clone.zh_p8_runtime import (
            p8_prosody_from_json_bytes,
            zh_p8_prosody_from_profile,
        )

        eff_prior = prior if prior is not None else load_zh_p7_prior()
        with np.load(p, allow_pickle=False) as d:
            prior_hash = bytes(np.asarray(d["prior_hash_utf8"], dtype=np.uint8).tolist()).decode("utf-8")
            glottal_str = bytes(np.asarray(d["glottal_json_utf8"], dtype=np.uint8).tolist()).decode("utf-8")
            glottal = json.loads(glottal_str) if glottal_str else glottal_dynamics_from_profile(tgt_prof)
            if "p8_prosody_json_utf8" in d.files:
                p8_prosody = p8_prosody_from_json_bytes(d["p8_prosody_json_utf8"], tgt_prof)
            else:
                p8_prosody = zh_p8_prosody_from_profile(tgt_prof)
            uvb_counts = np.asarray(d["uvb_counts"], dtype=np.int32).ravel()
            uv_traj_bank = {
                "envs": np.asarray(d["uvb_envs"], dtype=np.float64),
                "mu": np.asarray(d["uvb_mu"], dtype=np.float64),
                "sd": np.asarray(d["uvb_sd"], dtype=np.float64),
                "win_starts": np.asarray(d["uvb_win_starts"], dtype=np.int32),
                "win_ends": np.asarray(d["uvb_win_ends"], dtype=np.int32),
                "win_descs": np.asarray(d["uvb_win_descs"], dtype=np.float64),
                "win_n2": np.asarray(d["uvb_win_n2"], dtype=np.float64),
                "win_cent": np.asarray(d["uvb_win_cent"], dtype=np.float64),
                "n_uv_frames": int(uvb_counts[0]) if len(uvb_counts) >= 1 else 0,
                "n_uv_runs": int(uvb_counts[1]) if len(uvb_counts) >= 2 else 0,
            }
            sc = np.asarray(d["scalars_f64"], dtype=np.float64).ravel()
            gm = np.asarray(d["gap_med_2b"], dtype=np.float64).ravel()
            return {
                "prof": tgt_prof,
                "prior": eff_prior,
                "prior_hash": prior_hash or eff_prior.get("prior_hash", ""),
                "env": np.asarray(d["env"], dtype=np.float64),
                "env_mean": np.asarray(d["env_mean"], dtype=np.float64),
                "cep64": np.asarray(d["cep64"], dtype=np.float64),
                "lsf_pool": np.asarray(d["lsf_pool"], dtype=np.float64),
                "res_pool": np.asarray(d["res_pool"], dtype=np.float64),
                "bap_pool": np.asarray(d["bap_pool"], dtype=np.float64),
                "bap_pool_full": np.asarray(d["bap_pool_full"], dtype=np.float64),
                "bap_med": np.asarray(d["bap_med"], dtype=np.float64),
                "next_idx": np.asarray(d["next_idx"], dtype=np.int32),
                "k_lf": int(np.asarray(d["k_lf"]).ravel()[0]),
                "tgt_lsf_sd": np.asarray(d["tgt_lsf_sd"], dtype=np.float64),
                "tgt_mel_sd": np.asarray(d["tgt_mel_sd"], dtype=np.float64),
                "pool_f_spec": np.asarray(d["pool_f_spec"], dtype=np.float64),
                "tgt_mel24_mu": np.asarray(d["tgt_mel24_mu"], dtype=np.float64),
                "tgt_mel24_sd": np.asarray(d["tgt_mel24_sd"], dtype=np.float64),
                "pool_f_mel24": np.asarray(d["pool_f_mel24"], dtype=np.float64),
                "uv_env_pool": np.asarray(d["uv_env_pool"], dtype=np.float64),
                "uv_mel16": np.asarray(d["uv_mel16"], dtype=np.float64),
                "uv_mel16_mu": np.asarray(d["uv_mel16_mu"], dtype=np.float64),
                "uv_mel16_sd": np.asarray(d["uv_mel16_sd"], dtype=np.float64),
                "uv_centroid_hz": np.asarray(d["uv_centroid_hz"], dtype=np.float64),
                "uv_env_mean": np.asarray(d["uv_env_mean"], dtype=np.float64),
                "uv_traj_bank": uv_traj_bank,
                "edge_uv_mean": np.asarray(d["edge_uv_mean"], dtype=np.float64),
                "v_ratio": float(sc[0]) if len(sc) >= 1 else 0.55,
                "f0_std_st": float(sc[1]) if len(sc) >= 2 else 3.0,
                "v_cep32_sd": np.asarray(d["v_cep32_sd"], dtype=np.float64),
                "v_bap_pool": np.asarray(d["v_bap_pool"], dtype=np.float64),
                "v_mel16_mu": np.asarray(d["v_mel16_mu"], dtype=np.float64),
                "v_mel16_sd": np.asarray(d["v_mel16_sd"], dtype=np.float64),
                "v_mel16_z": np.asarray(d["v_mel16_z"], dtype=np.float64),
                "v_mel16_n2": np.asarray(d["v_mel16_n2"], dtype=np.float64),
                "gap_med_2b": (float(gm[0]), float(gm[1])) if len(gm) >= 2 else (0.04, 0.04),
                "hard_cls": np.asarray(d["hard_cls"], dtype=np.int32),
                "post_w": np.asarray(d["post_w"], dtype=np.float64),
                "class_obs_counts": np.asarray(d["class_obs_counts"], dtype=np.float64),
                "class_res_mean": np.asarray(d["class_res_mean"], dtype=np.float64),
                "class_bap_med": np.asarray(d["class_bap_med"], dtype=np.float64),
                "global_cep64_mean": np.asarray(d["global_cep64_mean"], dtype=np.float64),
                "global_lsf48_mean": np.asarray(d["global_lsf48_mean"], dtype=np.float64),
                "z_coords": np.asarray(d["z_coords"], dtype=np.float64),
                "class_cep64": np.asarray(d["class_cep64"], dtype=np.float64),
                "class_lsf48": np.asarray(d["class_lsf48"], dtype=np.float64),
                "class_cep64_prior": np.asarray(d["class_cep64_prior"], dtype=np.float64),
                "class_lsf48_prior": np.asarray(d["class_lsf48_prior"], dtype=np.float64),
                "class_cep64_obs": np.asarray(d["class_cep64_obs"], dtype=np.float64),
                "class_lsf48_obs": np.asarray(d["class_lsf48_obs"], dtype=np.float64),
                "alpha_shrink": np.asarray(d["alpha_shrink"], dtype=np.float64),
                "glottal": glottal,
                "p8_prosody": p8_prosody,
            }
    except Exception:
        return None
