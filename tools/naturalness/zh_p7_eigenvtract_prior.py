"""Stage P7 Track 3A: Cross-Phoneme Linear Eigen-Vocal-Tract Prior + Phone-Class Conditioned Zero-ML Conversion."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence
from unittest.mock import patch

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly

from exp_20_pybot_larynx import EXP_DIR, HOP, N_BINS, N_FFT, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.adapter import _build_3formant_knots, _viterbi_select_pool, estimate_clone_vtln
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
    extract_clone_profile,
    extract_trueharm_f14_hz,
    log_env_to_mel_dct,
    normalize_env_shared_band,
)
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_20_pybot_larynx.multilingual.fetch_multispk_scaling_corpora import load_locked_exclusions
from exp_20_pybot_larynx.multilingual.schema import strip_allophone_suffix
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm

from .zh_nat_p6_bank import _read_24k_pcm, collect_p6_zh_excluded_texts, normalize_zh_cjk
from .zh_p7_highorder_clone import OUT_ROOT, apply_monge_ot, fit_monge_ot
from .zh_p7_phase2_clone import _HI_TAPER, _warp_with_spec

DEFAULT_PRIOR_PATH = OUT_ROOT / "p7_eigenvtract_prior.npz"
AISHELL3_SUBSET_DIR = REPO_ROOT.parent / ".cache" / "aishell3_p7_subset"
BROADCAST_DIR = EXP_DIR / "crossling_data" / "zh_male_broadcast"
BZNSYP_DIR = REPO_ROOT / "legacy" / "exp_v15_bznsyp_tts" / "bznsyp_data" / "BZNSYP"

EIGEN_PHONE_CLASSES: tuple[str, ...] = (
    "V_OPEN_A",             # 0: a, ia, ua, ai, an, uan nucleus (a, æ)
    "V_OPEN_BACK",          # 1: ao, iao, ang, iang, uang nucleus (ɑ)
    "V_MID_BACK_RND",       # 2: o, uo, ou, iu nucleus (o, ɔ)
    "V_MID_BACK_UNR",       # 3: e final (ɤ)
    "V_MID_SCHWA",          # 4: en, un, eng, ueng nucleus (ə, ʌ)
    "V_MID_FRONT",          # 5: ie, ve, ian, van, ei, ui nucleus (e, ɛ, eɪ)
    "V_CLOSE_FRONT",        # 6: i, in, ing nucleus (i, ɪ)
    "V_CLOSE_ROUND_FRONT",  # 7: v/ü, vn/ün nucleus (y)
    "V_CLOSE_BACK",         # 8: u, ong, iong, ao/ou offglide (u, ʊ)
    "V_APICAL_RETRO",       # 9: er, zhi/chi/shi/ri, zi/ci/si (ɚ, ɻ̩, ɹ̩, ɝ)
    "GLIDE_FRONT",          # 10: palatal glides (j, ɥ)
    "GLIDE_LAB_LIQ",        # 11: labial glide & liquids (w, l, ɹ, ɾ)
    "NASAL_ALL",            # 12: nasals (m, n, ŋ, ɲ, ɴ)
    "VOICED_OBST",          # 13: voiced retroflex / obstruents (ɻ, b, d, ɡ, v, z, ...)
)
N_EIGEN_CLASSES = len(EIGEN_PHONE_CLASSES)
N_ACOUSTIC_DIMS = 14
LPC_ORDER = 48
N_CEP_EIGEN = 64
CEP_DIM = N_CEP_EIGEN - 1  # cep[1..63]
LSF_DIM = LPC_ORDER        # 48
FEAT_DIM = CEP_DIM + LSF_DIM  # 111
GRID_N = 384

_FREQS = np.fft.rfftfreq(N_FFT, 1.0 / SR)
_UV_CENT_MASK = (_FREQS >= 800.0) & (_FREQS <= 10500.0)
_UV_CENT_FREQS = _FREQS[_UV_CENT_MASK]


def _a_weight_sq(freqs: np.ndarray) -> np.ndarray:
    """Compute IEC 61672 A-weighting squared gain normalized to 1.0 at 1000 Hz."""
    f2 = np.square(np.asarray(freqs, dtype=np.float64))

    def _ra(x2: np.ndarray) -> np.ndarray:
        num = (12194.0 ** 2) * (x2 * x2)
        den = (x2 + 20.6 ** 2) * np.sqrt((x2 + 107.7 ** 2) * (x2 + 737.9 ** 2)) * (x2 + 12194.0 ** 2)
        return num / np.maximum(den, 1e-30)

    ra_1k = float(_ra(np.array([1000.0 ** 2], dtype=np.float64))[0])
    return np.square(_ra(f2) / max(ra_1k, 1e-30))


_AW2 = _a_weight_sq(_FREQS)


def _uv_centroid_hz(log_env: np.ndarray) -> np.ndarray:
    """Compute 800-10500 Hz power-weighted spectral centroid (Hz) from `(T, N_BINS)` log-envelopes."""
    arr = np.asarray(log_env, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    pw = np.exp(2.0 * np.clip(arr[:, _UV_CENT_MASK], -16.0, 5.0))
    return (pw @ _UV_CENT_FREQS) / np.maximum(np.sum(pw, axis=1), 1e-18)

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

# Fallback speaker-normalized 4D articulatory prototypes for each of K=14 classes
# [sonorant_oral, F1_openness, F2_frontness, F3_brightness]
_FALLBACK_CLASS_PROTOS_4D = np.array(
    [
        [+0.70, +1.25, +0.05, +0.25],  # 0: V_OPEN_A
        [+0.55, +1.15, -0.85, -0.25],  # 1: V_OPEN_BACK
        [+0.35, -0.10, -1.10, -0.55],  # 2: V_MID_BACK_RND
        [+0.30, +0.05, -0.60, +0.10],  # 3: V_MID_BACK_UNR
        [+0.15, +0.00, +0.00, +0.00],  # 4: V_MID_SCHWA
        [+0.60, +0.15, +1.00, +0.40],  # 5: V_MID_FRONT
        [+0.60, -1.15, +1.40, +0.85],  # 6: V_CLOSE_FRONT
        [+0.25, -1.10, +0.85, -0.65],  # 7: V_CLOSE_ROUND_FRONT
        [+0.15, -1.20, -1.30, -1.00],  # 8: V_CLOSE_BACK
        [+0.40, +0.20, -0.15, +1.20],  # 9: V_APICAL_RETRO
        [-0.35, -0.85, +1.15, +0.45],  # 10: GLIDE_FRONT
        [-0.45, -0.60, -0.75, -0.45],  # 11: GLIDE_LAB_LIQ
        [-1.45, -0.65, -0.15, -0.55],  # 12: NASAL_ALL
        [-1.10, -0.20, +0.10, +1.10],  # 13: VOICED_OBST
    ],
    dtype=np.float64,
)

EXCLUDED_SPEAKERS_P73A: frozenset[str] = frozenset(
    {
        "ssb0073",
        "ssb0005",
        "ssb0139",
        "ssb0966",
        "ssb0502",
        "welt",
        "sparkle",
        "neuvillette",
        "zh_male_neuvillette",
        "ascend_2",
        "ascend_17",
        "ascend_spk_2",
        "ascend_spk_17",
    }
)


def get_excluded_speakers_set() -> set[str]:
    """Return lowercase set of all locked/eval speakers excluded from prior training."""
    locked = {s.strip().lower() for s in load_locked_exclusions().speakers}
    return locked | set(EXCLUDED_SPEAKERS_P73A)


def ipa_to_eigen_class(ipa: str | None) -> int:
    """Deterministically map any IPA phone label to one of `0..N_EIGEN_CLASSES-1`."""
    base = strip_allophone_suffix(ipa)
    if base in _IPA_TO_CLASS:
        return _IPA_TO_CLASS[base]
    # Handle common diacritics or tie-bars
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
    """Map synthesis `PhoneEvent` spans to `(hard_cls[n_frames], soft_w[n_frames, K])`."""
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

    # Gentle 1-frame boundary smoothing across adjacent non-pause phonetic transitions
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
    """Compute speaker-normalized 14-dim acoustic-phonetic features for zero-ML bucketing."""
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
    """Deterministic zero-ML diagonal Gaussian Bayes classifier over K=14 Mandarin classes."""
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
        # Temper prior bias so rare classes remain reachable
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


def _read_audio_24k_mono(path: Path) -> np.ndarray:
    w, sr_in = sf.read(path, dtype="float64")
    if w.ndim > 1:
        w = np.mean(w, axis=1)
    if int(sr_in) != SR and len(w) > 0:
        g = math.gcd(SR, int(sr_in))
        w = resample_poly(w, SR // g, int(sr_in) // g)
    return _rms_norm(np.asarray(w, dtype=np.float64), target_dbfs=-20.0)


def load_zero_leakage_training_pool(
    *,
    aishell3_dir: Path = AISHELL3_SUBSET_DIR,
    include_local_broadcast: bool = True,
    max_utts_per_spk: int = 10,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load zero-leakage Mandarin multi-speaker utterances with pinyin sequences."""
    import exp_20_pybot_larynx  # ensure legacy path registered
    from exp_v5_arch import crossling_frontend as cf

    excl_spks = get_excluded_speakers_set()
    excl_texts = collect_p6_zh_excluded_texts()

    records: list[dict[str, Any]] = []
    seen_spk_utts: dict[str, int] = defaultdict(int)

    mf_p = aishell3_dir / "manifest_verified.json"
    if mf_p.is_file():
        mf = json.loads(mf_p.read_text(encoding="utf-8"))
        for it in mf.get("items", []):
            spk = str(it["spk"]).strip()
            if spk.lower() in excl_spks:
                continue
            if seen_spk_utts[spk] >= int(max_utts_per_spk):
                continue
            wp = aishell3_dir / "wav" / spk / str(it["wav"])
            if not wp.is_file() or wp.stat().st_size < 1000:
                continue
            hanzi = str(it.get("hanzi") or "")
            norm = normalize_zh_cjk(hanzi)
            if not norm or norm in excl_texts:
                continue
            pinyins = list(it.get("pinyins") or [])
            ipas: list[str] = []
            ok = True
            for py in pinyins:
                try:
                    _, _, _, s_ipas = cf.pinyin_to_ipa(py)
                    ipas.extend(s_ipas)
                except Exception:
                    ok = False
                    break
            if not ok or not ipas:
                continue
            records.append(
                {
                    "id": f"{spk}_{Path(it['wav']).stem}",
                    "speaker": spk,
                    "gender": str(it.get("gender") or "unknown"),
                    "corpus": "aishell3",
                    "path": wp,
                    "hanzi": hanzi,
                    "pinyins": pinyins,
                    "ipas": ipas,
                }
            )
            seen_spk_utts[spk] += 1

    # Optionally include local broadcast AISHELL-3 speakers not already covered (e.g., SSB1863)
    bc_mf = BROADCAST_DIR / "manifest_broadcast.json"
    if include_local_broadcast and bc_mf.is_file():
        mb = json.loads(bc_mf.read_text(encoding="utf-8"))
        held_ids = {str(x) for x in mb.get("held30_ids", [])}
        for u in mb.get("utterances", []):
            uid = str(u.get("id") or "")
            if uid in held_ids:
                continue
            spk = str(u.get("speaker") or "").strip()
            if not spk or spk.lower() in excl_spks:
                continue
            if seen_spk_utts[spk] >= int(max_utts_per_spk):
                continue
            wp = Path(str(u.get("path") or ""))
            if not wp.is_file():
                continue
            txt = str(u.get("punct_text") or u.get("text") or "")
            norm = normalize_zh_cjk(txt)
            if not norm or norm in excl_texts:
                continue
            pinyins = list(u.get("pinyin") or [])
            if not pinyins:
                continue
            ipas = []
            ok = True
            for py in pinyins:
                try:
                    _, _, _, s_ipas = cf.pinyin_to_ipa(py)
                    ipas.extend(s_ipas)
                except Exception:
                    ok = False
                    break
            if not ok or not ipas:
                continue
            records.append(
                {
                    "id": f"{spk}_{uid}",
                    "speaker": spk,
                    "gender": "male",
                    "corpus": "aishell3_local",
                    "path": wp,
                    "hanzi": norm,
                    "pinyins": pinyins,
                    "ipas": ipas,
                }
            )
            seen_spk_utts[spk] += 1

    spks = sorted({r["speaker"] for r in records})
    meta = {
        "n_speakers": len(spks),
        "n_utterances": len(records),
        "speakers": spks,
        "n_aishell3_speakers": len([s for s in spks if s.upper().startswith("SSB")]),
    }
    return records, meta


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


def _analyze_one_record(rec: dict[str, Any]) -> dict[str, Any] | None:
    from exp_v11_align_gmm.gmm_hmm_aligner import _trim_utterance_active

    wav = _read_audio_24k_mono(rec["path"])
    le, f0, v, bap = analyze_true_harmonic_env(wav, sr=SR)
    feats_full = SimpleNamespace(
        log_env=np.asarray(le, dtype=np.float64),
        voiced=np.asarray(v, dtype=bool),
        f0_hz=np.asarray(f0, dtype=np.float64),
        bap=np.asarray(bap, dtype=np.float64),
        n_fft=N_FFT,
    )
    cs, ce, cf0, cf1 = _trim_utterance_active(wav, feats_full, sr=SR, hop=HOP)
    wav_t = wav[cs:ce]
    le_t = feats_full.log_env[cf0:cf1]
    v_t = feats_full.voiced[cf0:cf1]
    f0_t = feats_full.f0_hz[cf0:cf1]
    if len(le_t) < max(12, len(rec["ipas"]) + 2) or int(np.count_nonzero(v_t & (f0_t > 40.0))) < 8:
        return None
    feats_t = SimpleNamespace(log_env=le_t, voiced=v_t, f0_hz=f0_t, n_fft=N_FFT)
    return {
        **rec,
        "wav": wav_t,
        "feats": feats_t,
        "le": le_t,
        "f0": f0_t,
        "v": v_t,
    }


def _align_training_records_gmm(
    records: list[dict[str, Any]],
    *,
    n_em: int = 3,
    max_workers: int = 6,
    log=print,
) -> list[dict[str, Any]]:
    """Run zero-ML 3-state GMM-HMM Viterbi alignment (`exp_v11_align_gmm`) on training pool."""
    from exp_v11_align_gmm.gmm_hmm_aligner import _train_and_align_gmm
    import time

    t0 = time.time()
    prepped: list[dict[str, Any]] = []
    n_workers = max(1, min(int(max_workers), os.cpu_count() or 4))
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init) as ex:
        for idx, res in enumerate(ex.map(_analyze_one_record, records, chunksize=8), start=1):
            if res is not None:
                prepped.append(res)
            if idx % 100 == 0 or idx == len(records):
                log(f"[P7.3A-Prior] Analyzed {idx}/{len(records)} utts ({len(prepped)} valid) in {time.time() - t0:.1f}s", flush=True)

    if not prepped:
        raise RuntimeError("No valid training utterances after trimming for GMM-HMM alignment")

    t1 = time.time()
    log(f"[P7.3A-Prior] Running {n_em}-iter GMM-HMM Viterbi alignment on {len(prepped)} utts...", flush=True)
    _, bounds_map = _train_and_align_gmm(prepped, n_em=n_em, sr=SR, hop=HOP)
    log(f"[P7.3A-Prior] GMM-HMM alignment finished in {time.time() - t1:.1f}s", flush=True)
    for rec in prepped:
        uid = rec["id"]
        n_fr = len(rec["le"])
        frame_cls = np.full(n_fr, -1, dtype=np.int32)
        for ipa, (ps, _pm, pe) in zip(rec["ipas"], bounds_map[uid]):
            sa = max(0, min(n_fr, int(ps)))
            sb = max(sa, min(n_fr, int(pe)))
            if sb > sa:
                frame_cls[sa:sb] = ipa_to_eigen_class(ipa)
        rec["frame_cls"] = frame_cls
    return prepped


def fit_eigenvtract_prior_from_features(
    speaker_class_cep64: np.ndarray,
    speaker_class_lsf48: np.ndarray,
    speaker_class_counts: np.ndarray,
    class_feat_mu: np.ndarray,
    class_feat_var: np.ndarray,
    *,
    speaker_ids: Sequence[str],
    class_counts_total: np.ndarray | None = None,
    n_components: int = 24,
) -> dict[str, Any]:
    """Fit pure linear-algebra Eigen-Vocal-Tract PCA + MAP ridge prior from `(S, K, D)` class templates."""
    cep = np.asarray(speaker_class_cep64, dtype=np.float64)
    lsf = np.asarray(speaker_class_lsf48, dtype=np.float64)
    cnt = np.asarray(speaker_class_counts, dtype=np.float64)
    n_spk, k_cls, d_cep = cep.shape
    d_lsf = int(lsf.shape[2])
    if cep.shape[:2] != lsf.shape[:2] or cnt.shape != (n_spk, k_cls):
        raise ValueError("Mismatched shapes in fit_eigenvtract_prior_from_features")
    if k_cls != N_EIGEN_CLASSES or d_cep != CEP_DIM or d_lsf != LSF_DIM:
        raise ValueError(f"Expected K={N_EIGEN_CLASSES}, cep={CEP_DIM}, lsf={LSF_DIM}; got K={k_cls}, cep={d_cep}, lsf={d_lsf}")

    raw_mat = np.concatenate([cep, lsf], axis=2)  # (S, K, 111)
    obs = cnt >= 2.0

    # Weighted class mean initialization + 3-pass iterative SVD completion for any sparse/missing cells
    w_norm = np.where(obs, np.sqrt(np.maximum(cnt, 0.0)), 0.0)
    mu_init = np.zeros((k_cls, FEAT_DIM), dtype=np.float64)
    for k in range(k_cls):
        wk = w_norm[:, k]
        if float(np.sum(wk)) > 1e-6:
            mu_init[k] = np.sum(wk[:, None] * raw_mat[:, k, :], axis=0) / np.sum(wk)
        else:
            mu_init[k] = np.mean(raw_mat[:, k, :], axis=0)

    comp = np.where(obs[:, :, None], raw_mat, mu_init[None, :, :])
    r_eff = max(1, min(int(n_components), n_spk - 1, k_cls * FEAT_DIM))

    # Block balance between cep64 and lsf48 so PCA represents both smoothly
    cep_rms = max(float(np.sqrt(np.mean(np.var(comp[:, :, :CEP_DIM], axis=0)))), 1e-3)
    lsf_rms = max(float(np.sqrt(np.mean(np.var(comp[:, :, CEP_DIM:], axis=0)))), 1e-3)
    feat_scale = np.concatenate(
        [np.full(CEP_DIM, cep_rms, dtype=np.float64), np.full(LSF_DIM, lsf_rms, dtype=np.float64)]
    )

    for _ in range(3):
        mu_cur = np.mean(comp, axis=0)
        centered = ((comp - mu_cur[None, :, :]) / feat_scale[None, None, :]).reshape(n_spk, k_cls * FEAT_DIM)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        u_tmp = vt[:r_eff]
        recon = (centered @ u_tmp.T) @ u_tmp
        comp_new = mu_cur[None, :, :] + (recon.reshape(n_spk, k_cls, FEAT_DIM) * feat_scale[None, None, :])
        comp = np.where(obs[:, :, None], raw_mat, comp_new)

    mu_0 = np.mean(comp, axis=0)  # (K, 111)
    centered_final = ((comp - mu_0[None, :, :]) / feat_scale[None, None, :]).reshape(n_spk, k_cls * FEAT_DIM)
    _, s_vals, vt_final = np.linalg.svd(centered_final, full_matrices=False)
    eig_vars_all = (s_vals ** 2) / max(1, n_spk - 1)
    u_scaled = vt_final[:r_eff].reshape(r_eff, k_cls, FEAT_DIM)
    # Store unscaled basis U_basis[r, k, d] so y[k] = mu_0[k] + sum_r z_r * U_basis[r, k]
    u_basis = u_scaled * feat_scale[None, None, :]
    eig_var = np.maximum(eig_vars_all[:r_eff], 1e-6)

    if class_counts_total is None:
        class_counts_total = np.sum(cnt, axis=0)
    tot = np.maximum(np.asarray(class_counts_total, dtype=np.float64), 1.0)
    class_log_prior = np.log(tot / np.sum(tot))

    spk_arr = np.asarray([str(s) for s in speaker_ids], dtype="<U32")
    h = hashlib.sha256()
    h.update(mu_0.astype(np.float32).tobytes())
    h.update(u_basis.astype(np.float32).tobytes())
    prior_hash = h.hexdigest()[:16]

    return {
        "schema": "zh-p7-eigenvtract-prior-v1",
        "prior_hash": prior_hash,
        "runtime_neural_weights_mb": 0.0,
        "n_speakers": int(n_spk),
        "n_classes": int(k_cls),
        "n_components": int(r_eff),
        "cep_dim": int(CEP_DIM),
        "lsf_dim": int(LSF_DIM),
        "class_names": np.asarray(EIGEN_PHONE_CLASSES, dtype="<U32"),
        "speaker_ids": spk_arr,
        "mu_0": mu_0.astype(np.float64),
        "u_basis": u_basis.astype(np.float64),
        "eig_var": eig_var.astype(np.float64),
        "cep_scale": float(cep_rms),
        "lsf_scale": float(lsf_rms),
        "class_feat_mu": np.asarray(class_feat_mu, dtype=np.float64),
        "class_feat_var": np.maximum(np.asarray(class_feat_var, dtype=np.float64), 0.05),
        "class_log_prior": class_log_prior.astype(np.float64),
        "speaker_obs_counts": cnt.astype(np.float64),
    }


def save_eigenvtract_prior(prior: dict[str, Any], path: Path | str = DEFAULT_PRIOR_PATH) -> Path:
    """Save Eigen-Vocal-Tract prior to `.npz` strictly with `allow_pickle=False`."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p,
        schema=np.asarray([str(prior["schema"])], dtype="<U32"),
        prior_hash=np.asarray([str(prior["prior_hash"])], dtype="<U16"),
        class_names=np.asarray(prior["class_names"], dtype="<U32"),
        speaker_ids=np.asarray(prior["speaker_ids"], dtype="<U32"),
        mu_0=np.asarray(prior["mu_0"], dtype=np.float32),
        u_basis=np.asarray(prior["u_basis"], dtype=np.float32),
        eig_var=np.asarray(prior["eig_var"], dtype=np.float32),
        cep_scale=np.asarray([float(prior["cep_scale"])], dtype=np.float32),
        lsf_scale=np.asarray([float(prior["lsf_scale"])], dtype=np.float32),
        class_feat_mu=np.asarray(prior["class_feat_mu"], dtype=np.float32),
        class_feat_var=np.asarray(prior["class_feat_var"], dtype=np.float32),
        class_log_prior=np.asarray(prior["class_log_prior"], dtype=np.float32),
        speaker_obs_counts=np.asarray(prior["speaker_obs_counts"], dtype=np.float32),
    )
    return out_p


def load_eigenvtract_prior(path: Path | str = DEFAULT_PRIOR_PATH) -> dict[str, Any]:
    """Load Eigen-Vocal-Tract prior `.npz` strictly with `allow_pickle=False`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing Eigen-Vocal-Tract prior: {p}")
    with np.load(p, allow_pickle=False) as d:
        mu_0 = np.asarray(d["mu_0"], dtype=np.float64)
        u_basis = np.asarray(d["u_basis"], dtype=np.float64)
        eig_var = np.asarray(d["eig_var"], dtype=np.float64)
        cep_scale = float(np.asarray(d["cep_scale"]).ravel()[0])
        lsf_scale = float(np.asarray(d["lsf_scale"]).ravel()[0])
        class_feat_mu = np.asarray(d["class_feat_mu"], dtype=np.float64)
        class_feat_var = np.asarray(d["class_feat_var"], dtype=np.float64)
        class_log_prior = np.asarray(d["class_log_prior"], dtype=np.float64)
        speaker_obs_counts = np.asarray(d["speaker_obs_counts"], dtype=np.float64)
        class_names = tuple(str(x) for x in d["class_names"].tolist())
        speaker_ids = tuple(str(x) for x in d["speaker_ids"].tolist())
        schema = str(np.asarray(d["schema"]).ravel()[0])
        prior_hash = str(np.asarray(d["prior_hash"]).ravel()[0])

    for arr in (mu_0, u_basis, eig_var, class_feat_mu, class_feat_var, class_log_prior):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values found in Eigen-Vocal-Tract prior {p}")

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
        "speaker_obs_counts": speaker_obs_counts,
    }


def build_and_save_eigenvtract_prior(
    out_path: Path = DEFAULT_PRIOR_PATH,
    *,
    aishell3_dir: Path = AISHELL3_SUBSET_DIR,
    n_components: int = 24,
    n_em: int = 3,
    log=print,
) -> dict[str, Any]:
    """Assemble zero-leakage speakers, align via GMM-HMM, fit linear Eigen-Vocal-Tract prior, and save `.npz`."""
    records, pool_meta = load_zero_leakage_training_pool(aishell3_dir=aishell3_dir)
    if pool_meta["n_speakers"] < 2:
        raise RuntimeError(f"Insufficient training speakers: {pool_meta['n_speakers']}")
    log(
        f"[P7.3A-Prior] Aligning {pool_meta['n_utterances']} utterances across "
        f"{pool_meta['n_speakers']} speakers ({pool_meta['n_aishell3_speakers']} AISHELL-3)...",
        flush=True,
    )
    aligned = _align_training_records_gmm(records, n_em=n_em, log=log)

    by_spk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in aligned:
        by_spk[rec["speaker"]].append(rec)

    spks = sorted(by_spk.keys())
    n_spk = len(spks)
    spk_cep = np.zeros((n_spk, N_EIGEN_CLASSES, CEP_DIM), dtype=np.float64)
    spk_lsf = np.zeros((n_spk, N_EIGEN_CLASSES, LSF_DIM), dtype=np.float64)
    spk_cnt = np.zeros((n_spk, N_EIGEN_CLASSES), dtype=np.float64)
    feat_by_cls: list[list[np.ndarray]] = [[] for _ in range(N_EIGEN_CLASSES)]

    for si, spk in enumerate(spks):
        envs_all, cls_all, f0s_all = [], [], []
        for rec in by_spk[spk]:
            vm = np.asarray(rec["v"], dtype=bool) & (np.asarray(rec["f0"], dtype=np.float64) > 40.0) & (rec["frame_cls"] >= 0)
            if not np.any(vm):
                continue
            envs_all.append(normalize_env_shared_band(rec["le"][vm], _FREQS))
            cls_all.append(rec["frame_cls"][vm])
            f0s_all.append(np.asarray(rec["f0"][vm], dtype=np.float64))
        if not envs_all:
            continue
        env_s = np.vstack(envs_all)
        cls_s = np.concatenate(cls_all)
        f0_s = np.concatenate(f0s_all)

        f14 = extract_trueharm_f14_hz(env_s, float(np.median(f0_s)))
        f1, f2, f3 = (float(f14[0]), float(f14[1]), float(f14[2])) if len(f14) >= 3 else (480.0, 1700.0, 2800.0)
        ac_feat = extract_acoustic_bucket_features(env_s, f1, f2, f3)

        cep_s = log_env_to_cep(env_s, n_cep=N_CEP_EIGEN)[:, 1:N_CEP_EIGEN]
        a_s, _ = env_to_lpc(env_s, order=LPC_ORDER, n_fft=N_FFT)
        lsf_s = lpc_to_lsf_fast(a_s, grid_n=GRID_N)

        for k in range(N_EIGEN_CLASSES):
            mk = cls_s == k
            n_k = int(np.count_nonzero(mk))
            spk_cnt[si, k] = float(n_k)
            if n_k > 0:
                spk_cep[si, k] = np.mean(cep_s[mk], axis=0)
                spk_lsf[si, k] = np.mean(lsf_s[mk], axis=0)
                feat_by_cls[k].append(ac_feat[mk])

    class_feat_mu = np.zeros((N_EIGEN_CLASSES, N_ACOUSTIC_DIMS), dtype=np.float64)
    class_feat_var = np.ones((N_EIGEN_CLASSES, N_ACOUSTIC_DIMS), dtype=np.float64)
    for k in range(N_EIGEN_CLASSES):
        if feat_by_cls[k]:
            mat = np.vstack(feat_by_cls[k])
            class_feat_mu[k] = np.mean(mat, axis=0)
            if len(mat) >= 2:
                class_feat_var[k] = np.maximum(np.var(mat, axis=0, ddof=1), 0.12)

    prior = fit_eigenvtract_prior_from_features(
        spk_cep,
        spk_lsf,
        spk_cnt,
        class_feat_mu,
        class_feat_var,
        speaker_ids=spks,
        n_components=n_components,
    )
    saved_p = save_eigenvtract_prior(prior, out_path)
    sz_mb = saved_p.stat().st_size / (1024.0 * 1024.0)
    log(
        f"[P7.3A-Prior] Saved {saved_p} ({sz_mb:.3f} MB, speakers={prior['n_speakers']}, "
        f"R={prior['n_components']}, K={prior['n_classes']}, allow_pickle=False)",
        flush=True,
    )
    return load_eigenvtract_prior(saved_p)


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
    """Solve closed-form MAP ridge least-squares for Eigen-Vocal-Tract coords & all K classes."""
    mu_0 = np.asarray(prior["mu_0"], dtype=np.float64)       # (K, 111)
    u_basis = np.asarray(prior["u_basis"], dtype=np.float64) # (R, K, 111)
    eig_var = np.asarray(prior["eig_var"], dtype=np.float64) # (R,)
    cep_sc = max(float(prior["cep_scale"]), 1e-3)
    lsf_sc = max(float(prior["lsf_scale"]), 1e-3)

    r_dim, k_cls, d_tot = u_basis.shape
    obs_full = np.concatenate([obs_cep, obs_lsf], axis=1)  # (K, 111)
    w_cls = np.where(obs_counts > 1e-6, obs_counts / (obs_counts + float(obs_tau)), 0.0)

    scale_vec = np.concatenate([np.full(CEP_DIM, 1.0 / cep_sc), np.full(LSF_DIM, 1.0 / lsf_sc)])

    # Normal equation (A^T W A + lam * diag(1/eig_var)) z = A^T W (obs - mu_0)
    ata = np.diag(float(ridge_lam) / np.maximum(eig_var, 1e-6))
    atb = np.zeros(r_dim, dtype=np.float64)
    for k in range(k_cls):
        wk = float(w_cls[k])
        if wk <= 1e-8:
            continue
        uk = u_basis[:, k, :] * scale_vec[None, :]  # (R, 111)
        rk = (obs_full[k] - mu_0[k]) * scale_vec    # (111,)
        ata += wk * (uk @ uk.T)
        atb += wk * (uk @ rk)

    z_star = np.linalg.solve(ata, atb)
    prior_pred = mu_0 + np.einsum("r,rkd->kd", z_star, u_basis)  # (K, 111)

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


def _desc3(m_sub: np.ndarray) -> np.ndarray:
    """Compute a 3-point onset/mid/offset summary descriptor `(3*D,)` for a `(L, D)` segment."""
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
    """Resample `(L, ...)` array along time to `target_len` frames via linear interpolation."""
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
    wavs: list[np.ndarray],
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
                    uv_traj_segs.append({
                        "env": es,
                        "mel12": log_env_to_mel_dct(es, n_dim=48, sr=SR)[:, 1:13],
                        "cent": _uv_centroid_hz(es),
                    })
                    if s_i > 0 and vm[s_i - 1]:
                        edge_uv_envs.append(es[: min(4, len(es))])

    if not envs_runs:
        raise RuntimeError("Enrollment audio has no voiced runs >= 3 frames")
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
        edge_uv_mean = (
            np.mean(uv_env_pool, axis=0) if len(uv_env_pool) > 0 else np.mean(env, axis=0)
        )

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


def _extract_voiced_and_uv_pool_arrays(
    wavs: list[np.ndarray],
    *,
    max_frames: int = 3500,
    max_uv_frames: int = 2500,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pools = _extract_target_pools_full(wavs, max_frames=max_frames, max_uv_frames=max_uv_frames)
    return (
        pools["env"],
        pools["bap_pool"],
        pools["bap_pool_full"],
        pools["next_idx"],
        pools["uv_env_pool"],
    )


def _extract_voiced_pool_arrays(
    wavs: list[np.ndarray],
    *,
    max_frames: int = 3500,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    env, bap_pool, _, next_idx, _ = _extract_voiced_and_uv_pool_arrays(wavs, max_frames=max_frames, max_uv_frames=0)
    return env, bap_pool, next_idx


def enroll_speaker_eigenvtract(
    wavs: list[np.ndarray],
    tgt_prof: VoiceCloneProfile,
    prior: dict[str, Any],
    *,
    max_frames: int = 3500,
    max_uv_frames: int = 2500,
    ridge_lam: float = 0.35,
    shrink_tau: float = 12.0,
) -> dict[str, Any]:
    """Enroll target speaker by bucketing voiced frames and solving Eigen-Vocal-Tract ridge LS for all K classes."""
    pools = _extract_target_pools_full(wavs, max_frames=max_frames, max_uv_frames=max_uv_frames)
    env = pools["env"]
    bap_pool = pools["bap_pool"]
    bap_pool_full = pools["bap_pool_full"]
    next_idx = pools["next_idx"]
    uv_env_pool = pools["uv_env_pool"]
    hard_cls, post_w = classify_frames_acoustic(env, tgt_prof, prior)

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
        prior,
        ridge_lam=ridge_lam,
        shrink_tau=shrink_tau,
    )

    return {
        "prof": tgt_prof,
        "prior": prior,
        "prior_hash": prior.get("prior_hash", ""),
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
        **solved,
    }


def _get_warped_source_templates(
    src_stats: dict[str, Any],
    tgt_model: dict[str, Any],
    prior: dict[str, Any],
    knots_3f: tuple[np.ndarray, np.ndarray] | None,
    alpha_raw: float,
    strength: float,
) -> dict[str, Any]:
    """Compute (and cache) Eigen-Vocal-Tract templates + Monge-OT operators for the warped source speaker."""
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
    solved = _solve_eigenvtract_templates(w_norm.T @ cep64, w_norm.T @ lsf48, eff_cnt, prior, ridge_lam=0.35, shrink_tau=12.0)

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


EIGEN_PRESETS: tuple[str, ...] = (
    "default",
    "bandsplit_crisp",
    "bandsplit_hi",
    "natural_smooth",
    "natural_smooth_aw",
    "manifold_balanced",
    "manifold_hi",
    "clean_traj",
    "manifold_traj",
)

_BANDSPLIT_CFG: dict[str, dict[str, float]] = {
    "default": {
        "w_lsf_lo": 0.58,
        "w_lsf_hi": 0.58,
        "w_res_lo": 0.52,
        "w_res_hi": 0.52,
        "gap_sh": 0.78,
        "anat_hi_w": 0.0,
        "cep_contrast_w": 0.0,
        "cep_contrast_cap": 1.0,
        "jump_smooth_lo": 0.0,
        "tilt_anchor_3b": 0.0,
        "aw_energy_norm": 0.0,
        "env_w_lo": 0.0,
        "env_w_hi": 0.0,
        "env_f_lo": 1050.0,
        "env_f_hi": 1800.0,
        "uv_alpha": 0.0,
        "uv_ltas_3b": 0.0,
        "bap_w": 0.0,
        "delta_sigma": 0.0,
    },
    "bandsplit_crisp": {
        "w_lsf_lo": 0.35,
        "w_lsf_hi": 0.86,
        "w_res_lo": 0.28,
        "w_res_hi": 0.80,
        "gap_sh": 0.82,
        "anat_hi_w": 0.10,
        "cep_contrast_w": 0.16,
        "cep_contrast_cap": 1.18,
        "jump_smooth_lo": 1.0,
        "tilt_anchor_3b": 0.0,
        "aw_energy_norm": 0.0,
        "env_w_lo": 0.0,
        "env_w_hi": 0.0,
        "env_f_lo": 1050.0,
        "env_f_hi": 1800.0,
        "uv_alpha": 0.0,
        "uv_ltas_3b": 0.0,
        "bap_w": 0.0,
        "delta_sigma": 0.0,
    },
    "bandsplit_hi": {
        "w_lsf_lo": 0.44,
        "w_lsf_hi": 0.94,
        "w_res_lo": 0.36,
        "w_res_hi": 0.90,
        "gap_sh": 0.88,
        "anat_hi_w": 0.14,
        "cep_contrast_w": 0.22,
        "cep_contrast_cap": 1.22,
        "jump_smooth_lo": 1.0,
        "tilt_anchor_3b": 0.0,
        "aw_energy_norm": 0.0,
        "env_w_lo": 0.0,
        "env_w_hi": 0.0,
        "env_f_lo": 1050.0,
        "env_f_hi": 1800.0,
        "uv_alpha": 0.0,
        "uv_ltas_3b": 0.0,
        "bap_w": 0.0,
        "delta_sigma": 0.0,
    },
    "natural_smooth": {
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
        "aw_energy_norm": 0.0,
        "env_w_lo": 0.0,
        "env_w_hi": 0.0,
        "env_f_lo": 1050.0,
        "env_f_hi": 1800.0,
        "uv_alpha": 0.0,
        "uv_ltas_3b": 0.0,
        "bap_w": 0.0,
        "delta_sigma": 0.0,
    },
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
    "manifold_balanced": {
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
        "env_w_hi": 0.88,
        "env_f_lo": 1050.0,
        "env_f_hi": 1800.0,
        "uv_alpha": 0.55,
        "uv_ltas_3b": 0.0,
        "bap_w": 0.0,
        "delta_sigma": 2.0,
    },
    "manifold_hi": {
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
        "env_w_lo": 0.08,
        "env_w_hi": 0.94,
        "env_f_lo": 1000.0,
        "env_f_hi": 1700.0,
        "uv_alpha": 0.68,
        "uv_ltas_3b": 0.0,
        "bap_w": 0.0,
        "delta_sigma": 2.0,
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

_ANAT_HI_TAPER = (
    np.clip((_FREQS - 2000.0) / 600.0, 0.0, 1.0)
    * np.where(_FREQS > 8200.0, np.clip(1.0 - (_FREQS - 8200.0) / 1600.0, 0.0, 1.0), 1.0)
)


def _piecewise_cosine_curve(freqs: np.ndarray, knots_hz: np.ndarray, knot_vals: np.ndarray) -> np.ndarray:
    """Evaluate a C1-smooth piecewise-cosine curve across monotonic frequency knots."""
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
    """Anchor 3-band `[100-1200, 1200-2800, 2800-7500] Hz` spectral tilt onto `tgt_env_mean` smoothly."""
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
    """Compute `(w_lsf[n_lsf], w_res[n_bins], cfg)` for Phase 3.5 band-split spectral transfer."""
    if preset not in _BANDSPLIT_CFG:
        raise ValueError(f"Unknown Eigen-Vocal-Tract preset {preset!r}; expected one of {EIGEN_PRESETS}")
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
    preset: str = "default",
) -> tuple[np.ndarray, np.ndarray]:
    """Core Eigen-Vocal-Tract conversion returning `(ctrl_out, idx_sel)`."""
    if preset not in _BANDSPLIT_CFG:
        raise ValueError(f"Unknown Eigen-Vocal-Tract preset {preset!r}; expected one of {EIGEN_PRESETS}")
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

    # 1. Map ctrl synthesis domain -> true-harmonic re_an domain & apply VTLN
    x_re = normalize_env_shared_band(arr, _FREQS) - h_voc[None, :]
    s_w = normalize_env_shared_band(_warp_with_spec(x_re, knots_3f=knots_3f, alpha_raw=alpha_raw, strength=s), _FREQS)

    # 2. Source Eigen-Vocal-Tract templates & cached Monge-OT operators in warped domain
    src_tpl = _get_warped_source_templates(src_stats, tgt_model, prior, knots_3f, alpha_raw, s)

    # 3. Align voiced frames via synthesis PhoneEvents (with acoustic fallback for uncovered frames)
    vm = np.asarray(v_mask, dtype=bool)
    fb_cls, fb_post = classify_frames_acoustic(s_w, src_tpl["warped_prof"], prior)
    if events and len(vm) > 0 and int(np.count_nonzero(vm)) == len(arr):
        fb_full = np.full(len(vm), 4, dtype=np.int32)
        fb_full[vm] = fb_cls
        hard_full, soft_full = align_events_to_buckets(events, len(vm), fallback_classes=fb_full)
        hard_q, soft_w = hard_full[vm], soft_full[vm]
    elif events and len(vm) == len(arr):
        hard_q, soft_w = align_events_to_buckets(events, len(arr), fallback_classes=fb_cls)
    else:
        hard_q, soft_w = fb_cls, fb_post

    # 4. Full global LTAS64 anchor + within-speaker phone-conditioned Eigen-Vocal-Tract cep64 deviation + fine OT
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

    # 5. LPC-48 Monge-OT + Phone-Bucket-Masked Viterbi Pool Transfer + Eigen-Vocal-Tract Unseen Fallback
    a_q, g_q = env_to_lpc(s_cond, order=LPC_ORDER, n_fft=N_FFT)
    lsf_q = lpc_to_lsf_fast(a_q, grid_n=GRID_N)
    res_q = s_cond - lpc_to_log_env(a_q, g_q, n_fft=N_FFT)

    lsf_ot = enforce_lsf_spacing(np.sort(apply_monge_ot(lsf_q, *src_tpl["ot_lsf"], blend=0.72 * s), axis=1), min_sep=0.007)
    tgt_rel_lsf = tgt_model["class_lsf48"] - tgt_model["global_lsf48_mean"][None, :]
    src_rel_lsf = src_tpl["class_lsf48"] - src_tpl["global_lsf48_mean"][None, :]
    delta_rel_lsf = np.clip(tgt_rel_lsf - src_rel_lsf, -0.14, 0.14)
    lsf_prior = enforce_lsf_spacing(np.sort(lsf_ot + (0.60 * s) * (soft_w @ delta_rel_lsf), axis=1), min_sep=0.007)

    # Stage 1: Phone-conditioned Viterbi selection (lsf+mel14) for crisp F1/F2 vowel trajectories
    a_swq, _ = env_to_lpc(s_w, order=LPC_ORDER, n_fft=N_FFT)
    lsf_swq = lpc_to_lsf_fast(a_swq, grid_n=GRID_N)
    mel_swq = log_env_to_mel_dct(s_w, n_dim=48, sr=SR)[:, 1:15]
    k_lf = int(tgt_model["k_lf"])
    q_f_raw = np.hstack([lsf_swq[:, :k_lf] / tgt_model["tgt_lsf_sd"][None, :], (mel_swq / tgt_model["tgt_mel_sd"][None, :]) * 0.65])
    q_f_spec = apply_monge_ot(q_f_raw, *src_tpl["ot_feat_vit"], blend=min(1.0, s))
    pool_f = tgt_model["pool_f_spec"]

    pool_fn2 = np.sum(pool_f * pool_f, axis=1)
    d2_spec = np.maximum(np.sum(q_f_spec * q_f_spec, axis=1, keepdims=True) + pool_fn2[None, :] - 2.0 * (q_f_spec @ pool_f.T), 0.0)
    # Normalized phone-bucket affinity mask: strongly penalize cross-phoneme pool frames (prevents blurring!)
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

    # Protect F1/F2 vowel trajectories from non-contiguous pool jump glitches in band-split presets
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

    # Stage 2 (manifold_*): smooth-delta high-band manifold polish preserving crisp Stage-1 F1/F2 trajectories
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

    # Light high-frequency fixed anatomical polish (2.2-8.5 kHz) + bounded c6..28 temporal contrast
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

    # 6. Exact H_voc re-insertion & per-frame power preservation
    ctrl_out = y_re + h_voc[None, :]
    post_pwr = (
        np.sum(np.exp(2.0 * ctrl_out) * _AW2[None, :], axis=1)
        if aw_norm
        else np.sum(np.exp(2.0 * ctrl_out), axis=1)
    )
    ctrl_out = ctrl_out + (0.5 * np.log(np.maximum(pre_pwr, 1e-18) / np.maximum(post_pwr, 1e-18)))[:, None]
    return np.clip(np.nan_to_num(ctrl_out, nan=0.0, posinf=5.0, neginf=-16.0), -16.0, 5.0), idx_sel


def apply_eigenvtract_spectral(
    raw_v_env: np.ndarray,
    events: Sequence[Any],
    v_mask: np.ndarray,
    src_stats: dict[str, Any],
    tgt_model: dict[str, Any],
    *,
    strength: float = 0.90,
    preset: str = "default",
) -> np.ndarray:
    """Apply exact `H_voc`-cancelled phone-bucket conditioned Eigen-Vocal-Tract spectral conversion."""
    out, _ = _apply_eigenvtract_spectral_core(
        raw_v_env,
        events,
        v_mask,
        src_stats,
        tgt_model,
        strength=strength,
        preset=preset,
    )
    return out


def _select_active_unvoiced_mask(arr: np.ndarray, events: Sequence[Any], v_mask: np.ndarray) -> np.ndarray:
    """Return boolean mask of active non-pause unvoiced frames above silence threshold."""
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


def apply_eigenvtract_unvoiced(
    raw_ctrl_env: np.ndarray,
    events: Sequence[Any],
    v_mask: np.ndarray,
    tgt_model: dict[str, Any],
    *,
    strength: float = 0.90,
    uv_alpha: float = 0.80,
) -> np.ndarray:
    """Apply centroid-conditioned unvoiced spectral manifold conversion leaving pauses & silences untouched."""
    arr = np.asarray(raw_ctrl_env, dtype=np.float64).copy()
    s = float(np.clip(strength, 0.0, 1.0))
    alpha = float(np.clip(float(uv_alpha) * s, 0.0, 1.0))
    uv_pool = tgt_model.get("uv_env_pool")
    if len(arr) == 0 or alpha <= 1e-4 or uv_pool is None or len(uv_pool) == 0:
        return arr

    active_uv = _select_active_unvoiced_mask(arr, events, v_mask)
    if not np.any(active_uv):
        return arr

    q_raw = arr[active_uv]
    pre_pwr = np.sum(np.exp(2.0 * q_raw) * _AW2[None, :], axis=1)
    q_norm = normalize_env_shared_band(q_raw, _FREQS)

    uv_mel16 = np.asarray(tgt_model["uv_mel16"], dtype=np.float64)
    uv_mu = np.asarray(tgt_model["uv_mel16_mu"], dtype=np.float64)
    uv_sd = np.maximum(np.asarray(tgt_model["uv_mel16_sd"], dtype=np.float64), 0.05)
    t_cent = np.asarray(tgt_model["uv_centroid_hz"], dtype=np.float64)

    q_mel16 = log_env_to_mel_dct(q_norm, n_dim=48, sr=SR)[:, 1:17]
    q_z = (q_mel16 - uv_mu[None, :]) / uv_sd[None, :]
    t_z = (uv_mel16 - uv_mu[None, :]) / uv_sd[None, :]
    d2_mel = np.maximum(
        np.sum(q_z * q_z, axis=1, keepdims=True) + np.sum(t_z * t_z, axis=1)[None, :] - 2.0 * (q_z @ t_z.T),
        0.0,
    )
    q_cent = _uv_centroid_hz(q_norm)
    d2_cent = ((q_cent[:, None] - t_cent[None, :]) / 800.0) ** 2 * 6.0
    uv_idx = np.argmin(d2_mel + d2_cent, axis=1)

    delta_uv = np.asarray(uv_pool, dtype=np.float64)[uv_idx] - q_norm
    delta_uv_sm = delta_uv.copy()
    dv_uv = np.diff(np.pad(active_uv.astype(np.int8), (1, 1)))
    pos_uv = 0
    for s_i, e_i in zip(np.where(dv_uv == 1)[0], np.where(dv_uv == -1)[0]):
        sl = int(e_i - s_i)
        if sl >= 3:
            delta_uv_sm[pos_uv : pos_uv + sl] = gaussian_filter1d(
                delta_uv[pos_uv : pos_uv + sl], sigma=1.2, axis=0, mode="nearest"
            )
        pos_uv += sl

    uv_blend = q_norm + alpha * delta_uv_sm
    post_pwr = np.sum(np.exp(2.0 * uv_blend) * _AW2[None, :], axis=1)
    uv_out = uv_blend + (0.5 * np.log(np.maximum(pre_pwr, 1e-18) / np.maximum(post_pwr, 1e-18)))[:, None]
    arr[active_uv] = np.clip(np.nan_to_num(uv_out, nan=0.0, posinf=5.0, neginf=-16.0), -16.0, 5.0)
    return arr


def apply_eigenvtract_unvoiced_ltas3b(
    raw_ctrl_env: np.ndarray,
    events: Sequence[Any],
    v_mask: np.ndarray,
    tgt_model: dict[str, Any],
    *,
    strength: float = 0.90,
    uv_ltas_w: float = 0.75,
) -> np.ndarray:
    """Apply smooth 3-centroid-bin unvoiced LTAS shift with `_AW2` power norm, leaving pauses/silences untouched."""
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


_SIBILANT_IPAS: frozenset[str] = frozenset({"s", "ʂ", "ɕ", "ts", "tʂ", "tɕ", "tsʰ", "tʂʰ", "tɕʰ"})


def apply_eigenvtract_unvoiced_traj(
    raw_ctrl_env: np.ndarray,
    events: Sequence[Any],
    v_mask: np.ndarray,
    tgt_model: dict[str, Any],
    *,
    strength: float = 0.90,
    uv_alpha: float = 0.90,
) -> np.ndarray:
    """Apply smooth 3-bin LTAS shift + non-sibilant pool-richness-gated unvoiced trajectory overlay with `_AW2` power norm."""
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
    """Restore upward-only `cep[1:24]` temporal contrast in re-analyzed domain with `_AW2` power norm."""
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
    """Transfer dynamic high-band `bap[vm, 1:]` from nearest target frames while keeping `bap[:, 0]` invariant."""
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
    ctrl: Any,
    tgt_model: dict[str, Any],
    *,
    strength: float = 0.90,
    f0_std_w: float = 0.70,
    devoice_tail: float = 0.22,
) -> None:
    """Align voiced F0 dynamic range (median-preserving) and de-voice trailing low-energy frames when duty-cycle excess >= 0.08."""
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


class _P73AEigenPatch:
    """Reusable context manager hooking `apply_xling_clone_to_control` with Eigen-Vocal-Tract spectral conversion."""

    def __init__(
        self,
        src_stats: dict[str, Any],
        tgt_model: dict[str, Any],
        *,
        strength_override: float | None = None,
        blend_bap: bool = True,
        preset: str = "default",
    ) -> None:
        if preset not in _BANDSPLIT_CFG:
            raise ValueError(f"Unknown Eigen-Vocal-Tract preset {preset!r}; expected one of {EIGEN_PRESETS}")
        self.src_stats = src_stats
        self.tgt_model = tgt_model
        self.strength_override = strength_override
        self.blend_bap = bool(blend_bap)
        self.preset = str(preset)
        self._patcher: Any = None

    def __enter__(self) -> Any:
        from exp_20_pybot_larynx.clone import xling_profile as _xp

        real_fn = _xp.apply_xling_clone_to_control
        src_stats = self.src_stats
        tgt_model = self.tgt_model
        s_ov = self.strength_override
        blend_bap = self.blend_bap
        preset = self.preset

        def _wrapped(ctrl: Any, *args: Any, **kwargs: Any):
            events = args[0] if len(args) >= 1 else kwargs.get("events", ())
            raw_env = np.asarray(ctrl.log_env, dtype=np.float64).copy()
            raw_tilt = (
                None
                if getattr(ctrl, "glottal_tilt_db_per_oct", None) is None
                else np.asarray(ctrl.glottal_tilt_db_per_oct, dtype=np.float64).copy()
            )
            v_mask = np.asarray(ctrl.voiced, dtype=bool) & (np.asarray(ctrl.f0_hz, dtype=np.float64) > 40.0)
            strength = float(s_ov if s_ov is not None else kwargs.get("strength", 0.90))
            clone_f0 = bool(kwargs.get("clone_f0", True))

            rt_kw = dict(kwargs)
            rt_kw["quality_tier"] = "realtime"
            out_ctrl, eff_ph, clone_meta = real_fn(ctrl, *args, **rt_kw)

            if clone_f0 and strength > 1e-4:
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
                        tgt_model,
                        strength=strength,
                        preset=preset,
                    )
                    if is_traj and float(bcfg_p.get("cep_std_w", 0.0)) > 1e-4:
                        new_v_env = apply_voiced_cep_std_restore(
                            new_v_env,
                            np.asarray(src_stats["h_voc"], dtype=np.float64),
                            tgt_model,
                            strength=strength,
                            cep_std_w=float(bcfg_p["cep_std_w"]),
                        )
                    out_ctrl.log_env[v_mask] = new_v_env
                    if raw_tilt is not None:
                        if is_smooth_family:
                            s_eff = float(np.clip(strength, 0.0, 1.0))
                            centered_tilt = raw_tilt[v_mask] - float(np.mean(raw_tilt[v_mask]))
                            adj_tilt = raw_tilt.copy()
                            adj_tilt[v_mask] = (1.0 - s_eff) * raw_tilt[v_mask] + s_eff * centered_tilt
                            out_ctrl.glottal_tilt_db_per_oct = adj_tilt
                        else:
                            out_ctrl.glottal_tilt_db_per_oct = raw_tilt
                    if is_traj and float(bcfg_p.get("bap_hi_w", 0.0)) > 1e-4:
                        if blend_bap:
                            out_ctrl.bap = apply_voiced_bap_hi_transfer(
                                out_ctrl.bap,
                                out_ctrl.log_env[v_mask],
                                v_mask,
                                np.asarray(src_stats["h_voc"], dtype=np.float64),
                                tgt_model,
                                strength=strength,
                                bap_w=float(bcfg_p["bap_hi_w"]),
                            )
                    elif is_manifold and bap_w_cfg > 0.0 and blend_bap and "bap_pool_full" in tgt_model:
                        wb = float(np.clip(bap_w_cfg * np.clip(strength, 0.0, 1.0), 0.0, 0.85))
                        out_ctrl.bap[v_mask, 1:] = np.clip(
                            (1.0 - wb) * out_ctrl.bap[v_mask, 1:] + wb * tgt_model["bap_pool_full"][idx_sel, 1:],
                            0.004,
                            0.985,
                        )
                    elif blend_bap and "class_bap_med" in tgt_model:
                        hard_e, _ = align_events_to_buckets(events, len(v_mask))
                        bap_hi = tgt_model["class_bap_med"][hard_e[v_mask], 1:]
                        wb = float(np.clip(0.55 * strength, 0.0, 0.85))
                        out_ctrl.bap[v_mask, 1:] = np.clip(
                            (1.0 - wb) * out_ctrl.bap[v_mask, 1:] + wb * bap_hi,
                            0.005,
                            0.99,
                        )
                    if is_smooth_family and float(bcfg_p.get("bap_hi_w", 0.0)) <= 1e-4:
                        tgt_f0_med = float(getattr(tgt_model["prof"], "f0_median_hz", 200.0) or 200.0)
                        if tgt_f0_med < 145.0:
                            bap_hi_scale = 1.0 - 0.18 * float(np.clip(strength, 0.0, 1.0))
                            out_ctrl.bap[v_mask, 2:] = np.clip(out_ctrl.bap[v_mask, 2:] * bap_hi_scale, 0.005, 0.99)
                if is_traj:
                    apply_micro_prosody_and_breathy_tail(
                        out_ctrl,
                        tgt_model,
                        strength=strength,
                        f0_std_w=float(bcfg_p.get("f0_std_w", 0.0)),
                        devoice_tail=float(bcfg_p.get("devoice_tail", 0.0)),
                    )
                    v_mask_eff = np.asarray(out_ctrl.voiced, dtype=bool) & (np.asarray(out_ctrl.f0_hz, dtype=np.float64) > 40.0)
                    if float(bcfg_p.get("uv_traj_alpha", 0.0)) > 1e-4:
                        out_ctrl.log_env = apply_eigenvtract_unvoiced_traj(
                            out_ctrl.log_env,
                            events,
                            v_mask_eff,
                            tgt_model,
                            strength=strength,
                            uv_alpha=float(bcfg_p["uv_traj_alpha"]),
                        )
                    elif float(bcfg_p.get("uv_ltas_3b", 0.0)) > 1e-4 and len(tgt_model.get("uv_env_pool", ())) >= 24:
                        out_ctrl.log_env = apply_eigenvtract_unvoiced_ltas3b(
                            out_ctrl.log_env,
                            events,
                            v_mask_eff,
                            tgt_model,
                            strength=strength,
                            uv_ltas_w=float(bcfg_p["uv_ltas_3b"]),
                        )
                elif preset == "natural_smooth_aw" and len(tgt_model.get("uv_env_pool", ())) >= 24:
                    out_ctrl.log_env = apply_eigenvtract_unvoiced_ltas3b(
                        out_ctrl.log_env,
                        events,
                        v_mask,
                        tgt_model,
                        strength=strength,
                        uv_ltas_w=float(_BANDSPLIT_CFG[preset]["uv_ltas_3b"]),
                    )
                elif is_manifold and len(tgt_model.get("uv_env_pool", ())) >= 24:
                    out_ctrl.log_env = apply_eigenvtract_unvoiced(
                        out_ctrl.log_env,
                        events,
                        v_mask,
                        tgt_model,
                        strength=strength,
                        uv_alpha=float(_BANDSPLIT_CFG[preset]["uv_alpha"]),
                    )
                clone_meta = {**clone_meta, "p73a_eigenvtract": True, "p73a_preset": preset}
            return out_ctrl, eff_ph, clone_meta

        self._patcher = patch.object(_xp, "apply_xling_clone_to_control", _wrapped)
        return self._patcher.__enter__()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        patcher = self._patcher
        self._patcher = None
        return patcher.__exit__(exc_type, exc, tb) if patcher is not None else False


def main() -> None:
    ap = argparse.ArgumentParser(description="Build offline Eigen-Vocal-Tract prior (.npz).")
    ap.add_argument("--out", type=Path, default=DEFAULT_PRIOR_PATH)
    ap.add_argument("--n-components", type=int, default=24)
    ap.add_argument("--n-em", type=int, default=3)
    args = ap.parse_args()
    build_and_save_eigenvtract_prior(out_path=args.out, n_components=args.n_components, n_em=args.n_em)


if __name__ == "__main__":
    main()
