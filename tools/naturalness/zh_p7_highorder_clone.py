"""Stage P7 Phase 0 & 1: High-Order (LPC-48 + cep64 + Monge-OT) Zero-ML Mandarin Cloning."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import html as html_lib
import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from exp_20_pybot_larynx import EXP_DIR, HOP, N_BINS, N_FFT, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.adapter import _warp_log_env_3formant
from exp_20_pybot_larynx.clone.lsf_ops import (
    enforce_lsf_spacing,
    env_to_lpc,
    lpc_to_log_env,
    lpc_to_lsf_fast,
    lsf_to_lpc_batch,
)
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    extract_clone_profile,
    extract_clone_profile_from_wavs,
    log_env_to_mel_dct,
    normalize_env_shared_band,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine

from .en_nat_p4_welt_demo import STORY_PAIRS, _build_welt_ref_preview, _concat_with_pauses, _synth_paras
from .en_nat_step2_clone_ab import _band_stats_wav, _l2_norm, _to_16k
from .en_nat_step3_diag import _synth_s13
from .invisible_gf_zh_demo import _build_sparkle_ref_preview
from .m14_probe import equalized_wavs
from .m15_lj_data import read_json, write_json
from .zh_nat_p6_bank import (
    OUT_ROOT as P6_OUT_ROOT,
    _audio_data_uri,
    _bank_patches,
    _human_ref_acoustic_stats,
    _materialize_baseline_refs,
    _read_24k_pcm,
    _run_stage_b_controls,
    _score_zh_arms,
    load_p6_zh_eval_texts,
)
from .zh_nat_p6_male_v2 import (
    BANK_NAME as MALE_V2_BANK,
    V2_F5_DIR,
    _v2_arm_patches,
)
from .zh_nat_p6_studio_male import audit_s_sh_separation

OUT_ROOT = EXP_DIR / "samples" / "zh_nat_p7"
SSB0005_DIR = REPO_ROOT / "legacy" / "exp_v8_data" / "corpus" / "zh" / "SSB0005"
SRC_MALE_REF = REPO_ROOT.parent / ".cache" / "colab_inputs" / "pybot-p6-zh-male-v2" / "ref_zh_male_v2.wav"
SRC_FEMALE_REF = REPO_ROOT.parent / ".cache" / "colab_inputs" / "pybot-p6-zh-inputs" / "ref_zh_female.wav"

P7_PHASE1_MODES: tuple[str, ...] = (
    "p7_m1_ltas64",
    "p7_m2_cep64_ot",
    "p7_m3_lpc48_ot_res64",
    "p7_m4_lpc48_ot_pool",
    "p7_m5_cep64_ot_strong",
)
_FREQS = np.fft.rfftfreq(N_FFT, 1.0 / SR)
_HI_TAPER = np.where(_FREQS > 9000.0, np.clip(1.0 - (_FREQS - 9000.0) / 2500.0, 0.0, 1.0), 1.0)


def _materialize_p7_refs(out_root: Path = OUT_ROOT) -> dict[str, list[Path]]:
    """Return materialized 24 kHz mono `-20 dBFS` reference clips for all 4 Phase 0/1 targets."""
    base_map = _materialize_baseline_refs(P6_OUT_ROOT)
    ssb5_dir = out_root / "refs" / "ssb0005"
    ssb5_dir.mkdir(parents=True, exist_ok=True)
    src_wavs = sorted(SSB0005_DIR.rglob("*.wav"))[:10]
    if len(src_wavs) < 5:
        raise FileNotFoundError(f"Expected SSB0005 reference WAVs under {SSB0005_DIR}, found {len(src_wavs)}")

    ssb5_out: list[Path] = []
    for src in src_wavs:
        dst = ssb5_dir / src.name
        if not dst.is_file() or dst.stat().st_size == 0:
            arr, sr_in = sf.read(src, dtype="float64")
            if arr.ndim > 1:
                arr = np.mean(arr, axis=1)
            if int(sr_in) != SR and len(arr) > 0:
                g = math.gcd(SR, int(sr_in))
                arr = resample_poly(arr, SR // g, int(sr_in) // g)
            arr = _rms_norm(np.asarray(arr, dtype=np.float64), target_dbfs=-20.0)
            sf.write(str(dst), arr.astype(np.float32), SR, subtype="PCM_16")
        ssb5_out.append(dst)

    return {
        "welt": base_map["welt"],
        "ssb0073": base_map["ssb0073"],
        "sparkle": base_map["sparkle"],
        "ssb0005": ssb5_out,
    }


def _mat_sqrt_sym(C: np.ndarray, *, inv: bool = False) -> np.ndarray:
    """Symmetric positive-definite matrix square root (or inverse square root)."""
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
    """Fit regularized closed-form Gaussian Monge optimal transport `(mu_s, mu_t, A_ot)`."""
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

    # Clamp eigenvalues cleanly so small-sample axes never blow up or collapse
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
    """Apply Gaussian Monge OT affine map blended with identity by `blend in [0, 1]`."""
    arr = np.asarray(X, dtype=np.float64)
    if len(arr) == 0 or float(blend) <= 1e-6:
        return arr.copy()
    b = float(np.clip(blend, 0.0, 1.0))
    x_ot = mu_t[None, :] + (arr - mu_s[None, :]) @ A_ot
    return (1.0 - b) * arr + b * x_ot


def extract_highorder_source_stats(
    kb_path: Path,
    src_prof: VoiceCloneProfile,
    *,
    max_frames: int = 3500,
) -> dict[str, Any]:
    """Extract normalized voiced log-envelopes and formant medians from a 0.0 MB KB."""
    d = np.load(kb_path, allow_pickle=False)
    cep = np.asarray(d["ctx_pns_cep"], dtype=np.float64).reshape(-1, int(d["ctx_pns_cep"].shape[-1]))
    vp = np.asarray(d["ctx_pns_vp"], dtype=np.float64).reshape(-1)
    mask = (vp > 0.65) & np.all(np.isfinite(cep), axis=1)
    cep_v = cep[mask]
    if len(cep_v) == 0:
        raise RuntimeError(f"No valid voiced KB frames in {kb_path}")
    if len(cep_v) > int(max_frames):
        ix = np.linspace(0, len(cep_v) - 1, int(max_frames), dtype=int)
        cep_v = cep_v[ix]
    raw_env = cep_to_log_env(cep_v, n_bins=N_BINS)
    env_n = normalize_env_shared_band(raw_env, _FREQS)
    return {
        "env": env_n,
        "f0_med_hz": float(getattr(src_prof, "f0_median_hz", 140.0) or 140.0),
        "f1_med_hz": float(getattr(src_prof, "f1_median_hz", 480.0) or 480.0),
        "f2_med_hz": float(getattr(src_prof, "f2_median_hz", 1600.0) or 1600.0),
        "f3_med_hz": float(getattr(src_prof, "f3_median_hz", 2700.0) or 2700.0),
    }


def extract_highorder_target_stats(
    wavs: list[np.ndarray],
    tgt_prof: VoiceCloneProfile,
    *,
    lpc_order: int = 48,
    n_cep: int = 64,
    max_frames: int = 3000,
    grid_n: int = 384,
) -> dict[str, Any]:
    """Extract full-band `LPC-48 + cep64 + BAP` target representation from enrollment audio."""
    envs, baps = [], []
    for w in wavs:
        le, f0, v, bap = analyze_true_harmonic_env(np.asarray(w, dtype=np.float64), sr=SR)
        vm = np.asarray(v, dtype=bool) & (np.asarray(f0, dtype=np.float64) > 40.0)
        if np.any(vm):
            envs.append(normalize_env_shared_band(le[vm], _FREQS))
            baps.append(np.clip(bap[vm], 0.004, 0.985))
    if not envs:
        raise RuntimeError("Target enrollment has no voiced frames")
    env = np.vstack(envs)
    bap_pool = np.vstack(baps)
    if len(env) > int(max_frames):
        ix = np.linspace(0, len(env) - 1, int(max_frames), dtype=int)
        env = env[ix]
        bap_pool = bap_pool[ix]

    cep64 = log_env_to_cep(env, n_cep=n_cep)
    a_t, g_t = env_to_lpc(env, order=lpc_order, n_fft=N_FFT)
    lsf = lpc_to_lsf_fast(a_t, grid_n=grid_n)
    res = env - lpc_to_log_env(a_t, g_t, n_fft=N_FFT)
    res_cep64 = log_env_to_cep(res, n_cep=n_cep)
    mel14 = log_env_to_mel_dct(env, n_dim=48, sr=SR)[:, 1:15]
    return {
        "env": env,
        "env_mean": np.mean(env, axis=0),
        "cep64": cep64,
        "lsf": lsf,
        "res": res,
        "res_mean": np.mean(res, axis=0),
        "res_cep64": res_cep64,
        "mel14": mel14,
        "bap_pool": bap_pool,
        "bap_med": np.median(bap_pool, axis=0),
        "f0_med_hz": float(getattr(tgt_prof, "f0_median_hz", 140.0) or 140.0),
        "f1_med_hz": float(getattr(tgt_prof, "f1_median_hz", 480.0) or 480.0),
        "f2_med_hz": float(getattr(tgt_prof, "f2_median_hz", 1600.0) or 1600.0),
        "f3_med_hz": float(getattr(tgt_prof, "f3_median_hz", 2700.0) or 2700.0),
        "lpc_order": int(lpc_order),
        "n_cep": int(n_cep),
        "grid_n": int(grid_n),
    }


def _compute_conservative_3f_knots(src_stats: dict[str, Any], tgt_stats: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    f1s = float(np.clip(src_stats["f1_med_hz"], 260.0, 820.0))
    f2s = float(np.clip(src_stats["f2_med_hz"], 1050.0, 2600.0))
    f3s = float(np.clip(src_stats["f3_med_hz"], 2100.0, 4200.0))
    f2s = max(f2s, f1s + 300.0)
    f3s = max(f3s, f2s + 450.0)

    r1 = float(np.clip(float(tgt_stats["f1_med_hz"]) / f1s, 0.84, 1.18))
    r2 = float(np.clip(float(tgt_stats["f2_med_hz"]) / f2s, 0.84, 1.18))
    r3 = float(np.clip(float(tgt_stats["f3_med_hz"]) / f3s, 0.86, 1.16))

    f1t = f1s * r1
    f2t = max(f1t + 260.0, f2s * r2)
    f3t = min(4600.0, max(f2t + 400.0, f3s * r3))
    src_k = np.array([0.0, f1s, f2s, f3s, 0.5 * SR], dtype=np.float64)
    out_k = np.array([0.0, f1t, f2t, f3t, 0.5 * SR], dtype=np.float64)
    return out_k, src_k


def fit_p7_pair_model(
    src_stats: dict[str, Any],
    tgt_stats: dict[str, Any],
    *,
    lpc_order: int = 48,
    n_cep: int = 64,
    grid_n: int = 384,
) -> dict[str, Any]:
    """Fit cached P7 Phase 1 high-order VTLN + LTAS64 + Monge-OT operators on exact warped domain."""
    out_k, src_k = _compute_conservative_3f_knots(src_stats, tgt_stats)
    src_w = _warp_log_env_3formant(src_stats["env"], out_k, src_k, sr=SR, n_fft=N_FFT)
    src_w = normalize_env_shared_band(src_w, _FREQS)

    src_w_mean = np.mean(src_w, axis=0)
    src_w_cep64 = log_env_to_cep(src_w, n_cep=n_cep)
    a_sw, g_sw = env_to_lpc(src_w, order=lpc_order, n_fft=N_FFT)
    src_w_lsf = lpc_to_lsf_fast(a_sw, grid_n=grid_n)
    src_w_res = src_w - lpc_to_log_env(a_sw, g_sw, n_fft=N_FFT)
    src_w_res_mean = np.mean(src_w_res, axis=0)
    src_w_res_cep64 = log_env_to_cep(src_w_res, n_cep=n_cep)
    src_w_mel14 = log_env_to_mel_dct(src_w, n_dim=48, sr=SR)[:, 1:15]

    raw_ltas = np.clip(tgt_stats["env_mean"] - src_w_mean, -2.2, 2.2)
    ltas64 = cep_to_log_env(log_env_to_cep(raw_ltas[None, :], n_cep=n_cep), n_bins=N_BINS)[0] * _HI_TAPER

    raw_res_ltas = np.clip(tgt_stats["res_mean"] - src_w_res_mean, -1.8, 1.8)
    res_ltas64 = cep_to_log_env(log_env_to_cep(raw_res_ltas[None, :], n_cep=n_cep), n_bins=N_BINS)[0] * _HI_TAPER

    ot_cep_lo = fit_monge_ot(src_w_cep64[:, 1:25], tgt_stats["cep64"][:, 1:25], reg=0.12, max_eig_ratio=2.4)
    ot_cep_hi = fit_monge_ot(src_w_cep64[:, 25:64], tgt_stats["cep64"][:, 25:64], reg=0.10, max_eig_ratio=2.8)
    ot_cep_lo_strong = fit_monge_ot(src_w_cep64[:, 1:25], tgt_stats["cep64"][:, 1:25], reg=0.08, max_eig_ratio=2.6)
    ot_cep_hi_strong = fit_monge_ot(src_w_cep64[:, 25:64], tgt_stats["cep64"][:, 25:64], reg=0.08, max_eig_ratio=3.0)
    ot_lsf = fit_monge_ot(src_w_lsf, tgt_stats["lsf"], reg=0.12, max_eig_ratio=2.2)
    ot_res64 = fit_monge_ot(src_w_res_cep64[:, 1:64], tgt_stats["res_cep64"][:, 1:64], reg=0.15, max_eig_ratio=2.4)
    ot_mel14 = fit_monge_ot(src_w_mel14, tgt_stats["mel14"], reg=0.12, max_eig_ratio=2.4)

    k_lsf_feat = min(28, int(tgt_stats["lsf"].shape[1]))
    tgt_lsf_mu = np.mean(tgt_stats["lsf"][:, :k_lsf_feat], axis=0)
    tgt_lsf_sd = np.maximum(np.std(tgt_stats["lsf"][:, :k_lsf_feat], axis=0), 0.015)
    tgt_mel_mu = np.mean(tgt_stats["mel14"], axis=0)
    tgt_mel_sd = np.maximum(np.std(tgt_stats["mel14"], axis=0), 0.04)
    f_pool = np.hstack(
        [
            (tgt_stats["lsf"][:, :k_lsf_feat] - tgt_lsf_mu[None, :]) / tgt_lsf_sd[None, :],
            ((tgt_stats["mel14"] - tgt_mel_mu[None, :]) / tgt_mel_sd[None, :]) * 0.65,
        ]
    )
    f_pool_norm2 = np.sum(f_pool * f_pool, axis=1)

    return {
        "lpc_order": int(lpc_order),
        "n_cep": int(n_cep),
        "grid_n": int(grid_n),
        "out_k": out_k,
        "src_k": src_k,
        "ltas64": ltas64,
        "res_ltas64": res_ltas64,
        "ot_cep_lo": ot_cep_lo,
        "ot_cep_hi": ot_cep_hi,
        "ot_cep_lo_strong": ot_cep_lo_strong,
        "ot_cep_hi_strong": ot_cep_hi_strong,
        "ot_lsf": ot_lsf,
        "ot_res64": ot_res64,
        "ot_mel14": ot_mel14,
        "k_lsf_feat": int(k_lsf_feat),
        "tgt_lsf_mu": tgt_lsf_mu,
        "tgt_lsf_sd": tgt_lsf_sd,
        "tgt_mel_mu": tgt_mel_mu,
        "tgt_mel_sd": tgt_mel_sd,
        "tgt_lsf_pool": tgt_stats["lsf"],
        "tgt_res_pool": tgt_stats["res"],
        "tgt_bap_pool": tgt_stats["bap_pool"],
        "tgt_bap_med": tgt_stats["bap_med"],
        "f_pool": f_pool,
        "f_pool_norm2": f_pool_norm2,
    }


def apply_p7_highorder_spectral(
    raw_v_env: np.ndarray,
    pair_model: dict[str, Any],
    *,
    mode: str,
    strength: float = 0.90,
    v_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Transform voiced frames `(N_v, 513)` under one of the 5 P7 Phase 1 high-order modes."""
    arr = np.asarray(raw_v_env, dtype=np.float64)
    if len(arr) == 0 or float(strength) <= 1e-4:
        return arr.copy(), None
    if mode not in P7_PHASE1_MODES:
        raise ValueError(f"Unknown P7 Phase 1 mode: {mode!r}")

    s = float(np.clip(strength, 0.0, 1.0))
    pre_pwr = np.sum(np.exp(2.0 * arr), axis=1)
    env_n = normalize_env_shared_band(arr, _FREQS)
    w_v = _warp_log_env_3formant(env_n, pair_model["out_k"], pair_model["src_k"], sr=SR, n_fft=N_FFT)
    s_w = normalize_env_shared_band(w_v, _FREQS)

    lpc_order = int(pair_model["lpc_order"])
    grid_n = int(pair_model["grid_n"])
    n_cep = int(pair_model["n_cep"])
    opt_bap_hi: np.ndarray | None = None

    if mode == "p7_m1_ltas64":
        recon = s_w + (s * pair_model["ltas64"])[None, :]
    elif mode in ("p7_m2_cep64_ot", "p7_m5_cep64_ot_strong"):
        c_in = log_env_to_cep(s_w, n_cep=n_cep)
        c_out = c_in.copy()
        if mode == "p7_m2_cep64_ot":
            c_out[:, 1:25] = apply_monge_ot(c_in[:, 1:25], *pair_model["ot_cep_lo"], blend=0.75 * s)
            c_out[:, 25:n_cep] = apply_monge_ot(c_in[:, 25:n_cep], *pair_model["ot_cep_hi"], blend=min(1.0, 0.95 * s))
        else:
            c_out[:, 1:25] = apply_monge_ot(c_in[:, 1:25], *pair_model["ot_cep_lo_strong"], blend=min(1.0, 0.90 * s))
            c_out[:, 25:n_cep] = apply_monge_ot(c_in[:, 25:n_cep], *pair_model["ot_cep_hi_strong"], blend=min(1.0, 1.00 * s))
            b_med = np.asarray(pair_model["tgt_bap_med"][1:], dtype=np.float64)
            opt_bap_hi = np.broadcast_to(b_med[None, :], (len(arr), len(b_med))).copy()
        recon = cep_to_log_env(c_out, n_bins=N_BINS)
    else:
        a_q, g_q = env_to_lpc(s_w, order=lpc_order, n_fft=N_FFT)
        lsf_q = lpc_to_lsf_fast(a_q, grid_n=grid_n)
        res_q = s_w - lpc_to_log_env(a_q, g_q, n_fft=N_FFT)

        lsf_ot = apply_monge_ot(lsf_q, *pair_model["ot_lsf"], blend=0.85 * s)
        lsf_ot = enforce_lsf_spacing(np.sort(lsf_ot, axis=1), min_sep=0.007)

        res_c_q = log_env_to_cep(res_q, n_cep=n_cep)
        res_c_ot = res_c_q.copy()
        res_c_ot[:, 1:n_cep] = apply_monge_ot(res_c_q[:, 1:n_cep], *pair_model["ot_res64"], blend=0.80 * s)
        res_ot = cep_to_log_env(res_c_ot, n_bins=N_BINS) + (0.80 * s * pair_model["res_ltas64"])[None, :]

        if mode == "p7_m3_lpc48_ot_res64":
            a_out = lsf_to_lpc_batch(lsf_ot)
            recon = lpc_to_log_env(a_out, g_q, n_fft=N_FFT) + res_ot
        else:
            mel_q = log_env_to_mel_dct(s_w, n_dim=48, sr=SR)[:, 1:15]
            mel_ot = apply_monge_ot(mel_q, *pair_model["ot_mel14"], blend=0.85 * s)
            k_lf = int(pair_model["k_lsf_feat"])
            f_q = np.hstack(
                [
                    (lsf_ot[:, :k_lf] - pair_model["tgt_lsf_mu"][None, :]) / pair_model["tgt_lsf_sd"][None, :],
                    ((mel_ot - pair_model["tgt_mel_mu"][None, :]) / pair_model["tgt_mel_sd"][None, :]) * 0.65,
                ]
            )
            f_pool = pair_model["f_pool"]
            d2 = np.maximum(
                np.sum(f_q * f_q, axis=1, keepdims=True)
                + pair_model["f_pool_norm2"][None, :]
                - 2.0 * (f_q @ f_pool.T),
                0.0,
            )
            k_top = min(5, len(f_pool))
            ik = np.argpartition(d2, k_top - 1, axis=1)[:, :k_top]
            d2k = np.take_along_axis(d2, ik, axis=1)
            tau = max(1.0, float(np.median(d2k[:, 0])) * 0.35)
            wk = np.exp(-(d2k - np.min(d2k, axis=1, keepdims=True)) / tau)
            wk /= np.maximum(np.sum(wk, axis=1, keepdims=True), 1e-12)

            lsf_ex = np.einsum("nk,nkp->np", wk, pair_model["tgt_lsf_pool"][ik])
            res_ex = np.einsum("nk,nkb->nb", wk, pair_model["tgt_res_pool"][ik])
            bap_ex = np.einsum("nk,nkb->nb", wk, pair_model["tgt_bap_pool"][ik])

            w_ex = 0.35 * s
            lsf_mix = (1.0 - w_ex) * lsf_ot + w_ex * lsf_ex
            if v_mask is not None and len(lsf_mix) >= 4:
                vi = np.asarray(v_mask, dtype=np.int8)
                dv = np.diff(np.pad(vi, (1, 1)))
                seg_pos = 0
                for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
                    seg_len = int(e_i - s_i)
                    if seg_len >= 4 and seg_pos + seg_len <= len(lsf_mix):
                        seg_l = lsf_mix[seg_pos : seg_pos + seg_len]
                        pad_l = np.pad(seg_l, ((1, 1), (0, 0)), mode="edge")
                        lsf_mix[seg_pos : seg_pos + seg_len] = (
                            0.08 * pad_l[:-2] + 0.84 * pad_l[1:-1] + 0.08 * pad_l[2:]
                        )
                    seg_pos += seg_len
            lsf_mix = enforce_lsf_spacing(np.sort(lsf_mix, axis=1), min_sep=0.007)
            res_mix = (1.0 - w_ex) * res_ot + w_ex * res_ex
            a_out = lsf_to_lpc_batch(lsf_mix)
            recon = lpc_to_log_env(a_out, g_q, n_fft=N_FFT) + res_mix
            opt_bap_hi = bap_ex[:, 1:]

    post_pwr = np.sum(np.exp(2.0 * recon), axis=1)
    recon = recon + (0.5 * np.log(np.maximum(pre_pwr, 1e-18) / np.maximum(post_pwr, 1e-18)))[:, None]
    recon = np.clip(np.nan_to_num(recon, nan=0.0, posinf=5.0, neginf=-16.0), -16.0, 5.0)
    return recon, opt_bap_hi


class _P7ClonePatch:
    """Reusable context manager replacing stage1/2 spectral envelope while keeping F0 & Stage B controls."""

    def __init__(self, pair_model: dict[str, Any], *, mode: str) -> None:
        self.pair_model = pair_model
        self.mode = mode
        self._patcher: Any = None

    def __enter__(self) -> Any:
        from exp_20_pybot_larynx.clone import xling_profile as _xp

        real_fn = _xp.apply_xling_clone_to_control
        pair_model = self.pair_model
        mode = self.mode

        def _wrapped(ctrl: LarynxControl, *args: Any, **kwargs: Any):
            raw_env = np.asarray(ctrl.log_env, dtype=np.float64).copy()
            v_mask = np.asarray(ctrl.voiced, dtype=bool) & (np.asarray(ctrl.f0_hz, dtype=np.float64) > 40.0)
            strength = float(kwargs.get("strength", 0.90))
            clone_f0 = bool(kwargs.get("clone_f0", True))

            rt_kw = dict(kwargs)
            rt_kw["quality_tier"] = "realtime"
            out_ctrl, eff_ph, clone_meta = real_fn(ctrl, *args, **rt_kw)
            if clone_f0 and strength > 1e-4 and np.any(v_mask):
                new_v_env, opt_bap_hi = apply_p7_highorder_spectral(
                    raw_env[v_mask],
                    pair_model,
                    mode=mode,
                    strength=strength,
                    v_mask=v_mask,
                )
                out_ctrl.log_env[v_mask] = new_v_env
                if opt_bap_hi is not None:
                    wb = 0.60 * float(np.clip(strength, 0.0, 1.0))
                    out_ctrl.bap[v_mask, 1:] = np.clip(
                        (1.0 - wb) * out_ctrl.bap[v_mask, 1:] + wb * opt_bap_hi,
                        0.005,
                        0.99,
                    )
                clone_meta = {**clone_meta, "p7_mode": mode, "p7_lpc_order": pair_model["lpc_order"], "p7_n_cep": pair_model["n_cep"]}
            return out_ctrl, eff_ph, clone_meta

        self._patcher = patch.object(_xp, "apply_xling_clone_to_control", _wrapped)
        return self._patcher.__enter__()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        patcher = self._patcher
        self._patcher = None
        if patcher is not None:
            return patcher.__exit__(exc_type, exc, tb)
        return False


def _p7_clone_patch(pair_model: dict[str, Any], *, mode: str) -> _P7ClonePatch:
    return _P7ClonePatch(pair_model, mode=mode)


def _load_target_context(out_root: Path = OUT_ROOT) -> tuple[LarynxStudioEngine, dict[str, list[Path]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load engine, materialized 4-target references, source base profiles/stats, and target pair models."""
    ref_map = _materialize_p7_refs(out_root)
    eng = LarynxStudioEngine()
    eng.ensure_ready()

    ssb73_prof = extract_clone_profile_from_wavs(ref_map["ssb0073"], name="p7_ssb0073", profile_id="p7_eval_ssb0073")
    ssb5_prof = extract_clone_profile_from_wavs(ref_map["ssb0005"], name="p7_ssb0005", profile_id="p7_eval_ssb0005")
    sparkle_waves = [_read_24k_pcm(p)[0] for p in ref_map["sparkle"]]
    sparkle_pool_prof = extract_clone_profile(sparkle_waves, name="p7_sparkle_pool", profile_id="p7_sparkle_pool", orig_sr_hint=SR)
    with eng._clone_lock:
        eng._clone_profiles[ssb73_prof.profile_id] = ssb73_prof
        eng._clone_profiles[ssb5_prof.profile_id] = ssb5_prof
        eng._clone_profiles[sparkle_pool_prof.profile_id] = sparkle_pool_prof
        welt_prof = eng._clone_profiles["hsr_welt_zh"]
        sparkle_prof = eng._clone_profiles["hsr_sparkle_zh"]

    m_kb = P6_OUT_ROOT / MALE_V2_BANK / f"knowledge_{MALE_V2_BANK}.npz"
    m_src_prof = VoiceCloneProfile.from_json((P6_OUT_ROOT / MALE_V2_BANK / f"{MALE_V2_BANK}_zh_profile.json").read_text(encoding="utf-8"))
    f_kb = P6_OUT_ROOT / "f5_zh_female_500" / "knowledge_f5_zh_female_500.npz"
    f_src_prof = VoiceCloneProfile.from_json((P6_OUT_ROOT / "f5_zh_female_500" / "f5_zh_female_500_zh_profile.json").read_text(encoding="utf-8"))

    src_stats_m = extract_highorder_source_stats(m_kb, m_src_prof)
    src_stats_f = extract_highorder_source_stats(f_kb, f_src_prof)

    tgt_meta = {
        "welt": {"gender": "male", "foil": "ssb0073", "pid": "hsr_welt_zh", "policy": "male_s16", "prof": welt_prof, "src_stats": src_stats_m},
        "ssb0073": {"gender": "male", "foil": "welt", "pid": "p7_eval_ssb0073", "policy": "male_s16", "prof": ssb73_prof, "src_stats": src_stats_m},
        "sparkle": {"gender": "female", "foil": "ssb0005", "pid": "hsr_sparkle_zh", "policy": "female_sf", "prof": sparkle_prof, "src_stats": src_stats_f},
        "ssb0005": {"gender": "female", "foil": "sparkle", "pid": "p7_eval_ssb0005", "policy": "female_sf", "prof": ssb5_prof, "src_stats": src_stats_f},
    }
    pair_models: dict[str, dict[str, Any]] = {}
    for sp, tm in tgt_meta.items():
        wavs = [_read_24k_pcm(p)[0] for p in ref_map[sp]]
        t_stats = extract_highorder_target_stats(wavs, tm["prof"])
        pair_models[sp] = fit_p7_pair_model(tm["src_stats"], t_stats)

    return eng, ref_map, tgt_meta, pair_models


def run_phase0_calibration(*, out_root: Path = OUT_ROOT, log=print) -> dict[str, Any]:
    """Phase 0: Measure `larynx_v2` full / lpc48 / cep64 / lpc48+res64 ceilings + source leakage."""
    from tools.judge.judge_cli import JudgeModels, load_audio_16k_mono

    out_root.mkdir(parents=True, exist_ok=True)
    ref_map = _materialize_p7_refs(out_root)
    jm = JudgeModels(load_asr=False)

    centroids: dict[str, np.ndarray] = {}
    for sp, ps in ref_map.items():
        es = [jm.embed(load_audio_16k_mono(p)) for p in ps]
        centroids[sp] = _l2_norm(np.mean(np.stack(es, axis=0), axis=0))
    centroids["src_male_v2"] = jm.embed(load_audio_16k_mono(SRC_MALE_REF))
    centroids["src_female_p6"] = jm.embed(load_audio_16k_mono(SRC_FEMALE_REF))

    rows: dict[str, Any] = {}
    for sp, src_k in (("welt", "src_male_v2"), ("ssb0073", "src_male_v2"), ("sparkle", "src_female_p6"), ("ssb0005", "src_female_p6")):
        clips = [_read_24k_pcm(p)[0] for p in ref_map[sp]]
        w = _concat_with_pauses(clips, pause_s=0.15)[: 12 * SR]
        le, f0, v, bap = analyze_true_harmonic_env(w, sr=SR)

        def _sc(wav: np.ndarray) -> dict[str, float]:
            e = jm.embed(_to_16k(wav))
            st = float(np.dot(e, centroids[sp]))
            ss = float(np.dot(e, centroids[src_k]))
            return {"sim_target": round(st, 4), "sim_src_base": round(ss, 4), "margin_src": round(st - ss, 4)}

        def _sy(log_e: np.ndarray) -> np.ndarray:
            return synthesize_larynx_v2(
                LarynxControl(f0_hz=f0, voiced=v, log_env=log_e, bap=bap, sr=SR, hop=HOP, n_fft=N_FFT),
                glottal_mode="parametric_lf",
            )

        a48, g48 = env_to_lpc(le, order=48, n_fft=N_FFT)
        le_lpc48 = lpc_to_log_env(a48, g48, n_fft=N_FFT)
        res48 = le - le_lpc48
        le_res64 = cep_to_log_env(log_env_to_cep(res48, n_cep=64), n_bins=N_BINS)
        le_cep64 = cep_to_log_env(log_env_to_cep(le, n_cep=64), n_bins=N_BINS)

        rows[sp] = {
            "orig": _sc(w),
            "larynx_v2_full": _sc(_sy(le)),
            "larynx_v2_cep64": _sc(_sy(le_cep64)),
            "larynx_v2_lpc48": _sc(_sy(le_lpc48)),
            "larynx_v2_lpc48_res64": _sc(_sy(le_lpc48 + le_res64)),
        }
        log(f"[P7-Phase0] {sp}: orig={rows[sp]['orig']['sim_target']} full={rows[sp]['larynx_v2_full']['sim_target']} lpc48+res64={rows[sp]['larynx_v2_lpc48_res64']['sim_target']}", flush=True)

    doc = {"schema": "zh-nat-p7-phase0-v1", "generated_at": datetime.now(timezone.utc).isoformat(), "targets": rows}
    write_json(out_root / "p7_phase0_calibration.json", doc)
    return doc


def run_phase1_ablation(*, out_root: Path = OUT_ROOT, skip_judge: bool = False, log=print) -> dict[str, Any]:
    """Run Phase 1 4-target ZH_DEV10 evaluation across P6 baselines and 5 P7 high-order modes."""
    from . import zh_nat_p6_bank as _p6b

    out_root.mkdir(parents=True, exist_ok=True)
    dev10, _ = load_p6_zh_eval_texts()
    eng, ref_map, tgt_meta, pair_models = _load_target_context(out_root)
    human_stats = {sp: _human_ref_acoustic_stats(ps) for sp, ps in ref_map.items()}

    m_bank_patches = _bank_patches(P6_OUT_ROOT, MALE_V2_BANK, "male")
    f_bank_patches = _bank_patches(P6_OUT_ROOT, "f5_zh_female_500", "sf")

    arms: list[dict[str, Any]] = []
    for sp, tm in tgt_meta.items():
        base_ps = m_bank_patches if tm["gender"] == "male" else f_bank_patches
        arms.append({"speaker": sp, "foil": tm["foil"], "arm": "p6_default_hq", "mode": "s13", "pid": tm["pid"], "policy": tm["policy"], "quality_tier": "hq", "patches": base_ps})
        if tm["gender"] == "male":
            _, v2_hi_patches = _v2_arm_patches(P6_OUT_ROOT, "v2_coral_hi_no_refine")
            arms.append({"speaker": sp, "foil": tm["foil"], "arm": "p6_v2_coral_hi", "mode": "s13", "pid": tm["pid"], "policy": tm["policy"], "quality_tier": "hq", "patches": v2_hi_patches})
        for p7m in P7_PHASE1_MODES:
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": p7m,
                "mode": "s13",
                "pid": tm["pid"],
                "policy": tm["policy"],
                "quality_tier": "realtime",
                "patches": [*base_ps, _p7_clone_patch(pair_models[sp], mode=p7m)],
            })

    captured_w16: list[np.ndarray] = []
    real_to_16k = _p6b._to_16k

    def _cap_to_16k(w24: np.ndarray) -> np.ndarray:
        w16 = real_to_16k(w24)
        captured_w16.append(w16)
        return w16

    with patch.object(_p6b, "_to_16k", _cap_to_16k):
        scored, human_sim = _score_zh_arms(eng, arms, dev10, ref_map, human_stats, skip_judge=skip_judge, log=log)

    if not skip_judge:
        from tools.judge.judge_cli import JudgeModels, load_audio_16k_mono

        if len(captured_w16) != len(arms) * len(dev10):
            raise RuntimeError(f"Captured audio count mismatch: {len(captured_w16)} vs {len(arms) * len(dev10)}")
        jm = JudgeModels(load_asr=False)
        src_embs = {
            "male": jm.embed(load_audio_16k_mono(SRC_MALE_REF)),
            "female": jm.embed(load_audio_16k_mono(SRC_FEMALE_REF)),
        }
        n_utt = len(dev10)
        for idx_a, spec in enumerate(arms):
            key = spec.get("key") or f"{spec['speaker']}/{spec['arm']}"
            row = scored[key]
            src_emb = src_embs[tgt_meta[spec["speaker"]]["gender"]]
            slice_w = captured_w16[idx_a * n_utt : (idx_a + 1) * n_utt]
            ss = float(np.mean([float(np.dot(jm.embed(w16), src_emb)) for w16 in slice_w]))
            row["sim_src_base"] = round(ss, 4)
            row["margin_src"] = round(float(row.get("sim_target", 0.0)) - ss, 4)

    # Rank Phase 1 arms jointly across all 4 targets
    rank_rows: list[dict[str, Any]] = []
    for p7m in P7_PHASE1_MODES:
        rs = [scored[f"{sp}/{p7m}"] for sp in tgt_meta if "sim_target" in scored.get(f"{sp}/{p7m}", {})]
        if len(rs) != len(tgt_meta):
            continue
        m_sim = float(np.mean([r["sim_target"] for r in rs]))
        m_src = float(np.mean([r["sim_src_base"] for r in rs]))
        m_mar = float(np.mean([r["margin_src"] for r in rs]))
        m_cer = float(np.mean([r["cer"] for r in rs]))
        sc = m_sim + 0.35 * m_mar - 0.85 * m_cer
        rank_rows.append({"arm": p7m, "score": round(sc, 4), "mean_sim": round(m_sim, 4), "mean_src": round(m_src, 4), "mean_margin_src": round(m_mar, 4), "mean_cer": round(m_cer, 4)})
    rank_rows.sort(key=lambda x: x["score"], reverse=True)
    best_p7 = rank_rows[0]["arm"] if rank_rows else "p7_m3_lpc48_ot_res64"
    hi_sim_row = max(rank_rows, key=lambda x: x["mean_sim"]) if rank_rows else {"arm": best_p7}
    hi_sim_p7 = str(hi_sim_row["arm"])

    # Stage B 8/8 controls on best P7 arm (male + female)
    controls = {
        "welt": _run_stage_b_controls(eng, tgt_meta["welt"]["prof"], base_policy="male_s16", patches=[*m_bank_patches, _p7_clone_patch(pair_models["welt"], mode=best_p7)]),
        "sparkle": _run_stage_b_controls(eng, tgt_meta["sparkle"]["prof"], base_policy="female_sf", patches=[*f_bank_patches, _p7_clone_patch(pair_models["sparkle"], mode=best_p7)]),
    }
    if not (controls["welt"]["all_ok"] and controls["sparkle"]["all_ok"]):
        raise RuntimeError(f"Stage B controls FAILED in P7 Phase 1: {controls}")

    s_sh_m = audit_s_sh_separation(P6_OUT_ROOT / MALE_V2_BANK / f"knowledge_{MALE_V2_BANK}.npz", min_delta_hz=1800.0)
    s_sh_f = audit_s_sh_separation(P6_OUT_ROOT / "f5_zh_female_500" / "knowledge_f5_zh_female_500.npz", min_delta_hz=1800.0)

    doc = {
        "schema": "zh-nat-p7-phase1-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "best_arm": best_p7,
        "highest_sim_arm": hi_sim_p7,
        "ranking": rank_rows,
        "controls": controls,
        "base_s_sh_audit": {"male_v2": s_sh_m, "female_p6": s_sh_f},
        "human_reference": {sp: {**human_stats[sp], **human_sim.get(sp, {})} for sp in ref_map},
        "arms": scored,
    }
    write_json(out_root / "p7_phase1_eval.json", doc)

    md = [
        "# Stage P7 Phase 1 高阶零神经克隆评测（`LPC-48 + cep64 + Monge-OT` · `0.0 MB` 权重）",
        "",
        f"- 综合推荐最佳：**`{best_p7}`** | 最高相似度方案：**`{hi_sim_p7}`**",
        f"- 可控性 Stage B (`8/8`)：male=`{controls['welt']['all_ok']}`, female=`{controls['sparkle']['all_ok']}`",
        f"- 底库 `s - ʂ` 门禁：male=`+{s_sh_m['delta_s_minus_sh_hz']} Hz`, female=`+{s_sh_f['delta_s_minus_sh_hz']} Hz`",
        "",
        "| 目标 / 方案 | FB | `F0` (`Δst`) | `CER_norm` (`ed`) | `sim_target` | `sim_src_base` | `margin_src` | `margin_foil` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, r in scored.items():
        cer_s = f"{r['cer']} ({r['total_edits']})" if "cer" in r else "-"
        md.append(
            f"| `{key}` | {r.get('dp_fallbacks', '-')} | {r['f0_med_hz']} (`{r['delta_f0_st']:+.2f}`) | "
            f"{cer_s} | {r.get('sim_target', '-')} | {r.get('sim_src_base', '-')} | {r.get('margin_src', '-')} | {r.get('margin', '-')} |"
        )
    (out_root / "p7_phase1_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return doc


def build_p7_phase1_preview_html(*, out_root: Path = OUT_ROOT, log=print) -> Path:
    """Build equalized `-20 dBFS` HTML comparison page for Welt & Sparkle (`REF / F5 / P6 / P7`)."""
    from tools.judge.judge_cli import JudgeModels, load_audio_16k_mono

    out_root.mkdir(parents=True, exist_ok=True)
    wav_dir = out_root / "p7_phase1_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    eval_p = out_root / "p7_phase1_eval.json"
    eval_doc = read_json(eval_p) if eval_p.is_file() else {}
    best_p7 = str(eval_doc.get("best_arm") or "p7_m3_lpc48_ot_res64")
    hi_sim_p7 = str(eval_doc.get("highest_sim_arm") or "p7_m5_cep64_ot_strong")
    p7_pair = [best_p7, hi_sim_p7] if hi_sim_p7 != best_p7 else [best_p7, "p7_m4_lpc48_ot_pool" if best_p7 != "p7_m4_lpc48_ot_pool" else "p7_m2_cep64_ot"]

    zh_ex = [zh for zh, _ in STORY_PAIRS[:6]]
    eng, ref_map, tgt_meta, pair_models = _load_target_context(out_root)
    m_bank_patches = _bank_patches(P6_OUT_ROOT, MALE_V2_BANK, "male")
    f_bank_patches = _bank_patches(P6_OUT_ROOT, "f5_zh_female_500", "sf")
    _, v2_hi_patches = _v2_arm_patches(P6_OUT_ROOT, "v2_coral_hi_no_refine")

    welt_ref_p = wav_dir / "welt_ref_preview.wav"
    sparkle_ref_p = wav_dir / "sparkle_ref_preview.wav"
    welt_dur = _build_welt_ref_preview(welt_ref_p)
    sparkle_dur = _build_sparkle_ref_preview(sparkle_ref_p)

    def _run_pl(pid: str, policy: str, qt: str, patches: list[Any]) -> np.ndarray:
        pl = {"engine_mode": "multilingual_s13", "quality_tier": qt, "base_voice_policy": policy, "deep_habit": False, "clone_profile_id": pid, "clone_f0": True, "clone_rate": False}
        with ExitStack() as stack:
            for cm in patches:
                stack.enter_context(cm)
            return _synth_paras(eng, zh_ex, pl)

    def _concat_f5(subset: str) -> np.ndarray:
        return _concat_with_pauses([_read_24k_pcm(V2_F5_DIR / subset / f"story_{i + 1:02d}.flac")[0] for i in range(6)], pause_s=0.45)

    log(f"[P7-Preview] Synthesizing Welt & Sparkle long-form WAVs ({p7_pair})...", flush=True)
    raw_waves = {
        "welt_f5_ceiling": _concat_f5("f5_story_welt"),
        "welt_p6_best": _run_pl("hsr_welt_zh", "male_s16", "hq", v2_hi_patches),
        f"welt_{p7_pair[0]}": _run_pl("hsr_welt_zh", "male_s16", "realtime", [*m_bank_patches, _p7_clone_patch(pair_models["welt"], mode=p7_pair[0])]),
        f"welt_{p7_pair[1]}": _run_pl("hsr_welt_zh", "male_s16", "realtime", [*m_bank_patches, _p7_clone_patch(pair_models["welt"], mode=p7_pair[1])]),
        "sparkle_f5_ceiling": _concat_f5("f5_story_sparkle"),
        "sparkle_p6_best": _run_pl("hsr_sparkle_zh", "female_sf", "hq", f_bank_patches),
        f"sparkle_{p7_pair[0]}": _run_pl("hsr_sparkle_zh", "female_sf", "realtime", [*f_bank_patches, _p7_clone_patch(pair_models["sparkle"], mode=p7_pair[0])]),
        f"sparkle_{p7_pair[1]}": _run_pl("hsr_sparkle_zh", "female_sf", "realtime", [*f_bank_patches, _p7_clone_patch(pair_models["sparkle"], mode=p7_pair[1])]),
    }
    equalized_wavs(wav_dir, raw_waves, target_db=-20.0)

    jm = JudgeModels(load_asr=False)
    centroids = {
        "welt": _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in ref_map["welt"]], axis=0), axis=0)),
        "sparkle": _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in ref_map["sparkle"]], axis=0), axis=0)),
        "src_male": jm.embed(load_audio_16k_mono(SRC_MALE_REF)),
        "src_female": jm.embed(load_audio_16k_mono(SRC_FEMALE_REF)),
    }

    uris = {"welt_ref": _audio_data_uri(welt_ref_p), "sparkle_ref": _audio_data_uri(sparkle_ref_p)}
    meta_stats: dict[str, dict[str, Any]] = {}
    for k in raw_waves:
        p = wav_dir / f"{k}.wav"
        arr, _ = sf.read(p, dtype="float64")
        if not check_wav_sanity(arr, SR)["ok"]:
            raise RuntimeError(f"Preview WAV sanity failed: {p}")
        sp = "welt" if k.startswith("welt_") else "sparkle"
        src_k = "src_male" if sp == "welt" else "src_female"
        emb = jm.embed(_to_16k(arr))
        meta_stats[k] = {
            "dur": round(len(arr) / float(SR), 2),
            "sim_tgt": round(float(np.dot(emb, centroids[sp])), 4),
            "sim_src": round(float(np.dot(emb, centroids[src_k])), 4),
        }
        uris[k] = _audio_data_uri(p)

    def _card(title: str, sub: str, key: str, badge: str) -> str:
        st = meta_stats.get(key)
        st_s = f" | {st['dur']}s | sim_tgt={st['sim_tgt']} | sim_src={st['sim_src']}" if st else ""
        return (
            f"<div class='card'><div class='row'><span class='badge'>{html_lib.escape(badge)}</span>"
            f"<b>{html_lib.escape(title)}</b><span class='meta'>{html_lib.escape(sub + st_s)}</span></div>"
            f"<audio controls preload='metadata' src='{uris[key]}'></audio></div>"
        )

    ev_rows = []
    for k, r in (eval_doc.get("arms") or {}).items():
        ev_rows.append(
            f"<tr><td><code>{html_lib.escape(k)}</code></td><td>{r.get('cer', '-')} ({r.get('total_edits', '-')})</td>"
            f"<td>{r.get('sim_target', '-')}</td><td>{r.get('sim_src_base', '-')}</td><td>{r.get('margin_src', '-')}</td></tr>"
        )

    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Stage P7 Phase 1 高阶 0.0 MB 克隆 A/B 试听（Welt + Sparkle）</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f141a; color: #e6edf3; max-width: 980px; margin: 28px auto; padding: 0 18px; line-height: 1.55; }}
  h1, h2 {{ color: #79c0ff; }}
  .panel {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px; margin-bottom: 18px; }}
  .card {{ background: #0d1117; border: 1px solid #2b313a; border-radius: 8px; padding: 12px; margin: 10px 0; }}
  .row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 8px; }}
  .badge {{ background: #238636; color: #fff; padding: 2px 8px; border-radius: 999px; font-size: 12px; }}
  .meta {{ color: #8b949e; font-size: 13px; }}
  audio {{ width: 100%; height: 38px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #2b313a; padding: 6px 8px; text-align: left; }}
  th {{ color: #79c0ff; }}
</style>
</head>
<body>
<h1>Stage P7 Phase 1：高阶全频谱（LPC-48 + cep64 + Monge-OT）对比试听（-20 dBFS）</h1>
<p class="meta">生成时间：{datetime.now(timezone.utc).isoformat()} | 运行时 0.0 MB 权重 | 推荐最佳：<code>{html_lib.escape(p7_pair[0])}</code> | 最高相似度：<code>{html_lib.escape(p7_pair[1])}</code></p>
<div class="panel">
  <h2>一、瓦尔特·杨（Welt / hsr_welt_zh）对比</h2>
  {_card("真人原声参考（Welt 干声）", f"{welt_dur}s", "welt_ref", "REF")}
  {_card("335M F5-TTS 上限参照", "神经网络对照", "welt_f5_ceiling", "F5-335M")}
  {_card("P6 基线最佳（v2_coral_hi_no_refine）", "0.0 MB 旧克隆器", "welt_p6_best", "P6-BEST")}
  {_card(f"P7 Phase 1 综合最佳（{p7_pair[0]}）", "0.0 MB 高阶克隆", f"welt_{p7_pair[0]}", "P7-BEST")}
  {_card(f"P7 Phase 1 高相似度对照（{p7_pair[1]}）", "0.0 MB 高阶克隆", f"welt_{p7_pair[1]}", "P7-HI")}
</div>
<div class="panel">
  <h2>二、花火（Sparkle / hsr_sparkle_zh）对比</h2>
  {_card("真人原声参考（Sparkle 干声）", f"{sparkle_dur}s", "sparkle_ref", "REF")}
  {_card("335M F5-TTS 上限参照", "神经网络对照", "sparkle_f5_ceiling", "F5-335M")}
  {_card("P6 基线最佳（f5_zh_female_500 nopool）", "0.0 MB 旧克隆器", "sparkle_p6_best", "P6-BEST")}
  {_card(f"P7 Phase 1 综合最佳（{p7_pair[0]}）", "0.0 MB 高阶克隆", f"sparkle_{p7_pair[0]}", "P7-BEST")}
  {_card(f"P7 Phase 1 高相似度对照（{p7_pair[1]}）", "0.0 MB 高阶克隆", f"sparkle_{p7_pair[1]}", "P7-HI")}
</div>
<div class="panel">
  <h2>三、ZH_DEV10 4说话人定量结果</h2>
  <table><thead><tr><th>方案</th><th>CER_norm (ed)</th><th>sim_target</th><th>sim_src_base</th><th>margin_src</th></tr></thead>
  <tbody>{''.join(ev_rows)}</tbody></table>
</div>
</body>
</html>
"""
    out_html = out_root / "p7_phase1_preview.html"
    out_html.write_text(html_text, encoding="utf-8")
    log(f"[P7-Preview] Wrote {out_html} ({out_html.stat().st_size / (1024.0 * 1024.0):.2f} MB)", flush=True)
    return out_html


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage P7 Phase 0 & 1 high-order zero-ML cloning benchmark.")
    ap.add_argument("action", choices=("phase0", "phase1", "preview-html", "all"))
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()

    if args.action in ("phase0", "all"):
        run_phase0_calibration(out_root=args.out_root)
    if args.action in ("phase1", "all"):
        run_phase1_ablation(out_root=args.out_root, skip_judge=args.skip_judge)
        print((args.out_root / "p7_phase1_eval.md").read_text(encoding="utf-8"), flush=True)
    if args.action in ("preview-html", "all"):
        build_p7_phase1_preview_html(out_root=args.out_root)


if __name__ == "__main__":
    main()
