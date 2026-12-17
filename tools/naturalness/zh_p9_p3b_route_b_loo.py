"""Stage P9 Phase 3B Route-B LOO: Zero-ML Leave-One-Out Voice Cloning Benchmark.

Tests audio-only voice cloning (0.0 MB ML weights, no target bank, no transcripts)
across all 10 P9 targets using only the other 9 speakers' cached 7-bin coupled
`Mel64` banks plus each target's 30s raw reference WAVs.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.clone.adapter import _build_3formant_knots, apply_clone_to_control, estimate_clone_vtln
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    compute_canonical_voiced_coords,
    extract_clone_profile_from_wavs,
    extract_trueharm_f14_hz,
    log_env_to_mel_dct,
    mel_dct_to_log_env,
    normalize_env_shared_band,
    voiced_anchor_weights,
)
from exp_20_pybot_larynx.clone.zh_p7_runtime import _FREQS, _warp_with_spec, enroll_zh_p7_speaker
from exp_20_pybot_larynx.clone.zh_p8_runtime import apply_zh_p8_full_pipeline
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2

from .en_nat_step1 import STUDIO_SEED
from .m15_lj_data import read_json, write_json
from .zh_nat_p6_bank import _read_24k_pcm, load_p6_zh_eval_texts
from .zh_p9_bank_batch import F5_BANKS_DIR
from .zh_p9_ceiling_ladder import (
    _ScoringRig,
    _load_bank_assets,
    _load_bank_src_stats,
    _write_pcm24,
)
from .zh_p9_heldout import MANIFEST_PATH, OUT_ROOT
from .zh_p9_p3b_coupled import (
    CoupledBank,
    GATE_DIR,
    N_MEL_DIM,
    P3A_WAV_DIR,
    P3B_CACHE_DIR,
    P3B_WAV_DIR,
    build_coupled_control,
)

RB_WAV_DIR = OUT_ROOT / "p3b_route_b_loo_wavs"
COUPLED_MODE = "Y3_y1_f0_hybrid_varnorm"
DEFAULT_ARMS: tuple[str, ...] = (
    "L6_p8_full",
    "R1_loo_nn1_raw",
    "R2_loo_subspace",
    "R3_r2_mel64_res",
    "R4_r3_ref_knn_mel64",
    "R5_r1_plus_p8",
    "R6_nn1_v2_p8_full",
    "R7_subspace_v2_p8_full",
    "R8_r6_plus_mel64_knn",
    "R9_vtln_mel64_pure",
    "R10b_nn1_v3_p8_only",
    "R10_nn1_v3_p8_mel64knn",
    "Y3b_oracle_bank",
    "B0_L3_base",
)


@dataclass
class SpeakerFingerprint:
    """Compact 0.0 MB Mel64 + canonical-anchor + formant + BAP speaker descriptor."""

    name: str
    f0_med_hz: float
    f0_mean_st: float
    f0_std_st: float
    ref_log_amp: float
    f1_med_hz: float
    f2_med_hz: float
    f3_med_hz: float
    mel_mean: np.ndarray
    mel_std: np.ndarray
    mel_anc12_res: np.ndarray
    bap_mean: np.ndarray
    uv_mel_mean: np.ndarray
    voiced_mel64: np.ndarray | None = None
    voiced_bap: np.ndarray | None = None
    tgt_prof: VoiceCloneProfile | None = None
    tgt_phasor: np.ndarray | None = None
    p7_data: dict[str, Any] | None = None


def _compute_anc12_and_formants(
    mel_v: np.ndarray,
    f0_med_hz: float,
) -> tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Compute canonical 12-anchor Mel64 residuals and F1-F3 formants from voiced Mel64 frames."""
    n_tot = len(mel_v)
    mel_mean = np.mean(mel_v, axis=0)
    mel_std = np.maximum(np.std(mel_v, axis=0), 0.05)

    idx = np.linspace(0, n_tot - 1, min(n_tot, 1600), dtype=np.int32)
    m_sub = mel_v[idx]
    env_v = mel_dct_to_log_env(m_sub, n_bins=N_BINS, sr=SR)
    f14 = extract_trueharm_f14_hz(env_v, f0_med_hz)
    if len(f14) >= 3:
        f1, f2, f3 = float(f14[0]), float(f14[1]), float(f14[2])
    else:
        f1, f2, f3 = 480.0, 1850.0, 3000.0

    env_norm = normalize_env_shared_band(env_v, _FREQS)
    z_raw = compute_canonical_voiced_coords(env_norm, _FREQS, f1, f2, f3)
    z = (z_raw - np.mean(z_raw, axis=0, keepdims=True)) / np.maximum(np.std(z_raw, axis=0, keepdims=True), 1e-4)
    w12 = voiced_anchor_weights(z, tau=1.15)

    mel_anc12 = np.zeros((12, N_MEL_DIM), dtype=np.float64)
    for a_i in range(12):
        ws = float(np.sum(w12[:, a_i]))
        mel_anc12[a_i] = (w12[:, a_i] @ m_sub) / ws if ws >= 5.0 else mel_mean
    mel_anc12_res = mel_anc12 - mel_mean[None, :]
    return f1, f2, f3, mel_mean, mel_std, mel_anc12_res


def extract_anchor_fingerprint(name: str, bank: CoupledBank) -> SpeakerFingerprint:
    """Extract corpus descriptor directly from an anchor speaker's cached `CoupledBank`."""
    vm_tok = bank.purity_ok & (np.mean(bank.vp, axis=1) >= 0.45)
    if int(np.sum(vm_tok)) < 50:
        vm_tok = bank.purity_ok & (np.mean(bank.vp, axis=1) >= 0.35)
    mel_v = bank.mel64[vm_tok].reshape(-1, N_MEL_DIM)
    bap_v = bank.bap[vm_tok].reshape(-1, N_BAP)
    if len(mel_v) > 4000:
        idx = np.linspace(0, len(mel_v) - 1, 4000, dtype=np.int32)
        mel_v = mel_v[idx]
        bap_v = bap_v[idx]

    f1, f2, f3, mel_mean, mel_std, mel_anc12_res = _compute_anc12_and_formants(mel_v, bank.spk_f0_med_hz)
    uv_tok = bank.purity_ok & (np.mean(bank.vp, axis=1) <= 0.15)
    uv_mel_mean = np.median(bank.mel64[uv_tok].reshape(-1, N_MEL_DIM), axis=0) if np.any(uv_tok) else mel_mean.copy()
    bap_mean = np.median(bap_v, axis=0)
    return SpeakerFingerprint(
        name=name,
        f0_med_hz=float(bank.spk_f0_med_hz),
        f0_mean_st=float(bank.spk_f0_mean_st),
        f0_std_st=float(bank.spk_f0_std_st),
        ref_log_amp=float(bank.ref_log_amp),
        f1_med_hz=f1,
        f2_med_hz=f2,
        f3_med_hz=f3,
        mel_mean=mel_mean,
        mel_std=mel_std,
        mel_anc12_res=mel_anc12_res,
        bap_mean=bap_mean,
        uv_mel_mean=uv_mel_mean,
    )


def extract_target_fingerprint(
    name: str,
    ref_paths: Sequence[Path],
    *,
    need_p7: bool,
) -> SpeakerFingerprint:
    """Extract target descriptor + phase + optional P7 model strictly from raw 30s ref WAVs."""
    ref_wavs: list[np.ndarray] = []
    f0_l: list[np.ndarray] = []
    mel_l: list[np.ndarray] = []
    bap_l: list[np.ndarray] = []
    uv_l: list[np.ndarray] = []
    ref_log_amps: list[float] = []

    for rp in ref_paths:
        w24, _ = _read_24k_pcm(rp)
        ref_wavs.append(w24)
        log_env, f0, voi, bap = analyze_true_harmonic_env(w24, sr=SR, hop=HOP, n_fft=N_FFT)
        vm = voi & (f0 > 45.0)
        if int(np.sum(vm)) < 8:
            continue
        utt_log_ref = float(np.median(np.mean(log_env[vm, 1:257], axis=1)))
        mel64 = log_env_to_mel_dct(log_env - utt_log_ref, n_dim=N_MEL_DIM, sr=SR)
        ref_log_amps.append(utt_log_ref)
        f0_l.append(f0[vm])
        mel_l.append(mel64[vm])
        bap_l.append(bap[vm])
        uvm = (~voi) & (np.mean(log_env[:, 1:257], axis=1) >= utt_log_ref - 2.6)
        if np.any(uvm):
            uv_l.append(mel64[uvm])

    if not f0_l:
        raise RuntimeError(f"No voiced frames extracted from target refs for {name}")

    f0_cat = np.concatenate(f0_l, axis=0)
    mel_v_cat = np.concatenate(mel_l, axis=0)
    bap_cat = np.concatenate(bap_l, axis=0)
    f0_med_hz = float(np.median(f0_cat))
    st = 12.0 * np.log2(f0_cat / max(f0_med_hz, 45.0))
    st = st[np.abs(st) < 12.0]
    f0_mean_st = float(np.mean(st)) if len(st) else 0.0
    f0_std_st = float(np.clip(np.std(st), 1.4, 4.5)) if len(st) >= 8 else 2.5
    ref_log_amp = float(np.median(ref_log_amps))
    bap_mean = np.median(bap_cat, axis=0)

    f1, f2, f3, mel_mean, mel_std, mel_anc12_res = _compute_anc12_and_formants(mel_v_cat, f0_med_hz)
    uv_mel_mean = np.median(np.concatenate(uv_l, axis=0), axis=0) if uv_l else mel_mean.copy()

    if len(mel_v_cat) > 4000:
        idx = np.linspace(0, len(mel_v_cat) - 1, 4000, dtype=np.int32)
        mel_v_cat = mel_v_cat[idx]
        bap_cat = bap_cat[idx]

    tgt_prof = extract_clone_profile_from_wavs(ref_paths, name=f"p9_rb_{name}", profile_id=f"p9_rb_{name}")
    tgt_phasor = tgt_prof.reconstruct_coherent_phasor()
    p7_data = enroll_zh_p7_speaker(ref_wavs, tgt_prof) if need_p7 else None

    return SpeakerFingerprint(
        name=name,
        f0_med_hz=f0_med_hz,
        f0_mean_st=f0_mean_st,
        f0_std_st=f0_std_st,
        ref_log_amp=ref_log_amp,
        f1_med_hz=f1,
        f2_med_hz=f2,
        f3_med_hz=f3,
        mel_mean=mel_mean,
        mel_std=mel_std,
        mel_anc12_res=mel_anc12_res,
        bap_mean=bap_mean,
        uv_mel_mean=uv_mel_mean,
        voiced_mel64=mel_v_cat,
        voiced_bap=bap_cat,
        tgt_prof=tgt_prof,
        tgt_phasor=tgt_phasor,
        p7_data=p7_data,
    )


def _fp_vec(fp: SpeakerFingerprint) -> np.ndarray:
    return np.concatenate([
        np.array([3.0 * math.log2(max(fp.f0_med_hz, 50.0) / 160.0)], dtype=np.float64),
        fp.mel_mean[1:32],
        0.10 * fp.mel_anc12_res[:, 1:17].ravel(),
        2.0 * fp.bap_mean[:4],
    ])


def _solve_simplex_qp(
    phi_act: np.ndarray,
    phi_t: np.ndarray,
    n_total: int,
    act: Sequence[int],
    fallback_idx: int,
) -> tuple[np.ndarray, int]:
    m = len(act)
    w0 = np.full(m, 1.0 / float(m), dtype=np.float64)

    def _obj(w: np.ndarray) -> float:
        diff = phi_act.T @ w - phi_t
        return float(np.sum(diff * diff) + 0.25 * np.sum(w * w))

    res = minimize(
        _obj,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
    )
    if res.success and np.all(np.isfinite(res.x)) and float(np.sum(np.maximum(res.x, 0.0))) > 1e-8:
        w_opt = np.maximum(np.asarray(res.x, dtype=np.float64), 0.0)
    else:
        w_opt = w0

    w_full = np.zeros(n_total, dtype=np.float64)
    for j, a_idx in enumerate(act):
        w_full[a_idx] = float(w_opt[j])
    w_sum = float(np.sum(w_full))
    if w_sum > 1e-12:
        w_full /= w_sum
    else:
        w_full[fallback_idx] = 1.0
    return w_full, int(np.argmax(w_full))


def solve_anchor_weights(
    tgt: SpeakerFingerprint,
    anchors: Sequence[SpeakerFingerprint],
) -> tuple[np.ndarray, int, int]:
    """Solve convex simplex anchor weights and return `(w_full, nn1_idx, sub_base_idx)`."""
    phi_t = _fp_vec(tgt)
    dists = [float(np.linalg.norm(_fp_vec(a) - phi_t)) for a in anchors]
    nn1_idx = int(np.argmin(dists))

    st_diffs = [abs(12.0 * math.log2(max(a.f0_med_hz, 45.0) / max(tgt.f0_med_hz, 45.0))) for a in anchors]
    act = [i for i, d in enumerate(st_diffs) if d <= 7.0]
    if len(act) < 2:
        act = list(np.argsort(st_diffs)[: min(3, len(anchors))])

    phi_act = np.stack([_fp_vec(anchors[i]) for i in act], axis=0)
    w_full, sub_base_idx = _solve_simplex_qp(phi_act, phi_t, len(anchors), act, nn1_idx)
    return w_full, nn1_idx, sub_base_idx


def _fp_vec_v2(fp: SpeakerFingerprint) -> np.ndarray:
    return np.concatenate([
        np.array([
            8.0 * math.log2(max(fp.f0_med_hz, 50.0) / 160.0),
            3.0 * math.log2(max(fp.f1_med_hz, 200.0) / 500.0),
            3.0 * math.log2(max(fp.f2_med_hz, 800.0) / 1800.0),
            3.0 * math.log2(max(fp.f3_med_hz, 1600.0) / 2800.0),
        ], dtype=np.float64),
        0.65 * fp.mel_mean[1:24],
        0.08 * fp.mel_anc12_res[:, 1:17].ravel(),
        2.0 * fp.bap_mean[:4],
    ])


def _solve_register_safe_weights(
    tgt: SpeakerFingerprint,
    anchors: Sequence[SpeakerFingerprint],
    vec_fn,
) -> tuple[np.ndarray, int, int]:
    """Register-safe simplex anchor selector parameterized by descriptor vectorizer."""
    tgt_is_fem = tgt.f0_med_hz >= 175.0
    same_side = [i for i, a in enumerate(anchors) if (a.f0_med_hz >= 175.0) == tgt_is_fem]
    st_diffs = [abs(12.0 * math.log2(max(a.f0_med_hz, 45.0) / max(tgt.f0_med_hz, 45.0))) for a in anchors]
    act = [i for i in same_side if st_diffs[i] <= 5.5]
    if len(act) < 2:
        act = same_side if len(same_side) >= 1 else list(np.argsort(st_diffs)[: min(3, len(anchors))])

    phi_t = vec_fn(tgt)
    dists_act = [float(np.linalg.norm(vec_fn(anchors[i]) - phi_t)) for i in act]
    nn1_idx = act[int(np.argmin(dists_act))]
    phi_act = np.stack([vec_fn(anchors[i]) for i in act], axis=0)
    w_full, sub_base_idx = _solve_simplex_qp(phi_act, phi_t, len(anchors), act, nn1_idx)
    return w_full, nn1_idx, sub_base_idx


def solve_anchor_weights_v2(
    tgt: SpeakerFingerprint,
    anchors: Sequence[SpeakerFingerprint],
) -> tuple[np.ndarray, int, int]:
    """Register-safe, formant-weighted simplex anchor selector `(w_full, nn1_idx, sub_base_idx)`."""
    return _solve_register_safe_weights(tgt, anchors, _fp_vec_v2)


def _fp_vec_v3(fp: SpeakerFingerprint) -> np.ndarray:
    """Tilt-invariant physical descriptor prioritizing F0, F1-F3 formants, BAP, and mid/high Mel."""
    return np.concatenate([
        np.array([
            10.0 * math.log2(max(fp.f0_med_hz, 50.0) / 160.0),
            5.0 * math.log2(max(fp.f1_med_hz, 200.0) / 500.0),
            5.0 * math.log2(max(fp.f2_med_hz, 800.0) / 1800.0),
            5.0 * math.log2(max(fp.f3_med_hz, 1600.0) / 2800.0),
        ], dtype=np.float64),
        6.0 * fp.bap_mean[:3],
        0.45 * fp.mel_mean[4:24],
    ])


def solve_anchor_weights_v3(
    tgt: SpeakerFingerprint,
    anchors: Sequence[SpeakerFingerprint],
) -> tuple[np.ndarray, int, int]:
    """Tilt-invariant, register-safe anchor selector `(w_full, nn1_idx, sub_base_idx)`."""
    return _solve_register_safe_weights(tgt, anchors, _fp_vec_v3)


def build_subspace_src_stats(
    bank_sub_orig_f0: CoupledBank,
    sub_fp: SpeakerFingerprint,
    base_src_stats: dict[str, Any],
    bank_tag: str,
) -> dict[str, Any]:
    """Build matched Stage P8 `src_stats` dict aligned with shifted subspace `bank_sub`."""
    prof_sub = copy.deepcopy(base_src_stats["prof"])
    prof_sub.f0_median_hz = float(sub_fp.f0_med_hz)
    prof_sub.f1_median_hz = float(sub_fp.f1_med_hz)
    prof_sub.f2_median_hz = float(sub_fp.f2_med_hz)
    prof_sub.f3_median_hz = float(sub_fp.f3_med_hz)
    prof_sub.bap6_voiced_median = [float(x) for x in sub_fp.bap_mean]

    vm_tok = bank_sub_orig_f0.purity_ok & (np.mean(bank_sub_orig_f0.vp, axis=1) >= 0.45)
    if int(np.sum(vm_tok)) < 50:
        vm_tok = bank_sub_orig_f0.purity_ok & (np.mean(bank_sub_orig_f0.vp, axis=1) >= 0.35)
    mel_v = bank_sub_orig_f0.mel64[vm_tok].reshape(-1, N_MEL_DIM)
    if len(mel_v) > 3000:
        mel_v = mel_v[np.linspace(0, len(mel_v) - 1, 3000, dtype=np.int32)]
    env_sub = normalize_env_shared_band(mel_dct_to_log_env(mel_v, n_bins=N_BINS, sr=SR), _FREQS)
    return {
        "bank_name": bank_tag,
        "env": env_sub,
        "h_voc": np.zeros(N_BINS, dtype=np.float64),
        "prof": prof_sub,
        "f0_med_hz": float(sub_fp.f0_med_hz),
        "f1_med_hz": float(sub_fp.f1_med_hz),
        "f2_med_hz": float(sub_fp.f2_med_hz),
        "f3_med_hz": float(sub_fp.f3_med_hz),
    }


def blend_fingerprints(anchors: Sequence[SpeakerFingerprint], w_full: np.ndarray) -> SpeakerFingerprint:
    """Compute weighted convex combination of anchor speaker descriptors."""
    return SpeakerFingerprint(
        name="subspace_blend",
        f0_med_hz=float(sum(float(w_full[i]) * a.f0_med_hz for i, a in enumerate(anchors))),
        f0_mean_st=float(sum(float(w_full[i]) * a.f0_mean_st for i, a in enumerate(anchors))),
        f0_std_st=float(sum(float(w_full[i]) * a.f0_std_st for i, a in enumerate(anchors))),
        ref_log_amp=float(sum(float(w_full[i]) * a.ref_log_amp for i, a in enumerate(anchors))),
        f1_med_hz=float(sum(float(w_full[i]) * a.f1_med_hz for i, a in enumerate(anchors))),
        f2_med_hz=float(sum(float(w_full[i]) * a.f2_med_hz for i, a in enumerate(anchors))),
        f3_med_hz=float(sum(float(w_full[i]) * a.f3_med_hz for i, a in enumerate(anchors))),
        mel_mean=sum(float(w_full[i]) * a.mel_mean for i, a in enumerate(anchors)),
        mel_std=sum(float(w_full[i]) * a.mel_std for i, a in enumerate(anchors)),
        mel_anc12_res=sum(float(w_full[i]) * a.mel_anc12_res for i, a in enumerate(anchors)),
        bap_mean=sum(float(w_full[i]) * a.bap_mean for i, a in enumerate(anchors)),
        uv_mel_mean=sum(float(w_full[i]) * a.uv_mel_mean for i, a in enumerate(anchors)),
    )


def make_f0_overridden_bank(donor: CoupledBank, tgt: SpeakerFingerprint) -> CoupledBank:
    """Shallow-copy donor bank while overriding speaker F0 calibration stats to target."""
    out = copy.copy(donor)
    out.spk_f0_med_hz = float(tgt.f0_med_hz)
    out.spk_f0_mean_st = float(tgt.f0_mean_st)
    out.spk_f0_std_st = float(tgt.f0_std_st)
    return out


def make_subspace_bank(
    donor: CoupledBank,
    anchor_banks: Sequence[CoupledBank],
    w_full: np.ndarray,
    tgt: SpeakerFingerprint,
) -> CoupledBank:
    """Copy donor bank and shift each phoneme's Mel64/BAP/duration toward convex anchor subspace."""
    out = copy.copy(donor)
    out.mel64 = donor.mel64.copy()
    out.bap = donor.bap.copy()
    out.proto_mel64 = {k: v.copy() for k, v in donor.proto_mel64.items()}
    out.proto_bap = {k: v.copy() for k, v in donor.proto_bap.items()}
    out.dur_med_pk = dict(donor.dur_med_pk)
    out.dur_med_ctx = dict(donor.dur_med_ctx)

    active_k = [i for i in range(len(anchor_banks)) if float(w_full[i]) > 1e-4]
    ctx_by_pk: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    for k_ctx in out.dur_med_ctx:
        ctx_by_pk[k_ctx[0]].append(k_ctx)

    for pk_k, idxs in donor.by_pk.items():
        mel_num = np.zeros_like(donor.proto_mel64[pk_k], dtype=np.float64)
        bap_num = np.zeros_like(donor.proto_bap[pk_k], dtype=np.float64)
        w_spec = 0.0
        dur_num = 0.0
        w_dur = 0.0
        for k in active_k:
            bk = anchor_banks[k]
            wk = float(w_full[k])
            if pk_k in bk.proto_mel64:
                mel_num += wk * bk.proto_mel64[pk_k]
                bap_num += wk * bk.proto_bap[pk_k]
                w_spec += wk
            if pk_k in bk.dur_med_pk:
                dur_num += wk * float(bk.dur_med_pk[pk_k])
                w_dur += wk
        if w_spec > 1e-8:
            sub_mel = mel_num / w_spec
            sub_bap = bap_num / w_spec
            d_mel = sub_mel[:, 1:48] - donor.proto_mel64[pk_k][:, 1:48]
            out.mel64[idxs, :, 1:48] += 0.85 * d_mel[None, :, :]
            out.proto_mel64[pk_k][:, 1:48] += 0.85 * d_mel
            d_bap = sub_bap - donor.proto_bap[pk_k]
            out.bap[idxs] = np.clip(out.bap[idxs] + 0.80 * d_bap[None, :, :], 0.004, 0.995)
            out.proto_bap[pk_k] = np.clip(out.proto_bap[pk_k] + 0.80 * d_bap, 0.004, 0.995)
        if w_dur > 1e-8 and pk_k in donor.dur_med_pk:
            sub_dur = dur_num / w_dur
            r_d = float(np.clip(sub_dur / max(float(donor.dur_med_pk[pk_k]), 10.0), 0.65, 1.55))
            out.dur_med_pk[pk_k] = float(donor.dur_med_pk[pk_k]) * r_d
            for k_ctx in ctx_by_pk.get(pk_k, ()):
                out.dur_med_ctx[k_ctx] = float(donor.dur_med_ctx[k_ctx]) * r_d

    out.global_mel64 = np.median(out.mel64, axis=0)
    out.global_bap = np.median(out.bap, axis=0)
    out.spk_f0_med_hz = float(tgt.f0_med_hz)
    out.spk_f0_mean_st = float(tgt.f0_mean_st)
    out.spk_f0_std_st = float(tgt.f0_std_st)
    return out


def _apply_r3_adaptation(
    ctrl: LarynxControl,
    mel_all: np.ndarray,
    speech_mask: np.ndarray,
    ref_log_amp: float,
    sub_fp: SpeakerFingerprint,
    tgt: SpeakerFingerprint,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply canonical-anchor + LTAS + variance + BAP + UV residual adaptation on `Mel64`."""
    mel_out = mel_all.copy()
    bap_out = np.asarray(ctrl.bap, dtype=np.float64).copy()
    log_env_out = np.asarray(ctrl.log_env, dtype=np.float64).copy()

    vm = speech_mask & np.asarray(ctrl.voiced, dtype=bool) & (np.asarray(ctrl.f0_hz, dtype=np.float64) > 45.0)
    if np.any(vm):
        mel_v = mel_out[vm].copy()
        env_v = mel_dct_to_log_env(mel_v, n_bins=N_BINS, sr=SR)
        env_norm = normalize_env_shared_band(env_v, _FREQS)
        z_raw = compute_canonical_voiced_coords(
            env_norm, _FREQS, sub_fp.f1_med_hz, sub_fp.f2_med_hz, sub_fp.f3_med_hz
        )
        z = (z_raw - np.mean(z_raw, axis=0, keepdims=True)) / np.maximum(np.std(z_raw, axis=0, keepdims=True), 1e-4)
        w12 = voiced_anchor_weights(z, tau=1.15)
        d_anc = np.clip(w12 @ (tgt.mel_anc12_res[:, 1:24] - sub_fp.mel_anc12_res[:, 1:24]), -1.8, 1.8)
        mel_v[:, 1:24] += 0.65 * d_anc
        mel_v[:, 1:32] += 0.88 * (tgt.mel_mean[1:32] - sub_fp.mel_mean[1:32])
        mel_v[:, 32:48] += 0.65 * (tgt.mel_mean[32:48] - sub_fp.mel_mean[32:48])
        r_std = 1.0 + 0.45 * (
            np.clip(tgt.mel_std[1:32] / np.maximum(sub_fp.mel_std[1:32], 0.08), 0.78, 1.32) - 1.0
        )
        mel_v[:, 1:32] = tgt.mel_mean[1:32] + (mel_v[:, 1:32] - tgt.mel_mean[1:32]) * r_std
        mel_out[vm] = mel_v
        bap_out[vm] = np.clip(bap_out[vm] + 0.75 * (tgt.bap_mean - sub_fp.bap_mean), 0.004, 0.995)

    uvm = speech_mask & (~np.asarray(ctrl.voiced, dtype=bool))
    if np.any(uvm):
        mel_out[uvm, 1:24] += 0.50 * np.clip(tgt.uv_mel_mean[1:24] - sub_fp.uv_mel_mean[1:24], -1.5, 1.5)

    if np.any(speech_mask):
        log_env_out[speech_mask] = np.clip(
            mel_dct_to_log_env(mel_out[speech_mask], n_bins=N_BINS, sr=SR) + float(ref_log_amp),
            -16.0,
            6.0,
        )
    return mel_out, bap_out, log_env_out


def _query_voiced_knn(mel_v: np.ndarray, tgt: SpeakerFingerprint) -> tuple[np.ndarray, np.ndarray]:
    """Query top-8 weighted target voiced frames on normalized Mel64[1:20]."""
    assert tgt.voiced_mel64 is not None and tgt.voiced_bap is not None
    w_q = np.empty(19, dtype=np.float64)
    w_q[:9] = 1.4
    w_q[9:] = 0.8
    inv_std = w_q / np.maximum(tgt.mel_std[1:20], 0.05)

    q_feat = mel_v[:, 1:20] * inv_std[None, :]
    r_feat = tgt.voiced_mel64[:, 1:20] * inv_std[None, :]
    q2 = np.sum(q_feat * q_feat, axis=1, keepdims=True)
    r2 = np.sum(r_feat * r_feat, axis=1, keepdims=True).T
    d2 = np.maximum(q2 + r2 - 2.0 * (q_feat @ r_feat.T), 0.0)

    n_ref = len(tgt.voiced_mel64)
    k = min(8, n_ref)
    if n_ref > k:
        nn_idx = np.argpartition(d2, k, axis=1)[:, :k]
        d2_k = np.take_along_axis(d2, nn_idx, axis=1)
    else:
        nn_idx = np.broadcast_to(np.arange(n_ref, dtype=np.int32)[None, :], (len(mel_v), n_ref))
        d2_k = d2

    scale = max(float(np.median(d2_k)), 1e-4)
    logits = -d2_k / (2.0 * scale)
    logits -= np.max(logits, axis=1, keepdims=True)
    wts = np.exp(logits)
    wts /= np.maximum(np.sum(wts, axis=1, keepdims=True), 1e-12)

    m_knn = np.sum(wts[:, :, None] * tgt.voiced_mel64[nn_idx], axis=1)
    b_knn = np.sum(wts[:, :, None] * tgt.voiced_bap[nn_idx], axis=1)
    return m_knn, b_knn


def _smooth_voiced_delta(d_mel: np.ndarray, vm: np.ndarray) -> np.ndarray:
    v_idx = np.flatnonzero(vm)
    d_mel_sm = d_mel.copy()
    if len(v_idx) >= 3:
        contig_mid = (v_idx[1:-1] == v_idx[:-2] + 1) & (v_idx[2:] == v_idx[1:-1] + 1)
        d_mel_sm[1:-1][contig_mid] = (
            0.15 * d_mel[:-2][contig_mid]
            + 0.70 * d_mel[1:-1][contig_mid]
            + 0.15 * d_mel[2:][contig_mid]
        )
    return d_mel_sm


def _apply_r4_ref_knn(
    ctrl_r2: LarynxControl,
    mel_r3: np.ndarray,
    bap_r3: np.ndarray,
    log_env_r3: np.ndarray,
    speech_mask: np.ndarray,
    ref_log_amp: float,
    tgt: SpeakerFingerprint,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine `R3` voiced frames via soft `k=8` NN projection onto target 30s ref Mel64 frames."""
    if tgt.voiced_mel64 is None or tgt.voiced_bap is None or len(tgt.voiced_mel64) == 0:
        return bap_r3, log_env_r3

    vm = speech_mask & np.asarray(ctrl_r2.voiced, dtype=bool) & (np.asarray(ctrl_r2.f0_hz, dtype=np.float64) > 45.0)
    if not np.any(vm):
        return bap_r3, log_env_r3

    mel_out = mel_r3.copy()
    bap_out = bap_r3.copy()
    log_env_out = log_env_r3.copy()

    mel_v = mel_r3[vm]
    bap_v = bap_r3[vm]
    m_knn, b_knn = _query_voiced_knn(mel_v, tgt)

    d_mel = np.zeros_like(mel_v)
    d_mel[:, 1:12] = 0.25 * (m_knn[:, 1:12] - mel_v[:, 1:12])
    d_mel[:, 12:48] = 0.55 * (m_knn[:, 12:48] - mel_v[:, 12:48])
    d_mel[:, 48:] = 0.30 * (m_knn[:, 48:] - mel_v[:, 48:])

    mel_out[vm] = mel_v + _smooth_voiced_delta(d_mel, vm)
    bap_out[vm] = np.clip(0.60 * bap_v + 0.40 * b_knn, 0.004, 0.995)
    if np.any(speech_mask):
        log_env_out[speech_mask] = np.clip(
            mel_dct_to_log_env(mel_out[speech_mask], n_bins=N_BINS, sr=SR) + float(ref_log_amp),
            -16.0,
            6.0,
        )
    return bap_out, log_env_out


def _warp_sub_fingerprint(
    sub_fp: SpeakerFingerprint,
    knots_3f: tuple[np.ndarray, np.ndarray] | None,
    alpha_raw: float,
    strength: float,
) -> SpeakerFingerprint:
    """Apply VTLN frequency warp to subspace descriptor so R3 residual avoids double-counting VTLN."""
    env_m = mel_dct_to_log_env(sub_fp.mel_mean[None, :], n_bins=N_BINS, sr=SR)
    env_m_w = _warp_with_spec(env_m, knots_3f=knots_3f, alpha_raw=alpha_raw, strength=strength)
    mel_mean_w = log_env_to_mel_dct(env_m_w, n_dim=N_MEL_DIM, sr=SR)[0]

    mel_anc12_raw = sub_fp.mel_anc12_res + sub_fp.mel_mean[None, :]
    env_a = mel_dct_to_log_env(mel_anc12_raw, n_bins=N_BINS, sr=SR)
    env_a_w = _warp_with_spec(env_a, knots_3f=knots_3f, alpha_raw=alpha_raw, strength=strength)
    mel_anc12_w = log_env_to_mel_dct(env_a_w, n_dim=N_MEL_DIM, sr=SR)

    out = copy.copy(sub_fp)
    out.mel_mean = mel_mean_w
    out.mel_anc12_res = mel_anc12_w - mel_mean_w[None, :]
    return out


def _run_p8_clone_pipeline(
    bank: CoupledBank,
    txt: str,
    src_stats: dict[str, Any],
    tgt_fp: SpeakerFingerprint,
    base_phasor: np.ndarray | None,
    base_id: str,
    seed: int,
) -> tuple[LarynxControl, np.ndarray | None, dict[str, float], dict[str, Any]]:
    """Run coupled bank synthesis -> `apply_clone_to_control(0.90)` -> `apply_zh_p8_full_pipeline(0.90)`."""
    assert tgt_fp.tgt_prof is not None
    raw, laid, _, _, info = build_coupled_control(bank, txt, mode=COUPLED_MODE, seed=seed)
    cloned, eff_ph, _ = apply_clone_to_control(
        raw,
        src_stats["prof"],
        tgt_fp.tgt_prof,
        strength=0.90,
        clone_f0=True,
        clone_glottal=True,
        base_coherent_phasor=base_phasor,
    )
    ctrl_p8, phasor_p8, _, synth_kw = apply_zh_p8_full_pipeline(
        raw,
        cloned,
        laid,
        src_stats,
        tgt_fp.p7_data or {},
        tgt_fp.tgt_prof,
        eff_ph,
        strength=0.90,
        clone_f0=True,
        clone_rate=False,
        base_id=base_id,
    )
    return ctrl_p8, phasor_p8, synth_kw, info


def _apply_p8_mel64_knn_residual(ctrl_p8: LarynxControl, tgt_fp: SpeakerFingerprint) -> LarynxControl:
    """Apply `Mel64` kNN high-band timbre & BAP residual refinement on top of a P8 control."""
    vm = np.asarray(ctrl_p8.voiced, dtype=bool) & (np.asarray(ctrl_p8.f0_hz, dtype=np.float64) > 45.0)
    log_env_out = np.asarray(ctrl_p8.log_env, dtype=np.float64).copy()
    bap_out = np.asarray(ctrl_p8.bap, dtype=np.float64).copy()
    if np.any(vm) and tgt_fp.voiced_mel64 is not None and len(tgt_fp.voiced_mel64) > 0:
        utt_ref = float(np.median(np.mean(log_env_out[vm, 1:257], axis=1)))
        mel_v = log_env_to_mel_dct(log_env_out[vm] - utt_ref, n_dim=N_MEL_DIM, sr=SR)
        m_knn, b_knn = _query_voiced_knn(mel_v, tgt_fp)
        d_mel = np.zeros_like(mel_v)
        d_mel[:, 1:12] = 0.15 * (m_knn[:, 1:12] - mel_v[:, 1:12])
        d_mel[:, 12:48] = 0.50 * (m_knn[:, 12:48] - mel_v[:, 12:48])
        d_mel[:, 48:56] = 0.35 * (m_knn[:, 48:56] - mel_v[:, 48:56])
        d_mel_sm = _smooth_voiced_delta(d_mel, vm)
        log_env_out[vm] = np.clip(
            log_env_out[vm] + mel_dct_to_log_env(d_mel_sm, n_bins=N_BINS, sr=SR), -16.0, 6.0
        )
        bap_out[vm] = np.clip(0.70 * bap_out[vm] + 0.30 * b_knn, 0.004, 0.995)
    return LarynxControl(f0_hz=ctrl_p8.f0_hz, voiced=ctrl_p8.voiced, log_env=log_env_out, bap=bap_out)


def run_loo_eval(
    *,
    targets: Sequence[str] | None = None,
    arms: Sequence[str] | None = None,
    manifest_path: Path = MANIFEST_PATH,
    cache_dir: Path = P3B_CACHE_DIR,
    f5_banks_dir: Path = F5_BANKS_DIR,
    out_tag: str = "p9_route_b_loo_fast",
    skip_asr: bool = False,
    force: bool = False,
    log=print,
) -> dict[str, Any]:
    mf = read_json(manifest_path)
    all_targets = mf["targets"]
    all_names = list(all_targets.keys())
    sel_targets = list(targets) if targets else list(all_names)
    sel_arms = list(arms) if arms else list(DEFAULT_ARMS)
    dev10, _ = load_p6_zh_eval_texts()

    need_p7 = any(
        a in sel_arms
        for a in (
            "R5_r1_plus_p8",
            "R6_nn1_v2_p8_full",
            "R7_subspace_v2_p8_full",
            "R8_r6_plus_mel64_knn",
            "R9_vtln_mel64_pure",
            "R10b_nn1_v3_p8_only",
            "R10_nn1_v3_p8_mel64knn",
        )
    )
    need_rb = any(a.startswith("R") for a in sel_arms)
    need_v1 = any(
        a in sel_arms
        for a in ("R1_loo_nn1_raw", "R2_loo_subspace", "R3_r2_mel64_res", "R4_r3_ref_knn_mel64", "R5_r1_plus_p8")
    )
    need_v2 = any(
        a in sel_arms
        for a in ("R6_nn1_v2_p8_full", "R7_subspace_v2_p8_full", "R8_r6_plus_mel64_knn", "R9_vtln_mel64_pure")
    )
    need_v3 = any(a in sel_arms for a in ("R10b_nn1_v3_p8_only", "R10_nn1_v3_p8_mel64knn"))

    banks_by_name: dict[str, CoupledBank] = {}
    anchor_fp_by_name: dict[str, SpeakerFingerprint] = {}
    if need_rb:
        log(f"[Route-B-LOO] Loading {len(all_names)} coupled caches & anchor descriptors...", flush=True)
        for nm in all_names:
            bk = CoupledBank(cache_dir / f"{nm}_coupled_n500.npz")
            banks_by_name[nm] = bk
            anchor_fp_by_name[nm] = extract_anchor_fingerprint(nm, bk)

    rig = _ScoringRig(load_asr=not skip_asr, asr_cache_path=OUT_ROOT / "ladder_asr_cache.json")
    per_target: dict[str, dict[str, Any]] = {}
    anchor_meta_by_target: dict[str, dict[str, Any]] = {}

    for tgt_name in sel_targets:
        td = all_targets[tgt_name]
        ref_ps = [Path(c["wav"]) for c in td["ref_tiers"]["30s"]["clips"]]

        # Strict Leave-One-Out anchor pool
        anchor_names = [nm for nm in all_names if nm != tgt_name]
        assert tgt_name not in anchor_names

        tgt_fp: SpeakerFingerprint | None = None
        nn1_name = "-"
        sub_base_name = "-"
        top3_pairs: list[tuple[str, float]] = []
        bank_nn1_f0: CoupledBank | None = None
        bank_nn1_orig: CoupledBank | None = None
        bank_sub: CoupledBank | None = None
        sub_fp: SpeakerFingerprint | None = None
        src_stats_nn1: dict[str, Any] | None = None
        base_phasor_nn1: np.ndarray | None = None
        bank_nn1_v2: CoupledBank | None = None
        src_stats_nn1_v2: dict[str, Any] | None = None
        base_phasor_nn1_v2: np.ndarray | None = None
        bank_sub_v2_orig: CoupledBank | None = None
        bank_sub_v2_tgt: CoupledBank | None = None
        sub_fp_v2: SpeakerFingerprint | None = None
        sub_fp_v2_warped: SpeakerFingerprint | None = None
        src_stats_sub_v2: dict[str, Any] | None = None
        vtln_alpha_v2: float = 1.0
        vtln_knots_v2: tuple[np.ndarray, np.ndarray] | None = None
        bank_nn1_v3: CoupledBank | None = None
        src_stats_nn1_v3: dict[str, Any] | None = None
        base_phasor_nn1_v3: np.ndarray | None = None

        if need_rb:
            tgt_fp = extract_target_fingerprint(tgt_name, ref_ps, need_p7=need_p7)
            anchor_fps = [anchor_fp_by_name[nm] for nm in anchor_names]
            anchor_bks = [banks_by_name[nm] for nm in anchor_names]

            if need_v1:
                w_full, nn1_idx, sub_base_idx = solve_anchor_weights(tgt_fp, anchor_fps)
                nn1_name = anchor_names[nn1_idx]
                sub_base_name = anchor_names[sub_base_idx]
                order = np.argsort(-w_full)[:3]
                top3_pairs = [(anchor_names[int(j)], round(float(w_full[int(j)]), 3)) for j in order if float(w_full[int(j)]) > 1e-4]
                if not need_v2 and not need_v3:
                    anchor_meta_by_target[tgt_name] = {
                        "tgt_f0_med_hz": round(tgt_fp.f0_med_hz, 1),
                        "nn1": nn1_name,
                        "sub_base": sub_base_name,
                        "top3": top3_pairs,
                    }
                    log(
                        f"[Route-B-LOO] {tgt_name} (f0={tgt_fp.f0_med_hz:.1f}Hz): "
                        f"nn1={nn1_name}, sub_base={sub_base_name}, top3={top3_pairs}",
                        flush=True,
                    )

                need_r1 = "R1_loo_nn1_raw" in sel_arms
                need_r234 = any(a in sel_arms for a in ("R2_loo_subspace", "R3_r2_mel64_res", "R4_r3_ref_knn_mel64"))
                if need_r1:
                    bank_nn1_f0 = make_f0_overridden_bank(anchor_bks[nn1_idx], tgt_fp)
                if need_r234:
                    bank_sub = make_subspace_bank(anchor_bks[sub_base_idx], anchor_bks, w_full, tgt_fp)
                    sub_fp = blend_fingerprints(anchor_fps, w_full)
                if "R5_r1_plus_p8" in sel_arms:
                    bank_nn1_orig = anchor_bks[nn1_idx]
                    bdir = f5_banks_dir / f"{nn1_name}_n500"
                    bname = f"f5_{nn1_name}_n500"
                    _, dry_prof_nn1 = _load_bank_assets(bdir, bname)
                    src_stats_nn1 = _load_bank_src_stats(bdir, bname, dry_prof_nn1)
                    base_phasor_nn1 = dry_prof_nn1.reconstruct_coherent_phasor()

            if need_v2:
                w_v2, nn1_v2_idx, sub_v2_idx = solve_anchor_weights_v2(tgt_fp, anchor_fps)
                nn1_v2_name = anchor_names[nn1_v2_idx]
                sub_v2_name = anchor_names[sub_v2_idx]
                order_v2 = np.argsort(-w_v2)[:3]
                top3_v2 = [(anchor_names[int(j)], round(float(w_v2[int(j)]), 3)) for j in order_v2 if float(w_v2[int(j)]) > 1e-4]
                if not need_v3:
                    anchor_meta_by_target[tgt_name] = {
                        "tgt_f0_med_hz": round(tgt_fp.f0_med_hz, 1),
                        "nn1": nn1_v2_name,
                        "sub_base": sub_v2_name,
                        "top3": top3_v2,
                    }
                    log(
                        f"[Route-B-LOO-v2] {tgt_name} (f0={tgt_fp.f0_med_hz:.1f}Hz): "
                        f"nn1={nn1_v2_name}, sub_base={sub_v2_name}, top3={top3_v2}",
                        flush=True,
                    )

                if "R6_nn1_v2_p8_full" in sel_arms or "R8_r6_plus_mel64_knn" in sel_arms:
                    bank_nn1_v2 = anchor_bks[nn1_v2_idx]
                    bdir_2 = f5_banks_dir / f"{nn1_v2_name}_n500"
                    bname_2 = f"f5_{nn1_v2_name}_n500"
                    _, dry_prof_v2 = _load_bank_assets(bdir_2, bname_2)
                    src_stats_nn1_v2 = _load_bank_src_stats(bdir_2, bname_2, dry_prof_v2)
                    base_phasor_nn1_v2 = dry_prof_v2.reconstruct_coherent_phasor()

                if "R7_subspace_v2_p8_full" in sel_arms or "R9_vtln_mel64_pure" in sel_arms:
                    sub_fp_v2 = blend_fingerprints(anchor_fps, w_v2)
                    bank_sub_v2_orig = make_subspace_bank(anchor_bks[sub_v2_idx], anchor_bks, w_v2, sub_fp_v2)
                    bdir_sb = f5_banks_dir / f"{sub_v2_name}_n500"
                    bname_sb = f"f5_{sub_v2_name}_n500"
                    _, dry_prof_sb = _load_bank_assets(bdir_sb, bname_sb)
                    base_src_sb = _load_bank_src_stats(bdir_sb, bname_sb, dry_prof_sb)
                    src_stats_sub_v2 = build_subspace_src_stats(bank_sub_v2_orig, sub_fp_v2, base_src_sb, f"sub_v2_{tgt_name}")
                    if "R9_vtln_mel64_pure" in sel_arms:
                        bank_sub_v2_tgt = make_subspace_bank(anchor_bks[sub_v2_idx], anchor_bks, w_v2, tgt_fp)
                        assert tgt_fp.tgt_prof is not None
                        vtln_alpha_v2, _ = estimate_clone_vtln(src_stats_sub_v2["prof"], tgt_fp.tgt_prof)
                        vtln_knots_v2 = _build_3formant_knots(
                            src_stats_sub_v2["prof"], tgt_fp.tgt_prof, vtln_alpha_v2, strength=1.0, sr=SR
                        )
                        sub_fp_v2_warped = _warp_sub_fingerprint(sub_fp_v2, vtln_knots_v2, vtln_alpha_v2, 0.85)

            if need_v3:
                w_v3, nn1_v3_idx, sub_v3_idx = solve_anchor_weights_v3(tgt_fp, anchor_fps)
                nn1_v3_name = anchor_names[nn1_v3_idx]
                sub_v3_name = anchor_names[sub_v3_idx]
                order_v3 = np.argsort(-w_v3)[:3]
                top3_v3 = [(anchor_names[int(j)], round(float(w_v3[int(j)]), 3)) for j in order_v3 if float(w_v3[int(j)]) > 1e-4]
                anchor_meta_by_target[tgt_name] = {
                    "tgt_f0_med_hz": round(tgt_fp.f0_med_hz, 1),
                    "nn1": nn1_v3_name,
                    "sub_base": sub_v3_name,
                    "top3": top3_v3,
                }
                log(
                    f"[Route-B-LOO-v3] {tgt_name} (f0={tgt_fp.f0_med_hz:.1f}Hz): "
                    f"nn1={nn1_v3_name}, sub_base={sub_v3_name}, top3={top3_v3}",
                    flush=True,
                )
                bank_nn1_v3 = anchor_bks[nn1_v3_idx]
                bdir_3 = f5_banks_dir / f"{nn1_v3_name}_n500"
                bname_3 = f"f5_{nn1_v3_name}_n500"
                _, dry_prof_v3 = _load_bank_assets(bdir_3, bname_3)
                src_stats_nn1_v3 = _load_bank_src_stats(bdir_3, bname_3, dry_prof_v3)
                base_phasor_nn1_v3 = dry_prof_v3.reconstruct_coherent_phasor()

        # Pre-generate Route B arms together per utterance so R2 -> R3 -> R4 reuse control computation
        items_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in sel_arms}
        stats_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for i_u, (uid, txt) in enumerate(dev10):
            seed_u = STUDIO_SEED + i_u
            # Pre-check cached baseline arms
            for arm in sel_arms:
                if arm == "L6_p8_full":
                    wp = OUT_ROOT / "ladder_wavs" / "L6" / "p8_full" / tgt_name / "30s" / f"{uid}.wav"
                    items_by_arm[arm].append({"id": uid, "text": txt, "wav": str(wp)})
                elif arm == "Y3b_oracle_bank":
                    wp = P3B_WAV_DIR / "Y3b_f0_hybrid70_varnorm" / tgt_name / f"{uid}.wav"
                    items_by_arm[arm].append({"id": uid, "text": txt, "wav": str(wp)})
                elif arm == "B0_L3_base":
                    wp = P3A_WAV_DIR / "B0_L3_base" / tgt_name / f"{uid}.wav"
                    if not wp.is_file():
                        wp = OUT_ROOT / "ladder_wavs" / "L3" / tgt_name / f"{uid}.wav"
                    items_by_arm[arm].append({"id": uid, "text": txt, "wav": str(wp)})

            # R1
            if "R1_loo_nn1_raw" in sel_arms:
                wp = RB_WAV_DIR / "R1_loo_nn1_raw" / tgt_name / f"{uid}.wav"
                sp = RB_WAV_DIR / "R1_loo_nn1_raw" / tgt_name / f"{uid}.json"
                if force or not wp.is_file() or not sp.is_file():
                    assert bank_nn1_f0 is not None and tgt_fp is not None
                    ctrl_1, _, _, _, info_1 = build_coupled_control(bank_nn1_f0, txt, mode=COUPLED_MODE, seed=seed_u)
                    wav_1 = synthesize_larynx_v2(
                        ctrl_1, glottal_mode="dynamic_coherent", coherent_phasor=tgt_fp.tgt_phasor, uv_level_boost_db=0.0, seed=seed_u
                    )
                    _write_pcm24(wp, wav_1)
                    write_json(sp, info_1)
                stats_by_arm["R1_loo_nn1_raw"].append(read_json(sp))
                items_by_arm["R1_loo_nn1_raw"].append({"id": uid, "text": txt, "wav": str(wp)})

            # R2 / R3 / R4 chained reuse
            r234_arms = [a for a in ("R2_loo_subspace", "R3_r2_mel64_res", "R4_r3_ref_knn_mel64") if a in sel_arms]
            if r234_arms:
                missing_r234 = any(
                    force
                    or not (RB_WAV_DIR / a / tgt_name / f"{uid}.wav").is_file()
                    or not (RB_WAV_DIR / a / tgt_name / f"{uid}.json").is_file()
                    for a in r234_arms
                )
                ctrl_2 = mel_all_2 = speech_mask_2 = info_2 = None
                mel_3 = bap_3 = log_env_3 = None
                if missing_r234:
                    assert bank_sub is not None and tgt_fp is not None and sub_fp is not None
                    ctrl_2, _, mel_all_2, speech_mask_2, info_2 = build_coupled_control(
                        bank_sub, txt, mode=COUPLED_MODE, seed=seed_u
                    )
                if "R2_loo_subspace" in sel_arms:
                    wp2 = RB_WAV_DIR / "R2_loo_subspace" / tgt_name / f"{uid}.wav"
                    sp2 = RB_WAV_DIR / "R2_loo_subspace" / tgt_name / f"{uid}.json"
                    if force or not wp2.is_file() or not sp2.is_file():
                        assert ctrl_2 is not None and tgt_fp is not None and info_2 is not None
                        wav_2 = synthesize_larynx_v2(
                            ctrl_2, glottal_mode="dynamic_coherent", coherent_phasor=tgt_fp.tgt_phasor, uv_level_boost_db=0.0, seed=seed_u
                        )
                        _write_pcm24(wp2, wav_2)
                        write_json(sp2, info_2)
                    stats_by_arm["R2_loo_subspace"].append(read_json(sp2))
                    items_by_arm["R2_loo_subspace"].append({"id": uid, "text": txt, "wav": str(wp2)})

                if "R3_r2_mel64_res" in sel_arms or "R4_r3_ref_knn_mel64" in sel_arms:
                    wp3 = RB_WAV_DIR / "R3_r2_mel64_res" / tgt_name / f"{uid}.wav"
                    sp3 = RB_WAV_DIR / "R3_r2_mel64_res" / tgt_name / f"{uid}.json"
                    wp4 = RB_WAV_DIR / "R4_r3_ref_knn_mel64" / tgt_name / f"{uid}.wav"
                    sp4 = RB_WAV_DIR / "R4_r3_ref_knn_mel64" / tgt_name / f"{uid}.json"
                    need_r3_comp = (
                        ("R3_r2_mel64_res" in sel_arms and (force or not wp3.is_file() or not sp3.is_file()))
                        or ("R4_r3_ref_knn_mel64" in sel_arms and (force or not wp4.is_file() or not sp4.is_file()))
                    )
                    if need_r3_comp:
                        assert ctrl_2 is not None and mel_all_2 is not None and speech_mask_2 is not None
                        assert bank_sub is not None and sub_fp is not None and tgt_fp is not None
                        mel_3, bap_3, log_env_3 = _apply_r3_adaptation(
                            ctrl_2, mel_all_2, speech_mask_2, bank_sub.ref_log_amp, sub_fp, tgt_fp
                        )
                    if "R3_r2_mel64_res" in sel_arms:
                        if force or not wp3.is_file() or not sp3.is_file():
                            assert ctrl_2 is not None and bap_3 is not None and log_env_3 is not None and info_2 is not None and tgt_fp is not None
                            ctrl_3 = LarynxControl(f0_hz=ctrl_2.f0_hz, voiced=ctrl_2.voiced, log_env=log_env_3, bap=bap_3)
                            wav_3 = synthesize_larynx_v2(
                                ctrl_3, glottal_mode="dynamic_coherent", coherent_phasor=tgt_fp.tgt_phasor, uv_level_boost_db=0.0, seed=seed_u
                            )
                            _write_pcm24(wp3, wav_3)
                            write_json(sp3, info_2)
                        stats_by_arm["R3_r2_mel64_res"].append(read_json(sp3))
                        items_by_arm["R3_r2_mel64_res"].append({"id": uid, "text": txt, "wav": str(wp3)})
                    if "R4_r3_ref_knn_mel64" in sel_arms:
                        if force or not wp4.is_file() or not sp4.is_file():
                            assert ctrl_2 is not None and mel_3 is not None and bap_3 is not None and log_env_3 is not None
                            assert speech_mask_2 is not None and bank_sub is not None and info_2 is not None and tgt_fp is not None
                            bap_4, log_env_4 = _apply_r4_ref_knn(
                                ctrl_2, mel_3, bap_3, log_env_3, speech_mask_2, bank_sub.ref_log_amp, tgt_fp
                            )
                            ctrl_4 = LarynxControl(f0_hz=ctrl_2.f0_hz, voiced=ctrl_2.voiced, log_env=log_env_4, bap=bap_4)
                            wav_4 = synthesize_larynx_v2(
                                ctrl_4, glottal_mode="dynamic_coherent", coherent_phasor=tgt_fp.tgt_phasor, uv_level_boost_db=0.0, seed=seed_u
                            )
                            _write_pcm24(wp4, wav_4)
                            write_json(sp4, info_2)
                        stats_by_arm["R4_r3_ref_knn_mel64"].append(read_json(sp4))
                        items_by_arm["R4_r3_ref_knn_mel64"].append({"id": uid, "text": txt, "wav": str(wp4)})

            # R5
            if "R5_r1_plus_p8" in sel_arms:
                wp5 = RB_WAV_DIR / "R5_r1_plus_p8" / tgt_name / f"{uid}.wav"
                sp5 = RB_WAV_DIR / "R5_r1_plus_p8" / tgt_name / f"{uid}.json"
                if force or not wp5.is_file() or not sp5.is_file():
                    assert bank_nn1_orig is not None and src_stats_nn1 is not None and tgt_fp is not None and tgt_fp.tgt_prof is not None
                    ctrl_orig, laid_orig, _, _, info_5 = build_coupled_control(
                        bank_nn1_orig, txt, mode=COUPLED_MODE, seed=seed_u
                    )
                    ctrl_p8, phasor_p8, _, synth_kw = apply_zh_p8_full_pipeline(
                        ctrl_orig,
                        ctrl_orig.copy(),
                        laid_orig,
                        src_stats_nn1,
                        tgt_fp.p7_data or {},
                        tgt_fp.tgt_prof,
                        base_phasor_nn1,
                        strength=0.85,
                        clone_f0=True,
                        clone_rate=False,
                        base_id=td["policy"],
                    )
                    wav_5 = synthesize_larynx_v2(
                        ctrl_p8,
                        glottal_mode="dynamic_coherent",
                        coherent_phasor=phasor_p8 if phasor_p8 is not None else tgt_fp.tgt_phasor,
                        uv_level_boost_db=0.35,
                        seed=seed_u,
                        **(synth_kw or {}),
                    )
                    _write_pcm24(wp5, wav_5)
                    write_json(sp5, info_5)
                stats_by_arm["R5_r1_plus_p8"].append(read_json(sp5))
                items_by_arm["R5_r1_plus_p8"].append({"id": uid, "text": txt, "wav": str(wp5)})

            # R6 & R8 (R6 P8 full -> R8 Mel64 kNN residual)
            r68_arms = [a for a in ("R6_nn1_v2_p8_full", "R8_r6_plus_mel64_knn") if a in sel_arms]
            if r68_arms:
                wp6 = RB_WAV_DIR / "R6_nn1_v2_p8_full" / tgt_name / f"{uid}.wav"
                sp6 = RB_WAV_DIR / "R6_nn1_v2_p8_full" / tgt_name / f"{uid}.json"
                wp8 = RB_WAV_DIR / "R8_r6_plus_mel64_knn" / tgt_name / f"{uid}.wav"
                sp8 = RB_WAV_DIR / "R8_r6_plus_mel64_knn" / tgt_name / f"{uid}.json"
                need_r6_comp = (
                    ("R6_nn1_v2_p8_full" in sel_arms and (force or not wp6.is_file() or not sp6.is_file()))
                    or ("R8_r6_plus_mel64_knn" in sel_arms and (force or not wp8.is_file() or not sp8.is_file()))
                )
                ctrl_6_p8 = phasor_6_p8 = synth_kw_6 = info_6 = None
                if need_r6_comp:
                    assert bank_nn1_v2 is not None and src_stats_nn1_v2 is not None and tgt_fp is not None and tgt_fp.tgt_prof is not None
                    raw_6, laid_6, _, _, info_6 = build_coupled_control(bank_nn1_v2, txt, mode=COUPLED_MODE, seed=seed_u)
                    cloned_6, eff_ph_6, _ = apply_clone_to_control(
                        raw_6,
                        src_stats_nn1_v2["prof"],
                        tgt_fp.tgt_prof,
                        strength=0.90,
                        clone_f0=True,
                        clone_glottal=True,
                        base_coherent_phasor=base_phasor_nn1_v2,
                    )
                    ctrl_6_p8, phasor_6_p8, _, synth_kw_6 = apply_zh_p8_full_pipeline(
                        raw_6,
                        cloned_6,
                        laid_6,
                        src_stats_nn1_v2,
                        tgt_fp.p7_data or {},
                        tgt_fp.tgt_prof,
                        eff_ph_6,
                        strength=0.90,
                        clone_f0=True,
                        clone_rate=False,
                        base_id=td["policy"],
                    )
                if "R6_nn1_v2_p8_full" in sel_arms:
                    if force or not wp6.is_file() or not sp6.is_file():
                        assert ctrl_6_p8 is not None and info_6 is not None and tgt_fp is not None
                        wav_6 = synthesize_larynx_v2(
                            ctrl_6_p8,
                            glottal_mode="dynamic_coherent",
                            coherent_phasor=phasor_6_p8 if phasor_6_p8 is not None else tgt_fp.tgt_phasor,
                            uv_level_boost_db=0.35,
                            seed=seed_u,
                            **(synth_kw_6 or {}),
                        )
                        _write_pcm24(wp6, wav_6)
                        write_json(sp6, info_6)
                    stats_by_arm["R6_nn1_v2_p8_full"].append(read_json(sp6))
                    items_by_arm["R6_nn1_v2_p8_full"].append({"id": uid, "text": txt, "wav": str(wp6)})
                if "R8_r6_plus_mel64_knn" in sel_arms:
                    if force or not wp8.is_file() or not sp8.is_file():
                        assert ctrl_6_p8 is not None and info_6 is not None and tgt_fp is not None
                        vm8 = np.asarray(ctrl_6_p8.voiced, dtype=bool) & (np.asarray(ctrl_6_p8.f0_hz, dtype=np.float64) > 45.0)
                        log_env_8 = np.asarray(ctrl_6_p8.log_env, dtype=np.float64).copy()
                        bap_8 = np.asarray(ctrl_6_p8.bap, dtype=np.float64).copy()
                        if np.any(vm8) and tgt_fp.voiced_mel64 is not None and len(tgt_fp.voiced_mel64) > 0:
                            utt_ref_8 = float(np.median(np.mean(log_env_8[vm8, 1:257], axis=1)))
                            mel_v8 = log_env_to_mel_dct(log_env_8[vm8] - utt_ref_8, n_dim=N_MEL_DIM, sr=SR)
                            m_knn_8, b_knn_8 = _query_voiced_knn(mel_v8, tgt_fp)
                            d_mel_8 = np.zeros_like(mel_v8)
                            d_mel_8[:, 1:12] = 0.15 * (m_knn_8[:, 1:12] - mel_v8[:, 1:12])
                            d_mel_8[:, 12:48] = 0.50 * (m_knn_8[:, 12:48] - mel_v8[:, 12:48])
                            d_mel_8[:, 48:56] = 0.35 * (m_knn_8[:, 48:56] - mel_v8[:, 48:56])
                            d_mel_8_sm = _smooth_voiced_delta(d_mel_8, vm8)
                            log_env_8[vm8] = np.clip(
                                log_env_8[vm8] + mel_dct_to_log_env(d_mel_8_sm, n_bins=N_BINS, sr=SR), -16.0, 6.0
                            )
                            bap_8[vm8] = np.clip(0.70 * bap_8[vm8] + 0.30 * b_knn_8, 0.004, 0.995)
                        ctrl_8 = LarynxControl(f0_hz=ctrl_6_p8.f0_hz, voiced=ctrl_6_p8.voiced, log_env=log_env_8, bap=bap_8)
                        wav_8 = synthesize_larynx_v2(
                            ctrl_8,
                            glottal_mode="dynamic_coherent",
                            coherent_phasor=phasor_6_p8 if phasor_6_p8 is not None else tgt_fp.tgt_phasor,
                            uv_level_boost_db=0.35,
                            seed=seed_u,
                            **(synth_kw_6 or {}),
                        )
                        _write_pcm24(wp8, wav_8)
                        write_json(sp8, info_6)
                    stats_by_arm["R8_r6_plus_mel64_knn"].append(read_json(sp8))
                    items_by_arm["R8_r6_plus_mel64_knn"].append({"id": uid, "text": txt, "wav": str(wp8)})

            # R7 (subspace v2 + apply_clone_to_control + apply_zh_p8_full_pipeline)
            if "R7_subspace_v2_p8_full" in sel_arms:
                wp7 = RB_WAV_DIR / "R7_subspace_v2_p8_full" / tgt_name / f"{uid}.wav"
                sp7 = RB_WAV_DIR / "R7_subspace_v2_p8_full" / tgt_name / f"{uid}.json"
                if force or not wp7.is_file() or not sp7.is_file():
                    assert bank_sub_v2_orig is not None and src_stats_sub_v2 is not None and tgt_fp is not None and tgt_fp.tgt_prof is not None
                    raw_7, laid_7, _, _, info_7 = build_coupled_control(bank_sub_v2_orig, txt, mode=COUPLED_MODE, seed=seed_u)
                    cloned_7, eff_ph_7, _ = apply_clone_to_control(
                        raw_7,
                        src_stats_sub_v2["prof"],
                        tgt_fp.tgt_prof,
                        strength=0.90,
                        clone_f0=True,
                        clone_glottal=True,
                        base_coherent_phasor=tgt_fp.tgt_phasor,
                    )
                    ctrl_7_p8, phasor_7_p8, _, synth_kw_7 = apply_zh_p8_full_pipeline(
                        raw_7,
                        cloned_7,
                        laid_7,
                        src_stats_sub_v2,
                        tgt_fp.p7_data or {},
                        tgt_fp.tgt_prof,
                        eff_ph_7,
                        strength=0.90,
                        clone_f0=True,
                        clone_rate=False,
                        base_id=td["policy"],
                    )
                    wav_7 = synthesize_larynx_v2(
                        ctrl_7_p8,
                        glottal_mode="dynamic_coherent",
                        coherent_phasor=phasor_7_p8 if phasor_7_p8 is not None else tgt_fp.tgt_phasor,
                        uv_level_boost_db=0.35,
                        seed=seed_u,
                        **(synth_kw_7 or {}),
                    )
                    _write_pcm24(wp7, wav_7)
                    write_json(sp7, info_7)
                stats_by_arm["R7_subspace_v2_p8_full"].append(read_json(sp7))
                items_by_arm["R7_subspace_v2_p8_full"].append({"id": uid, "text": txt, "wav": str(wp7)})

            # R9 (3-formant VTLN + warped Mel64 R3 + ref kNN R4 + target UV cloning)
            if "R9_vtln_mel64_pure" in sel_arms:
                wp9 = RB_WAV_DIR / "R9_vtln_mel64_pure" / tgt_name / f"{uid}.wav"
                sp9 = RB_WAV_DIR / "R9_vtln_mel64_pure" / tgt_name / f"{uid}.json"
                if force or not wp9.is_file() or not sp9.is_file():
                    assert bank_sub_v2_tgt is not None and src_stats_sub_v2 is not None and sub_fp_v2_warped is not None and tgt_fp is not None and tgt_fp.tgt_prof is not None
                    ctrl_9, _, mel_all_9, speech_mask_9, info_9 = build_coupled_control(
                        bank_sub_v2_tgt, txt, mode=COUPLED_MODE, seed=seed_u
                    )
                    vm9 = speech_mask_9 & np.asarray(ctrl_9.voiced, dtype=bool) & (np.asarray(ctrl_9.f0_hz, dtype=np.float64) > 45.0)
                    mel_all_w = mel_all_9.copy()
                    if np.any(vm9):
                        env_w9 = _warp_with_spec(
                            ctrl_9.log_env[vm9], knots_3f=vtln_knots_v2, alpha_raw=vtln_alpha_v2, strength=0.85
                        )
                        mel_w9 = log_env_to_mel_dct(env_w9 - bank_sub_v2_tgt.ref_log_amp, n_dim=N_MEL_DIM, sr=SR)
                        mel_w9[:, 0] = mel_all_9[vm9, 0]
                        mel_all_w[vm9] = mel_w9
                    mel_9_r3, bap_9_r3, log_env_9_r3 = _apply_r3_adaptation(
                        ctrl_9, mel_all_w, speech_mask_9, bank_sub_v2_tgt.ref_log_amp, sub_fp_v2_warped, tgt_fp
                    )
                    bap_9, log_env_9 = _apply_r4_ref_knn(
                        ctrl_9, mel_9_r3, bap_9_r3, log_env_9_r3, speech_mask_9, bank_sub_v2_tgt.ref_log_amp, tgt_fp
                    )
                    uvm9 = speech_mask_9 & (~np.asarray(ctrl_9.voiced, dtype=bool))
                    if np.any(uvm9):
                        uv_cloned_9, _, _ = apply_clone_to_control(
                            ctrl_9,
                            src_stats_sub_v2["prof"],
                            tgt_fp.tgt_prof,
                            strength=0.85,
                            clone_f0=False,
                            clone_glottal=False,
                        )
                        log_env_9[uvm9] = uv_cloned_9.log_env[uvm9]
                        bap_9[uvm9] = uv_cloned_9.bap[uvm9]
                    ctrl_9_out = LarynxControl(f0_hz=ctrl_9.f0_hz, voiced=ctrl_9.voiced, log_env=log_env_9, bap=bap_9)
                    wav_9 = synthesize_larynx_v2(
                        ctrl_9_out, glottal_mode="dynamic_coherent", coherent_phasor=tgt_fp.tgt_phasor, uv_level_boost_db=0.20, seed=seed_u
                    )
                    _write_pcm24(wp9, wav_9)
                    write_json(sp9, info_9)
                stats_by_arm["R9_vtln_mel64_pure"].append(read_json(sp9))
                items_by_arm["R9_vtln_mel64_pure"].append({"id": uid, "text": txt, "wav": str(wp9)})

            # R10b & R10 (tilt-invariant v3 anchor + P8 full -> + Mel64 kNN residual)
            r10_arms = [a for a in ("R10b_nn1_v3_p8_only", "R10_nn1_v3_p8_mel64knn") if a in sel_arms]
            if r10_arms:
                wp10b = RB_WAV_DIR / "R10b_nn1_v3_p8_only" / tgt_name / f"{uid}.wav"
                sp10b = RB_WAV_DIR / "R10b_nn1_v3_p8_only" / tgt_name / f"{uid}.json"
                wp10 = RB_WAV_DIR / "R10_nn1_v3_p8_mel64knn" / tgt_name / f"{uid}.wav"
                sp10 = RB_WAV_DIR / "R10_nn1_v3_p8_mel64knn" / tgt_name / f"{uid}.json"
                need_r10_comp = (
                    ("R10b_nn1_v3_p8_only" in sel_arms and (force or not wp10b.is_file() or not sp10b.is_file()))
                    or ("R10_nn1_v3_p8_mel64knn" in sel_arms and (force or not wp10.is_file() or not sp10.is_file()))
                )
                ctrl_10_p8 = phasor_10_p8 = synth_kw_10 = info_10 = None
                if need_r10_comp:
                    assert bank_nn1_v3 is not None and src_stats_nn1_v3 is not None and tgt_fp is not None
                    ctrl_10_p8, phasor_10_p8, synth_kw_10, info_10 = _run_p8_clone_pipeline(
                        bank_nn1_v3, txt, src_stats_nn1_v3, tgt_fp, base_phasor_nn1_v3, td["policy"], seed_u
                    )
                if "R10b_nn1_v3_p8_only" in sel_arms:
                    if force or not wp10b.is_file() or not sp10b.is_file():
                        assert ctrl_10_p8 is not None and info_10 is not None and tgt_fp is not None
                        wav_10b = synthesize_larynx_v2(
                            ctrl_10_p8,
                            glottal_mode="dynamic_coherent",
                            coherent_phasor=phasor_10_p8 if phasor_10_p8 is not None else tgt_fp.tgt_phasor,
                            uv_level_boost_db=0.35,
                            seed=seed_u,
                            **(synth_kw_10 or {}),
                        )
                        _write_pcm24(wp10b, wav_10b)
                        write_json(sp10b, info_10)
                    stats_by_arm["R10b_nn1_v3_p8_only"].append(read_json(sp10b))
                    items_by_arm["R10b_nn1_v3_p8_only"].append({"id": uid, "text": txt, "wav": str(wp10b)})
                if "R10_nn1_v3_p8_mel64knn" in sel_arms:
                    if force or not wp10.is_file() or not sp10.is_file():
                        assert ctrl_10_p8 is not None and info_10 is not None and tgt_fp is not None
                        ctrl_10 = _apply_p8_mel64_knn_residual(ctrl_10_p8, tgt_fp)
                        wav_10 = synthesize_larynx_v2(
                            ctrl_10,
                            glottal_mode="dynamic_coherent",
                            coherent_phasor=phasor_10_p8 if phasor_10_p8 is not None else tgt_fp.tgt_phasor,
                            uv_level_boost_db=0.35,
                            seed=seed_u,
                            **(synth_kw_10 or {}),
                        )
                        _write_pcm24(wp10, wav_10)
                        write_json(sp10, info_10)
                    stats_by_arm["R10_nn1_v3_p8_mel64knn"].append(read_json(sp10))
                    items_by_arm["R10_nn1_v3_p8_mel64knn"].append({"id": uid, "text": txt, "wav": str(wp10)})

        per_target[tgt_name] = {}
        for arm in sel_arms:
            log(f"[Route-B-LOO] Scoring {tgt_name} / {arm} @ 30s...", flush=True)
            sc = rig.score_group(items=items_by_arm[arm], ref_paths=ref_ps, run_asr=(not skip_asr))
            st_list = stats_by_arm.get(arm, [])
            tot_j = sum(int(x.get("total_joins", 0)) for x in st_list)
            cg_j = sum(int(x.get("contig_joins", 0)) for x in st_list)
            per_target[tgt_name][arm] = {
                "ecapa_mean": sc["ecapa_mean"],
                "ecapa_ci95": sc["ecapa_ci95"],
                "campplus_mean": sc["campplus_mean"],
                "campplus_ci95": sc["campplus_ci95"],
                "cer": sc["cer"],
                "dur_s_mean": round(float(np.mean([x["dur_s"] for x in st_list])), 3) if st_list else None,
                "vfr_mean": round(float(np.mean([x["vfr"] for x in st_list])), 4) if st_list else None,
                "contiguity_rate": round(float(cg_j) / float(max(1, tot_j)), 4) if st_list else None,
            }

    def _agg(split_name: str | None) -> dict[str, dict[str, Any]]:
        tgts = [t for t in sel_targets if split_name is None or all_targets[t]["split"] == split_name]
        if not tgts:
            return {}
        l6e = float(np.mean([per_target[t]["L6_p8_full"]["ecapa_mean"] for t in tgts])) if "L6_p8_full" in sel_arms else None
        l6c = float(np.mean([per_target[t]["L6_p8_full"]["campplus_mean"] for t in tgts])) if "L6_p8_full" in sel_arms else None
        y3e = float(np.mean([per_target[t]["Y3b_oracle_bank"]["ecapa_mean"] for t in tgts])) if "Y3b_oracle_bank" in sel_arms else None
        y3c = float(np.mean([per_target[t]["Y3b_oracle_bank"]["campplus_mean"] for t in tgts])) if "Y3b_oracle_bank" in sel_arms else None
        out: dict[str, dict[str, Any]] = {}
        for arm in sel_arms:
            ec = float(np.mean([per_target[t][arm]["ecapa_mean"] for t in tgts]))
            cm = float(np.mean([per_target[t][arm]["campplus_mean"] for t in tgts]))
            cers = [float(per_target[t][arm]["cer"]) for t in tgts if per_target[t][arm].get("cer") is not None]
            cgs = [float(per_target[t][arm]["contiguity_rate"]) for t in tgts if per_target[t][arm].get("contiguity_rate") is not None]
            vfrs = [float(per_target[t][arm]["vfr_mean"]) for t in tgts if per_target[t][arm].get("vfr_mean") is not None]
            durs = [float(per_target[t][arm]["dur_s_mean"]) for t in tgts if per_target[t][arm].get("dur_s_mean") is not None]
            ge = ((ec - l6e) / (y3e - l6e)) if (l6e is not None and y3e is not None and abs(y3e - l6e) > 1e-6) else None
            gc = ((cm - l6c) / (y3c - l6c)) if (l6c is not None and y3c is not None and abs(y3c - l6c) > 1e-6) else None
            out[arm] = {
                "n_targets": len(tgts),
                "ecapa_mean": round(ec, 4),
                "campplus_mean": round(cm, 4),
                "cer_mean": round(float(np.mean(cers)), 4) if cers else None,
                "delta_ecapa_vs_L6": round(ec - l6e, 4) if l6e is not None else None,
                "delta_cam_vs_L6": round(cm - l6c, 4) if l6c is not None else None,
                "gap_close_e_vs_Y3b": round(ge, 4) if ge is not None else None,
                "gap_close_c_vs_Y3b": round(gc, 4) if gc is not None else None,
                "contiguity_rate": round(float(np.mean(cgs)), 4) if cgs else None,
                "vfr_mean": round(float(np.mean(vfrs)), 4) if vfrs else None,
                "dur_s_mean": round(float(np.mean(durs)), 3) if durs else None,
            }
        return out

    report = {
        "schema": "zh-nat-p9-route-b-loo-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "targets": sel_targets,
        "arms": sel_arms,
        "anchor_meta": anchor_meta_by_target,
        "summary": {"dev": _agg("dev"), "heldout": _agg("heldout"), "all": _agg(None)},
        "per_target": per_target,
    }
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    write_json(GATE_DIR / f"{out_tag}.json", report)
    (GATE_DIR / f"{out_tag}.md").write_text(_render_md(report, all_targets), encoding="utf-8")
    log(f"[Route-B-LOO] Wrote {GATE_DIR / (out_tag + '.md')}", flush=True)
    return report


def _render_md(report: dict[str, Any], all_targets: dict[str, Any]) -> str:
    lines = [
        "# Stage P9 Route B Leave-One-Out 零样本音色克隆预验证报告（0.0 MB ML）",
        "",
        f"- 生成时间：`{report['generated_at']}`",
        f"- 目标：`{', '.join(report['targets'])}`",
        "",
        "## 一、全目标汇总（30s 参考，严格剔除目标自身底座）",
        "",
        "| 实验臂 | ECAPA | ΔE vs L6 | GapClose vs Y3b | CAM++ | ΔC vs L6 | GapClose_C vs Y3b | CER |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in report["arms"]:
        r = report["summary"]["all"][arm]
        de = f"{r['delta_ecapa_vs_L6']:+.4f}" if r["delta_ecapa_vs_L6"] is not None else "-"
        dc = f"{r['delta_cam_vs_L6']:+.4f}" if r["delta_cam_vs_L6"] is not None else "-"
        ge = f"{r['gap_close_e_vs_Y3b']:+.1%}" if r["gap_close_e_vs_Y3b"] is not None else "-"
        gc = f"{r['gap_close_c_vs_Y3b']:+.1%}" if r["gap_close_c_vs_Y3b"] is not None else "-"
        cer = f"{r['cer_mean']:.4f}" if r["cer_mean"] is not None else "-"
        lines.append(f"| `{arm}` | {r['ecapa_mean']:.4f} | {de} | {ge} | {r['campplus_mean']:.4f} | {dc} | {gc} | {cer} |")

    if report["summary"].get("dev") and report["summary"].get("heldout"):
        lines += [
            "",
            "### Dev (4) vs Heldout (6) 分割汇总",
            "",
            "| split | 实验臂 | ECAPA | ΔE vs L6 | GapClose_E | CAM++ | ΔC vs L6 | GapClose_C | CER |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for sp_name in ("dev", "heldout"):
            sp_blk = report["summary"][sp_name]
            for arm in report["arms"]:
                r = sp_blk[arm]
                de = f"{r['delta_ecapa_vs_L6']:+.4f}" if r["delta_ecapa_vs_L6"] is not None else "-"
                dc = f"{r['delta_cam_vs_L6']:+.4f}" if r["delta_cam_vs_L6"] is not None else "-"
                ge = f"{r['gap_close_e_vs_Y3b']:+.1%}" if r["gap_close_e_vs_Y3b"] is not None else "-"
                gc = f"{r['gap_close_c_vs_Y3b']:+.1%}" if r["gap_close_c_vs_Y3b"] is not None else "-"
                cer = f"{r['cer_mean']:.4f}" if r["cer_mean"] is not None else "-"
                lines.append(f"| `{sp_name}` | `{arm}` | {r['ecapa_mean']:.4f} | {de} | {ge} | {r['campplus_mean']:.4f} | {dc} | {gc} | {cer} |")

    if report.get("anchor_meta"):
        lines += [
            "",
            "### LOO 锚点选择与 Top-3 权重",
            "",
            "| 目标 | F0_med(Hz) | NN1 底座 | 子空间基底 | Top-3 锚点权重 |",
            "|---|---:|---|---|---|",
        ]
        for t in report["targets"]:
            am = report["anchor_meta"].get(t)
            if not am:
                continue
            top3_s = ", ".join(f"{nm}:{w:.3f}" for nm, w in am.get("top3", []))
            lines.append(f"| `{t}` | {am['tgt_f0_med_hz']:.1f} | `{am['nn1']}` | `{am['sub_base']}` | `{top3_s}` |")

    lines += ["", "## 二、逐目标明细", "", "| 目标 | 分割 | 实验臂 | ECAPA | CAM++ | CER | 连续率 | `vfr` | 均长(s) |", "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for t in report["targets"]:
        sp = all_targets[t]["split"]
        for arm in report["arms"]:
            r = report["per_target"][t][arm]
            cer = f"{r['cer']:.4f}" if r.get("cer") is not None else "-"
            cg = f"{r['contiguity_rate']:.1%}" if r.get("contiguity_rate") is not None else "-"
            vfr = f"{r['vfr_mean']:.3f}" if r.get("vfr_mean") is not None else "-"
            dur = f"{r['dur_s_mean']:.2f}" if r.get("dur_s_mean") is not None else "-"
            lines.append(f"| `{t}` | `{sp}` | `{arm}` | {r['ecapa_mean']:.4f} | {r['campplus_mean']:.4f} | {cer} | {cg} | {vfr} | {dur} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage P9 Phase 3B Route B LOO benchmark")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--targets", type=str, default="all")
    parser.add_argument("--arms", type=str, default="all")
    parser.add_argument("--out-tag", type=str, default="p9_route_b_loo_fast")
    parser.add_argument("--skip-asr", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    mf = read_json(args.manifest)
    tgts = (
        list(mf["targets"].keys())
        if args.targets.strip().lower() == "all"
        else [t.strip() for t in args.targets.split(",") if t.strip()]
    )
    arms = (
        None
        if args.arms.strip().lower() == "all"
        else [a.strip() for a in args.arms.split(",") if a.strip()]
    )
    run_loo_eval(
        targets=tgts,
        arms=arms,
        manifest_path=args.manifest,
        out_tag=args.out_tag,
        skip_asr=bool(args.skip_asr),
        force=bool(args.force),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
