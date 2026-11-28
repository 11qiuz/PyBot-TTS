"""Runtime Zero-ML Multi-Donor US English Eigenvoice Selector & Trajectory Transport."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from threading import Lock
from typing import Any, Sequence

import numpy as np
from scipy.fft import rfftfreq

from exp_20_pybot_larynx import EXP_DIR, N_BAP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.acoustics.knowledge import _interp_phase_bins
from exp_20_pybot_larynx.clone.lsf_ops import (
    env_to_lpc,
    lpc_to_log_env,
    lsf_to_lpc_batch,
)
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    load_en_source_profile,
    log_env_to_mel_dct,
    mel_dct_to_log_env,
)
from exp_20_pybot_larynx.crossling.en_articulation import resolve_en_allophone
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import normalize_stress
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_v9_timbre_v3.eq_decoupler import normalize_env_shared_band

EN_DONOR_BASIS_PATH = EXP_DIR / "crossling" / "en_donor_basis.npz"
FORBIDDEN_DONOR_SPEAKERS = frozenset({"bdl", "rms", "clb", "slt"})
EXCLUDED_NON_NA_DONORS = frozenset({"rxr"})

_BASIS_LOCK = Lock()
_CACHED_BASIS_PATH: str | None = None
_CACHED_BASIS: "EnDonorBasis | None" = None
_FREQS = rfftfreq(N_FFT, 1.0 / SR)
_BW_TAPER = 0.5 * (1.0 + np.cos(math.pi * np.clip((_FREQS - 6400.0) / 1100.0, 0.0, 1.0)))


def _precompute_wb_phone_deltas(
    donor_names: list[str],
    donor_is_wideband: np.ndarray,
    donor_f14_hz: np.ndarray,
    phone_is_voiced: np.ndarray,
    phone_lsf: np.ndarray,
    phone_res_mel: np.ndarray,
    phone_count: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute 4F-VTLN-aligned zero-mean wideband-patched Mel-48 phone deltas (d>0 vs LJSpeech)."""
    from exp_20_pybot_larynx.clone.adapter import _warp_log_env_3formant

    n_d, n_k, n_u, _ = phone_lsf.shape
    d_vtln_mel48 = np.zeros((n_d, n_k, n_u, 48), dtype=np.float64)
    d_res_mel48 = np.zeros((n_d, n_k, n_u, 48), dtype=np.float64)
    v_idx = np.where(phone_is_voiced)[0]
    if len(v_idx) == 0:
        return d_vtln_mel48, d_res_mel48

    bw = _BW_TAPER[None, :]
    nyq = 0.5 * SR
    ljs_f14 = donor_f14_hz[0]

    ljs_lsf_v = phone_lsf[0, v_idx].reshape(-1, 24)
    ljs_lpc_e = normalize_env_shared_band(
        lpc_to_log_env(lsf_to_lpc_batch(ljs_lsf_v), np.ones(len(ljs_lsf_v), dtype=np.float64), n_fft=N_FFT),
        _FREQS,
    )
    ljs_res_e = mel_dct_to_log_env(phone_res_mel[0, v_idx].reshape(-1, 48), n_bins=N_BINS, sr=SR)
    ljs_env_v = normalize_env_shared_band(ljs_lpc_e + ljs_res_e, _FREQS).reshape(len(v_idx), n_u, N_BINS)

    for d in range(1, n_d):
        if donor_names[d] in EXCLUDED_NON_NA_DONORS:
            continue
        valid_v = phone_count[d, v_idx] >= 3
        vi_d = v_idx[valid_v]
        if len(vi_d) == 0:
            continue

        dl = phone_lsf[d, vi_d].reshape(-1, 24)
        dr = phone_res_mel[d, vi_d].reshape(-1, 48)
        d_lpc_e = normalize_env_shared_band(
            lpc_to_log_env(lsf_to_lpc_batch(dl), np.ones(len(dl), dtype=np.float64), n_fft=N_FFT),
            _FREQS,
        )
        d_res_e = mel_dct_to_log_env(dr, n_bins=N_BINS, sr=SR)
        d_env = normalize_env_shared_band(d_lpc_e + d_res_e, _FREQS)
        ljs_m = ljs_env_v[valid_v].reshape(-1, N_BINS)

        df14 = donor_f14_hz[d]
        out_k = np.array([0.0, ljs_f14[0], ljs_f14[1], ljs_f14[2], ljs_f14[3], 6800.0, nyq], dtype=np.float64)
        src_k = np.array([0.0, df14[0], df14[1], df14[2], df14[3], 6800.0, nyq], dtype=np.float64)
        d_warped = _warp_log_env_3formant(d_env, out_k, src_k, sr=SR, n_fft=N_FFT)
        if not donor_is_wideband[d]:
            d_warped_wb = normalize_env_shared_band(bw * d_warped + (1.0 - bw) * ljs_m, _FREQS)
            d_wb = normalize_env_shared_band(bw * d_env + (1.0 - bw) * ljs_m, _FREQS)
        else:
            d_warped_wb = normalize_env_shared_band(d_warped, _FREQS)
            d_wb = d_env

        cnt_w = phone_count[0, vi_d].astype(np.float64)
        cnt_w /= max(1e-12, float(np.sum(cnt_w)))

        diff_w = (d_warped_wb - ljs_m).reshape(len(vi_d), n_u, N_BINS)
        mean_dw = np.sum(cnt_w[:, None, None] * np.mean(diff_w, axis=1, keepdims=True), axis=0, keepdims=True)
        diff_w_zm = (diff_w - mean_dw) * (1.0 if donor_is_wideband[d] else bw[None, :, :])
        d_vtln_mel48[d, vi_d] = log_env_to_mel_dct(
            diff_w_zm.reshape(-1, N_BINS), n_dim=48, sr=SR
        ).reshape(len(vi_d), n_u, 48)

        a0, g0 = env_to_lpc(ljs_m, order=24, n_fft=N_FFT)
        r0 = ljs_m - normalize_env_shared_band(lpc_to_log_env(a0, g0, n_fft=N_FFT), _FREQS)
        ad, gd = env_to_lpc(d_wb, order=24, n_fft=N_FFT)
        rd = d_wb - normalize_env_shared_band(lpc_to_log_env(ad, gd, n_fft=N_FFT), _FREQS)
        diff_r = (rd - r0).reshape(len(vi_d), n_u, N_BINS)
        mean_dr = np.sum(cnt_w[:, None, None] * np.mean(diff_r, axis=1, keepdims=True), axis=0, keepdims=True)
        diff_r_zm = (diff_r - mean_dr) * (1.0 if donor_is_wideband[d] else bw[None, :, :])
        d_res_mel48[d, vi_d] = log_env_to_mel_dct(
            diff_r_zm.reshape(-1, N_BINS), n_dim=48, sr=SR
        ).reshape(len(vi_d), n_u, 48)

    return d_vtln_mel48, d_res_mel48


@dataclass
class EnDonorBasis:
    """Zero-ML multi-donor acoustic eigenvoice basis (`allow_pickle=False` `.npz`)."""

    donor_names: list[str]
    donor_is_wideband: np.ndarray
    donor_f0_hz: np.ndarray
    donor_f14_hz: np.ndarray
    donor_env_mel32: np.ndarray
    donor_hnr_db: np.ndarray
    donor_tilt_db_oct: np.ndarray
    donor_bap6: np.ndarray
    donor_uv_rel_np: np.ndarray
    donor_coh_phasor32_re: np.ndarray
    donor_coh_phasor32_im: np.ndarray
    donor_cb_v_mel: np.ndarray
    donor_cb_v_bap: np.ndarray
    phone_keys: list[str]
    key_to_idx: dict[str, int]
    phone_is_voiced: np.ndarray
    phone_lsf: np.ndarray
    phone_res_mel: np.ndarray
    phone_bap: np.ndarray
    phone_count: np.ndarray
    phone_vtln_env_delta_mel48: np.ndarray
    phone_wb_res_delta_mel48: np.ndarray

    @classmethod
    def load(cls, path: Path | str = EN_DONOR_BASIS_PATH) -> "EnDonorBasis":
        with np.load(Path(path), allow_pickle=False) as d:
            names = [str(x) for x in d["donor_names"].tolist()]
            if set(names) & FORBIDDEN_DONOR_SPEAKERS:
                raise AssertionError(f"Leakage detected in donor basis: {set(names) & FORBIDDEN_DONOR_SPEAKERS}")
            keys = [str(x) for x in d["phone_keys"].tolist()]
            is_wb = d["donor_is_wideband"].astype(bool)
            f14 = d["donor_f14_hz"].astype(np.float64)
            is_v = d["phone_is_voiced"].astype(bool)
            p_lsf = d["phone_lsf"].astype(np.float64)
            p_res = d["phone_res_mel"].astype(np.float64)
            p_cnt = d["phone_count"].astype(np.int32)
            d_vtln, d_res = _precompute_wb_phone_deltas(names, is_wb, f14, is_v, p_lsf, p_res, p_cnt)
            return cls(
                donor_names=names,
                donor_is_wideband=is_wb,
                donor_f0_hz=d["donor_f0_hz"].astype(np.float64),
                donor_f14_hz=f14,
                donor_env_mel32=d["donor_env_mel32"].astype(np.float64),
                donor_hnr_db=d["donor_hnr_db"].astype(np.float64),
                donor_tilt_db_oct=d["donor_tilt_db_oct"].astype(np.float64),
                donor_bap6=d["donor_bap6"].astype(np.float64),
                donor_uv_rel_np=d["donor_uv_rel_np"].astype(np.float64),
                donor_coh_phasor32_re=d["donor_coh_phasor32_re"].astype(np.float64),
                donor_coh_phasor32_im=d["donor_coh_phasor32_im"].astype(np.float64),
                donor_cb_v_mel=d["donor_cb_v_mel"].astype(np.float64),
                donor_cb_v_bap=d["donor_cb_v_bap"].astype(np.float64),
                phone_keys=keys,
                key_to_idx={k: i for i, k in enumerate(keys)},
                phone_is_voiced=is_v,
                phone_lsf=p_lsf,
                phone_res_mel=p_res,
                phone_bap=d["phone_bap"].astype(np.float64),
                phone_count=p_cnt,
                phone_vtln_env_delta_mel48=d_vtln,
                phone_wb_res_delta_mel48=d_res,
            )


def is_en_donor_basis_ready(path: Path | str = EN_DONOR_BASIS_PATH) -> bool:
    return Path(path).is_file()


def get_en_donor_basis(path: Path | str = EN_DONOR_BASIS_PATH) -> EnDonorBasis | None:
    global _CACHED_BASIS_PATH, _CACHED_BASIS
    p = Path(path)
    p_str = str(p.resolve())
    with _BASIS_LOCK:
        if _CACHED_BASIS is not None and _CACHED_BASIS_PATH == p_str:
            return _CACHED_BASIS
    if not p.is_file():
        return None
    basis = EnDonorBasis.load(p)
    with _BASIS_LOCK:
        _CACHED_BASIS_PATH = p_str
        _CACHED_BASIS = basis
    return basis


def clear_en_donor_basis_cache() -> None:
    global _CACHED_BASIS_PATH, _CACHED_BASIS
    with _BASIS_LOCK:
        _CACHED_BASIS_PATH = None
        _CACHED_BASIS = None


def _speaker_feature_vec(
    f0_hz: float,
    f14_hz: np.ndarray,
    mel32: np.ndarray,
    tilt_db_oct: float,
    has_mel: bool,
) -> np.ndarray:
    f0_feat = np.array([2.4 * math.log2(max(50.0, f0_hz) / 150.0)], dtype=np.float64)
    f14_ref = np.array([380.0, 1600.0, 2700.0, 3800.0], dtype=np.float64)
    fmt_feat = 1.6 * np.log2(np.clip(f14_hz, 120.0, 5200.0) / f14_ref)
    if has_mel and len(mel32) >= 12:
        m_slice = mel32[1:12] - np.mean(mel32[1:12])
        mel_feat = 0.45 * (m_slice / max(0.5, float(np.std(m_slice))))
    else:
        mel_feat = np.zeros(11, dtype=np.float64)
    tilt_feat = np.array([0.55 * (float(tilt_db_oct) + 4.5) / 3.0], dtype=np.float64)
    return np.concatenate([f0_feat, fmt_feat, mel_feat, tilt_feat])


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex `{w >= 0, sum(w) = 1}`."""
    n = len(v)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    rho = int(np.where(cond)[0][-1]) if np.any(cond) else 0
    theta = cssv[rho] / float(rho + 1)
    return np.maximum(v - theta, 0.0)


def select_donor_weights(tgt_prof: VoiceCloneProfile, basis: EnDonorBasis) -> np.ndarray:
    """Select non-negative convex donor weights matching target vocal-tract & F0 geometry."""
    n_d = len(basis.donor_names)
    tgt_f0 = max(55.0, float(tgt_prof.f0_median_hz))
    f14_raw = getattr(tgt_prof, "true_f14_hz", [])
    if len(f14_raw) == 4:
        tgt_f14 = np.asarray(f14_raw, dtype=np.float64)
    else:
        tgt_f14 = np.array(
            [
                float(tgt_prof.f1_median_hz),
                float(tgt_prof.f2_median_hz),
                float(tgt_prof.f3_median_hz),
                3800.0,
            ],
            dtype=np.float64,
        )
    mel_raw = getattr(tgt_prof, "true_env_mel_q32", [])
    has_mel = len(mel_raw) >= 12
    tgt_mel = np.asarray(mel_raw[:32], dtype=np.float64) if has_mel else np.zeros(32, dtype=np.float64)
    z_tgt = _speaker_feature_vec(tgt_f0, tgt_f14, tgt_mel, float(tgt_prof.tilt_db_per_oct), has_mel)

    z_don = np.stack(
        [
            _speaker_feature_vec(
                float(basis.donor_f0_hz[i]),
                basis.donor_f14_hz[i],
                basis.donor_env_mel32[i],
                float(basis.donor_tilt_db_oct[i]),
                has_mel,
            )
            for i in range(n_d)
        ],
        axis=0,
    )

    allowed = np.array([n not in EXCLUDED_NON_NA_DONORS for n in basis.donor_names], dtype=bool)
    f0_st = np.abs(12.0 * np.log2(tgt_f0 / np.maximum(50.0, basis.donor_f0_hz)))
    active = np.where((f0_st <= 6.5) & allowed)[0]
    if active.size == 0:
        cand = np.where(allowed)[0]
        active = cand[np.argsort(f0_st[cand])[: min(3, len(cand))]]

    z_act = z_don[active]
    d2 = np.sum((z_act - z_tgt[None, :]) ** 2, axis=1)
    tau = max(0.35, 0.35 * float(np.median(d2)))
    logits = -(d2 - float(np.min(d2))) / tau
    w_sm = np.exp(logits)
    w_sm /= max(1e-12, float(np.sum(w_sm)))

    # Ridge-regularized simplex fit in active donor space
    k_act = len(active)
    A = z_act @ z_act.T + 0.15 * np.eye(k_act, dtype=np.float64)
    b = z_act @ z_tgt
    lip = max(1.0, float(np.linalg.norm(A, ord=2)))
    w_nnls = w_sm.copy()
    step = 0.85 / lip
    for _ in range(45):
        grad = A @ w_nnls - b
        w_nnls = _project_simplex(w_nnls - step * grad)

    w_comb = 0.50 * w_sm + 0.50 * w_nnls
    w_comb[w_comb < 0.03] = 0.0
    if float(np.sum(w_comb)) <= 1e-9:
        w_comb = np.zeros(k_act, dtype=np.float64)
        w_comb[int(np.argmin(d2))] = 1.0
    else:
        w_comb /= float(np.sum(w_comb))

    weights = np.zeros(n_d, dtype=np.float64)
    weights[active] = w_comb
    return weights


def _smooth_contiguous(arr: np.ndarray, mask: np.ndarray, passes: int = 2) -> np.ndarray:
    out = arr.copy()
    mi = mask.astype(np.int8)
    dv = np.diff(np.pad(mi, (1, 1)))
    starts = np.where(dv == 1)[0]
    ends = np.where(dv == -1)[0]
    for s_i, e_i in zip(starts, ends):
        if int(e_i - s_i) < 3:
            continue
        seg = out[s_i:e_i]
        for _ in range(passes):
            pad = np.pad(seg, ((1, 1), (0, 0)), mode="edge")
            seg = 0.15 * pad[:-2] + 0.70 * pad[1:-1] + 0.15 * pad[2:]
        out[s_i:e_i] = seg
    return out


def _resolve_phone_key(plan_item: dict[str, Any], basis: EnDonorBasis) -> int | None:
    ipa = str(plan_item.get("ipa", "ə"))
    allo = str(plan_item.get("phone") or resolve_en_allophone(ipa))
    stress = normalize_stress(plan_item.get("stress"), allo)
    for k in (f"{allo}|s{stress}", allo, ipa):
        idx = basis.key_to_idx.get(k)
        if idx is not None:
            return idx
    return None


def apply_en_donor_transport(
    ctrl: LarynxControl,
    phone_plans: Sequence[dict[str, Any]],
    tgt_prof: VoiceCloneProfile,
    basis: EnDonorBasis,
    *,
    strength: float = 0.90,
) -> tuple[LarynxControl, VoiceCloneProfile, np.ndarray | None, dict[str, Any]]:
    """Apply 4F-VTLN-aligned zero-mean wideband-patched US-English phone deltas onto LJSpeech control."""
    base_src = load_en_source_profile()
    assert base_src is not None, "en_source_profile.json must exist"
    raw_weights = select_donor_weights(tgt_prof, basis)
    s_tr = float(np.clip(strength / 0.90, 0.0, 1.0)) if strength < 0.90 else 1.0
    weights = np.zeros_like(raw_weights)
    weights[0] = 1.0 - s_tr
    weights += s_tr * raw_weights
    weights /= max(1e-12, float(np.sum(weights)))

    if weights[0] >= 0.95 or len(ctrl.f0_hz) == 0:
        return ctrl, base_src, None, {
            "donor_active": False,
            "weights": {n: round(float(w), 3) for n, w in zip(basis.donor_names, weights) if w > 1e-3},
        }

    n_fr = len(ctrl.f0_hz)
    d_v_fr = np.zeros((n_fr, 48), dtype=np.float64)
    d_uv_fr = np.zeros((n_fr, 48), dtype=np.float64)
    v_cov = np.zeros(n_fr, dtype=np.float64)
    u_cov = np.zeros(n_fr, dtype=np.float64)

    n_bin_u = basis.phone_lsf.shape[2]
    centers = (np.arange(n_bin_u, dtype=np.float64) + 0.5) / float(n_bin_u)

    for p in phone_plans:
        if p.get("is_pause", False):
            continue
        a = max(0, min(n_fr, int(p["start_fr"])))
        b = max(a, min(n_fr, int(p["end_fr"])))
        if b <= a:
            continue
        k_idx = _resolve_phone_key(p, basis)
        if k_idx is None:
            continue
        n_ljs = int(basis.phone_count[0, k_idx])
        if n_ljs < 3:
            continue

        # Aggregate active donors with sufficient observations for this phone key
        act_d = [d for d in range(len(weights)) if weights[d] > 1e-4 and basis.phone_count[d, k_idx] >= 3]
        if not act_d:
            continue
        w_k = np.array([weights[d] for d in act_d], dtype=np.float64)
        w_sum = float(np.sum(w_k))
        if w_sum <= 1e-6:
            continue
        w_k /= w_sum
        n_don_eff = float(sum(wk * basis.phone_count[d, k_idx] for d, wk in zip(act_d, w_k)))
        rel = float(min(n_ljs, n_don_eff) / (min(n_ljs, n_don_eff) + 6.0)) * min(1.0, w_sum * 1.15)
        if rel <= 0.05:
            continue

        nf = b - a
        u_ph = np.linspace(0.0, 1.0, nf, dtype=np.float64) if nf > 1 else np.array([0.5], dtype=np.float64)

        if basis.phone_is_voiced[k_idx]:
            d_v_5 = sum(
                wk * (
                    0.25 * basis.phone_vtln_env_delta_mel48[d, k_idx]
                    + 0.65 * basis.phone_wb_res_delta_mel48[d, k_idx]
                )
                for d, wk in zip(act_d, w_k)
            ) * rel
            d_v_fr[a:b] = _interp_phase_bins(d_v_5, u_ph, centers)
            v_cov[a:b] = 1.0
        else:
            uv_mix = sum(wk * basis.phone_res_mel[d, k_idx] for d, wk in zip(act_d, w_k))
            d_uv_5 = (uv_mix - basis.phone_res_mel[0, k_idx]) * rel
            d_uv_fr[a:b] = _interp_phase_bins(d_uv_5, u_ph, centers)
            u_cov[a:b] = 1.0

    out = ctrl.copy()
    v_mask = out.voiced & (out.f0_hz > 40.0)
    if np.any(v_mask):
        d_v_sm = _smooth_contiguous(d_v_fr, v_mask, passes=1)
        d_env = mel_dct_to_log_env(d_v_sm[v_mask], n_bins=N_BINS, sr=SR) * _BW_TAPER[None, :]
        raw_v = out.log_env[v_mask]
        pre_p = np.sum(np.exp(2.0 * raw_v), axis=1)
        env_new = raw_v + np.clip(d_env, -1.1, 1.1)
        post_p = np.sum(np.exp(2.0 * env_new), axis=1)
        env_new += (0.5 * np.log(np.maximum(pre_p, 1e-18) / np.maximum(post_p, 1e-18)))[:, None]
        out.log_env[v_mask] = np.clip(env_new, -16.0, 5.0)

    # Active unvoiced consonant transport (smoothly tapered below 7.5 kHz)
    m_ua = (_FREQS >= 400.0) & (_FREQS <= 8500.0)
    u_lvl = np.mean(out.log_env[:, m_ua], axis=1)
    u_act = (~out.voiced) & (u_cov > 0.1) & (u_lvl > -12.5)
    if np.any(u_act):
        raw_u = out.log_env[u_act]
        pre_pu = np.sum(np.exp(2.0 * raw_u), axis=1)
        d_u_env = mel_dct_to_log_env(d_uv_fr[u_act], n_bins=N_BINS, sr=SR) * _BW_TAPER[None, :]
        u_new = raw_u + 0.65 * np.clip(d_u_env, -1.2, 1.2)
        post_pu = np.sum(np.exp(2.0 * u_new), axis=1)
        u_new += (0.5 * np.log(np.maximum(pre_pu, 1e-18) / np.maximum(post_pu, 1e-18)))[:, None]
        out.log_env[u_act] = np.clip(u_new, -16.0, 5.0)

    v_cov_ratio = round(float(np.mean(v_cov[v_mask])), 3) if np.any(v_mask) else 0.0
    u_cov_ratio = round(float(np.mean(u_cov[u_act])), 3) if np.any(u_act) else 0.0
    diag = {
        "donor_active": True,
        "weights": {n: round(float(w), 3) for n, w in zip(basis.donor_names, weights) if w > 1e-3},
        "v_cov_ratio": v_cov_ratio,
        "u_cov_ratio": u_cov_ratio,
    }
    return out, base_src, None, diag
