"""20-dev pure-DSP breakthrough benchmark: Full-Pool Audio CORAL-Viterbi vs V9-ResRidge + Phone-Plan Speed (n=3/12, no .lab)."""

from __future__ import annotations

import argparse
import hashlib
import math
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.fft import dct, idct
from scipy.signal import resample_poly

from exp_20_pybot_larynx import N_FFT, SR
from exp_20_pybot_larynx.clone import adapter as ad
from exp_20_pybot_larynx.clone import probe_parallel_v9_etv01 as p
from exp_20_pybot_larynx.clone import probe_v9_clean_ablation as v9c
from exp_20_pybot_larynx.clone.lsf_ops import (
    enforce_lsf_spacing,
    env_to_lpc,
    lpc_to_log_env,
    lpc_to_lsf_fast,
    lsf_to_lpc_batch,
)
from exp_20_pybot_larynx.clone.probe_english_envelope import alignment_features, exchange_envelope, frame_map, log_level
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    encode_manifold_codebook_b64,
    log_env_to_mel_dct,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_20_pybot_larynx.samples.english_buzz_20261127.measure import measures
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from exp_v9_timbre_v3.eq_decoupler import normalize_env_shared_band

prior = p.prior
unlock = p.unlock
OUT = prior.SAMPLES / "v9_resridge_dev"
POOL_CACHE_PATH = OUT / "pool_cache_44.pkl"

MODES = (
    "1_v9_base",
    "2_v9_gradC0",
    "3_v9_audio_coral_vit",
    "4_v9_resridge",
    "5_v9_resridge_spd",
    "c0",
)

HZ = np.fft.rfftfreq(N_FFT, 1.0 / SR)
MASK_6K = HZ <= 6000.0
TAPER_6K = 0.5 * (1.0 + np.cos(np.pi * np.clip((HZ - 5500.0) / 1000.0, 0.0, 1.0)))
DB = 20.0 / math.log(10.0)


def build_src_profile_fixed(studio, fixed_texts: list[str]) -> tuple[VoiceCloneProfile, list[LarynxControl]]:
    """Build LJSpeech Stage-10 source codebook once from fixed English texts (zero target info)."""
    vp0 = p.engine.VoiceParams.from_dict({"seed": 123, "clone_profile_id": ""})
    active = p._active_rules(studio, vp0)
    src_ctrls: list[LarynxControl] = []
    src_envs = []
    for txt in fixed_texts:
        with studio._synth_lock:
            bc, _ = p.engine.build_utterance_control(
                txt,
                "en_src",
                studio._kb,
                studio._arbiter,
                active,
                vp0,
                project_pure_en_to_zh=False,
                clone_target_profile=None,
                phone_spans=[],
            )
        src_ctrls.append(bc.copy())
        src_envs.append(normalize_env_shared_band(bc.log_env[bc.voiced], HZ))
    src_mat = np.vstack(src_envs)
    src_mel48 = log_env_to_mel_dct(src_mat, n_dim=48, sr=SR)
    ck = src_mel48[:, 1:17]
    z_s = (ck - ck.mean(0)) / np.maximum(ck.std(0), 0.04)
    kv_s = min(128, max(32, len(z_s) // 10))
    cent_s, lab_s = kmeans2(
        z_s,
        z_s[np.linspace(0, len(z_s) - 1, kv_s, dtype=int)],
        iter=12,
        minit="matrix",
        missing="warn",
    )
    med_s = [
        int(np.where(lab_s == k)[0][np.argmin(np.sum((z_s[lab_s == k] - cent_s[k]) ** 2, axis=1))])
        for k in range(kv_s)
        if np.any(lab_s == k)
    ]
    src_cb_b64 = encode_manifold_codebook_b64(
        src_mel48[med_s],
        np.full((len(med_s), 6), 0.2, dtype=np.float64),
        np.zeros((0, 28), dtype=np.float64),
        np.zeros(12, dtype=np.float64),
        magic=b"PBM5",
    )
    src_p_fixed = replace(
        studio._en_source_profile,
        manifold_codebook_b64=src_cb_b64,
        true_env_mel_q32=[round(float(x), 4) for x in src_mel48[:, :32].mean(axis=0)],
    )
    return src_p_fixed, src_ctrls


def load_or_build_pool_cache(by_sid: dict[str, dict]) -> dict[str, dict]:
    """Cache uncompressed full voiced frame features (zero .lab) for the 44 enrollment clips."""
    ordered_sids = sorted(by_sid.keys())
    if POOL_CACHE_PATH.exists():
        cached = pickle.loads(POOL_CACHE_PATH.read_bytes())
        if cached.get("version") == "pool_44_v1" and cached.get("ids") == ordered_sids:
            print(f"Loaded uncompressed pool cache: {len(cached['by_sid'])} utterances", flush=True)
            return cached["by_sid"]

    items = prior.data.by_key(prior.data.load_manifest())
    out = {}
    for idx, sid in enumerate(ordered_sids):
        per_sp = {}
        for sp in prior.READERS:
            raw = prior._rms_norm(
                prior.data.active_region(prior.data.read_wav_24k(prior.data.REPO / items[sp, sid]["path"])),
                target_dbfs=-20,
            )
            rc = measured_controls(raw)
            _, _, _, bap1 = analyze_true_harmonic_env(raw, bap_scale=1.0)
            vm = rc.voiced
            ev = normalize_env_shared_band(rc.log_env[vm], HZ)
            at, gt = env_to_lpc(ev, order=24, n_fft=N_FFT)
            lsf_t = enforce_lsf_spacing(lpc_to_lsf_fast(at), min_sep=0.010).astype(np.float32)
            res_t = (ev - lpc_to_log_env(at, gt, n_fft=N_FFT)).astype(np.float16)
            mel_t = log_env_to_mel_dct(ev, n_dim=48, sr=SR)[:, 1:15].astype(np.float32)
            per_sp[sp] = dict(
                lsf=lsf_t,
                res=res_t,
                mel=mel_t,
                bap=bap1[vm].astype(np.float32),
                v_idx=np.flatnonzero(vm).astype(np.int32),
            )
        out[sid] = per_sp
        if (idx + 1) % 10 == 0 or idx + 1 == len(ordered_sids):
            print(f"cached uncompressed pool {idx + 1}/{len(ordered_sids)} ({sid})", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    POOL_CACHE_PATH.write_bytes(pickle.dumps({"version": "pool_44_v1", "ids": ordered_sids, "by_sid": out}, protocol=4))
    return out


def extract_v9_query_feats(base_c: LarynxControl, src_p: VoiceCloneProfile, tgt_p: VoiceCloneProfile):
    """Apply V9 4-formant warp + corpus EQ on source voiced frames and extract query features."""
    vm = base_c.voiced
    raw_v = base_c.log_env[vm]
    pre_pwr = np.sum(np.exp(2.0 * raw_v), axis=1)
    env_v_n = normalize_env_shared_band(raw_v, HZ)
    src_k = np.array([0.0, *src_p.true_f14_hz, 7500.0, 0.5 * SR], dtype=np.float64)
    out_k = np.array([0.0, *tgt_p.true_f14_hz, 7500.0, 0.5 * SR], dtype=np.float64)
    w_v = ad._warp_log_env_3formant(env_v_n, out_k, src_k, sr=SR, n_fft=N_FFT)
    eq_curve, s_lm, s_ls, s_mm, s_ms = ad._cached_v9_src_stats(
        src_p.manifold_codebook_b64,
        tuple(round(float(x), 4) for x in src_p.true_env_mel_q32),
        tuple(round(float(x), 4) for x in tgt_p.true_env_mel_q32),
        tuple(round(float(x), 3) for x in out_k),
        tuple(round(float(x), 3) for x in src_k),
        1.0,
        N_FFT,
        SR,
    )
    w_v_eq = w_v + eq_curve[None, :]
    a_q, g_q = env_to_lpc(w_v_eq, order=24, n_fft=N_FFT)
    lsf_q = enforce_lsf_spacing(lpc_to_lsf_fast(a_q), min_sep=0.010)
    res_q = w_v_eq - lpc_to_log_env(lsf_to_lpc_batch(lsf_q), g_q, n_fft=N_FFT)
    mel_q = log_env_to_mel_dct(w_v_eq, n_dim=48, sr=SR)[:, 1:15]
    return pre_pwr, g_q, lsf_q, res_q, mel_q, (s_lm, s_ls, s_mm, s_ms)


def coral_transform(X_src: np.ndarray, X_tgt: np.ndarray, reg: float = 0.45):
    ms = X_src.mean(axis=0)
    mt = X_tgt.mean(axis=0)
    Cs = np.cov((X_src - ms).T) + reg * np.eye(X_src.shape[1])
    Ct = np.cov((X_tgt - mt).T) + reg * np.eye(X_tgt.shape[1])
    es, Vs = np.linalg.eigh(Cs)
    et, Vt = np.linalg.eigh(Ct)
    W = ((Vs * (np.maximum(es, 1e-4) ** -0.5)) @ Vs.T) @ ((Vt * (np.maximum(et, 1e-4) ** 0.5)) @ Vt.T)
    return ms.astype(np.float64), mt.astype(np.float64), W.astype(np.float64)


def viterbi_select(d2: np.ndarray, pool_f: np.ndarray, q_f: np.ndarray, pool_next: np.ndarray, *, k_cand: int = 16, lam_slope: float = 0.35, beta_contig: float = 1.5) -> np.ndarray:
    T = len(q_f)
    if T == 0:
        return np.zeros(0, dtype=np.int32)
    K = min(k_cand, len(pool_f))
    cand = np.argpartition(d2, K - 1, axis=1)[:, :K]
    emit = np.take_along_axis(d2, cand, axis=1)
    dp = np.zeros((T, K), dtype=np.float64)
    bp = np.zeros((T, K), dtype=np.int32)
    dp[0] = emit[0]
    for t in range(1, T):
        dq = q_f[t] - q_f[t - 1]
        cp = cand[t - 1]
        cc = cand[t]
        de = pool_f[cc][None, :, :] - pool_f[cp][:, None, :]
        sc = lam_slope * np.sum((de - dq[None, None, :]) ** 2, axis=2)
        cg = (pool_next[cp][:, None] == cc[None, :]).astype(np.float64)
        tot = dp[t - 1][:, None] + (sc - beta_contig * cg)
        best_p = np.argmin(tot, axis=0)
        bp[t] = best_p
        dp[t] = emit[t] + tot[best_p, np.arange(K)]
    pk = np.zeros(T, dtype=np.int32)
    pk[-1] = int(np.argmin(dp[-1]))
    for t in range(T - 2, -1, -1):
        pk[t] = bp[t + 1, pk[t + 1]]
    return cand[np.arange(T), pk]


def fit_audio_coral_model(
    sub_sids: list[str],
    pool_cache: dict[str, dict],
    src_p_fixed: VoiceCloneProfile,
    src_ctrls_fixed: list[LarynxControl],
    tgt_prof: VoiceCloneProfile,
    target_sp: str,
) -> dict:
    """100% audio-only Full-Pool + CORAL + Viterbi model (uses zero target transcripts)."""
    p_lsf, p_res, p_mel, p_bap, p_next = [], [], [], [], []
    offset = 0
    for sid in sub_sids:
        pd = pool_cache[sid][target_sp]
        v_idx = pd["v_idx"]
        nxt = np.full(len(v_idx), -1, dtype=np.int32)
        for ii in range(len(v_idx) - 1):
            if v_idx[ii + 1] == v_idx[ii] + 1:
                nxt[ii] = offset + ii + 1
        p_lsf.append(pd["lsf"])
        p_res.append(pd["res"])
        p_mel.append(pd["mel"])
        p_bap.append(pd["bap"])
        p_next.append(nxt)
        offset += len(v_idx)

    pool_lsf = np.vstack(p_lsf).astype(np.float64)
    pool_res = np.vstack(p_res).astype(np.float16)
    pool_mel = np.vstack(p_mel).astype(np.float64)
    pool_bap = np.vstack(p_bap).astype(np.float64)
    pool_next = np.concatenate(p_next)

    t_lsf_mu = pool_lsf[:, :16].mean(axis=0)
    t_lsf_sd = np.maximum(pool_lsf[:, :16].std(axis=0), 0.025)
    t_mel_mu = pool_mel.mean(axis=0)
    t_mel_sd = np.maximum(pool_mel.std(axis=0), 0.05)
    pool_f = np.hstack([(pool_lsf[:, :14] - t_lsf_mu[:14]) / t_lsf_sd[:14], ((pool_mel - t_mel_mu) / t_mel_sd) * 0.65])
    pool_f_n2 = np.sum(pool_f * pool_f, axis=1)

    # Fit source -> target CORAL using fixed LJSpeech base controls (zero target transcripts!)
    src_fq = []
    for bc in src_ctrls_fixed:
        _, _, lsf_q, _, mel_q, (s_lm, s_ls, s_mm, s_ms) = extract_v9_query_feats(bc, src_p_fixed, tgt_prof)
        src_fq.append(np.hstack([(lsf_q[:, :14] - s_lm[:14]) / s_ls[:14], ((mel_q - s_mm) / s_ms) * 0.65]))
    ms_c, mt_c, W_coral = coral_transform(np.vstack(src_fq), pool_f, reg=0.45)

    return dict(
        pool_lsf=pool_lsf.astype(np.float32),
        pool_res=pool_res,
        pool_bap=pool_bap.astype(np.float32),
        pool_next=pool_next,
        pool_f=pool_f.astype(np.float32),
        pool_f_n2=pool_f_n2.astype(np.float32),
        t_lsf_mu=t_lsf_mu,
        t_lsf_sd=t_lsf_sd,
        ms_c=ms_c,
        mt_c=mt_c,
        W_coral=W_coral,
    )


def render_audio_coral_vit(
    base_c: LarynxControl,
    c_v9_ref: LarynxControl,
    opts: dict,
    src_p_fixed: VoiceCloneProfile,
    tgt_prof: VoiceCloneProfile,
    cmod: dict,
    n_utts: int,
) -> np.ndarray:
    c_out = c_v9_ref.copy()
    bap0_before = c_out.bap[:, 0].copy()
    vm = base_c.voiced
    if vm.any():
        pre_pwr, g_q, lsf_q, res_q, mel_q, (s_lm, s_ls, s_mm, s_ms) = extract_v9_query_feats(base_c, src_p_fixed, tgt_prof)
        z_q_lsf = (lsf_q[:, :16] - s_lm) / s_ls
        lsf_ot = lsf_q.copy()
        lsf_ot[:, :16] = 0.32 * lsf_q[:, :16] + 0.68 * (cmod["t_lsf_mu"] + z_q_lsf * cmod["t_lsf_sd"])
        lsf_ot = enforce_lsf_spacing(lsf_ot, min_sep=0.012)

        fq = np.hstack([z_q_lsf[:, :14], ((mel_q - s_mm) / s_ms) * 0.65])
        fq_coral = cmod["mt_c"] + (fq - cmod["ms_c"]) @ cmod["W_coral"]

        pool_f = cmod["pool_f"].astype(np.float64)
        pool_f_n2 = cmod["pool_f_n2"].astype(np.float64)
        d2 = np.maximum(np.sum(fq_coral * fq_coral, axis=1, keepdims=True) + pool_f_n2[None, :] - 2.0 * (fq_coral @ pool_f.T), 0.0)

        idx_sel = np.zeros(len(fq_coral), dtype=np.int32)
        vi = vm.astype(np.int8)
        dv = np.diff(np.pad(vi, (1, 1)))
        pos = 0
        for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
            L = int(e_i - s_i)
            idx_sel[pos : pos + L] = viterbi_select(
                d2[pos : pos + L],
                pool_f,
                fq_coral[pos : pos + L],
                cmod["pool_next"],
                k_cand=16,
                lam_slope=0.35,
                beta_contig=1.5,
            )
            pos += L

        pool_lsf = cmod["pool_lsf"].astype(np.float64)
        pool_res = cmod["pool_res"].astype(np.float64)
        pool_bap = cmod["pool_bap"].astype(np.float64)

        xfer = 0.72
        res_w = 0.75
        lo = enforce_lsf_spacing((1.0 - xfer) * lsf_ot + xfer * pool_lsf[idx_sel], min_sep=0.012)
        rec = lpc_to_log_env(lsf_to_lpc_batch(lo), g_q, n_fft=N_FFT) + ((1.0 - res_w) * res_q + res_w * pool_res[idx_sel])
        post_p = np.sum(np.exp(2.0 * rec), axis=1)
        rec += (0.5 * np.log(np.maximum(pre_pwr, 1e-18) / np.maximum(post_p, 1e-18)))[:, None]
        shape = c_out.log_env.copy()
        shape[vm] = np.clip(rec, -16.0, 5.0)
        c_out = exchange_envelope(c_out, shape, vm)
        assert_matched_energy(c_v9_ref, c_out, vm)

        w_hi = v9c.ALPHA_GRADC0[1:] * (n_utts / (n_utts + 2.0))
        b_ex = pool_bap[idx_sel]
        c_out.bap[vm, 1:] = np.clip(w_hi[None, :] * b_ex[:, 1:] + (1.0 - w_hi[None, :]) * c_out.bap[vm, 1:], 0.005, 0.99)
    assert np.array_equal(c_out.bap[:, 0], bap0_before), "CORAL-Viterbi modified Band-0 BAP!"
    o_use = {**opts, "subharm_strength": 0.0}
    return p.ab.synthesize_larynx_v2_tapered(c_out, pulse_edge_taper=64, **o_use)


def assert_matched_energy(orig: LarynxControl, mod: LarynxControl, mask: np.ndarray) -> None:
    assert np.allclose(log_level(orig.log_env[mask]), log_level(mod.log_env[mask]), rtol=0.0, atol=1e-10)


def v9_voiced_feats(ctrl: LarynxControl):
    vm = ctrl.voiced
    ev = normalize_env_shared_band(ctrl.log_env[vm], HZ)
    a, g = env_to_lpc(ev, order=24, n_fft=N_FFT)
    lsf = enforce_lsf_spacing(lpc_to_lsf_fast(a), min_sep=0.010)
    lp = lpc_to_log_env(lsf_to_lpc_batch(lsf), g, n_fft=N_FFT)
    res = ev - lp
    mel = log_env_to_mel_dct(ev, n_dim=48, sr=SR)[:, 1:15]
    X = np.hstack([lsf[:, :16], mel])
    return ev, g, lsf, res, X


def cl_weights(Xz_in: np.ndarray, C_k: np.ndarray, temp: float = 3.0) -> np.ndarray:
    d2 = np.sum((Xz_in[:, None, :16] - C_k[None, :, :]) ** 2, axis=2)
    lg = -(d2 - d2.min(axis=1, keepdims=True)) / temp
    w = np.exp(lg)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    return w


def fit_resridge_model(studio, sub_utts: list[dict], target_sp: str, prof: VoiceCloneProfile, n_utts: int) -> dict:
    """Fit MAP-shrunk Global + Soft 4-Cluster Hierarchical Local Ridge over V9 voiced frames (zero .lab)."""
    X_list, dlsf_list, dres_list = [], [], []
    with studio._clone_lock:
        studio._clone_profiles[prof.profile_id] = prof
    for u in sub_utts:
        raw = prior._rms_norm(
            prior.data.active_region(prior.data.read_wav_24k(prior.data.REPO / u["targets"][target_sp]["real_active_wav_path"])),
            target_dbfs=-20,
        )
        rc_u = measured_controls(raw)
        clip_u = studio.synthesize_segment(
            u["text"],
            {"seed": 123, "clone_profile_id": prof.profile_id},
            english_phone_transform=(lambda c, s: c),
        )
        cv9_u = studio.control.copy()
        _, _, lsf_s, res_s, X_s = v9_voiced_feats(cv9_u)

        f1, a1 = alignment_features(clip_u.samples, cv9_u)
        f2, _ = alignment_features(raw, rc_u)
        p1, p2 = _dtw_align_path(f1, f2)
        fm = frame_map(cv9_u, rc_u, p1, p2)
        vm_p = fm.valid & a1 & cv9_u.voiced & (fm.sample(rc_u.voiced.astype(float)) > 0.5)
        if vm_p.sum() >= 10:
            v_pos = np.cumsum(cv9_u.voiced) - 1
            qi = v_pos[vm_p]
            ev_t = normalize_env_shared_band(fm.sample(rc_u.log_env)[vm_p], HZ)
            at, gt = env_to_lpc(ev_t, order=24, n_fft=N_FFT)
            lsf_t = enforce_lsf_spacing(lpc_to_lsf_fast(at), min_sep=0.010)
            lp_t = lpc_to_log_env(lsf_to_lpc_batch(lsf_t), gt, n_fft=N_FFT)
            res_t = ev_t - lp_t

            X_list.append(X_s[qi])
            dlsf_list.append(lsf_t - lsf_s[qi])
            dr_6k = (res_t - res_s[qi])[:, MASK_6K]
            dres_list.append(dct(dr_6k, type=2, norm="ortho", axis=1)[:, :20])

    X_tr = np.vstack(X_list)
    dL_tr = np.vstack(dlsf_list)
    dR_tr = np.vstack(dres_list)
    X_mu = X_tr.mean(axis=0)
    X_sd = np.maximum(X_tr.std(axis=0), 1e-3)
    Xz = (X_tr - X_mu) / X_sd
    X_aug = np.hstack([Xz, np.ones((len(Xz), 1))])
    D = X_aug.shape[1]

    lam_g = 320.0 if n_utts >= 10 else 500.0
    reg_g = np.eye(D) * lam_g
    reg_g[-1, -1] = 25.0
    Wg_L = np.linalg.solve(X_aug.T @ X_aug + reg_g, X_aug.T @ dL_tr)
    Wg_R = np.linalg.solve(X_aug.T @ X_aug + reg_g, X_aug.T @ dR_tr)

    C_k, _ = kmeans2(Xz[:, :16], Xz[np.linspace(0, len(Xz) - 1, 4, dtype=int), :16], iter=14, minit="matrix", missing="warn")
    Wcl_tr = cl_weights(Xz, C_k, temp=3.0)
    RL_rem = dL_tr - X_aug @ Wg_L
    RR_rem = dR_tr - X_aug @ Wg_R
    dWL, dWR = [], []
    for k in range(4):
        wk = Wcl_tr[:, k]
        nk = float(wk.sum())
        sh = nk / (nk + 550.0)
        Xw = X_aug * wk[:, None]
        rc_m = np.eye(D) * 300.0
        rc_m[-1, -1] = 30.0
        dWL.append(np.linalg.solve(Xw.T @ X_aug + rc_m, Xw.T @ RL_rem) * sh)
        dWR.append(np.linalg.solve(Xw.T @ X_aug + rc_m, Xw.T @ RR_rem) * sh)

    dur_rats = [u["targets"][target_sp]["real_dur"] / max(0.1, u["v9_base_dur"]) for u in sub_utts]
    dur_scale = float(np.clip(1.0 + (n_utts / (n_utts + 3.0)) * (float(np.median(dur_rats)) - 1.0), 0.78, 1.28))
    eff_speed = float(np.clip(1.0 / dur_scale, 0.78, 1.28))

    return dict(
        X_mu=X_mu,
        X_sd=X_sd,
        Wg_L=Wg_L,
        Wg_R=Wg_R,
        C_k=C_k,
        dWL=dWL,
        dWR=dWR,
        w_overall=float(n_utts / (n_utts + 2.0)),
        eff_speed=eff_speed,
        n_frames=len(X_tr),
    )


def render_resridge(ctrl_in: LarynxControl, opts_in: dict, rmod: dict, tgt_bap_med: np.ndarray, n_utts: int) -> np.ndarray:
    c = ctrl_in.copy()
    vm = c.voiced
    if vm.any():
        _, g_s, lsf_s, res_s, X_q = v9_voiced_feats(c)
        Xz_q = (X_q - rmod["X_mu"]) / rmod["X_sd"]
        Xq_a = np.hstack([Xz_q, np.ones((len(Xz_q), 1))])
        dL = Xq_a @ rmod["Wg_L"]
        dR = Xq_a @ rmod["Wg_R"]
        wcl = cl_weights(Xz_q, rmod["C_k"], temp=3.0)
        for k in range(4):
            dL = dL + wcl[:, k : k + 1] * (Xq_a @ rmod["dWL"][k])
            dR = dR + wcl[:, k : k + 1] * (Xq_a @ rmod["dWR"][k])

        w_ov = rmod["w_overall"]
        dL = np.clip(w_ov * dL, -0.22, 0.22)
        lsf_new = enforce_lsf_spacing(lsf_s + dL, min_sep=0.0115)

        c_pad = np.zeros((len(dR), int(MASK_6K.sum())), dtype=np.float64)
        c_pad[:, :20] = w_ov * dR
        dr_6k = np.clip(idct(c_pad, type=2, norm="ortho", axis=1), -5.0 / DB, 5.0 / DB)
        dr_full = np.zeros_like(res_s)
        dr_full[:, MASK_6K] = dr_6k
        dr_full *= TAPER_6K[None, :]

        rec = lpc_to_log_env(lsf_to_lpc_batch(lsf_new), g_s, n_fft=N_FFT) + res_s + dr_full
        shape = c.log_env.copy()
        shape[vm] = np.clip(rec, -16.0, 5.0)
        c = exchange_envelope(c, shape, vm)
        assert_matched_energy(ctrl_in, c, vm)

    c = v9c.apply_highband_bap_shift(c, tgt_bap_med, v9c.ALPHA_GRADC0 * (n_utts / (n_utts + 2.0)))
    o_use = {**opts_in, "subharm_strength": 0.0}
    return p.ab.synthesize_larynx_v2_tapered(c, pulse_edge_taper=64, **o_use)


def summarize_budget(rows, key: str) -> dict:
    metrics = (
        "mel_full",
        "mel_6k",
        "gallery_dist",
        "gallery_axis",
        "id_correct",
        "dur_rel_err",
        "f0_med_err",
        "buzz_score",
        "err_v_air",
        "seam_flux_p95",
    )
    return {m: {k: float(np.mean([r[key][m][k] for r in rows])) for k in metrics} for m in MODES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    enroll_ids = pickle.loads(unlock.CACHE_PATH.read_bytes())["ids"]
    subsets = p.build_subsets(enroll_ids)
    used_sids = {sid for _, _, sids in subsets for sid in sids}

    dev_rows = prior.load_json(prior.SAMPLES / "audible_bank_transfer/protocol.json")["rows"]
    unseen_ids = {r["sentence"] for r in prior.load_json(prior.SAMPLES / "voicecue_unseen/protocol.json")["rows"]}
    dev_ids = {r["sentence"] for r in dev_rows}
    assert len(enroll_ids) == 199 and len(dev_ids) == 20
    assert not (set(enroll_ids) & dev_ids) and not (set(enroll_ids) & unseen_ids) and not (dev_ids & unseen_ids)

    studio = prior.PhoneCapture()
    studio.ensure_ready()
    banks = {s: prior.AcousticKnowledgeEnStage10.load(prior.MATCHED / f"bank_{s}.npz") for s in prior.READERS}
    by_sid = p.load_or_build_enroll_cache_v01(studio, banks, used_sids)
    pool_cache = load_or_build_pool_cache(by_sid)

    # Speaker-agnostic fixed source profile & LJSpeech base controls (zero target info)
    fixed_src_texts = [by_sid[s]["text"] for s in subsets[3][2]]
    src_p_fixed, src_ctrls_fixed = build_src_profile_fixed(studio, fixed_src_texts)
    print(f"Built fixed LJSpeech src profile ({len(src_ctrls_fixed)} utts, zero target info)", flush=True)

    profiles = {}
    tgt_bap_meds = {}
    coral_models = {}
    resridge_models = {}
    v9_slots = {}
    for n_utts, seed_idx, sub_sids in subsets:
        sub_utts = [by_sid[s] for s in sub_sids]
        for tgt_sp in prior.READERS:
            tag = f"rr_{tgt_sp}_n{n_utts}_s{seed_idx}"
            prof = p.build_v9_profile(sub_utts, tgt_sp, f"v9_{tag}")
            with studio._clone_lock:
                studio._clone_profiles[prof.profile_id] = prof
            profiles[tgt_sp, n_utts, seed_idx] = prof
            v9_slots[tgt_sp, n_utts, seed_idx] = prof.profile_id
            tgt_bap_meds[tgt_sp, n_utts, seed_idx] = np.median(
                np.stack([u["targets"][tgt_sp]["tgt_bap_med"] for u in sub_utts]),
                axis=0,
            ).astype(np.float64)
            coral_models[tgt_sp, n_utts, seed_idx] = fit_audio_coral_model(
                sub_sids, pool_cache, src_p_fixed, src_ctrls_fixed, prof, tgt_sp
            )
            rm = fit_resridge_model(studio, sub_utts, tgt_sp, prof, n_utts)
            resridge_models[tgt_sp, n_utts, seed_idx] = rm
            print(f"fit {tag:18s}: spd={rm['eff_speed']:.3f} dtw_frames={rm['n_frames']}", flush=True)

    centers, _, _ = prior.real_centers()
    takes = prior.recordings(dev_rows)
    active_rules0 = p._active_rules(studio, p.engine.VoiceParams.from_dict({"seed": 123}))

    eval_rows = []
    for i, r in enumerate(dev_rows):
        sid = r["sentence"]
        text = r["text"]
        text_seed = int(hashlib.sha256(text.encode("utf8")).hexdigest()[:6], 16)
        per_tgt = {}
        for tgt_sp in prior.READERS:
            anc_sp = p.ANCHOR_OF[tgt_sp]
            real_w = prior._rms_norm(prior.data.active_region(takes[tgt_sp, sid]), target_dbfs=-20)
            real_dur = len(real_w) / SR
            real_bz = measures(real_w)
            real_f0_med = float(real_bz["f0"]) if real_bz.get("f0") is not None else 0.0
            gold_mel24 = prior.mel_frames(real_w, SR)
            gold_mel12 = prior.mel_frames(resample_poly(real_w, 1, 2), SR // 2)

            c0_w = unlock.render_c0(real_w, text_seed)
            c0_sc = v9c.score_v9_waveform(c0_w, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med)

            by_budget = {}
            for n_utts, seed_idx, _ in subsets:
                key = f"n{n_utts}_s{seed_idx}"
                slot = v9_slots[tgt_sp, n_utts, seed_idx]
                prof = profiles[tgt_sp, n_utts, seed_idx]
                tgt_bap_med = tgt_bap_meds[tgt_sp, n_utts, seed_idx]
                cmod = coral_models[tgt_sp, n_utts, seed_idx]
                rmod = resridge_models[tgt_sp, n_utts, seed_idx]

                clip_v9 = studio.synthesize_segment(
                    text,
                    {"seed": text_seed, "clone_profile_id": slot},
                    english_phone_transform=(lambda c, s: c),
                )
                c_v9 = studio.control.copy()
                o_v9 = studio.options.copy()

                vp = p.engine.VoiceParams.from_dict({"seed": text_seed, "clone_profile_id": slot})
                with studio._synth_lock:
                    base_c, _ = p.engine.build_utterance_control(
                        text,
                        "qry",
                        studio._kb,
                        studio._arbiter,
                        active_rules0,
                        vp,
                        project_pure_en_to_zh=False,
                        clone_target_profile=prof,
                        phone_spans=[],
                    )

                w_gradC0 = v9c.render_v9_clean_mode("4_v9_tap64_gradC0", c_v9, o_v9, tgt_bap_med, n_utts)
                w_coral = render_audio_coral_vit(base_c, c_v9, o_v9, src_p_fixed, prof, cmod, n_utts)
                w_rr = render_resridge(c_v9, o_v9, rmod, tgt_bap_med, n_utts)

                if abs(rmod["eff_speed"] - 1.0) > 1e-3:
                    studio.synthesize_segment(
                        text,
                        {"seed": text_seed, "clone_profile_id": slot, "speed": rmod["eff_speed"]},
                        english_phone_transform=(lambda c, s: c),
                    )
                    w_rr_spd = render_resridge(studio.control.copy(), studio.options.copy(), rmod, tgt_bap_med, n_utts)
                else:
                    w_rr_spd = w_rr

                by_budget[key] = {
                    "1_v9_base": v9c.score_v9_waveform(clip_v9.samples, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "2_v9_gradC0": v9c.score_v9_waveform(w_gradC0, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "3_v9_audio_coral_vit": v9c.score_v9_waveform(w_coral, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "4_v9_resridge": v9c.score_v9_waveform(w_rr, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "5_v9_resridge_spd": v9c.score_v9_waveform(w_rr_spd, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "c0": c0_sc,
                }
            per_tgt[tgt_sp] = by_budget
        eval_rows.append(dict(sentence=sid, text=text, targets=per_tgt))
        print(f"dev {i + 1}/20 ({sid}) done", flush=True)

    summary = {}
    print("\n=== 20-DEV V9 CORAL-VITERBI & RESRIDGE BENCHMARK (NO .lab) ===")
    for tgt_sp in prior.READERS:
        summary[tgt_sp] = {}
        print(f"\n[Target: {tgt_sp.upper()}]")
        tgt_rows = [r["targets"][tgt_sp] for r in eval_rows]
        for n_utts, n_seeds in p.BUDGETS:
            seed_sums = [summarize_budget(tgt_rows, f"n{n_utts}_s{k}") for k in range(n_seeds)]
            agg = {
                m: {
                    k: dict(
                        mean=float(np.mean([ss[m][k] for ss in seed_sums])),
                        std=float(np.std([ss[m][k] for ss in seed_sums])),
                    )
                    for k in seed_sums[0][m]
                }
                for m in MODES
            }
            summary[tgt_sp][f"n{n_utts}"] = agg
            print(f"  -- n={n_utts} ({n_seeds} seed(s)) --")
            for m in MODES:
                c = agg[m]
                print(
                    f"    {m:22s} | 6k={c['mel_6k']['mean']:.3f}({c['mel_6k']['std']:.2f}) "
                    f"full={c['mel_full']['mean']:.3f} | gal={c['gallery_dist']['mean']:.3f} "
                    f"ax={c['gallery_axis']['mean']:+.3f} id={100*c['id_correct']['mean']:4.0f}% | "
                    f"dur={c['dur_rel_err']['mean']:.3f} bz={c['buzz_score']['mean']:.3f} "
                    f"eva={c['err_v_air']['mean']:.1f} flux={c['seam_flux_p95']['mean']:.2f}"
                )

    for tgt_sp in prior.READERS:
        n12 = summary[tgt_sp]["n12"]
        assert n12["4_v9_resridge"]["mel_6k"]["mean"] < n12["2_v9_gradC0"]["mel_6k"]["mean"], f"{tgt_sp} resridge failed mel_6k gate"
        assert n12["5_v9_resridge_spd"]["gallery_dist"]["mean"] < n12["2_v9_gradC0"]["gallery_dist"]["mean"], f"{tgt_sp} resridge_spd failed gal_d gate"

    protocol = dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        budgets=p.BUDGETS,
        modes=MODES,
    )
    prior.write_json(OUT / "protocol.json", protocol)
    (OUT / "models.pkl").write_bytes(
        pickle.dumps(
            dict(
                code_sha256=protocol["code_sha256"],
                src_p_fixed=src_p_fixed,
                profiles=profiles,
                tgt_bap_meds=tgt_bap_meds,
                coral_models=coral_models,
                resridge_models=resridge_models,
            ),
            protocol=4,
        )
    )
    prior.write_json(OUT / "results.json", dict(rows=eval_rows))
    prior.write_json(OUT / "summary.json", dict(dev=summary))


if __name__ == "__main__":
    main()
