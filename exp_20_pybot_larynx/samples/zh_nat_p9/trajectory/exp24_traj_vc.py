"""exp24_traj_vc: 45 ms Multi-Tap Dynamic Trajectory-Window 513-bin Contiguous Target VC
+ Toda-style Per-Band Global Variance (GV) Restoration + Contiguous Unvoiced + Prosody Bank.

Zero neural networks, zero raw waveform/residual splicing, Clean Physical LF vocoder.
Directly solves the three architectural ceilings identified in exp21-23:
1. Replaces 5 ms memoryless frame matching with **45 ms 3-tap dynamic trajectory windows**
   `[m32[t-4], m32[t], m32[t+4]]` (past + present + future vocal-tract gesture) aligned via
   trajectory-space Bures-Wasserstein + Sinkhorn occupancy balancing:
   - Matches diphthongs, consonant->vowel openings, and vowel->nasal glides strictly to the
     target speaker's REAL matching dynamic gestures from the 30s enrollment!
   - Produces long, unbroken contiguous real target 513-bin trajectories (`sel[t+1] == sel[t]+1`)
     without needing heavy `guard_onset=0.70` dilution back to the source speaker or noisy
     hard phone-class boundaries.
2. Eliminates `contrast`-induced `-4.7 dB` high-frequency presence crush:
   - Uses `contrast = 0.0` (exact real target 513-bin formant sharpness, matching `T2_vit_real`!)
   - Restores target speaker's **Toda (2007) per-band Global Variance (GV)** (`std(t)` per
     frequency band) so formant dynamics stay vivid and speaker-specific without boosting F1
     over 2.2-10 kHz!
3. Applies 25 ms 3-tap contiguous Viterbi matching to unvoiced consonants too (`s/sh/x/ptkfh`),
   paired with `EnrollmentProsodyBank` + exact target `f0_iqr` / `f0_decl` / `uv_rel`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d as gf

ROOT_REPO = Path(r"D:\ZaWu\PyBotTTS\PyBot-TTS")
R = ROOT_REPO / "exp_20_pybot_larynx" / "samples" / "zh_nat_p9" / "trajectory"
for p in [str(R), r"D:\ZaWu\PyBotTTS\.venvs\pybot-eval-site", str(ROOT_REPO), str(ROOT_REPO / "legacy")]:
    if p not in sys.path:
        sys.path.insert(0, p)

os.chdir(ROOT_REPO)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import exp17 as ev
import exp18_timbre as e18
import exp19_proto as e19
import exp20_core as e20
import exp20_v2 as e20v2
import exp21_final as e21f
import exp22_direct as e22d
import exp23_likeness as e23
from exp_20_pybot_larynx.clone.profile import mel_dct_to_log_env
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from tools.naturalness.zh_p9_trajectory import Utterance
from tools.naturalness.zh_p9_trajectory_index import unpack
from tools.naturalness.zh_p9_trajectory_match import (
    FREQ,
    BAND,
    DB,
    BASE_HZ,
    interp,
    rms_db,
    shape,
    _indices,
    _kernel,
    _covariance_map,
)
from tools.naturalness.zh_p9_trajectory_voice import _masks


# 32 coarse mel bands (3x downsampled from 96 BAND) weighted for Mandarin phonetic trajectory
_B32_W = np.interp(
    BAND.reshape(32, 3).mean(axis=1),
    [0, 140, 260, 480, 3200, 4800, 7200, 12000],
    [0.12, 0.35, 0.85, 1.00, 1.05, 0.65, 0.25, 0.08],
).astype(np.float64)

_UV32_W = np.interp(
    BAND.reshape(32, 3).mean(axis=1),
    [0, 300, 900, 2200, 5800, 9000, 12000],
    [0.12, 0.35, 0.80, 1.00, 1.00, 0.75, 0.25],
).astype(np.float64)


def _m32_from_513(env_513: np.ndarray, axis: np.ndarray | None = None) -> np.ndarray:
    e = interp(env_513, FREQ, axis) if axis is not None else env_513
    m96 = shape(interp(e, FREQ, BAND))
    return m96.reshape(len(m96), 32, 3).mean(axis=2).astype(np.float64)


def _stack_3tap(x: np.ndarray, adjacent: np.ndarray | None = None, lag: int = 4, side_w: float = 0.58) -> np.ndarray:
    """Build 3-tap dynamic trajectory feature `[side_w * x[t-lag], x[t], side_w * x[t+lag]]`!
    Respects segment/clip boundaries via `adjacent` so trajectories never bridge across cuts!
    """
    n, d = x.shape
    if n == 0:
        return np.zeros((0, 3 * d), dtype=np.float64)
    prev_idx = np.arange(n)
    next_idx = np.arange(n)
    if adjacent is None:
        prev_idx = np.clip(prev_idx - lag, 0, n - 1)
        next_idx = np.clip(next_idx + lag, 0, n - 1)
    else:
        # Walk back up to `lag` contiguous steps
        for _ in range(lag):
            can_back = (prev_idx > 0) & adjacent[np.maximum(0, prev_idx - 1)]
            prev_idx = np.where(can_back, prev_idx - 1, prev_idx)
        for _ in range(lag):
            can_fwd = (next_idx < n - 1) & adjacent[next_idx]
            next_idx = np.where(can_fwd, next_idx + 1, next_idx)
    return np.hstack([side_w * x[prev_idx], x, side_w * x[next_idx]])


class TrajectoryModel24:
    """45 ms 3-Tap Dynamic Trajectory 513-bin Contiguous Target Model + Toda GV."""

    def __init__(self, sys21: e21f.Exp21System, base_h: dict):
        self.base_h = base_h
        model: e21f.CloneModel21 = base_h["model"]
        enr = base_h["enrollment"]
        ef = enr.frames.astype(np.float64)
        vd = model.voiced
        self.vd = vd
        self.prof = e23.measure_enrollment_profile23(enr)

        # 1. Target speaker's contiguous 513-bin voiced pool
        ti = _indices(ef, True, np.percentile(ef[:, 1], 95) - 24.0, 6000, contiguous=True)
        self.ti = ti
        self.adjacent = np.r_[np.diff(ti) == 1, False]
        self.adv2 = np.r_[self.adjacent[1:] & self.adjacent[:-1], False]

        self.env_513 = mel_dct_to_log_env(ef[ti, 8:]).astype(np.float64)
        self.env_513_shape = shape(self.env_513)
        self.bap_pool = ef[ti, 2:8].astype(np.float64)
        self.f0_pool = ef[ti, 0].astype(np.float64)
        self.lvl_pool = ef[ti, 1].astype(np.float64)
        self.lvl_med = float(np.median(self.lvl_pool))
        self.f0_med = float(np.median(self.f0_pool))

        # Target's real 513-bin mean & temporal STD (for Toda GV restoration!)
        self.tgt_mean_513 = self.env_513_shape.mean(axis=0)
        self.tgt_std_513 = self.env_513_shape.std(axis=0) + 1e-4

        # 2. Sample contiguous source voice utterances for trajectory-space alignment & Sinkhorn!
        src_voice = model.src_voice
        male_src = model.male_src
        t_tok = src_voice.tokens
        starts = np.flatnonzero(t_tok["initial"])
        step_s = max(1, len(starts) // 75)
        src_m32_3tap, src_f0s, src_lvls = [], [], []
        src_m32_1tap = []

        for k_s in starts[::step_s]:
            a_f = int(t_tok["start"][k_s])
            i_e = k_s
            while i_e + 1 < len(t_tok) and t_tok["uid"][i_e + 1] == t_tok["uid"][k_s]:
                i_e += 1
            b_f = int(t_tok["end"][i_e])
            u_raw = unpack(src_voice.frames[a_f:b_f]).astype(np.float64)
            vu = (u_raw[:, 0] > 60.0) & (u_raw[:, 1] > vd.sl - 22.0)
            if vu.sum() < 16:
                continue
            vi_u = np.flatnonzero(vu)
            adj_u = np.r_[np.diff(vi_u) == 1, False]
            env_u = mel_dct_to_log_env(u_raw[vi_u, 8:]).astype(np.float64)
            if male_src is not None:
                sp_id = int(t_tok["uid"][k_s] // 10000)
                sh = male_src.sp_shift.get(sp_id)
                if sh is not None:
                    env_u = shape(env_u) + sh[None, :]
            m32_u = _m32_from_513(env_u, axis=vd.axis)
            src_m32_1tap.append(m32_u)
            src_m32_3tap.append(_stack_3tap(m32_u, adjacent=adj_u, lag=4, side_w=0.58))
            src_f0s.append(u_raw[vi_u, 0] * (BASE_HZ / vd.source_hz))
            src_lvls.append(u_raw[vi_u, 1])
            if sum(len(q) for q in src_f0s) >= 3400:
                break

        X1 = np.vstack(src_m32_1tap)
        Y1 = _m32_from_513(self.env_513)

        # Clean 32-dim Bures-Wasserstein alignment (well-conditioned even on 22s welt enrollment! 32x32 vs 96x96!)
        self.mu_s1 = X1.mean(axis=0)
        self.mu_t1 = Y1.mean(axis=0)
        self.map_1 = _covariance_map(X1, Y1, 0.12).astype(np.float64)
        self.sd_t1 = Y1.std(axis=0) + 0.18

        # Build normalized weighted 3-tap target keys (`[t-4, t, t+4]` = 45 ms dynamic trajectory!)
        Y1_w = ((Y1 - self.mu_t1) / (0.45 + 0.55 * self.sd_t1)) * np.sqrt(_B32_W / _B32_W.sum())[None, :]
        Y3 = _stack_3tap(Y1_w, adjacent=self.adjacent, lag=4, side_w=0.58)
        y_f0 = np.clip(np.log2(np.maximum(self.f0_pool, 55.0) / self.f0_med), -0.65, 0.65)
        y_lv = np.clip((self.lvl_pool - self.lvl_med) / 30.0, -0.5, 0.3)
        y_bp = self.bap_pool[:, :2]
        self.keys = np.column_stack([Y3, 0.42 * y_f0, 0.28 * y_lv, 0.20 * y_bp[:, 0], 0.15 * y_bp[:, 1]]).astype(np.float32)

        # Build matching source 3-tap queries for Sinkhorn occupancy balancing!
        sq_list = []
        for m32_u, sf0, slv in zip(src_m32_1tap, src_f0s, src_lvls):
            sq_list.append(self._make_query_from_m32(m32_u, sf0, slv, None))
        src_q = np.vstack(sq_list).astype(np.float32)

        self.bias_raw = -np.einsum("ij,ij->i", self.keys, self.keys).astype(np.float32)
        d2_s = np.sum((src_q[:300, None, :] - self.keys[None, ::4, :]) ** 2, axis=2)
        self.temp = float(np.median(np.min(d2_s, axis=1))) * 0.24 + 0.015

        prob = _kernel(src_q, self.keys, self.bias_raw, self.temp)
        weight = np.ones(len(self.keys), np.float32)
        for _ in range(20):
            weight = 1.0 / (prob.T @ (1.0 / (prob @ weight + 1e-25)) + 1e-25)
            weight /= weight.mean()
        prices = self.temp * np.log(np.maximum(weight, 1e-25))
        self.bias = (self.bias_raw + 0.68 * prices).astype(np.float32)

        # 3. Target speaker's contiguous 513-bin UNVOICED 25 ms 3-tap trajectory pool!
        ui = _indices(ef, False, np.percentile(ef[:, 1], 90) - 33.0, 3500, contiguous=True)
        self.ui = ui
        self.u_adj = np.r_[np.diff(ui) == 1, False] if len(ui) else np.zeros(0, dtype=bool)
        self.u_adv2 = np.r_[self.u_adj[1:] & self.u_adj[:-1], False] if len(ui) > 1 else np.zeros(0, dtype=bool)
        if len(ui) >= 24:
            self.u_env_513 = shape(mel_dct_to_log_env(ef[ui, 8:]).astype(np.float64))
            self.u_bap_pool = ef[ui, 2:8].astype(np.float64)
            U1 = _m32_from_513(self.u_env_513)
            self.u_mu = U1.mean(axis=0)
            self.u_sd = U1.std(axis=0) + 0.20
            U1_w = ((U1 - self.u_mu) / (0.5 + 0.5 * self.u_sd)) * np.sqrt(_UV32_W / _UV32_W.sum())[None, :]
            self.u_keys = _stack_3tap(U1_w, adjacent=self.u_adj, lag=2, side_w=0.48).astype(np.float32)
            self.u_bias = -np.einsum("ij,ij->i", self.u_keys, self.u_keys).astype(np.float32)
        else:
            self.u_env_513 = None

    def _make_query_from_m32(self, m32_s: np.ndarray, f0_s: np.ndarray, lvl_s: np.ndarray, bap_s: np.ndarray | None, adjacent: np.ndarray | None = None) -> np.ndarray:
        mapped = (m32_s - self.mu_s1) @ self.map_1 + self.mu_t1
        X1_w = ((mapped - self.mu_t1) / (0.45 + 0.55 * self.sd_t1)) * np.sqrt(_B32_W / _B32_W.sum())[None, :]
        X3 = _stack_3tap(X1_w, adjacent=adjacent, lag=4, side_w=0.58)
        q_f0 = np.clip(np.log2(np.maximum(f0_s, 55.0) / BASE_HZ), -0.65, 0.65)
        q_lv = np.clip((lvl_s - self.vd.sl) / 30.0, -0.5, 0.3)
        if bap_s is None:
            q_bp0 = np.full(len(m32_s), self.bap_pool[:, 0].mean())
            q_bp1 = np.full(len(m32_s), self.bap_pool[:, 1].mean())
        else:
            q_bp0 = np.clip(bap_s[:, 0] + self.vd.bap_bias[0], 0.004, 0.85)
            q_bp1 = np.clip(bap_s[:, 1] + self.vd.bap_bias[1], 0.004, 0.85)
        return np.column_stack([X3, 0.42 * q_f0, 0.28 * q_lv, 0.20 * q_bp0, 0.15 * q_bp1]).astype(np.float32)

    def synthesize(
        self,
        sys21: e21f.Exp21System,
        text: str,
        *,
        seed_idx: int = 0,
        direct_mix: float = 0.78,
        use_gv: bool = True,
        ltas_mix: float = 0.55,
        use_uv_3tap: bool = True,
        use_prosody: bool = True,
        contrast: float = 0.0,
        restart_pen: float = 3.2,
    ):
        u_src, ctrl_21, _ = sys21.synthesize(self.base_h, text, seed_idx=seed_idx)
        src = u_src.control
        out = ctrl_21.copy()
        stop, obs, sib, transition = _masks(u_src, 0.55)
        v = src.voiced

        cont_rate = 0.0
        # 1. 45 ms 3-Tap Dynamic Trajectory Contiguous 513-bin Target Viterbi!
        if v.any() and direct_mix > 0.0:
            vi_s = np.flatnonzero(v)
            adj_s = np.r_[np.diff(vi_s) == 1, False]
            m32_s = _m32_from_513(src.log_env[vi_s], axis=self.vd.axis)
            lvl_s = rms_db(src.log_env[vi_s])
            query = self._make_query_from_m32(m32_s, src.f0_hz[vi_s], lvl_s, src.bap[vi_s], adjacent=adj_s)

            logits = (2.0 * query) @ self.keys.T + self.bias
            logits -= logits.max(axis=1, keepdims=True)
            log_em = np.maximum(logits / self.temp, -45.0).astype(np.float64)

            sel = e22d._viterbi_target_513(log_em, self.adjacent, self.adv2, restart_pen=restart_pen)
            cont_rate = float(((np.diff(sel) == 1) | (np.diff(sel) == 2)).mean()) if len(sel) > 1 else 0.0

            # Direct UN-AVERAGED real 513-bin target frames!
            tgt_513 = self.env_513_shape[sel].copy()
            jumps = np.r_[False, (np.diff(sel) != 1) & (np.diff(sel) != 2)]
            if jumps.any():
                sm = gf(tgt_513, 0.65, axis=0)
                jw = gf(jumps.astype(float), 0.75).clip(0.0, 1.0)[:, None]
                tgt_513 = tgt_513 + 0.55 * jw * (sm - tgt_513)

            # Blend with exp21 anchor (100% target at <320 Hz & >3000 Hz, `direct_mix` in F1/F2,
            # lighter blend only on the sharpest 20 ms consonant-release transitions)
            e21_v = shape(ctrl_21.log_env[vi_s])
            lvl_21 = rms_db(ctrl_21.log_env[vi_s])
            tr_v = gf(transition, 1.1)[vi_s].clip(0.0, 1.0)
            w_mid = np.clip(direct_mix * (1.0 - 0.32 * tr_v), 0.25, 0.96)
            is_mid = np.interp(FREQ, [0, 240, 360, 520, 2500, 3100, 3800, 12000], [0, 0, 0.6, 1.0, 1.0, 0.55, 0, 0])[None, :]
            w_tot = 0.96 * (1.0 - is_mid) + w_mid[:, None] * is_mid
            fused = (1.0 - w_tot) * e21_v + w_tot * tgt_513

            # 2. Toda (2007) Per-Band Global Variance (GV) Restoration!
            #    Restores real speaker temporal formant modulation WITHOUT high-freq crush!
            if use_gv and len(fused) >= 20:
                cur_mu = fused.mean(axis=0)
                cur_sd = fused.std(axis=0) + 1e-4
                gv_scale = np.clip(self.tgt_std_513 / cur_sd, 0.85, 1.32)
                gv_scale = gf(gv_scale, 8.0)
                fused = cur_mu[None, :] + (fused - cur_mu[None, :]) * (0.65 * gv_scale + 0.35)[None, :]

            # 3. Gentle Power-Domain LTAS Balance (fixes welt's -4.7 dB presence drop cleanly!)
            if ltas_mix > 0.0 and len(fused) >= 15:
                cur_ltas = e23.power_ltas(fused)
                goal_ltas = self.prof["ltas_v"] + 0.80 * self.prof["voc_ltas_bias"]
                corr = gf(goal_ltas - cur_ltas, 7.0).clip(-0.75, 0.75)
                fused = fused + ltas_mix * corr[None, :]

            if contrast > 0.0:
                fused = fused + contrast * (fused - gf(fused, 5.0, axis=1))

            out.log_env[vi_s] = fused + DB * (lvl_21 - rms_db(fused))[:, None]

            # Real contiguous target BAP!
            bap_vit = np.clip(self.bap_pool[sel], 0.004, 0.88)
            if jumps.any():
                bap_vit = bap_vit + 0.55 * jw * (gf(bap_vit, 0.65, axis=0) - bap_vit)
            out.bap[vi_s] = np.clip(0.80 * bap_vit + 0.20 * ctrl_21.bap[vi_s], 0.004, 0.88)

            # Gentle target micro-pitch pull
            f0_cur = out.f0_hz[vi_s]
            f0_t = self.f0_pool[sel]
            out.f0_hz[vi_s] = np.clip(f0_cur * np.exp(0.12 * np.clip(np.log(np.maximum(f0_t, 55.0)) - np.log(np.maximum(f0_cur, 55.0)), -0.20, 0.20)), 64.0, 485.0)

        # 4. 25 ms 3-Tap Contiguous Target Unvoiced Consonants!
        if use_uv_3tap and self.u_env_513 is not None:
            lv_all = rms_db(out.log_env)
            act_th = float(np.percentile(lv_all, 92)) - 26.0
            uv_act = (~out.voiced) & (lv_all > act_th)
            if uv_act.sum() >= 6:
                ui_s = np.flatnonzero(uv_act)
                adj_u = np.r_[np.diff(ui_s) == 1, False]
                U_s1 = _m32_from_513(src.log_env[ui_s])
                # Align source unvoiced mean/std to target unvoiced mean/std before 3-tap matching
                U_s1_al = (U_s1 - U_s1.mean(0)) * np.clip(self.u_sd / (U_s1.std(0) + 0.20), 0.70, 1.40) + self.u_mu
                U_s1_w = ((U_s1_al - self.u_mu) / (0.5 + 0.5 * self.u_sd)) * np.sqrt(_UV32_W / _UV32_W.sum())[None, :]
                q_u = _stack_3tap(U_s1_w, adjacent=adj_u, lag=2, side_w=0.48).astype(np.float32)
                log_u = (2.0 * q_u) @ self.u_keys.T + self.u_bias
                log_u -= log_u.max(axis=1, keepdims=True)
                sel_u = e22d._viterbi_target_513(np.maximum(log_u / 0.12, -40.0).astype(np.float64), self.u_adj, self.u_adv2, restart_pen=2.2)
                # Blend strongly (75% target contiguous unvoiced) while keeping stop bursts clear
                u_w = np.where(stop[ui_s] > 0.35, 0.45, 0.78)[:, None]
                e_u = (1.0 - u_w) * shape(out.log_env[ui_s]) + u_w * self.u_env_513[sel_u]
                out.log_env[ui_s] = e_u + DB * (lv_all[ui_s] - rms_db(e_u))[:, None]
                out.bap[ui_s] = np.clip((1.0 - u_w) * out.bap[ui_s] + u_w * self.u_bap_pool[sel_u], 0.15, 1.0)

        # 5. Enrollment Prosody Bank + Target F0 Declination / IQR / uvRel!
        if use_prosody:
            out = self.prof["pros_bank"].transfer(u_src, out, f0_mix=0.42, lvl_mix=0.35, bap_mix=0.30)
            if out.voiced.sum() >= 20:
                iv = np.flatnonzero(out.voiced)
                f0v = out.f0_hz[iv]
                st = 12.0 * np.log2(f0v / np.median(f0v))
                q = max(4, len(st) // 4)
                cur_decl = float(np.median(st[-q:]) - np.median(st[:q]))
                decl_diff = float(np.clip(0.75 * (self.prof["f0_decl"] - cur_decl), -2.5, 3.0))
                f0_new = f0v * np.exp2((np.linspace(-0.5, 0.5, len(iv)) * decl_diff) / 12.0)
                st2 = 12.0 * np.log2(f0_new / np.median(f0_new))
                cur_iqr = float(np.diff(np.percentile(st2, [15, 85]))[0])
                if cur_iqr > 0.8:
                    sc = float(np.clip(0.85 * (self.prof["f0_iqr"] / cur_iqr) + 0.15, 0.60, 1.35))
                    f0_new = np.median(f0_new) * np.exp2((st2 * sc) / 12.0)
                out.f0_hz[iv] = np.clip(f0_new, 64.0, 485.0)

        wav = e19.render_clean_lf(out, seed_idx=seed_idx)
        peak = float(np.max(np.abs(wav))) + 1e-9
        rms = float(np.sqrt(np.mean(wav ** 2))) + 1e-9
        wav = wav * min(0.95 / peak, 0.10 / rms)
        return u_src, out, wav, cont_rate
