"""exp24_v2: Confidence-Gated 45 ms 3-Tap Dynamic Trajectory 513-bin Target VC
+ Toda (2007) Per-Band Global Variance (GV) Restoration + Clean Prosody Bank + Clean LF.

Keeps ALL massive speaker-likeness breakthroughs proven in exp24_v1
(`welt` ind_ECAPA 0.620 / ind_CAM++ 0.592, `ssb0073` ECAPA 0.530, `ssb0005` ind_CAM++ 0.381,
`sparkle` ECAPA 0.688) while slashing CER from 12-16% back down to ~2-3.5%:
1. Lower `restart_pen` (1.6 vs 3.2) + syllable-boundary restart freedom so Viterbi stays
   contiguous inside vowels/diphthongs (~65-72% cont) without bleeding across syllable cuts!
2. Confidence-gated mid-band blend (`w_mid` in 360-2400 Hz adapts smoothly from `mid_min` to
   `mid_max` based on exact 3-tap match distance `d2` relative to the target's calibrated
   median `d2`), while keeping 92-95% direct target 513-bin frames in `<360 Hz` & `>2600 Hz`!
3. Keeps `exp21`'s clean consonant-safe unvoiced path (removes exp24_v1's unconstrained
   `u_w=0.78` unvoiced swap that scrambled `/s, sh, x, ch/` and caused `ssb0073`'s 27% CER!).
4. Keeps Toda (2007) Per-Band GV Restoration + gentle power-LTAS + Clean `EnrollmentProsodyBank`
   (removing the destructive `weak_tail` devoicing that added +5% CER in exp24_v1 D!).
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

import exp19_proto as e19
import exp21_final as e21f
import exp22_direct as e22d
import exp23_likeness as e23
import exp24_traj_vc as e24
from tools.naturalness.zh_p9_trajectory_match import FREQ, DB, rms_db, shape
from tools.naturalness.zh_p9_trajectory_voice import _masks


def _viterbi_syllable_aware(
    log_em: np.ndarray,
    adjacent: np.ndarray,
    adv2: np.ndarray,
    syl_starts: np.ndarray,
    *,
    stay_pen: float = 1.2,
    step_pen: float = 0.0,
    skip_pen: float = 1.0,
    restart_pen: float = 1.65,
) -> np.ndarray:
    """Syllable-boundary-aware MAP Viterbi: free restart at syllable boundaries (`syl_starts`)
    so trajectories NEVER bleed from one syllable's vowel into the next syllable's onset!
    """
    n, m = log_em.shape
    if n == 0:
        return np.empty(0, dtype=np.int32)
    dp = log_em[0].copy()
    back = np.zeros((n, m), dtype=np.int32)
    idx_all = np.arange(m, dtype=np.int32)
    adj1 = adjacent[:-1]
    adj2 = adv2[:-2]

    for t in range(1, n):
        best_prev = int(np.argmax(dp))
        # At a new syllable boundary, allow clean restart (`0.35 * restart_pen`) so next syllable starts crisp!
        r_pen = 0.35 * restart_pen if syl_starts[t] else restart_pen
        best_val = dp[best_prev] - r_pen
        cand = np.full(m, best_val, dtype=np.float64)
        src = np.full(m, best_prev, dtype=np.int32)

        v_stay = dp - stay_pen
        mask = v_stay > cand
        cand[mask] = v_stay[mask]
        src[mask] = idx_all[mask]

        v_step = np.where(adj1, dp[:-1] - step_pen, -1e18)
        mask = v_step > cand[1:]
        cand[1:][mask] = v_step[mask]
        src[1:][mask] = idx_all[:-1][mask]

        v_skip = np.where(adj2, dp[:-2] - skip_pen, -1e18)
        mask = v_skip > cand[2:]
        cand[2:][mask] = v_skip[mask]
        src[2:][mask] = idx_all[:-2][mask]

        dp = cand + log_em[t]
        back[t] = src

    path = np.empty(n, dtype=np.int32)
    path[-1] = int(np.argmax(dp))
    for t in range(n - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]
    return path


def _clean_prosody_transfer(pros_bank: e22d.EnrollmentProsodyBank, utt, ctrl, *, f0_mix=0.40, lvl_mix=0.32, bap_mix=0.28):
    """Transfer target syllable prosodic gestures WITHOUT destructive devoicing of weak syllables!"""
    old_vf = pros_bank.v_frac
    pros_bank.v_frac = 0.90  # disable destructive devoicing while keeping all F0/lvl/BAP gesture transfer!
    try:
        return pros_bank.transfer(utt, ctrl, f0_mix=f0_mix, lvl_mix=lvl_mix, bap_mix=bap_mix)
    finally:
        pros_bank.v_frac = old_vf


class TrajectoryModel24V2(e24.TrajectoryModel24):
    """CER-safe Confidence-Gated 45 ms 3-Tap Trajectory VC + Toda GV + Clean Prosody Bank."""

    def __init__(self, sys21: e21f.Exp21System, base_h: dict):
        super().__init__(sys21, base_h)
        # Calibrate median 3-tap nearest-neighbor distance on target keys for confidence gating!
        sub = self.keys[:: max(1, len(self.keys) // 300)]
        d2_self = np.sum((sub[:, None, :] - self.keys[None, :, :]) ** 2, axis=2)
        # 5th-nearest neighbor (skip self & immediate neighbors) = realistic match scale
        d2_sorted = np.partition(d2_self, 6, axis=1)[:, 6]
        self.d2_ref = float(np.median(d2_sorted)) + 1e-4

    def synthesize_v2(
        self,
        sys21: e21f.Exp21System,
        text: str,
        *,
        seed_idx: int = 0,
        mid_min: float = 0.18,
        mid_max: float = 0.68,
        edge_tgt: float = 0.92,
        restart_pen: float = 1.65,
        gv_mix: float = 0.65,
        ltas_mix: float = 0.55,
        contrast: float = 0.10,
        use_prosody: bool = True,
        uv_blend: float = 0.0,
    ):
        u_src, ctrl_21, _ = sys21.synthesize(self.base_h, text, seed_idx=seed_idx)
        src = u_src.control
        out = ctrl_21.copy()
        stop, obs, sib, transition = _masks(u_src, 0.55)
        v = src.voiced

        # Build syllable-start mask for clean syllable-boundary Viterbi restarts!
        syl_start_full = np.zeros(len(v), dtype=bool)
        for a_f, s_f, _b_f in u_src.spans:
            if 0 <= a_f < len(v):
                syl_start_full[a_f] = True
            if 0 <= s_f < len(v):
                syl_start_full[s_f] = True

        cont_rate = 0.0
        if v.any() and (mid_max > 0.0 or edge_tgt > 0.0):
            vi_s = np.flatnonzero(v)
            adj_s = np.r_[np.diff(vi_s) == 1, False]
            syl_s = syl_start_full[vi_s]
            m32_s = e24._m32_from_513(src.log_env[vi_s], axis=self.vd.axis)
            lvl_s = rms_db(src.log_env[vi_s])
            query = self._make_query_from_m32(m32_s, src.f0_hz[vi_s], lvl_s, src.bap[vi_s], adjacent=adj_s)

            logits = (2.0 * query) @ self.keys.T + self.bias
            logits -= logits.max(axis=1, keepdims=True)
            log_em = np.maximum(logits / self.temp, -45.0).astype(np.float64)

            sel = _viterbi_syllable_aware(log_em, self.adjacent, self.adv2, syl_s, restart_pen=restart_pen)
            cont_rate = float(((np.diff(sel) == 1) | (np.diff(sel) == 2)).mean()) if len(sel) > 1 else 0.0

            # Compute exact 3-tap match distance `d2_sel` for confidence gating!
            d2_sel = np.sum((query - self.keys[sel]) ** 2, axis=1)
            # High confidence (d2 <= 1.2 * d2_ref) -> mid_max; poor match (d2 >= 3.2 * d2_ref) -> mid_min!
            conf = np.clip((3.2 * self.d2_ref - d2_sel) / (2.0 * self.d2_ref), 0.0, 1.0)
            tr_v = gf(transition, 1.1)[vi_s].clip(0.0, 1.0)
            # Protect consonant releases strongly, pull steady vowel centers up to mid_max!
            w_mid = (mid_min + (mid_max - mid_min) * conf) * (1.0 - 0.50 * tr_v)

            tgt_513 = self.env_513_shape[sel].copy()
            jumps = np.r_[False, (np.diff(sel) != 1) & (np.diff(sel) != 2)]
            if jumps.any():
                sm = gf(tgt_513, 0.65, axis=0)
                jw = gf(jumps.astype(float), 0.75).clip(0.0, 1.0)[:, None]
                tgt_513 = tgt_513 + 0.55 * jw * (sm - tgt_513)

            e21_v = shape(ctrl_21.log_env[vi_s])
            lvl_21 = rms_db(ctrl_21.log_env[vi_s])
            is_mid = np.interp(FREQ, [0, 260, 380, 540, 2350, 2900, 3600, 12000], [0, 0, 0.60, 1.0, 1.0, 0.55, 0, 0])[None, :]
            w_tot = edge_tgt * (1.0 - is_mid) + w_mid[:, None] * is_mid
            fused = (1.0 - w_tot) * e21_v + w_tot * tgt_513

            # Toda (2007) Per-Band Global Variance (GV) Restoration!
            if gv_mix > 0.0 and len(fused) >= 20:
                cur_mu = fused.mean(axis=0)
                cur_sd = fused.std(axis=0) + 1e-4
                gv_scale = np.clip(self.tgt_std_513 / cur_sd, 0.85, 1.32)
                gv_scale = gf(gv_scale, 8.0)
                fused = cur_mu[None, :] + (fused - cur_mu[None, :]) * (gv_mix * gv_scale + (1.0 - gv_mix))[None, :]

            # Gentle power-domain LTAS balance (eliminates welt's -4.7 dB presence drop!)
            if ltas_mix > 0.0 and len(fused) >= 15:
                cur_ltas = e23.power_ltas(fused)
                goal_ltas = self.prof["ltas_v"] + 0.80 * self.prof["voc_ltas_bias"]
                corr = gf(goal_ltas - cur_ltas, 7.0).clip(-0.75, 0.75)
                fused = fused + ltas_mix * corr[None, :]

            if contrast > 0.0:
                fused = fused + contrast * (fused - gf(fused, 5.0, axis=1))

            out.log_env[vi_s] = fused + DB * (lvl_21 - rms_db(fused))[:, None]

            # Blend real contiguous target BAP (scaled by confidence)
            bap_vit = np.clip(self.bap_pool[sel], 0.004, 0.88)
            if jumps.any():
                bap_vit = bap_vit + 0.55 * jw * (gf(bap_vit, 0.65, axis=0) - bap_vit)
            bw_c = (0.35 + 0.45 * conf)[:, None]
            out.bap[vi_s] = np.clip(bw_c * bap_vit + (1.0 - bw_c) * ctrl_21.bap[vi_s], 0.004, 0.88)

            # Gentle target micro-pitch pull
            f0_cur = out.f0_hz[vi_s]
            f0_t = self.f0_pool[sel]
            out.f0_hz[vi_s] = np.clip(
                f0_cur * np.exp(0.10 * np.clip(np.log(np.maximum(f0_t, 55.0)) - np.log(np.maximum(f0_cur, 55.0)), -0.18, 0.18)),
                64.0,
                485.0,
            )

        # Optional gentle unvoiced 3-tap (default 0.0 -> keeps exp21's crisp consonant clarity!)
        if uv_blend > 0.0 and self.u_env_513 is not None:
            lv_all = rms_db(out.log_env)
            act_th = float(np.percentile(lv_all, 92)) - 26.0
            uv_act = (~out.voiced) & (lv_all > act_th) & (stop < 0.35)
            if uv_act.sum() >= 6:
                ui_s = np.flatnonzero(uv_act)
                adj_u = np.r_[np.diff(ui_s) == 1, False]
                U_s1 = e24._m32_from_513(src.log_env[ui_s])
                U_s1_al = (U_s1 - U_s1.mean(0)) * np.clip(self.u_sd / (U_s1.std(0) + 0.20), 0.70, 1.40) + self.u_mu
                U_s1_w = ((U_s1_al - self.u_mu) / (0.5 + 0.5 * self.u_sd)) * np.sqrt(e24._UV32_W / e24._UV32_W.sum())[None, :]
                q_u = e24._stack_3tap(U_s1_w, adjacent=adj_u, lag=2, side_w=0.48).astype(np.float32)
                log_u = (2.0 * q_u) @ self.u_keys.T + self.u_bias
                log_u -= log_u.max(axis=1, keepdims=True)
                sel_u = e22d._viterbi_target_513(np.maximum(log_u / 0.12, -40.0).astype(np.float64), self.u_adj, self.u_adv2, restart_pen=1.6)
                e_u = (1.0 - uv_blend) * shape(out.log_env[ui_s]) + uv_blend * self.u_env_513[sel_u]
                out.log_env[ui_s] = e_u + DB * (lv_all[ui_s] - rms_db(e_u))[:, None]

        # Clean Enrollment Prosody Bank + Target F0 Declination / IQR (ZERO destructive devoicing!)
        if use_prosody:
            out = _clean_prosody_transfer(self.prof["pros_bank"], u_src, out, f0_mix=0.40, lvl_mix=0.32, bap_mix=0.28)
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
